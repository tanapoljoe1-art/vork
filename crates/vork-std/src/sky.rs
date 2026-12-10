//! Author-side solar disc declaration for std/sky's scattering atmosphere.
//! Constants, defaults, sun direction, and optical-depth transmission execute the
//! single-sourced Slang code from `libraries/std/sky.slang`.
use anyhow::{Result, ensure};
use glam::{Quat, Vec3};
use vork_scene::libraries::std_helpers::SkyOptions as Inputs;

unsafe extern "C" {
    fn vork_sky_sun_host(
        sun_elevation: f32,
        sun_rotation: f32,
        altitude: f32,
        air_density: f32,
        aerosol_density: f32,
        ozone_density: f32,
        out_six: *mut f32,
    );
}

fn slang_sun(i: &Inputs) -> (Vec3, Vec3) {
    let mut out = [0.0f32; 6];
    // SAFETY: `out` is a writable 6-float buffer matching `vork_sky_sun_host`.
    unsafe {
        vork_sky_sun_host(
            i.sun_elevation,
            i.sun_rotation,
            i.altitude,
            i.air_density,
            i.aerosol_density,
            i.ozone_density,
            out.as_mut_ptr(),
        );
    }
    (Vec3::new(out[0], out[1], out[2]), Vec3::new(out[3], out[4], out[5]))
}
pub fn evaluate(argument: &str) -> Result<String> {
    let i: Inputs = serde_json::from_str(argument)?;
    ensure!(
        !i.name.is_empty()
            && [
                i.sun_elevation,
                i.sun_rotation,
                i.altitude,
                i.air_density,
                i.aerosol_density,
                i.ozone_density,
                i.sun_size,
                i.sun_intensity
            ]
            .iter()
            .all(|v| v.is_finite()),
        "sky inputs must be finite and named"
    );
    ensure!(
        (0. ..=100000.).contains(&i.altitude)
            && [
                i.air_density,
                i.aerosol_density,
                i.ozone_density,
                i.sun_intensity
            ]
            .iter()
            .all(|v| (0. ..=1000.).contains(v))
            && (0. ..=std::f32::consts::FRAC_PI_2).contains(&i.sun_size),
        "sky inputs outside std/sky ranges"
    );
    let (direction, irradiance) = slang_sun(&i);
    let energy = irradiance * i.sun_intensity * (i.sun_size * 0.25).cos().powi(2);
    let intensity = if i.sun_size > 0. {
        energy.max_element()
    } else {
        0.
    };
    let color = if intensity > 0. {
        (energy / intensity).to_array()
    } else {
        [0.; 3]
    };
    Ok(serde_json::to_string(&serde_json::json!({"materials":{i.name.clone():{"program":"std/sky","inputs":{"sun_elevation":i.sun_elevation,"sun_rotation":i.sun_rotation,"altitude":i.altitude,"air_density":i.air_density,"aerosol_density":i.aerosol_density,"ozone_density":i.ozone_density}}},"nodes":[{"type":"light","name":i.name,"shape":"environment","material":i.name},{"type":"light","name":format!("{}_sun",i.name),"shape":"sun","rotation":Quat::from_rotation_arc(Vec3::NEG_Z,-direction).to_array(),"angle":i.sun_size,"color":color,"energy":intensity}]}))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solar_declarations_follow_azimuth_and_preserve_solar_irradiance() -> Result<()> {
        for rotation in [0., std::f32::consts::FRAC_PI_2, std::f32::consts::PI, -0.7] {
            let result:serde_json::Value=serde_json::from_str(&evaluate(&serde_json::json!({"sun_elevation":0.5,"sun_rotation":rotation,"air_density":0,"aerosol_density":0,"ozone_density":0}).to_string())?)?;
            let sun = &result["nodes"][1];
            let q: [f32; 4] = serde_json::from_value(sun["rotation"].clone())?;
            let expected = Vec3::new(
                0.5f32.cos() * rotation.sin(),
                0.5f32.sin(),
                -0.5f32.cos() * rotation.cos(),
            );
            assert!((-(Quat::from_array(q) * Vec3::NEG_Z) - expected).length() < 1e-6);
            let intensity = sun["energy"].as_f64().unwrap();
            let angle = sun["angle"].as_f64().unwrap();
            let rgb: Vec<f32> = serde_json::from_value(sun["color"].clone())?;
            for k in 0..3 {
                assert!(
                    (rgb[k] as f64 * intensity / (angle * 0.25).cos().powi(2)
                        - [147.4, 185.04, 191.198][k])
                        .abs()
                        < 0.0001
                );
            }
        }
        Ok(())
    }

    #[test]
    fn default_atmosphere_attenuates_blue_more_than_red_and_horizon_occludes() -> Result<()> {
        let defaults = Inputs::default();
        assert!((defaults.sun_elevation - 0.261799).abs() < 1e-6);
        assert_eq!(defaults.altitude, 100.);
        assert_eq!(defaults.air_density, 1.);

        let default_sky: serde_json::Value = serde_json::from_str(&evaluate("{}")?)?;
        let sun = &default_sky["nodes"][1];
        let color: Vec<f64> = serde_json::from_value(sun["color"].clone())?;
        let energy = sun["energy"].as_f64().unwrap();
        assert!(energy > 0. && energy < 191.2, "unexpected default energy {energy}");
        // Rayleigh scattering attenuates blue more strongly than red at low elevation.
        assert!(color[0] > color[2], "expected warmer sun through atmosphere: {color:?}");

        let night: serde_json::Value =
            serde_json::from_str(&evaluate(&serde_json::json!({"sun_elevation": -0.5}).to_string())?)?;
        assert_eq!(night["nodes"][1]["energy"].as_f64().unwrap(), 0.);
        Ok(())
    }
}
