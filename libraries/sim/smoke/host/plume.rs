use super::*;
use serde::Deserialize;
use serde_json::Map;
use vork_scene::libraries::{
    builders::schema_keys,
    sim::{SmokeDomain, SmokeProgram, SmokeShaping as Shaping, SmokeThresholdField},
};

pub(super) struct GridDomain {
    pub origin: [f32; 3],
    pub size: [f32; 3],
    pub resolution: [u32; 3],
}

pub(super) fn domain(value: &Value) -> Result<GridDomain> {
    let b: SmokeDomain =
        serde_json::from_value(value.clone()).context("give domain center, size and voxel_size")?;
    ensure!(
        b.center.iter().all(|v| v.is_finite()),
        "give domain a finite center"
    );
    ensure!(
        b.voxel_size.is_finite() && b.voxel_size > 0.,
        "give domain.voxel_size a positive finite pitch"
    );
    let mut resolution = [0; 3];
    for (axis, size) in b.size.into_iter().enumerate() {
        let n = f64::from(size) / f64::from(b.voxel_size);
        ensure!(
            size.is_finite()
                && size > 0.
                && n.round() >= 2.
                && n.round() <= u32::MAX as f64
                && (n - n.round()).abs() <= (n * f32::EPSILON as f64).min(0.001),
            "give domain.size integral multiples of voxel_size (at least two cells per axis)"
        );
        resolution[axis] = n.round() as u32;
    }
    Ok(GridDomain {
        origin: std::array::from_fn(|i| b.center[i] - 0.5 * b.size[i]),
        size: b.size,
        resolution,
    })
}

pub(super) fn faces(value: Option<&Value>) -> Result<u32> {
    let Some(v) = value else {
        // Floor closed (y_min = bit 2), other five faces open.
        return Ok(4);
    };
    let closed = |v: &Value| match v.as_str() {
        Some("open") => Ok(0u32),
        Some("closed") => Ok(1u32),
        _ => bail!("give boundary faces as open or closed"),
    };
    if v.is_string() {
        return Ok(63 * closed(v)?);
    }
    let obj = v
        .as_object()
        .context("give boundary as open, closed or six named faces")?;
    let mut mask = 0;
    for (i, key) in ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
        .iter()
        .enumerate()
    {
        mask |= closed(
            obj.get(*key)
                .with_context(|| format!("give boundary.{key}"))?,
        )? << i;
    }
    ensure!(
        obj.len() == 6,
        "boundary accepts only x_min, x_max, y_min, y_max, z_min, z_max"
    );
    Ok(mask)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sphere {
    shape: String,
    center: [f32; 3],
    radius: f32,
    region: Option<String>,
    field: String,
    operation: String,
    value: Value,
    blend_rate: Option<f32>,
}

pub(super) struct ParsedSources {
    pub rows: Vec<[f32; 3]>,
    pub count: u32,
    pub callbacks: Vec<String>,
    pub has_tracer: bool,
    pub has_fuel: bool,
    pub has_velocity: bool,
    pub has_surface: bool,
    pub swirl: f32,
    pub amplitude: f32,
    pub threshold: f32,
    pub temperature: bool,
    pub disturbance: f32,
    pub shredding: f32,
    pub sharpening: f32,
    pub vorticity: f32,
}

impl ParsedSources {
    /// True when tracers exist and every velocity sphere lies inside a tracer
    /// sphere of compatible region, so clear air never needs independent
    /// momentum-only tile expansion.
    pub fn tracer_domain_safe(&self) -> bool {
        if !self.has_tracer {
            return false;
        }
        let spheres: Vec<&[[f32; 3]]> = self
            .rows
            .chunks_exact(4)
            .take(self.count as usize)
            .collect();
        let tracers: Vec<&&[[f32; 3]]> = spheres
            .iter()
            .filter(|s| s[1][1] == 0. || s[1][1] == 1. || s[1][1] == 3.)
            .collect();
        spheres.iter().filter(|s| s[1][1] == 2.).all(|v| {
            let v_center = v[0];
            let v_radius = v[1][0];
            let v_surface = v[3][1] != 0.;
            tracers.iter().any(|t| {
                let t_surface = t[3][1] != 0.;
                if !v_surface && t_surface {
                    return false;
                }
                let dx = f64::from(v_center[0]) - f64::from(t[0][0]);
                let dy = f64::from(v_center[1]) - f64::from(t[0][1]);
                let dz = f64::from(v_center[2]) - f64::from(t[0][2]);
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                dist + f64::from(v_radius) <= f64::from(t[1][0]) * (1. + 1e-6)
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn check_step(
        &self,
        domain: &GridDomain,
        cell: f32,
        dt: f32,
        buoyancy: f32,
        cooling_rate: f32,
        dissipation: f32,
        viscosity: f32,
        burn_rate: f32,
        soot_yield: f32,
        expansion: f32,
        stock_law: bool,
        stock_force: bool,
    ) -> Result<()> {
        // Conservative first-tick bounds from ambient. A maximum or blend
        // cannot exceed both endpoints. Additive overlaps accumulate in order.
        let mut peaks = [0.0_f64; 4];
        for source in self.rows.chunks_exact(4) {
            let [_, field, operation] = source[1];
            let surface = source[3][1] != 0.;
            let peak = &mut peaks[field as usize];
            let target = f64::from(source[2].into_iter().map(f32::abs).fold(0., f32::max));
            *peak = if operation == 0. {
                *peak + target * f64::from(dt)
            } else if surface && field == 2. && operation == 1. {
                // An oblique directional jet can add momentum to pre-existing flow.
                *peak + 2. * 3_f64.sqrt() * target
            } else {
                peak.max(target)
            };
        }
        let mut dilatation = 0.0_f64;
        if stock_law {
            ensure!(
                (dt * cooling_rate).is_finite()
                    && (dt * dissipation).is_finite()
                    && (dt * burn_rate).is_finite(),
                "smoke reaction rate * dt overflows f32; reduce cooling_rate, dissipation, burn_rate or dt"
            );
            if self.has_fuel {
                let burned = peaks[3]
                    * -(-f64::from(burn_rate) * f64::from(dt)).exp_m1()
                    * ((peaks[1] - 300.) / 300.).clamp(0., 1.);
                let flame = burned / f64::from(dt);
                peaks[0] += burned * f64::from(soot_yield);
                peaks[1] += burned * 1500.;
                dilatation = f64::from(expansion) * flame;
                ensure!(
                    peaks[0] <= f64::from(f32::MAX)
                        && peaks[1] <= f64::from(f32::MAX)
                        && flame <= f64::from(f32::MAX)
                        && dilatation <= f64::from(f32::MAX)
                        && dilatation * f64::from(dt) <= f64::from(f32::MAX),
                    "smoke first-tick combustion or expansion exceeds f32 range; reduce fuel, burn_rate, soot_yield, expansion or dt"
                );
            }
        }
        // The shader forms the force in f32 before multiplying by dt.
        let force = if stock_force {
            (f64::from(buoyancy) * peaks[1]).max(0.5 * peaks[0]) + f64::from(self.amplitude)
        } else {
            0.0
        };
        let speed = peaks[2] + f64::from(dt) * force;
        let cell_travel = speed * f64::from(dt) / f64::from(cell) + dilatation * f64::from(dt);
        ensure!(
            peaks.iter().all(|v| 2. * v <= f64::from(f32::MAX))
                && force <= f64::from(f32::MAX)
                && speed <= f64::from(f32::MAX)
                && speed * 6. / f64::from(cell) + dilatation <= f64::from(f32::MAX)
                && cell_travel <= f64::from(1u32 << 31),
            "reduce sources values, buoyancy, shaping.turbulence.amplitude, expansion or dt to fit the smoke step"
        );
        if stock_force && viscosity > 0. {
            ensure!(
                (viscosity * dt / (cell * cell)).is_finite(),
                "smoke viscosity * dt / cell² overflows f32; reduce viscosity or dt"
            );
        }
        if stock_force && self.amplitude > 0. {
            let k = std::f32::consts::TAU / self.swirl;
            ensure!(
                domain.origin.into_iter().zip(domain.size).all(|(o, s)| (o
                    .abs()
                    .max((o + s).abs())
                    * k)
                    .is_finite()),
                "increase shaping.turbulence.swirl_size to fit world-space coordinates"
            );
        }
        Ok(())
    }

    pub fn parse(options: &Map<String, Value>, has_program: impl Fn(&str) -> bool) -> Result<Self> {
        let mut rows = Vec::new();
        let mut callbacks = Vec::new();
        let mut has_surface = false;
        if let Some(entries) = options.get("sources") {
            let entries = entries.as_array().context("give sources as a list")?;
            for (index, v) in entries.iter().enumerate() {
                let obj = v
                    .as_object()
                    .with_context(|| format!("give sources[{index}] as an object"))?;
                if obj.contains_key("program") {
                    super::super::check_schema_keys(
                        obj,
                        &format!("options.sources[{index}]"),
                        "smoke option",
                        schema_keys::<SmokeProgram>(),
                    )?;
                    let program = obj
                        .get("program")
                        .and_then(Value::as_str)
                        .with_context(|| format!("give sources[{index}] a declared program name"))?;
                    ensure!(
                        has_program(program),
                        "sources[{index}]: unknown program {program}; supply a declared program name"
                    );
                    callbacks.push(program.to_owned());
                    continue;
                }
                let s: Sphere = serde_json::from_value(v.clone())
                    .with_context(|| format!("invalid sources[{index}]"))?;
                ensure!(
                    s.shape == "sphere"
                        && s.radius.is_finite()
                        && s.radius > 0.
                        && s.center.iter().all(|v| v.is_finite()),
                    "give sources[{index}] a sphere with finite center and positive radius"
                );
                let region = match s.region.as_deref() {
                    None | Some("volume") => 0.,
                    Some("surface") => {
                        has_surface = true;
                        1.
                    }
                    _ => bail!("give sources[{index}].region as volume or surface"),
                };
                let (field, value) = match s.field.as_str() {
                    "density" | "temperature" | "fuel" => {
                        let n: f32 = serde_json::from_value(s.value)
                            .context("give scalar source a numeric value")?;
                        ensure!(
                            n.is_finite() && n >= 0.,
                            "give scalar source a finite nonnegative value"
                        );
                        let code = match s.field.as_str() {
                            "density" => 0.,
                            "temperature" => 1.,
                            _ => 3.,
                        };
                        (code, [n; 3])
                    }
                    "velocity" => (
                        2.,
                        serde_json::from_value(s.value)
                            .context("give velocity source a vector value")?,
                    ),
                    _ => bail!(
                        "give sources[{index}].field as density, temperature, fuel or velocity"
                    ),
                };
                ensure!(
                    value.iter().all(|v| v.is_finite()),
                    "give source finite values"
                );
                let op = match s.operation.as_str() {
                    "add" => 0.,
                    "maximum" => 1.,
                    "blend_to_target" => 2.,
                    _ => bail!("give source operation as add, maximum or blend_to_target"),
                };
                ensure!(
                    (op == 2.) == s.blend_rate.is_some(),
                    "give blend_rate only and always for blend_to_target"
                );
                let rate = s.blend_rate.unwrap_or(0.);
                ensure!(
                    rate.is_finite() && rate >= 0.,
                    "give blend_rate a finite nonnegative rate per second"
                );
                rows.extend([s.center, [s.radius, field, op], value, [rate, region, 0.]]);
            }
        }
        let count = u32::try_from(rows.len()).context("too many sources")? / 4;
        let has_tracer = rows
            .chunks_exact(4)
            .any(|s| s[1][1] == 0. || s[1][1] == 1. || s[1][1] == 3.);
        let has_fuel = rows.chunks_exact(4).any(|s| s[1][1] == 3.);
        let has_velocity = rows.chunks_exact(4).any(|s| s[1][1] == 2.);
        if rows.is_empty() {
            rows.push([0.; 3]);
        }
        let shaping: Shaping = serde_json::from_value(
            options.get("shaping").cloned().unwrap_or(json!({})),
        )
        .context("give shaping valid turbulence, disturbance, shredding, sharpening or vorticity values")?;
        let has_fire = has_fuel || !callbacks.is_empty();
        let disturbance = shaping.disturbance.unwrap_or(1.0);
        let shredding = shaping.shredding.unwrap_or(if has_fire { 1.0 } else { 0.0 });
        let sharpening = shaping.sharpening.unwrap_or(0.25);
        let vorticity = shaping.vorticity.unwrap_or(3.4);
        ensure!(
            disturbance.is_finite() && disturbance >= 0.,
            "give shaping.disturbance a finite nonnegative value"
        );
        ensure!(
            shredding.is_finite() && shredding >= 0.,
            "give shaping.shredding a finite nonnegative value"
        );
        ensure!(
            sharpening.is_finite() && (0.0..=1.0).contains(&sharpening),
            "give shaping.sharpening a finite value in [0, 1]"
        );
        ensure!(
            vorticity.is_finite() && vorticity >= 0.,
            "give shaping.vorticity a finite nonnegative value"
        );
        let mut result = Self {
            rows,
            count,
            callbacks,
            has_tracer,
            has_fuel,
            has_velocity,
            has_surface,
            swirl: 1.,
            amplitude: 0.,
            threshold: 0.,
            temperature: false,
            disturbance,
            shredding,
            sharpening,
            vorticity,
        };
        if let Some(t) = shaping.turbulence {
            ensure!(
                t.swirl_size.is_finite()
                    && t.swirl_size > 0.
                    && t.amplitude.is_finite()
                    && t.amplitude >= 0.
                    && t.threshold.is_finite()
                    && t.threshold >= 0.,
                "give turbulence positive swirl_size and finite nonnegative amplitude and threshold"
            );
            result.temperature = match t.threshold_field {
                SmokeThresholdField::Density => false,
                SmokeThresholdField::Temperature => true,
            };
            result.swirl = t.swirl_size;
            result.amplitude = t.amplitude;
            result.threshold = t.threshold;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(options: Value) -> Result<Value> {
        let mut options = options;
        options["name"] = json!("vent");
        let request = json!({"options":options,"scene":{"version":2,"nodes":[]}});
        Ok(crate::sim::evaluate("smoke", &request.to_string())?["scene"].clone())
    }

    #[test]
    fn plume_domain_faces_and_look() {
        let mut options = json!({"sources":[],"domain":{"center":[1,2,3],"size":[2,4,8],"voxel_size":0.25},
            "buoyancy":0.01,"cooling_rate":0.3,
            "shaping":{"turbulence":{"swirl_size":5,"amplitude":2,"threshold_field":"temperature","threshold":10}}});
        let scene = build(options.clone()).unwrap();
        let grid = &scene["geometry"]["vent_volume"]["tile_grid"];
        assert_eq!(grid["dimensions"], json!([8, 16, 32]));
        let inputs = &scene["materials"]["vent_forces"]["inputs"];
        assert_eq!(inputs["origin"], json!([0.0, 0.0, -1.0]));
        assert_eq!(inputs["swirl_size"], 5.0);
        assert_eq!(inputs["amplitude"], 2.0);
        assert_eq!(inputs["temperature_gate"], 1);
        assert_eq!(inputs["threshold"], 10.0);
        assert!((inputs["buoyancy"].as_f64().unwrap() - 0.01).abs() < 1e-8);
        options["look"] = json!({"extinction":3,"emission":[1,2,3]});
        let edited = build(options).unwrap();
        assert_eq!(scene["buffers"], edited["buffers"]);
        for (key, value) in scene["materials"].as_object().unwrap() {
            if key != "vent_medium" {
                assert_eq!(*value, edited["materials"][key]);
            }
        }
        let medium = &edited["materials"]["vent_medium"]["inputs"];
        assert_eq!(medium["extinction"], 3.0);
        assert_eq!(medium["emission"], json!([1.0, 2.0, 3.0]));
        let keys = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"];
        for mask in 0..64u32 {
            let obj: Map<_, _> = keys
                .iter()
                .enumerate()
                .map(|(i, key)| {
                    (
                        key.to_string(),
                        json!(if mask & (1 << i) == 0 {
                            "open"
                        } else {
                            "closed"
                        }),
                    )
                })
                .collect();
            assert_eq!(faces(Some(&Value::Object(obj))).unwrap(), mask);
        }
        assert_eq!(faces(None).unwrap(), 4);
    }

    #[test]
    fn plume_force_must_fit_before_time_scaling() {
        let mut options = json!({"dt":1e-12,"domain":{"center":[0,0,0],"size":[2e10,2e10,2e10],"voxel_size":1e10},
            "sources":[{"shape":"sphere","center":[0,0,0],"radius":2e10,"field":"temperature",
                        "operation":"maximum","value":1e20}],"buoyancy":1e20,"cooling_rate":0.0});
        assert!(
            build(options.clone())
                .unwrap_err()
                .to_string()
                .contains("smoke step")
        );
        options["buoyancy"] = json!(2e18);
        build(options.clone()).unwrap();
        options["shaping"] = json!({"turbulence":{"swirl_size":1,"amplitude":2e38,
            "threshold_field":"temperature","threshold":0}});
        assert!(
            build(options)
                .unwrap_err()
                .to_string()
                .contains("smoke step")
        );
    }

    #[test]
    fn plume_solver_uses_multigrid_cfl2_tracer_support_and_zero_memory_curl() {
        let options = json!({
            "domain": {"center": [0, 8, 0], "size": [16, 16, 16], "voxel_size": 0.5},
            "sources": [
                {"shape": "sphere", "center": [0, 2, 0], "radius": 2, "field": "density", "operation": "add", "value": 0.6},
                {"shape": "sphere", "center": [0, 2, 0], "radius": 2, "field": "velocity", "operation": "blend_to_target", "value": [0, 10, 0], "blend_rate": 4}
            ],
            "shaping": {"turbulence": {"swirl_size": 4, "amplitude": 1.5, "threshold_field": "density", "threshold": 0.01}}
        });
        let mut scene = build(options).unwrap();
        let steps: Vec<&str> = scene["simulation"]["steps"]
            .as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert!(steps.contains(&"vent_plume_curl"));
        assert!(steps.contains(&"vent_pressure_restrict"));
        assert!(steps.contains(&"vent_pressure_coarse"));
        assert!(steps.contains(&"vent_pressure_prolong"));
        assert_eq!(steps.iter().filter(|&&s| s == "vent_pressure").count(), 8);
        assert_eq!(steps.iter().filter(|&&s| s == "vent_pressure_black").count(), 8);
        // Zero extra per-cell buffers: plume_curl aliases dead post-source columns
        // (rhs, pressure, t1), leaving fuel1 free for combustion.
        let curl_inputs = &scene["materials"]["vent_plume_curl"]["inputs"];
        assert_eq!(curl_inputs["curl_x"]["buffer"], "vent_rhs");
        assert_eq!(curl_inputs["curl_y"]["buffer"], "vent_pressure");
        assert_eq!(curl_inputs["curl_z"]["buffer"], "vent_t1");
        assert!(scene["programs"]["vent_advect"]["source"].as_str().unwrap().contains("#define SMOKE_CFL 2."));
        assert!(scene["programs"]["vent_centre_velocity"]["source"].as_str().unwrap().contains("#define SMOKE_CFL 2."));
        assert!(scene["programs"]["vent_mark_support"]["source"].as_str().unwrap().contains("#define SMOKE_TRACER_DOMAIN"));
        assert!(scene["programs"]["vent_pressure_prolong"]["source"].as_str().unwrap().contains("#define SMOKE_PACKED_PRESSURE"));
        scene["nodes"].as_array_mut().unwrap().push(json!({"type": "camera"}));
        let text = scene.to_string();
        vork_scene::v2::Scene::from_json_for_export(text.as_bytes(), text.as_bytes(), None).unwrap();
    }

    #[test]
    fn surface_region_encodes_flag_enables_define_and_keeps_sparse_tiles() {
        let vol = build(json!({
            "domain": {"center": [0, 8, 0], "size": [16, 16, 16], "voxel_size": 0.5},
            "sources": [
                {"shape": "sphere", "center": [0, 2, 0], "radius": 2, "field": "density", "operation": "maximum", "value": 0.6},
                {"shape": "sphere", "center": [0, 2, 0], "radius": 2, "region": "volume", "field": "velocity", "operation": "maximum", "value": [0, 10, 0]}
            ]
        })).unwrap();
        assert!(!vol["programs"]["vent_sources"]["source"].as_str().unwrap().contains("SMOKE_SURFACE_REGION"));
        assert!(!vol["programs"]["vent_forces"]["source"].as_str().unwrap().contains("SMOKE_SURFACE_REGION"));
        assert_eq!(vol["buffers"]["vent_spheres"]["data"][3], json!([0.0, 0.0, 0.0]));
        assert_eq!(vol["buffers"]["vent_spheres"]["data"][7], json!([0.0, 0.0, 0.0]));

        let mut surf = build(json!({
            "domain": {"center": [0, 8, 0], "size": [16, 16, 16], "voxel_size": 0.5},
            "sources": [
                {"shape": "sphere", "center": [0, 2, 0], "radius": 2, "region": "surface", "field": "density", "operation": "maximum", "value": 0.6},
                {"shape": "sphere", "center": [0, 2, 0], "radius": 2, "region": "surface", "field": "velocity", "operation": "maximum", "value": [1, 12, 0]}
            ]
        })).unwrap();
        assert_eq!(surf["buffers"]["vent_spheres"]["data"][3], json!([0.0, 1.0, 0.0]));
        assert_eq!(surf["buffers"]["vent_spheres"]["data"][7], json!([0.0, 1.0, 0.0]));
        for pass in ["vent_sources", "vent_forces", "vent_mark_inlet", "vent_mark_support"] {
            assert!(
                surf["programs"][pass]["source"].as_str().unwrap().contains("#define SMOKE_SURFACE_REGION"),
                "{pass} missing SMOKE_SURFACE_REGION"
            );
        }
        // Surface region uses sparse tiles (not full-domain) and keeps tracer-domain support.
        assert_eq!(surf["materials"]["vent_prepare_support"]["inputs"]["full_domain"], json!(0));
        assert!(surf["simulation"]["steps"].as_array().unwrap().iter().any(|s| s == "vent_mark_support"));
        assert!(surf["programs"]["vent_mark_support"]["source"].as_str().unwrap().contains("#define SMOKE_TRACER_DOMAIN"));
        surf["nodes"].as_array_mut().unwrap().push(json!({"type": "camera"}));
        let text = surf.to_string();
        vork_scene::v2::Scene::from_json_for_export(text.as_bytes(), text.as_bytes(), None).unwrap();

        // A remote clear-air fan (velocity sphere outside every tracer sphere) must keep
        // free-air momentum growth enabled rather than clamping to SMOKE_TRACER_DOMAIN.
        let fan = build(json!({
            "domain": {"center": [64, 16, 16], "size": [128, 32, 32], "voxel_size": 1},
            "boundary": "open",
            "sources": [
                {"shape": "sphere", "center": [0, 16, 16], "radius": 7.5, "field": "velocity", "operation": "blend_to_target", "value": [14, 0, 0], "blend_rate": 20},
                {"shape": "sphere", "center": [68.5, 16.5, 16.5], "radius": 2.5, "field": "density", "operation": "add", "value": 0.6}
            ]
        })).unwrap();
        let mark_src = fan["programs"]["vent_mark_support"]["source"].as_str().unwrap();
        assert!(mark_src.contains("#define SMOKE_FREE_AIR"));
        assert!(!mark_src.contains("#define SMOKE_TRACER_DOMAIN"));
    }

    #[test]
    fn fuel_sphere_enables_combustion_blackbody_medium_and_multigrid_pressure() {
        let mut fire = build(json!({
            "domain": {"center": [0, 2, 0], "size": [4, 4, 4], "voxel_size": 0.125},
            "sources": [
                {"shape": "sphere", "center": [0, 0.3, 0], "radius": 0.3, "field": "density", "operation": "add", "value": 1.0},
                {"shape": "sphere", "center": [0, 0.3, 0], "radius": 0.3, "field": "temperature", "operation": "add", "value": 3000.0},
                {"shape": "sphere", "center": [0, 0.3, 0], "radius": 0.3, "field": "fuel", "operation": "add", "value": 2.0}
            ],
            "burn_rate": 4.0,
            "soot_yield": 0.35,
            "expansion": 0.1
        })).unwrap();
        assert!(fire["programs"]["vent_sources"]["source"].as_str().unwrap().contains("#define SMOKE_FUEL_SOURCE"));
        assert!(fire["materials"]["vent_medium"]["inputs"].get("flame").is_some(), "fuel fire defaults to blackbody fire_medium");
        let steps: Vec<&str> = fire["simulation"]["steps"]
            .as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert!(steps.contains(&"vent_pressure_restrict"));
        assert!(steps.contains(&"vent_plume_curl"));
        fire["nodes"].as_array_mut().unwrap().push(json!({"type": "camera"}));
        let text = fire.to_string();
        vork_scene::v2::Scene::from_json_for_export(text.as_bytes(), text.as_bytes(), None).unwrap();

        let closed = build(json!({
            "boundary": "closed",
            "domain": {"center": [0, 2, 0], "size": [4, 4, 4], "voxel_size": 0.125},
            "sources": [{"shape": "sphere", "center": [0, 0.3, 0], "radius": 0.3, "field": "density", "operation": "add", "value": 1.0}]
        })).unwrap();
        let closed_steps: Vec<&str> = closed["simulation"]["steps"]
            .as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert!(!closed_steps.contains(&"vent_pressure_restrict"));
        assert!(closed["materials"]["vent_medium"]["inputs"].get("emission").is_some(), "smoke-only defaults to non-emissive medium");
    }

    #[test]
    fn retired_legacy_spellings_refuse_with_one_line_replacement() {
        for (options, expected) in [
            (json!({"source":{"rate":[1,2,3]}}), "options.source was removed; use options.sources"),
            (json!({"radius":0.2}), "options.radius was removed; set radius on each sphere entry"),
            (json!({"turbulence":0.5}), "options.turbulence was removed; use options.shaping.turbulence"),
            (json!({"buoyancy_scale":0.01}), "options.buoyancy_scale was renamed to options.buoyancy"),
            (json!({"extinction":2.0}), "options.extinction was moved to options.look.extinction"),
            (json!({"emission":[1,0,0]}), "options.emission was moved to options.look.emission"),
            (json!({"coolingRate":1.0}), "options.coolingRate was renamed to options.cooling_rate"),
            (json!({"burnRate":2.0}), "options.burnRate was renamed to options.burn_rate"),
            (json!({"domain":{"origin":[0,0,0],"size":[1,1,1],"resolution":[8,8,8]}}), "options.domain.origin was removed; use options.domain: {center, size, voxel_size}"),
            (json!({"domain":{"center":[0,0,0],"size":[1,1,1],"resolution":[8,8,8]}}), "options.domain.resolution was removed; use options.domain: {center, size, voxel_size}"),
        ] {
            let error = format!("{:#}", build(options).unwrap_err());
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn rational_dt_strings_are_accepted_and_invalid_clocks_rejected() {
        for dt in ["1/96", "1/48", "1/24"] {
            let mut scene = build(json!({"dt": dt})).unwrap();
            assert_eq!(scene["simulation"]["dt"], json!(dt));
            scene["nodes"].as_array_mut().unwrap().push(json!({"type": "camera"}));
            let text = scene.to_string();
            vork_scene::v2::Scene::from_json_for_export(text.as_bytes(), text.as_bytes(), None).unwrap();
        }
        for bad in [json!("not-a-clock"), json!("0/1"), json!("-1/24"), json!(0), json!(-0.01), json!(true)] {
            let error = format!("{:#}", build(json!({"dt": bad})).unwrap_err());
            assert!(error.contains("dt"), "{bad}: {error}");
        }
    }

    #[test]
    fn invalid_smoke_controls_explain_the_repair() {
        for (options, expected) in [
            (
                json!({"sources":[],"domain":{"center":[0,0,0],"size":[2,2,2.1],"voxel_size":1}}),
                "voxel_size",
            ),
            (
                json!({"sources":[],"boundary":{"y_min":"closed"}}),
                "boundary.x_min",
            ),
            (
                json!({"sources":[],"shaping":{"turbulence":{"mask":"density"}}}),
                "unknown",
            ),
            (
                json!({"sources":[{"shape":"sphere","center":[0,1,0],"radius":1,"operation":"blend_to_target","field":"temperature","value":80}]}),
                "blend_rate",
            ),
            (
                json!({"sources":[{"shape":"sphere","center":[0,1,0],"radius":1,"region":"shell","operation":"maximum","field":"density","value":1}]}),
                "region as volume or surface",
            ),
        ] {
            let error = build(options).unwrap_err();
            assert!(format!("{error:#}").contains(expected), "{error:#}");
        }
    }

    #[test]
    fn shaping_defaults_and_overrides_wire_into_sources_and_forces() {
        // Smoke-only defaults: disturbance 1.0, shredding 0.0, sharpening 0.25, vorticity 3.4,
        // dissipation 0.0, viscosity 0.0.
        let smoke = build(json!({
            "domain": {"center": [0, 2, 0], "size": [4, 4, 4], "voxel_size": 0.25},
            "sources": [{"shape": "sphere", "center": [0, 0.5, 0], "radius": 0.4, "field": "density", "operation": "add", "value": 1.0}]
        })).unwrap();
        let f_in = &smoke["materials"]["vent_forces"]["inputs"];
        let s_in = &smoke["materials"]["vent_sources"]["inputs"];
        assert_eq!(f_in["disturbance"], 1.0);
        assert_eq!(f_in["shredding"], 0.0);
        assert_eq!(f_in["vorticity"], 3.4);
        assert_eq!(f_in["viscosity"], 0.0);
        assert_eq!(s_in["sharpening"], 0.25);
        assert_eq!(s_in["dissipation"], 0.0);

        // Fire defaults: shredding turns on (1.0) automatically when fuel is present.
        let fire = build(json!({
            "domain": {"center": [0, 2, 0], "size": [4, 4, 4], "voxel_size": 0.25},
            "sources": [
                {"shape": "sphere", "center": [0, 0.5, 0], "radius": 0.4, "field": "temperature", "operation": "add", "value": 2000.0},
                {"shape": "sphere", "center": [0, 0.5, 0], "radius": 0.4, "field": "fuel", "operation": "add", "value": 1.5}
            ]
        })).unwrap();
        assert_eq!(fire["materials"]["vent_forces"]["inputs"]["shredding"], 1.0);

        // Explicit overrides wire cleanly and pass scene validation.
        let mut custom = build(json!({
            "domain": {"center": [0, 2, 0], "size": [4, 4, 4], "voxel_size": 0.25},
            "dissipation": 0.3,
            "viscosity": 0.02,
            "shaping": {
                "disturbance": 1.6,
                "shredding": 1.4,
                "sharpening": 0.4,
                "vorticity": 4.2,
                "turbulence": {"swirl_size": 0.8, "amplitude": 1.5, "threshold_field": "density", "threshold": 0.01}
            },
            "sources": [{"shape": "sphere", "center": [0, 0.5, 0], "radius": 0.4, "field": "density", "operation": "add", "value": 1.0}]
        })).unwrap();
        let cf = &custom["materials"]["vent_forces"]["inputs"];
        let cs = &custom["materials"]["vent_sources"]["inputs"];
        assert!((cf["disturbance"].as_f64().unwrap() - 1.6).abs() < 1e-6);
        assert!((cf["shredding"].as_f64().unwrap() - 1.4).abs() < 1e-6);
        assert!((cf["vorticity"].as_f64().unwrap() - 4.2).abs() < 1e-6);
        assert!((cf["viscosity"].as_f64().unwrap() - 0.02).abs() < 1e-6);
        assert!((cs["sharpening"].as_f64().unwrap() - 0.4).abs() < 1e-6);
        assert!((cs["dissipation"].as_f64().unwrap() - 0.3).abs() < 1e-6);
        let cw = &custom["materials"]["vent_wavelet_energy"]["inputs"];
        let cfs = &custom["materials"]["vent_fine_sources"]["inputs"];
        assert!((cw["viscosity"].as_f64().unwrap() - 0.02).abs() < 1e-6);
        assert!((cw["disturbance"].as_f64().unwrap() - 1.6).abs() < 1e-6);
        assert!((cw["shredding"].as_f64().unwrap() - 1.4).abs() < 1e-6);
        assert!((cfs["sharpening"].as_f64().unwrap() - 0.4).abs() < 1e-6);
        assert!((cfs["dissipation"].as_f64().unwrap() - 0.3).abs() < 1e-6);
        custom["nodes"].as_array_mut().unwrap().push(json!({"type": "camera"}));
        let text = custom.to_string();
        vork_scene::v2::Scene::from_json_for_export(text.as_bytes(), text.as_bytes(), None).unwrap();

        // Out-of-range values fail with clear messages.
        for (options, expected) in [
            (json!({"dissipation": -0.1}), "dissipation"),
            (json!({"viscosity": -0.01}), "viscosity"),
            (json!({"shaping": {"disturbance": -0.5}}), "shaping.disturbance"),
            (json!({"shaping": {"shredding": -0.5}}), "shaping.shredding"),
            (json!({"shaping": {"sharpening": 1.5}}), "shaping.sharpening"),
            (json!({"shaping": {"sharpening": -0.1}}), "shaping.sharpening"),
            (json!({"shaping": {"vorticity": -1.0}}), "shaping.vorticity"),
        ] {
            let err = format!("{:#}", build(options).unwrap_err());
            assert!(err.contains(expected), "{err}");
        }
    }
}
