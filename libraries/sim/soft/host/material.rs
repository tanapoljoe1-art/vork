//! Source quantities are converted once, before assembling element energies.
use anyhow::{Context, Result, ensure};
use vork_usd::{PhysicsIntent, PrimIntent};

pub struct Elasticity {
    pub density: f64,
    pub mass: Option<f64>,
    pub bulk: f64,
    pub shear: f64,
    pub poisson: f64,
    pub elasticity_damping: f64,
    pub bend_damping: f64,
    pub surface: Option<Surface>,
    pub static_friction: f64,
    pub dynamic_friction: f64,
}

pub struct Surface {
    pub thickness: f64,
    pub membrane: f64,
    pub shear: f64,
    pub bend: f64,
}

fn scalar(prim: &PrimIntent, name: &str) -> Result<f64> {
    let value = prim
        .fields
        .get(name)
        .with_context(|| format!("missing authored or schema fallback {name}"))?
        .value
        .as_f64()
        .with_context(|| format!("{name} requires a finite scalar"))?;
    ensure!(value.is_finite(), "{name} must be finite");
    Ok(value)
}

pub fn read(stage: &PhysicsIntent, path: &str, shell: bool) -> Result<Elasticity> {
    let body = stage
        .prims
        .get(path)
        .with_context(|| format!("missing soft body {path}"))?;
    let material = body
        .physics_material
        .as_ref()
        .and_then(|p| stage.prims.get(p))
        .with_context(|| format!("{path}: bind a deformable physics material"))?;
    let m = stage.meters_per_unit;
    let kg = stage.kilograms_per_unit;
    ensure!(
        m.is_finite() && kg.is_finite() && m > 0.0 && kg > 0.0,
        "{path}: invalid stage length or mass unit"
    );
    let pressure_unit = kg / m;
    let young = scalar(material, "omniphysics:youngsModulus")? * pressure_unit;
    let poisson = scalar(material, "omniphysics:poissonsRatio")?;
    ensure!(
        young > 0.0 && poisson > -1.0 && poisson < 0.5,
        "{path}: require E > 0 and -1 < Poisson ratio < 0.5"
    );
    let shear = young / (2.0 * (1.0 + poisson));
    let bulk = young / (3.0 * (1.0 - 2.0 * poisson));
    let density = scalar(material, "omniphysics:density")? * kg / m.powi(3);
    let mass = scalar(body, "omniphysics:mass")? * kg;
    ensure!(
        density >= 0.0 && mass >= 0.0 && (mass > 0.0 || density > 0.0),
        "{path}: supply positive density or body mass"
    );
    let static_friction = scalar(material, "omniphysics:staticFriction")?;
    let dynamic_friction = scalar(material, "omniphysics:dynamicFriction")?;
    ensure!(
        static_friction >= 0.0 && dynamic_friction >= 0.0,
        "{path}: friction must be nonnegative"
    );
    let damping_coefficient = |key: &str| -> Result<f64> {
        let value = if material.fields.contains_key(key) {
            scalar(material, key)?
        } else {
            0.0
        };
        ensure!(value >= 0.0, "{path}: {key} must be nonnegative");
        Ok(value)
    };
    let elasticity_damping = damping_coefficient("physxDeformableMaterial:elasticityDamping")?;
    let bend_damping = damping_coefficient("physxDeformableMaterial:bendDamping")?;
    let surface = if shell {
        let thickness = scalar(material, "omniphysics:surfaceThickness")? * m;
        let bend = scalar(material, "omniphysics:surfaceBendStiffness")? * pressure_unit;
        let stretch = scalar(material, "omniphysics:surfaceStretchStiffness")? * pressure_unit;
        let shear_override = scalar(material, "omniphysics:surfaceShearStiffness")? * pressure_unit;
        ensure!(
            thickness > 0.0 && bend >= 0.0 && stretch >= 0.0 && shear_override >= 0.0,
            "{path}: supply positive thickness and nonnegative stiffness"
        );
        let membrane = (if stretch > 0.0 {
            stretch
        } else {
            young / (1.0 - poisson * poisson)
        }) * thickness;
        let rigidity = (if bend > 0.0 {
            bend
        } else {
            young / (12.0 * (1.0 - poisson * poisson))
        }) * thickness.powi(3);
        Some(Surface {
            thickness,
            membrane,
            bend: rigidity,
            shear: (if shear_override > 0.0 {
                shear_override
            } else {
                shear
            }) * thickness,
        })
    } else {
        None
    };
    Ok(Elasticity {
        density,
        mass: (mass > 0.0).then_some(mass),
        bulk,
        shear,
        poisson,
        elasticity_damping,
        bend_damping,
        surface,
        static_friction,
        dynamic_friction,
    })
}

impl Elasticity {
    /// Lump the rest element mass, then normalize the integral once to the
    /// authored body mass. Pinned rows retain their share of the rest mass.
    pub fn masses<const N: usize>(
        &self,
        particles: usize,
        elements: &[[usize; N]],
        measures: &[f64],
    ) -> Result<Vec<f64>> {
        ensure!(
            elements.len() == measures.len() && N > 0,
            "element mass input mismatch"
        );
        let mut masses = vec![0.0; particles];
        for (element, &measure) in elements.iter().zip(measures) {
            ensure!(
                measure.is_finite() && measure > 0.0,
                "rest element has nonpositive area or volume"
            );
            let share = measure / N as f64;
            for &i in element {
                *masses.get_mut(i).context("invalid rest particle index")? += share;
            }
        }
        let scale = self.mass.map_or_else(
            || self.density * self.surface.as_ref().map_or(1.0, |s| s.thickness),
            |mass| mass / masses.iter().sum::<f64>(),
        );
        for m in &mut masses {
            *m *= scale;
            ensure!(
                m.is_finite() && *m > 0.0,
                "remove unused particles or correct body mass"
            );
        }
        Ok(masses)
    }
}
