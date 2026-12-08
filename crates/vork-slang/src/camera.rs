//! Camera ray and per-contribution detector stages share ordinary Inputs and effects.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CalibrationLane {
    ScaleX, ScaleY, ShiftX, ShiftY,
    NearClip, FarClip, Projection, Enabled,
    ApertureRadius, FocusDepth, ApertureBlades, ApertureRotation,
    ApertureRatio, ShapeY, ShapeZ, ShapeW,
}

// The bridge row, lane identity, diagnostic label and point sizing role.
use CalibrationLane::*;
const CALIBRATION_ROWS: [(&str, [(CalibrationLane, &str, bool); 4]); 4] = [
    ("screen", [
        (ScaleX, "screen.x", true), (ScaleY, "screen.y", true),
        (ShiftX, "screen.z", true), (ShiftY, "screen.w", true),
    ]),
    ("clip", [
        (NearClip, "clip_start", true), (FarClip, "clip_end", false),
        (Projection, "projection", true), (Enabled, "calibration enabled", true),
    ]),
    ("aperture", [
        (ApertureRadius, "aperture radius", true), (FocusDepth, "focus depth", true),
        (ApertureBlades, "aperture_blades", false), (ApertureRotation, "aperture_rotation", false),
    ]),
    ("shape", [
        (ApertureRatio, "aperture_ratio", false), (ShapeY, "shape.y", false),
        (ShapeZ, "shape.z", false), (ShapeW, "shape.w", false),
    ]),
];

impl CalibrationLane {
    fn fields() -> impl Iterator<Item = (Self, (usize, usize), bool)> {
        CALIBRATION_ROWS.iter().enumerate().flat_map(|(row, (_, fields))| {
            fields.iter().enumerate().map(move |(col, &(lane, _, point_sizing))| {
                (lane, (row, col), point_sizing)
            })
        })
    }

    pub(super) fn position(self) -> (usize, usize) {
        Self::fields().find(|&(lane, ..)| lane == self).unwrap().1
    }

    pub(super) fn point_sizing_positions() -> impl Iterator<Item = (usize, usize)> {
        Self::fields().filter_map(|(_, position, point_sizing)| point_sizing.then_some(position))
    }
}

pub const CAMERA_CALIBRATION_FIELDS: [[&str; 4]; CALIBRATION_ROWS.len()] = {
    let mut fields = [[""; 4]; CALIBRATION_ROWS.len()];
    let mut row = 0;
    while row < CALIBRATION_ROWS.len() {
        let mut col = 0;
        while col < fields[row].len() {
            fields[row][col] = CALIBRATION_ROWS[row].1[col].1;
            col += 1;
        }
        row += 1;
    }
    fields
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CalibrationParameter {
    Aspect,
    Focus,
    Time,
    Base,
    Certificate,
    Status,
    InvalidValue,
}

impl CalibrationParameter {
    pub(super) const LAYOUT: [(Self, &str); 7] = [
        (Self::Aspect, "float aspect"),
        (Self::Focus, "float focus"),
        (Self::Time, "float time"),
        (Self::Base, "uint base"),
        (Self::Certificate, "out float4 r"),
        (Self::Status, "out uint status"),
        (Self::InvalidValue, "out float invalid_value"),
    ];

    pub(super) fn index(self) -> usize {
        Self::LAYOUT.iter().position(|&(parameter, _)| parameter == self).unwrap()
    }
}

// Matches CameraCalibrationStatus in camera_calibration.slang.
#[derive(Debug, Clone, Copy)]
pub(super) enum CalibrationRefusal {
    Lens,
    SensorWidth,
    SensorHeight,
    OrthoScale,
    Projection,
    FocusDistance,
    FocusObjectDepth,
    ApertureFstop,
    ApertureBlades,
    ApertureRatio,
}

impl CalibrationRefusal {
    pub(super) fn decode(status: i64) -> Result<Option<Self>> {
        Ok(Some(match status {
            0 => return Ok(None),
            1 => Self::Lens,
            2 => Self::SensorWidth,
            3 => Self::SensorHeight,
            4 => Self::OrthoScale,
            5 => Self::Projection,
            6 => Self::FocusDistance,
            7 => Self::FocusObjectDepth,
            8 => Self::ApertureFstop,
            9 => Self::ApertureBlades,
            10 => Self::ApertureRatio,
            _ => bail!("invalid projective camera calibration: status = {status}, expected a known CameraCalibrationStatus"),
        }))
    }

    pub(super) fn error(self, value: f32) -> anyhow::Error {
        let (field, limit) = match self {
            Self::Lens => ("lens", "> 0 mm"),
            Self::SensorWidth => ("sensor_width", "> 0 mm"),
            Self::SensorHeight => ("sensor_height", "> 0 mm"),
            Self::OrthoScale => ("ortho_scale", "> 0 m"),
            Self::Projection => ("projection", "0 (persp) when use_dof is true"),
            Self::FocusDistance => ("focus_distance", "> 0 m"),
            Self::FocusObjectDepth => ("focus_object depth", "> 0 m"),
            Self::ApertureFstop => ("aperture_fstop", "> 0"),
            Self::ApertureBlades => ("aperture_blades", "0 or 3 through 16"),
            Self::ApertureRatio => ("aperture_ratio", "0.01 through 100"),
        };
        anyhow::anyhow!("invalid projective camera calibration: {field} = {value}, expected {limit}")
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CameraProgram {
    #[serde(skip)]
    module: std::sync::OnceLock<naga::Module>,
    pub native: String,
    pub include: Vec<PathBuf>,
    pub wgsl: String,
    pub camera_entry: Option<String>,
    pub sensor_entry: Option<String>,
    pub calibration_entry: Option<String>,
    pub inputs: InputLayout,
    pub dependencies: Vec<PathBuf>,
    pub warnings: String,
}
impl Compiler {
    pub fn compile_camera(&self, abi: &Abi, source: &str, origin: &Path, tag: &str) -> Result<CameraProgram> {
        let compiled = self.compile(abi, source, origin, tag, false, |inputs, declarations| {
            ensure!(declarations.contains("camera"),
                "camera material requires CameraRay camera(CameraContext, Inputs) and optional float3 sensor(SensorContext, Inputs)");
            ensure!(inputs.fields.iter().all(|f| !matches!(f.ty, Type::Geometry | Type::Attribute(..)|Type::Aov|Type::FloatGrid|Type::VectorGrid|Type::Image)),
                "camera and sensor inputs must be numeric");
            let decode = inputs.slang_decode();
            let mut wrapper = "[shader(\"compute\")][numthreads(1,1,1)] void vork_entry() {}\n".to_owned();
            if declarations.contains("camera") {
                writeln!(wrapper, "export void vork_camera_{tag}(CameraContext ctx,uint base,out float4 r[3]) {{ {decode} let ray=camera(ctx,inputs); r[0]=float4(ray.origin.x,ray.origin.y,ray.origin.z,ray.wavelength_scale);r[1]=float4(ray.direction,ray.t_min);r[2]=float4(ray.weight.x,ray.weight.y,ray.weight.z,ray.t_max); }}")?;
            }
            if declarations.contains("sensor") {
                writeln!(wrapper, "export void vork_sensor_{tag}(SensorContext ctx,uint base,out float4 r[1]) {{ {decode} r[0]=float4(sensor(ctx,inputs),0.); }}")?;
            }
            if declarations.contains("camera_calibration") {
                write!(wrapper, "export void vork_camera_calibration_{tag}(")?;
                for (index, (parameter, declaration)) in CalibrationParameter::LAYOUT.into_iter().enumerate() {
                    if index > 0 { wrapper.push(','); }
                    wrapper.push_str(declaration);
                    if parameter == CalibrationParameter::Certificate {
                        write!(wrapper, "[{}]", CALIBRATION_ROWS.len())?;
                    }
                }
                write!(wrapper, ") {{ {decode} let c=camera_calibration(aspect,focus,time,inputs);")?;
                for (index, (member, _)) in CALIBRATION_ROWS.iter().enumerate() {
                    write!(wrapper, "r[{index}]=c.{member};")?;
                }
                writeln!(wrapper, "status=uint(c.status);invalid_value=c.invalid_value; }}")?;
            }
            Ok(wrapper)
        })?;
        Ok(CameraProgram {
            module: std::sync::OnceLock::new(),
            calibration_entry: compiled.declarations.contains("camera_calibration").then(||format!("vork_camera_calibration_{tag}_0_{tag}")),
            camera_entry: compiled.declarations.contains("camera").then(||format!("vork_camera_{tag}_0_{tag}")),
            sensor_entry: compiled.declarations.contains("sensor").then(||format!("vork_sensor_{tag}_0_{tag}")),
            native: compiled.native.replace("export void", "public void"),
            include: include_paths(origin),
            wgsl: compiled.output.wgsl,
            inputs: compiled.inputs,
            dependencies: compiled.output.dependencies,
            warnings: compiled.output.diagnostics,
        })
    }
}
impl CameraProgram {
    fn module(&self, abi: &Abi) -> Result<&naga::Module> {
        if self.module.get().is_none() { let _ = self.module.set(validated_module(&self.wgsl, abi)?); }
        Ok(self.module.get().unwrap())
    }

    pub fn uses_time(&self, abi: &Abi) -> Result<bool> {
        effects::camera_uses_time(self.module(abi)?, self.camera_entry.as_deref(), self.sensor_entry.as_deref(), self.calibration_entry.as_deref())
    }

    /// Whether the clock affects the calibration fields used for point sizing.
    #[doc(hidden)]
    pub fn point_projection_uses_time(&self, abi: &Abi) -> Result<bool> {
        let Some(entry) = self.calibration_entry.as_deref() else {
            return Ok(false);
        };
        effects::point_projection_uses_time(self.module(abi)?, entry)
    }

    /// Whether calibration can expose an aperture at any clock/input value.
    pub fn aperture_possible(&self, abi: &Abi, words: &[Option<u32>], aspect: f32, focus: Option<f32>) -> Result<bool> {
        self.calibration_entry.as_ref().map(|entry|
            effects::camera_aperture_possible(self.module(abi)?,entry,words,aspect,focus)
        ).transpose().map(|v|v.unwrap_or(true))
    }

    pub fn calibration(&self, abi: &Abi, words: &[u32], aspect: f32, focus: f32, time: f32) -> Result<Option<[[f32;4];4]>> {
        self.calibration_entry.as_ref().map(|entry| {
            effects::camera_calibration(self.module(abi)?,entry,words,aspect,focus,time)
        }).transpose()
    }

    pub fn unit_weight(&self, abi: &Abi, words: &[Option<u32>]) -> Result<bool> {
        effects::camera_unit_weight(self.module(abi)?,self.camera_entry.as_deref().context("camera entry missing")?,words)
    }

    /// Unknown/animated input words remain unknown. Only a proven identity
    /// wavelength mapping and wavelength-independent detector retain RGB.
    pub fn needs_spectral(&self, abi: &Abi, words: &[Option<u32>]) -> Result<bool> {
        let module = self.module(abi)?;
        effects::camera_needs_spectral(module, self.camera_entry.as_deref(), self.sensor_entry.as_deref(), words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn point_projection_clock_follows_calibration_bridge_fields() -> Result<()> {
        // The enable lane used to be labelled "clip.w". Its clock still
        // controls certificate availability under the new diagnostic name.
        let (row, col) = CalibrationLane::Enabled.position();
        assert_eq!(CAMERA_CALIBRATION_FIELDS[row][col], "calibration enabled");
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let compiler = Compiler::discover();
        for (index, (assignment, affects_sizing)) in [
            ("c.screen.x = time;", true),
            ("c.screen.w = time;", true),
            ("c.clip.x = time;", true),
            ("c.clip.y = time;", false),
            ("c.clip.z = time;", true),
            ("c.clip.w = time;", true),
            ("c.aperture.x = time;", true),
            ("c.aperture.y = time;", true),
            ("c.aperture.z = time;", false),
            ("c.shape.x = time;", false),
            ("c.status = time > 0. ? CameraCalibrationStatus.Lens : CameraCalibrationStatus.Valid;", true),
            ("c.invalid_value = time;", false),
        ].into_iter().enumerate() {
            let source = format!(r#"
                struct Inputs {{}}
                CameraRay camera(CameraContext ctx, Inputs i) {{
                    CameraRay ray;
                    ray.origin = ctx.origin;
                    ray.direction = ctx.forward;
                    return ray;
                }}
                CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {{
                    CameraCalibration c;
                    {assignment}
                    return c;
                }}"#);
            let program = compiler.compile_camera(&abi, &source, Path::new("projection-clock.slang"), &format!("projectionclock{index}"))?;
            assert!(program.uses_time(&abi)?, "{assignment}");
            assert_eq!(program.point_projection_uses_time(&abi)?, affects_sizing, "{assignment}");
            assert_eq!(program.aperture_possible(&abi, &[], 1., None)?,
                assignment == "c.aperture.x = time;", "{assignment}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn camera_stage_effects() -> Result<()> {
        let abi=Abi {aov_count:0, context:Abi::spec_context(), closure:openpbr_fields()};
        let compiler=Compiler::discover();
        let cases=[
            ("CameraRay camera(CameraContext c,Inputs i) {CameraRay r;r.origin=c.origin+c.time;r.direction=c.forward;return r;}",false),
            ("float3 sensor(SensorContext c,Inputs i) {return c.path_length>i.scale ? 1.:0.;}",false),
            ("float3 sensor(SensorContext c,Inputs i) {return c.wavelength>500. ? 1.:0.;}",true),
            ("float helper(SensorContext c) {return c.time;} float3 sensor(SensorContext c,Inputs i) {return helper(c);}",false),
            ("CameraRay camera(CameraContext c,Inputs i) {CameraRay r;r.origin=c.origin;r.direction=normalize(c.forward+c.right);r.weight=float3(i.scale);return r;}",false),
            ("CameraRay camera(CameraContext c,Inputs i) {CameraRay r;r.origin=c.origin;r.direction=c.forward;r.wavelength_scale=i.scale;return r;}",true),
        ];
        for (body,expected) in cases {
            let ray=if body.contains("CameraRay camera") {""} else {"CameraRay camera(CameraContext c,Inputs i) {CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=0.;r.t_max=1000.;return r;}"};
            let source=format!("struct Inputs {{float scale=2.;}};{body}{ray}");
            let p=compiler.compile_camera(&abi,&source,Path::new("camera-effects.slang"),"cameraeffects")?;
            let words=p.inputs.pack(&BTreeMap::new(),|_,_|unreachable!())?;
            assert_eq!(p.uses_time(&abi)?,body.contains("c.time"),"{body}");
            assert!(!p.point_projection_uses_time(&abi)?, "{body}");
            assert_eq!(p.needs_spectral(&abi,&words.iter().copied().map(Some).collect::<Vec<_>>())?,expected,"{body}");
            if body.contains("wavelength_scale=i.scale") {
                let mut identity=words.iter().copied().map(Some).collect::<Vec<_>>();
                identity[0]=Some(1);identity[p.inputs.fields[0].offset]=Some(1f32.to_bits());
                assert!(!p.needs_spectral(&abi,&identity)?);
                assert!(p.needs_spectral(&abi,&[None])?);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod transport_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn surface_spectral_effects_follow_outputs_and_bound_inputs() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        for (body,expected) in [
            ("c.base_color=float3(.5);",false),
            ("float unused=ctx.wavelength;c.base_color=float3(.5);",false),
            ("c.base_color=float3(ctx.wavelength/780.);",true),
            ("c.transmission_dispersion_scale=1.;",false),
            ("c.transmission_weight=1.;c.transmission_dispersion_scale=i.scale;",true),
        ] {
            let source=format!("struct Inputs {{float scale=1.;}}; Closure surface(ShadingContext ctx,Inputs i) {{Closure c;{body}return c;}}");
            let p=Compiler::discover().compile_surface(&abi,&source,Path::new("spectral-effects.slang"),"spectraleffects")?;
            assert_eq!(p.needs_spectral(&abi,&p.inputs.effect_words(&BTreeMap::new(),&BTreeSet::new())?)?,expected,"{body}");
            if body.contains("i.scale") {
                let values=serde_json::from_value(serde_json::json!({"scale":0}))?;
                assert!(!p.needs_spectral(&abi,&p.inputs.effect_words(&values,&BTreeSet::new())?)?);
                assert!(p.needs_spectral(&abi,&p.inputs.effect_words(&values,&["scale".into()].into())?)?);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod wavelength_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn medium_and_emitter_wavelength_dependencies() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        for (expression,expected) in [("c.time",false),("c.wavelength",true)] {
            let source=format!("struct Inputs {{}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m;m.scattering=float3({expression});return m;}}");
            let p=Compiler::discover().compile_medium(&abi,&source,Path::new("medium-spectrum.slang"),"mediumspectrum")?;
            assert_eq!(p.needs_spectral(&abi,&[])?,expected);
            let source=format!("struct Inputs {{}}; Closure surface(ShadingContext c,Inputs i) {{return unlit(float3({expression}));}}");
            let p=Compiler::discover().compile_surface(&abi,&source,Path::new("emitter-spectrum.slang"),"emitterspectrum")?;
            assert_eq!(p.needs_spectral(&abi,&[])?,expected);
        }
        Ok(())
    }
}

#[cfg(all(test, vork_private_tests))]
include!("camera_blend_spectral_tests_private.rs");

#[cfg(test)]
mod calibration_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn std_camera_calibration_owns_optics() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let p=Compiler::discover().compile_camera(&abi,include_str!("../../../libraries/std/camera.slang"),Path::new("std/camera.slang"),"stdcamera")?;
        let words=p.inputs.pack(&BTreeMap::new(),|_,_|unreachable!())?;
        assert!(!p.uses_time(&abi)?);
        assert!(p.unit_weight(&abi,&words.iter().copied().map(Some).collect::<Vec<_>>())?);
        assert!(!p.needs_spectral(&abi,&words.iter().copied().map(Some).collect::<Vec<_>>())?);
        let c=p.calibration(&abi,&words,2.,-1.,0.)?.context("std calibration")?;
        assert_eq!(c[1],[0.1,1000.,0.,1.]);
        assert!((c[0][0]-100./36.).abs()<1e-6);
        assert!((c[0][1]-100./18.).abs()<1e-6);
        assert_eq!(c[2][0],0.);
        let c=p.calibration(&abi,&words,0.5,7.,1.)?.unwrap();
        assert_eq!(c[2][1],7.);
        assert!((c[0][1]-100./36.).abs()<1e-6);
        Ok(())
    }
}
