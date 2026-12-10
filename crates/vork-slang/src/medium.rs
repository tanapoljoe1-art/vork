//! Medium entries share the surface stage's ABI, reflection and compiler transport.
use super::*;
/// Three float4 bridge vectors carry absorption/anisotropy, scattering, and emission.
pub const MEDIUM_VEC4S: usize = 3;
/// The interval proof follows ordered f32 operations, never fast-math algebra.
pub const MEDIUM_FP_FLAGS: [&str;2] = ["-fp-mode","precise"];
/// Vulkan only specifies trig accuracy for angles in [-pi, pi]. Bound the
/// native outputs explicitly, and use the same expression in the proof.
/// Native pow has a restricted base domain; even integer powers use ordered
/// multiplication, so signed bases have the same meaning on both backends.
pub(super) fn program_text(source: &str, origin: &Path) -> String {
    let mut prelude = String::new();
    // A textual include shares the root's macro scope. Intrinsics used only
    // in a header need the same ordered math as intrinsics in the root.
    let may_include = strip_comments(source).is_none_or(|stripped| stripped.contains('#'));
    if may_include || source.contains("pow") {
        prelude.push_str(r#"
float vork_medium_pow(float x, float y) {
    if (y == 2.0) return x * x;
    if (y >= 4.0 && y < 4294967296.0 && floor(y) == y) {
        uint power = uint(y);
        if ((power & 1u) == 0u) {
            float factor = x * x;
            float result = 1.0;
            power >>= 1u;
            for (uint bit = 0u; bit < 31u; ++bit) {
                if ((power & 1u) != 0u) result *= factor;
                power >>= 1u;
                if (power != 0u) factor *= factor;
            }
            return result;
        }
    }
    return pow(x, y);
}
"#);
        for width in 2..=4 {
            let components = ["x", "y", "z", "w"][..width].iter()
                .map(|c| format!("vork_medium_pow(x.{c}, y.{c})")).collect::<Vec<_>>().join(", ");
            writeln!(prelude, "float{width} vork_medium_pow(float{width} x, float{width} y) {{ return float{width}({components}); }}").unwrap();
        }
        prelude.push_str("#define pow(x,y) vork_medium_pow(x,y)\n");
    }
    if may_include || source.contains("sin") {
        prelude.push_str("#define sin(x) clamp(sin(x), -1.0, 1.0)\n");
    }
    if may_include || source.contains("cos") {
        prelude.push_str("#define cos(x) clamp(cos(x), -1.0, 1.0)\n");
    }
    let program = super::program_text(source, origin);
    // Keep authored source locations in Slang diagnostics.
    let (import, rest) = program.split_once('\n').unwrap();
    format!("{import}\n{prelude}{rest}")
}

/// Strip Slang `//` and `/* ... */` comments while preserving string, raw-string
/// and character literals as well as line breaks. Returns `None` on unterminated
/// block comments or literals so callers can treat malformed source conservatively.
fn strip_comments(source: &str) -> Option<String> {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    let mut chunk_start = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                out.push_str(&source[chunk_start..i]);
                out.push(' ');
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
                chunk_start = i;
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                out.push_str(&source[chunk_start..i]);
                out.push(' ');
                i += 2;
                let mut closed = false;
                while i + 1 < bytes.len() {
                    if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        closed = true;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
                if !closed {
                    return None;
                }
                chunk_start = i;
            }
            b'R' if bytes.get(i + 1) == Some(&b'"')
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')) =>
            {
                let delim_start = i + 2;
                let mut j = delim_start;
                while j < bytes.len()
                    && bytes[j] != b'('
                    && !bytes[j].is_ascii_whitespace()
                    && bytes[j] != b')'
                    && bytes[j] != b'\\'
                {
                    j += 1;
                }
                if bytes.get(j) != Some(&b'(') {
                    return None;
                }
                let delim = &source[delim_start..j];
                let terminator = format!("){delim}\"");
                let body_start = j + 1;
                let rel_end = source[body_start..].find(&terminator)?;
                i = body_start + rel_end + terminator.len();
            }
            b'"' | b'\'' => {
                let quote = bytes[i];
                i += 1;
                let mut closed = false;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => {
                            i += 1;
                            let escaped = source[i..].chars().next()?;
                            if matches!(escaped, '\n' | '\r') {
                                return None;
                            }
                            i += escaped.len_utf8();
                        }
                        c if c == quote => {
                            i += 1;
                            closed = true;
                            break;
                        }
                        b'\n' | b'\r' => return None,
                        _ => i += 1,
                    }
                }
                if !closed {
                    return None;
                }
            }
            _ => i += 1,
        }
    }
    out.push_str(&source[chunk_start..]);
    Some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WorkSource {
    pub stable: bool,
    pub has_include: bool,
}

/// Literal includes let Slang resolve shared code without selecting a
/// different callback body for each target. Keep rejecting macro expansion,
/// conditional directives and alternate spellings of preprocessor tokens,
/// while ignoring comments.
pub(super) fn analyze_work_source(source: &str) -> WorkSource {
    // Reject phase 1/2 line splicing and trigraphs before comment stripping,
    // because they alter comment and token boundaries in the preprocessor.
    if ["??=", "\\\n", "\\\r"].iter().any(|needle| source.contains(needle)) {
        return WorkSource { stable: false, has_include: false };
    }
    let Some(stripped) = strip_comments(source) else {
        return WorkSource { stable: false, has_include: false };
    };
    if ["%:", "__target_switch", "VORK_", "SLANG"]
        .iter().any(|needle| stripped.contains(needle))
    {
        return WorkSource { stable: false, has_include: false };
    }
    let mut has_include = false;
    for line in stripped.lines() {
        if !line.contains('#') {
            continue;
        }
        let Some((name, tail)) = line.trim_start().strip_prefix('#')
            .and_then(|line| line.trim_start().strip_prefix("include"))
            .and_then(|line| line.trim_start().strip_prefix('"'))
            .and_then(|line| line.split_once('"'))
        else {
            return WorkSource { stable: false, has_include: false };
        };
        if name.is_empty() || name.contains(['#', '\\']) || !tail.trim().is_empty() {
            return WorkSource { stable: false, has_include: false };
        }
        has_include = true;
    }
    WorkSource { stable: true, has_include }
}

pub(super) fn work_source_stable(source: &str) -> bool {
    analyze_work_source(source).stable
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MediumProgram {
    pub native: String,
    pub native_point: String,
    /// Compiler bridge identity; native instances may be renamed independently.
    coefficient_entry: String,
    work_source_stable: bool,
    pub native_includes: Vec<PathBuf>,
    pub wgsl: String,
    /// local position, time, word base, world position, and an output array of MEDIUM_VEC4S vectors.
    pub point: String,
    /// Proven independent of position by compiler dependency analysis.
    pub homogeneous: bool,
    #[serde(skip)]
    pub emission_free: bool,
    #[serde(skip)]
    pub scattering_free: bool,
    #[serde(skip)]
    pub time_dependent: bool,
    pub inputs: InputLayout,
    pub dependencies: Vec<PathBuf>,
    pub warnings: String,
}
impl Compiler {
    pub fn compile_medium(
        &self,
        abi: &Abi,
        source: &str,
        origin: &Path,
        tag: &str,
    ) -> Result<MediumProgram> {
        let compiled=self.compile(abi,source,origin,tag,true,|inputs,declarations| {
            ensure!(declarations.contains("medium"),"Slang AST probe did not recognize the required medium stage");
            ensure!(inputs.fields.iter().all(|field|field.ty!=Type::Image),"medium image inputs require a volume sampling interface");
            let decode=inputs.slang_decode();
            let entry="[shader(\"compute\")][numthreads(1,1,1)] void vork_entry() {}\n";
            // Preserve authored physical coefficients; transport validates them and
            // refuses the frame instead of silently clamping invalid outputs.
            let point=format!("public MediumCoefficients vork_medium_{tag}_point(float3 p,float time,uint base,float3 world_position,float wavelength=0.) {{\n{decode}\nMediumCoefficients m=medium(MediumContext(p,time,world_position,wavelength),inputs);\nreturn m;}}\npublic MediumCoefficients vork_medium_{tag}_coefficients(float3 p,float time,uint base,float3 world_position,float wavelength=0.) {{return vork_medium_{tag}_point(p,time,base,world_position,wavelength);}}\nexport void vork_medium_{tag}(float3 p,float time,uint base,float3 world_position,out float4 r[{MEDIUM_VEC4S}]) {{\nMediumCoefficients m=vork_medium_{tag}_coefficients(p,time,base,world_position);\nr[0]=float4(m.absorption,m.anisotropy);r[1]=float4(m.scattering,m.diameter);r[2]=float4(m.emission,0);\n}}\n");
            Ok(format!("{entry}{point}"))
        })?;
        let point = format!("vork_medium_{tag}_0_{tag}");
        let output = compiled.output;
        let work_source_stable = work_source_stable(source) && output.medium_dependencies_stable;
        ensure!(output.wgsl.contains(&format!("fn {point}(")), "Slang did not emit {point}");
        let module = validated_module(&output.wgsl, abi)?;
        let homogeneous = effects::medium_homogeneous(&module, &format!("vork_medium_{tag}_point_0_{tag}"),None)?;
        let native_point = format!("vork_medium_{tag}");
        let native = compiled.native.replace("export void", "public void");
        let current = vork_inputs::current_dir()?;
        Ok(MediumProgram {
            native,
            native_point,
            coefficient_entry: format!("vork_medium_{tag}_point_0_{tag}"),
            work_source_stable,
            native_includes: include_paths(origin)
                .into_iter()
                .map(|p| if p.is_absolute() { p } else { current.join(p) })
                .collect(),
            wgsl: output.wgsl,
            point,
            homogeneous,
            emission_free: false,
            scattering_free: false,
            time_dependent: true,
            inputs: compiled.inputs,
            dependencies: output.dependencies,
            warnings: output.diagnostics,
        })
    }
}

impl MediumProgram {
    /// Prove invariance with static words known and animated numeric words unknown,
    /// without baking values into a separate shader per instance.
    pub fn homogeneous_for_inputs(&self,abi:&Abi,words:&[Option<u32>]) -> Result<bool> {
        if self.homogeneous {return Ok(true);}
        let module=validated_module(&self.wgsl,abi)?;
        let entry=&self.coefficient_entry;
        effects::medium_homogeneous(&module,entry,Some(&words[..self.inputs.words]))
    }
}

impl MediumProgram {
    pub fn time_dependent_for_inputs(&self,abi:&Abi,words:&[Option<u32>])->Result<bool> {
        let module=validated_module(&self.wgsl,abi)?;
        effects::medium_time_dependent(&module,&self.coefficient_entry,&words[..self.inputs.words])
    }
    pub fn scattering_free_for_inputs(&self,abi:&Abi,words:&[Option<u32>])->Result<bool> {
        let module=validated_module(&self.wgsl,abi)?;
        effects::medium_scattering_free(&module,&self.coefficient_entry,&words[..self.inputs.words])
    }
    pub fn emission_free_for_inputs(&self,abi:&Abi,words:&[Option<u32>])->Result<bool> {
        let module=validated_module(&self.wgsl,abi)?;
        let entry=&self.coefficient_entry;
        effects::medium_emission_free(&module,entry,&words[..self.inputs.words])
    }

}

#[cfg(test)]
mod tail_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn scattering_proof_keeps_unknown_and_animated_inputs() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        for expression in ["i.amount", "i.amount*c.position.y", "i.amount*c.time"] {
            let source=format!("struct Inputs {{float amount=0.;}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m;m.absorption=float3(.1);m.emission=float3(.2);m.scattering=float3({expression});return m;}}");
            let p=Compiler::discover().compile_medium(&abi,&source,Path::new("scatter-proof.slang"),"scatterproof")?;
            let words=p.inputs.pack(&BTreeMap::new(),|_,_|unreachable!())?;
            let known=words.iter().copied().map(Some).collect::<Vec<_>>();
            assert!(p.scattering_free_for_inputs(&abi,&known)?,"{expression}");
            assert!(!p.scattering_free_for_inputs(&abi,&vec![None;words.len()])?,"{expression}");
            let mut inputs=BTreeMap::new();inputs.insert("amount".into(),serde_json::json!(0.2));
            let positive=p.inputs.pack(&inputs,|_,_|unreachable!())?;
            assert!(!p.scattering_free_for_inputs(&abi,&positive.into_iter().map(Some).collect::<Vec<_>>())?);
        }
        let fog=Compiler::discover().compile_medium(&abi,include_str!("../../vork-scene/tests/fixtures/medium.slang"),Path::new("fog-proof.slang"),"fogproof")?;
        for density in [0.1,1.,10.] {
            let inputs=serde_json::from_value(serde_json::json!({"density":density,"scattering":[0.,0.,0.]}))?;
            let words=fog.inputs.pack(&inputs,|_,_|unreachable!())?;
            assert!(fog.scattering_free_for_inputs(&abi,&words.into_iter().map(Some).collect::<Vec<_>>())?,"fog density {density}");
        }
        for expression in ["0.*exp(c.position.y)", "0.*(1./c.position.y)"] {
            let source=format!("struct Inputs {{}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m;m.scattering=float3({expression});return m;}}");
            let p=Compiler::discover().compile_medium(&abi,&source,Path::new("scatter-nonfinite.slang"),"scatternonfinite")?;
            assert!(!p.scattering_free_for_inputs(&abi,&[])?,"{expression}");
        }
        for expression in ["max(c.time,0.)", "max(c.position.x,0.)", "max(c.wavelength,0.)"] {
            let source=format!("struct Inputs {{}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m;m.scattering=float3({expression});return m;}}");
            let p=Compiler::discover().compile_medium(&abi,&source,Path::new("scatter-varying.slang"),"scattervarying")?;
            assert!(!p.scattering_free_for_inputs(&abi,&[])?,"{expression}");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn medium_clock_dependence_follows_coefficients() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        for (emission,expected) in [("i.energy",false),("i.energy*(1.+sin(c.time))",true),("0.*c.time+i.energy",false)] {
            let source=format!("struct Inputs {{float energy=1.;}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m;m.emission=float3({emission});return m;}}");
            let p=Compiler::discover().compile_medium(&abi,&source,Path::new("medium-clock.slang"),"clock")?;
            let words=p.inputs.pack(&BTreeMap::new(),|_,_|unreachable!())?;
            assert_eq!(p.time_dependent_for_inputs(&abi,&words.into_iter().map(Some).collect::<Vec<_>>())?,expected,"{emission}");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn height_program_has_a_finite_domain_majorant() -> Result<()> {
        let abi=Abi { aov_count: 0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source=include_str!("../tests/fixtures/fog-height.slang");
        let compiler=Compiler::discover();
        let program=compiler.compile_medium(&abi,source,Path::new("height-fog.slang"),"heightfog")?;
        let inputs=serde_json::from_value(serde_json::json!({"falloff":0.5,"absorption":[0.,2.,4.],"scattering":[1.,0.,2.]}))?;
        let words=program.inputs.pack(&inputs,|_,_|unreachable!())?;
        let proof_words=words.iter().copied().map(Some).collect::<Vec<_>>();
        let world_bound=program.carrier_extinction_majorant(&abi,&proof_words,[[0.,0.];3],Some([[-1.,1.];3]),[0.,1.])?;
        assert!(program.extinction_majorant(&abi,&proof_words,[[0.,0.];3],[0.,1.]).is_err());
        let local=compiler.compile_medium(&abi,&source.replace("ctx.world_position.y","ctx.position.y"),Path::new("local-height.slang"),"localheight")?;
        let bound=local.extinction_majorant(&abi,&proof_words,[[-1.,1.];3],[0.,1.])?;
        assert_eq!(world_bound,bound);
        let expected=6.*0.5f32.exp();
        assert!(bound>=expected && bound<expected*1.0001,"{bound} vs {expected}");
        Ok(())
    }
    #[test]
    fn authored_height_fixture_certifies_vacuum_channels() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source=include_str!("../../vork-scene/tests/fixtures/medium.slang");
        let program=Compiler::discover().compile_medium(&abi,source,Path::new("authored-height.slang"),"authoredheight")?;
        for (density,coefficients) in [(0.2,[0.;3]),(0.,[1.;3])] {
            let inputs=serde_json::from_value(serde_json::json!({
                "density":density,"height_falloff":0.4,"absorption":coefficients,"scattering":coefficients
            }))?;
            let words=program.inputs.pack(&inputs,|_,_|unreachable!())?;
            assert!(program.homogeneous_for_inputs(&abi,&words.iter().copied().map(Some).collect::<Vec<_>>())?);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn imported_constant_volume_retains_homogeneous_tail() -> Result<()> {
        let abi=Abi { aov_count: 0,context:Abi::spec_context(),closure:openpbr_fields()};
        for intensity in [0.,1.] {
            let source=format!("import blender.volume; struct Inputs {{}}; MediumCoefficients medium(MediumContext ctx,Inputs inputs) {{MediumPoint m;m.density=.05;m.color=float3(.8);m.blackbody_intensity={intensity:.1};return principled_volume(m);}}");
            let program=Compiler::discover().compile_medium(&abi,&source,Path::new("constant-volume.slang"),"constantvolume")?;
            assert!(program.homogeneous_for_inputs(&abi,&[])?,"{}",program.wgsl);
        }
        let source="import blender.volume; struct Inputs {}; MediumCoefficients medium(MediumContext ctx,Inputs inputs) {MediumPoint m;m.density=.05*exp(-ctx.position.y);m.color=float3(.8);return principled_volume(m);}";
        let program=Compiler::discover().compile_medium(&abi,source,Path::new("varying-volume.slang"),"varyingvolume")?;
        assert!(!program.homogeneous_for_inputs(&abi,&[])?);
        assert!(program.emission_free_for_inputs(&abi,&[])?,"{}",program.wgsl);
        for declaration in ["MediumCoefficients m;","MediumCoefficients m={};"] {
            let source=format!("struct Inputs {{}}; MediumCoefficients medium(MediumContext ctx,Inputs inputs) {{{declaration}m.absorption=float3(exp(-ctx.position.y));return m;}}");
            let program=Compiler::discover().compile_medium(&abi,&source,Path::new("default-emission.slang"),"defaultemission")?;
            assert!(!program.homogeneous_for_inputs(&abi,&[])?);
            assert!(program.emission_free_for_inputs(&abi,&[])?,"{}",program.wgsl);
        }
        Ok(())
    }

}

/// Range of one animated numeric input word, after the renderer's conversion
/// to the material's reflected storage type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MediumInputRange {
    Float([f32; 2]),
    Int([i32; 2]),
    Uint([u32; 2]),
    /// Per-publication enclosure for dense samples inside a local spatial box.
    /// Keyed by the private grid descriptor, beyond reflected material words.
    GridTile { position: [[f32; 2]; 3], values: [f32; 2] },
}

pub struct MediumBoundsEvaluator {
    module: naga::Module,
    entry: String,
}

impl MediumBoundsEvaluator {
    pub fn shell_bound(&self, words:&[Option<u32>], ranges:&BTreeMap<usize,MediumInputRange>,
        position:[[f32;2];3], world:Option<[[f32;2];3]>, times:[f32;2], radius:[f64;2]) -> Result<f32> {
        effects::shell_majorant(&self.module,&self.entry,words,ranges,position,world,times,radius)
    }
    pub fn extinction_bound(&self, words:&[Option<u32>], ranges:&BTreeMap<usize,MediumInputRange>,
        position:[[f32;2];3], world:Option<[[f32;2];3]>, times:[f32;2]) -> Result<f32> {
        effects::medium_majorant(&self.module,&self.entry,words,ranges,position,world,times)
    }
    pub fn emission_bound(&self, words:&[Option<u32>], ranges:&BTreeMap<usize,MediumInputRange>,
        position:[[f32;2];3], world:Option<[[f32;2];3]>, times:[f32;2]) -> Result<f32> {
        effects::medium_emission_bound(&self.module,&self.entry,words,ranges,position,world,times)
    }

    /// Importance only: unresolved RGB modulation may have unit luminance.
    pub fn emission_guide(&self, words:&[Option<u32>], ranges:&BTreeMap<usize,MediumInputRange>,
        position:[[f32;2];3], world:Option<[[f32;2];3]>, times:[f32;2]) -> Result<f32> {
        effects::medium_emission_guide(&self.module,&self.entry,words,ranges,position,world,times)
    }

    pub fn proves_vacuum(
        &self, words: &[Option<u32>], ranges: &BTreeMap<usize, MediumInputRange>,
        position: [[f32; 2]; 3], world: Option<[[f32; 2]; 3]>, times: [f32; 2],
        emission_free: bool,
    ) -> bool {
        effects::medium_majorant(&self.module, &self.entry, words, ranges, position, world, times)
            .is_ok_and(|bound| bound == 0.)
            && (emission_free || self.emission_bound(words, ranges, position, world, times)
                .is_ok_and(|bound| bound == 0.))
    }
}

impl MediumProgram {
    /// Conservative complete-expression extinction bound over a finite local
    /// space/time domain. Unknown input words (including animation) cannot be
    /// specialized to their initial values. Unsupported operations are errors.
    pub fn extinction_majorant(&self, abi:&Abi, words:&[Option<u32>], position:[[f32;2];3], times:[f32;2])->Result<f32> {
        self.carrier_extinction_majorant(abi, words, position, None, times)
    }

    pub fn carrier_extinction_majorant(&self, abi:&Abi, words:&[Option<u32>], position:[[f32;2];3], world:Option<[[f32;2];3]>, times:[f32;2])->Result<f32> {
        self.carrier_extinction_majorant_with_inputs(abi, words, &BTreeMap::new(), position, world, times)
    }

    pub fn carrier_extinction_majorant_with_inputs(
        &self, abi: &Abi, words: &[Option<u32>], ranges: &BTreeMap<usize, MediumInputRange>,
        position: [[f32; 2]; 3], world: Option<[[f32; 2]; 3]>, times: [f32; 2],
    ) -> Result<f32> {
        let module = validated_module(&self.wgsl, abi)?;
        effects::carrier_majorant(&module, &self.coefficient_entry, words, ranges, position, world, times)
    }

    /// Extinction at fixed sample points of a
    /// certification domain: carrier positions and times, with each grid and
    /// animated float input at one value inside its published range. A
    /// measurement to compare a proven majorant against, never a bound.
    /// Empty when no sample has a finite value, or a grid has no finite range.
    pub fn extinction_samples(
        &self, abi: &Abi, words: &[Option<u32>], ranges: &BTreeMap<usize, MediumInputRange>,
        position: [[f32; 2]; 3], world: Option<[[f32; 2]; 3]>, times: [f32; 2],
    ) -> Result<Vec<([f32; 3], Option<[f32; 3]>, f32)>> {
        const SAMPLES: usize = 32;
        let module = validated_module(&self.wgsl, abi)?;
        let mut grids = Vec::new();
        for field in &self.inputs.fields {
            if !matches!(field.ty, crate::Type::FloatGrid | crate::Type::VectorGrid) { continue; }
            let Some(Some(slot)) = words.get(field.offset) else { return Ok(Vec::new()) };
            let slot = *slot as usize;
            let range = |i: usize| words.get(slot + i).copied().flatten().map(f32::from_bits);
            match (range(4), range(5)) {
                (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo <= hi => grids.push((slot, [lo, hi])),
                _ => return Ok(Vec::new()),
            }
        }
        // Radical inverses in distinct prime bases; the first sample is the
        // domain's centre with every sampled input at its largest value.
        const PRIMES: [u32; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        let fraction = |index: usize, dimension: usize| -> f32 {
            if index == 0 { return if dimension < 4 { 0.5 } else { 1. }; }
            let base = PRIMES[dimension % PRIMES.len()];
            let (mut n, mut scale, mut value) = ((index + dimension / PRIMES.len()) as u32, 1. / base as f32, 0.);
            while n > 0 { value += (n % base) as f32 * scale; n /= base; scale /= base as f32; }
            value
        };
        let at = |[lo, hi]: [f32; 2], f: f32| (lo + (hi - lo) * f).clamp(lo, hi);
        let mut samples = Vec::with_capacity(SAMPLES);
        for index in 0..SAMPLES {
            let point = |box_: [[f32; 2]; 3]| std::array::from_fn(|axis| { let v = at(box_[axis], fraction(index, axis)); [v, v] });
            let time = at(times, fraction(index, 3));
            let mut sample = words.to_vec();
            for (g, (slot, range)) in grids.iter().enumerate() {
                let v = at(*range, fraction(index, 4 + g)).to_bits();
                sample[slot + 4] = Some(v);
                sample[slot + 5] = Some(v);
            }
            let sampled = ranges.iter().enumerate().map(|(r, (&key, range))| {
                let f = fraction(index, 4 + grids.len() + r);
                (key, match *range {
                    MediumInputRange::Float(range) => { let v = at(range, f); MediumInputRange::Float([v, v]) }
                    MediumInputRange::GridTile { position, values } => { let v = at(values, f); MediumInputRange::GridTile { position, values: [v, v] } }
                    other => other,
                })
            }).collect();
            if let Ok(value) = effects::medium_majorant(&module, &self.coefficient_entry, &sample, &sampled,
                point(position), world.map(point), [time, time]) {
                samples.push((point(position).map(|v| v[0]), world.map(|w| point(w).map(|v| v[0])), value));
            }
        }
        Ok(samples)
    }

    pub fn bounds_evaluator(&self, abi:&Abi) -> Result<MediumBoundsEvaluator> {
        Ok(MediumBoundsEvaluator {module:validated_module(&self.wgsl,abi)?,entry:self.coefficient_entry.clone()})
    }

    /// Bound every RGB emission component throughout the supplied domain. Grid
    /// input ranges must cover every lookup the program can make there.
    pub fn carrier_emission_bound_with_inputs(
        &self, abi: &Abi, words: &[Option<u32>], ranges: &BTreeMap<usize, MediumInputRange>,
        position: [[f32; 2]; 3], world: Option<[[f32; 2]; 3]>, times: [f32; 2],
    ) -> Result<f32> {
        self.bounds_evaluator(abi)?.emission_bound(words,ranges,position,world,times)
    }
}

#[cfg(test)]
mod certificate_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn bounded_procedurals_certify_through_slang() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        for (name, imports, density) in [
            ("puff", "", "exp(-20.*dot(c.position,c.position))"),
            ("factors", "", "exp(-dot(c.position,c.position))*smoothstep(-1.,1.,c.position.y)"),
            ("white", "import std.procedurals;", "white_noise(c.position).value"),
        ] {
            let source = format!("{imports} struct Inputs {{}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m; m.absorption={density}; return m;}}");
            let program = Compiler::discover().compile_medium(&abi,&source,Path::new("bounded.slang"),name)?;
            program.bounded_work_for_inputs(&abi,&[]).with_context(|| format!("{name}: {}", program.wgsl))?;
            let bound = program.extinction_majorant(&abi,&[],[[-2.,2.];3],[0.,1.])
                .with_context(|| format!("{name}: {}", program.wgsl))?;
            assert!(bound >= 1. && bound < 1.01, "{name}: {bound}");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn sunbeam_math_certifies_through_the_slang_bridge() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        for (tag, body, expected) in [
            ("swirl", "float3 p=clamp(c.position,-6.,6.); float t=c.time;
                m.absorption=clamp(1.+i.swirl*(sin(p.x*.37+t*.21)+sin(p.z*.31-p.y*.13-t*.08)
                    +sin(p.y*.59+p.x*.21-t*.27)),.1,2.);", 2.),
            ("phase", "float ph=clamp(i.phase,0.,10.); float x=c.position.x*.37+ph*.11;
                float t=abs((x-floor(x))*2.-1.);m.absorption=clamp(t*t*(3.-2.*t)*2.-1.,.1,2.);", 2.),
            ("beam", "float3 p=clamp(c.position,-4.,4.);
                m.absorption=sqrt(p.x*p.x+p.y*p.y);", 32f32.sqrt()),
            ("powers", "m.absorption=sqrt(pow(c.position.x,4.) + pow(c.position.y,6.));", 4352f32.sqrt()),
            ("cosine", "m.absorption=cos(c.position.x * .1 + 1.);", 0.6f32.cos()),
            ("saturated", "m.absorption=saturate(c.world_position.x);", 1.),
        ] {
            let source = format!("struct Inputs {{float swirl=.45;float phase=0.;}};
                MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m;{body}return m;}}");
            let program=Compiler::discover().compile_medium(&abi,&source,Path::new("sunbeam.slang"),tag)?;
            let defaults = program.inputs.pack(&BTreeMap::new(), |_, _| unreachable!())?;
            let dynamic = ["phase".to_owned()].into_iter().collect();
            let words = program.inputs.varying_words(&defaults, &dynamic);
            let bound = program.extinction_majorant(&abi, &words, [[-4.,4.];3], [0.,12.])
                .with_context(|| format!("{tag}: {}", program.wgsl))?;
            assert!(bound >= expected && bound < expected + 0.001, "{tag}: {bound} vs {expected}");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn animated_float_vector_and_integer_words_keep_their_numeric_ranges() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let source = "struct Inputs {float2 drift; int count; uint extra;};
            MediumCoefficients medium(MediumContext c, Inputs i) {
                MediumCoefficients m;
                m.absorption = i.drift.y * (1. + c.position.x*c.position.x) + float(i.count) + float(i.extra);
                return m;
            }";
        let program = Compiler::discover().compile_medium(&abi, source, Path::new("ranges.slang"), "ranges")?;
        let packed = program.inputs.pack(&BTreeMap::new(), |_, _| unreachable!())?;
        let dynamic = ["drift", "count", "extra"].map(str::to_owned).into_iter().collect();
        let words = program.inputs.varying_words(&packed, &dynamic);
        let offsets: BTreeMap<_, _> = program.inputs.fields.iter().map(|f| (f.name.as_str(), f.offset)).collect();
        let ranges = BTreeMap::from([
            (offsets["drift"], MediumInputRange::Float([0., 100.])),
            (offsets["drift"] + 1, MediumInputRange::Float([2., 9.])),
            (offsets["count"], MediumInputRange::Int([-2, 4])),
            (offsets["extra"], MediumInputRange::Uint([2, 3])),
        ]);
        let bound = program.carrier_extinction_majorant_with_inputs(
            &abi, &words, &ranges, [[-1., 1.]; 3], None, [0., 1.],
        )?;
        assert!((25. .. 25.0001).contains(&bound), "{bound}");
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang"]
    fn axis_falloff_with_supplied_inputs_certifies_in_a_world_carrier()->Result<()> {
        // Sizzle n-robot's sun-shaft dust: Gaussian falloff from an axis.
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="struct Inputs {float density=0.2; float3 origin=float3(2.2,0.96,0.); float3 dir=float3(-0.877,-0.408,-0.252); float radius=0.35; float3 color=float3(1.,0.97,0.92);};
            MediumCoefficients medium(MediumContext ctx,Inputs i) {
                float3 p=ctx.world_position-i.origin;
                float a=dot(p,i.dir);
                float3 perp=p-a*i.dir;
                float k=i.density*exp(-dot(perp,perp)/(i.radius*i.radius));
                MediumCoefficients m={};
                m.scattering=k*i.color;
                m.absorption=k*float3(0.04,0.05,0.07);
                return m;
            }";
        let p=Compiler::discover().compile_medium(&abi,source,Path::new("axis-falloff.slang"),"axisfalloff")?;
        let values=BTreeMap::from([("density".into(),serde_json::json!(0.12)),("radius".into(),serde_json::json!(0.26)),
            ("dir".into(),serde_json::json!([-0.889092,-0.380188,-0.254896]))]);
        let words=p.inputs.pack(&values,|_,_|unreachable!())?.into_iter().map(Some).collect::<Vec<_>>();
        let world=Some([[0.,4.],[0.,3.],[-2.,2.]]);
        let bound=p.carrier_extinction_majorant(&abi,&words,[[-1.,1.];3],world,[0.,1.])?;
        // Channel 0 peaks at 0.12*(1+0.04) on the axis.
        let peak=0.12f32*1.04;
        assert!(bound>=peak && bound<peak*1.001,"{bound} vs {peak}");
        // A radius that is not a nonzero constant leaves the Gaussian unbounded.
        let animated=p.inputs.varying_words(&p.inputs.pack(&values,|_,_|unreachable!())?,&["radius".to_owned()].into_iter().collect());
        let error=p.carrier_extinction_majorant(&abi,&animated,[[-1.,1.];3],world,[0.,1.]).unwrap_err();
        assert!(format!("{error:#}").contains("cannot prove finite extinction"),"{error:#}");
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang"]
    fn normalising_divide_certifies_like_its_divide_free_form()->Result<()> {
        // Sizzle n-ink's repro: a colour normalised by its own density.
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let program=|tag:&str,mix:&str| {
            let source=format!("struct Inputs {{ float r = 0.5; float3 indigo = float3(0.10, 0.16, 0.85); float3 vermilion = float3(0.92, 0.22, 0.06); }};
                float crisp(float c, float knee) {{ return c * c / (c + knee); }}
                MediumCoefficients medium(MediumContext ctx, Inputs i) {{
                    float d = saturate(1.0 - dot(ctx.position, ctx.position) / (i.r * i.r));
                    MediumCoefficients m = {{}};
                    {mix}
                    return m;
                }}");
            Compiler::discover().compile_medium(&abi,&source,Path::new("ink.slang"),tag)
        };
        let bound=|p:&MediumProgram| {
            let words=p.inputs.pack(&BTreeMap::new(),|_,_|unreachable!())?.into_iter().map(Some).collect::<Vec<_>>();
            p.carrier_extinction_majorant(&abi,&words,[[-0.5,0.5];3],None,[0.,1.]).with_context(|| p.wgsl.clone())
        };
        let divide=bound(&program("divide","float3 col = (d * float3(0.1,0.2,0.9)) / max(d, 1e-6);
            m.scattering = 200.0 * d * col; m.absorption = 200.0 * d * (1.0 - col);")?)?;
        let plain=bound(&program("nodivide","float3 col = d * float3(0.1,0.2,0.9);
            m.scattering = 200.0 * col; m.absorption = 200.0 * (d - col);")?)?;
        // True peak 200 at the centre; the interval sum of the two halves is 380 in both forms.
        assert!(plain>=380. && plain<380.001 && divide>=380. && divide<plain*1.0001,"{divide} vs {plain}");
        // Two concentrations mixed by their total, which Slang splits into
        // single-store locals; one passes through a ratio helper.
        let mixed=bound(&program("mix","float a = d; float b = crisp(saturate(ctx.position.x + 0.5), 0.04);
            float total = a + b;
            m.scattering = 900.0 * (a * i.indigo + b * i.vermilion) / max(total, 1e-6);")?)?;
        assert!(mixed>=900.*0.92 && mixed<900.*0.92*1.0001,"{mixed}");
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn complementary_medium_coefficients_share_a_carrier_bound() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        for blend in ["a * (1.0 - t) + b * t", "lerp(a, b, t)"] {
            let source = format!("import blender.volume;
                struct Inputs {{}};
                float3 blend(float3 a, float3 b, float t) {{ return {blend}; }}
                MediumCoefficients medium(MediumContext c, Inputs i) {{
                    MediumPoint p = {{}};
                    p.density = saturate(c.position.y);
                    p.color = blend(float3(.3,.7,1.), float3(2.,.9,.4), saturate(c.time));
                    return principled_volume(p);
                }}");
            let program = Compiler::discover().compile_medium(&abi, &source, Path::new("blend.slang"), "blend")?;
            let bound = program.extinction_majorant(&abi, &[], [[-1., 1.]; 3], [0., 1.])?;
            // At y=t=1 the first channel scatters 2, even though density is only 1.
            assert!((2.0..2.02).contains(&bound), "{blend}: {bound}");
        }
        Ok(())
    }

    #[test]
    #[ignore="requires pinned Slang"]
    fn sampled_peak_measures_a_loose_proof()->Result<()> {
        // x*1000*(1-x) peaks at 250 for x = 1/2; intervals prove 1000.
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i) {
            float x=saturate(c.position.x);
            MediumCoefficients m={}; m.absorption=float3(x*1000.*(1.-x)); return m;}";
        let p=Compiler::discover().compile_medium(&abi,source,Path::new("loose.slang"),"loose")?;
        let domain=[[-1.,1.];3];
        let proven=p.carrier_extinction_majorant(&abi,&[],domain,None,[0.,1.])?;
        let peak=p.extinction_samples(&abi,&[],&BTreeMap::new(),domain,None,[0.,1.])?.into_iter().map(|(_,_,v)|v).reduce(f32::max).context("no sample")?;
        assert!(proven>=1000. && (249.9..250.1).contains(&peak),"{proven} vs {peak}");
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang"]
    fn compiled_certificate_covers_inputs_helpers_time_and_unsampled_peak()->Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="struct Inputs {float amplitude=1000.;}; float peak(float x,float time) {return x>.01 && x<.02 ? 1.+time : 0.;} MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;m.absorption=float3(i.amplitude*peak(c.position.x,c.time));return m;}";
        let p=Compiler::discover().compile_medium(&abi,source,Path::new("certified-peak.slang"),"peak")?;
        let words=p.inputs.pack(&BTreeMap::new(),|_,_|unreachable!())?;
        let bound=p.extinction_majorant(&abi,&words.iter().copied().map(Some).collect::<Vec<_>>(),[[-1.,1.];3],[0.,2.])?;
        assert!(bound>=3000. && bound<3000.01,"{bound}");
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang"]
    fn world_position_retains_spatial_dependency()->Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let p=Compiler::discover().compile_medium(&abi,"struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;m.emission=c.world_position;return m;}",Path::new("world-coordinates.slang"),"worldcoordinates")?;
        assert!(!p.homogeneous_for_inputs(&abi,&[])?);
        Ok(())
    }
}

#[cfg(test)]
mod principled_certificate_tests {
    use super::*;
    #[test]
    #[ignore="requires pinned Slang"]
    fn converted_volume_coefficients_are_certified()->Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="import blender.volume; struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumPoint m={};m.density=.8+.4*c.position.z;return principled_volume(m);}";
        let p=Compiler::discover().compile_medium(&abi,source,Path::new("converted-volume.slang"),"converted")?;
        let bound=p.extinction_majorant(&abi,&[],[[-0.5,0.5];3],[0.,1.])?;
        assert!(bound>=1. && bound<1.00001,"{bound}");
        Ok(())
    }
}

#[cfg(test)]
mod arithmetic_contract_tests {
    use super::*;
    #[test]
    #[ignore="requires pinned Slang; verifies the certificate's native arithmetic contract"]
    fn certified_operations_preserve_order_in_spirv_and_metal()->Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="struct Inputs {float a=16777216.;float b=-16777216.;float c=-1.;float d=-.5;float e=1.5;}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;float sum=(((i.a+i.b)+i.c)+i.d)+i.e;m.absorption=float3(sum+max(c.position.x,0.));return m;}";
        let p=Compiler::discover().compile_medium(&abi,source,Path::new("ordered-medium.slang"),"ordered")?;
        let words=p.inputs.pack(&BTreeMap::new(),|_,_|unreachable!())?;
        assert_eq!(p.extinction_majorant(&abi,&words.iter().copied().map(Some).collect::<Vec<_>>(),[[-1.,0.],[-1.,1.],[-1.,1.]],[0.,1.])?,0.);
        // These runtime words must not be reassociated. All operations in the
        // declared graph are exact, but a different parenthesization can add .5.
        let mut modules=abi.native_modules();
        modules[0].1=abi.module();
        modules.push(("point_program".into(),p.native.clone()));
        modules.push(("ordered_test".into(),format!(r#"
import point_program;
[[vk::binding(0,0)]] StructuredBuffer<uint> words;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> output;
export uint native_material_word(uint i) {{return words[i];}}
[shader("compute")][numthreads(1,1,1)] void main() {{
    float4 values[3];{}(float3(-.5,0.,0.),0.,0u,float3(-.5,0.,0.),values);output[0]=values[0];
}}
"#,p.native_point)));
        let refs=modules.iter().map(|(n,s)|(n.as_str(),s.as_str())).collect::<Vec<_>>();
        let compiler=Compiler::discover();
        let bytes=compiler.compile_modules(&refs,"ordered_test",&[("main","compute")],
            &["-target","spirv","-emit-spirv-directly","-DVORK_NATIVE_MEDIUM","-fp-mode","precise"])?;
        let words=bytes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let mut protected=std::collections::BTreeSet::new();let mut arithmetic=Vec::new();let mut at=5;
        while at<words.len() {
            let count=(words[at]>>16) as usize;let op=words[at]&0xffff;
            ensure!(count>0 && at+count<=words.len(),"invalid SPIR-V instruction");
            if op==71 && count>=3 && words[at+2]==42 {protected.insert(words[at+1]);}
            if matches!(op,129|131|133|136) {arithmetic.push(words[at+2]);}
            at+=count;
        }
        assert!(arithmetic.len()>=4,"runtime arithmetic was not exercised");
        assert!(arithmetic.iter().all(|id|protected.contains(id)),"certificate arithmetic lacks NoContraction: {arithmetic:?}, protected {protected:?}");
        let msl=compiler.compile_modules(&refs,"ordered_test",&[("main","compute")],
            &["-target","metal","-DVORK_NATIVE_MEDIUM","-fp-mode","precise"])?;
        assert!(msl.starts_with(b"#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n"));
        Ok(())
    }
}

#[cfg(test)]
mod identity_and_grid_tests {
    use super::*;
    #[test]
    #[ignore="requires pinned Slang"]
    fn coefficient_analysis_survives_native_specialization() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let mut p=Compiler::discover().compile_medium(&abi,"struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;m.absorption=float3(exp(-c.position.y));return m;}",Path::new("renamed-medium.slang"),"renamed")?;
        p.native_point.push_str("_homogeneous");
        assert!(!p.homogeneous_for_inputs(&abi,&[])?);
        assert!(p.emission_free_for_inputs(&abi,&[])?);
        let bound=p.extinction_majorant(&abi,&[],[[-1.,1.];3],[0.,1.])?;
        assert!(bound>=1f32.exp() && bound<1f32.exp()*1.00001);
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang"]
    fn sparse_grid_analysis_remains_conservative() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="import std.grid; struct Inputs {FloatGrid density;VectorGrid color;}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;float d=max(sample_grid(i.density,c.position),0.);float3 a=max(sample_grid(i.color,c.position),0.);m.scattering=d*a;m.absorption=d*max(1.-a,0.);m.emission=.1*a;return m;}";
        let p=Compiler::discover().compile_medium(&abi,source,Path::new("sparse-medium.slang"),"sparse")?;
        // Grid payloads live beyond the reflected numeric input words.
        let words=vec![Some(128);p.inputs.words];
        assert!(!p.homogeneous_for_inputs(&abi,&words)?);
        assert!(!p.emission_free_for_inputs(&abi,&words)?);
        Ok(())
    }
}

#[cfg(test)]
mod dense_certificate_tests {
    use super::*;
    #[test]
    #[ignore="requires pinned Slang"]
    fn blackbody_guide_preserves_temperature_dependent_intensity() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let source = "import std.color; import std.grid; struct Inputs { FloatGrid heat; }; MediumCoefficients medium(MediumContext c,Inputs i) { MediumCoefficients m={}; float t=293.+max(0.,sample_grid(i.heat,c.position)); float ratio=t/1500.; m.emission=(smoothstep(800.,1200.,t)*ratio*ratio*ratio*ratio)*blackbody(t); return m; }";
        let program = Compiler::discover().compile_medium(&abi, source, Path::new("blackbody-guide.slang"), "thermal")?;
        let eval = program.bounds_evaluator(&abi)?;
        let slot = program.inputs.words;
        let mut words = program.inputs.pack(&BTreeMap::from([("heat".into(), serde_json::json!({"grid":"heat"}))]), |_,_| Ok(slot as u32))?;
        words.extend([u32::MAX, 16, 16, 16, 0, 2500f32.to_bits()]);
        let words = words.into_iter().map(Some).collect::<Vec<_>>();
        let tile = [[-1., 0.]; 3];
        let guide = |high| {
            let ranges = BTreeMap::from([(slot, MediumInputRange::GridTile { position:tile, values:[0.,high] })]);
            eval.emission_guide(&words, &ranges, tile, None, [0.,0.])
        };
        assert_eq!(guide(0.)?, 0.);
        assert!(guide(2000.)? > guide(1200.)? && guide(1200.)? > 0.);
        Ok(())
    }

    #[test]
    #[ignore="requires pinned Slang"]
    fn stock_fire_medium_certifies_tight_extinction_and_planck_emission_bounds() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let source = include_str!("../../../libraries/sim/smoke/fire_medium.slang");
        let program = Compiler::discover().compile_medium(&abi, source, Path::new("fire_medium.slang"), "stockfire")?;
        let eval = program.bounds_evaluator(&abi)?;
        let base = program.inputs.words;
        let mut grid_slot = base;
        let mut slots = BTreeMap::new();
        let mut words = program.inputs.pack(
            &BTreeMap::from([
                ("density".into(), serde_json::json!({"grid": "d"})),
                ("temperature".into(), serde_json::json!({"grid": "t"})),
                ("flame".into(), serde_json::json!({"grid": "f"})),
                ("extinction".into(), serde_json::json!(2.0)),
                ("ambient".into(), serde_json::json!(293.15)),
            ]),
            |name, _| {
                let s = grid_slot;
                slots.insert(name.to_owned(), s);
                grid_slot += 6;
                Ok(s as u32)
            },
        )?;
        // Global grid headers: [u32::MAX, 16, 16, 16, lo, hi]
        for name in ["density", "temperature", "flame"] {
            let s = slots[name];
            if words.len() < s + 6 { words.resize(s + 6, 0); }
            let (lo, hi) = match name {
                "temperature" => (0f32, 2000f32),
                _ => (0f32, 2.0f32),
            };
            words[s..s + 6].copy_from_slice(&[u32::MAX, 16, 16, 16, lo.to_bits(), hi.to_bits()]);
        }
        let words = words.into_iter().map(Some).collect::<Vec<_>>();
        let tile = [[-1., 0.]; 3];
        let tile_ranges = |d_hi: f32, t_hi: f32, f_hi: f32| BTreeMap::from([
            (slots["density"], MediumInputRange::GridTile { position: tile, values: [0., d_hi] }),
            (slots["temperature"], MediumInputRange::GridTile { position: tile, values: [0., t_hi] }),
            (slots["flame"], MediumInputRange::GridTile { position: tile, values: [0., f_hi] }),
        ]);
        // Tight extinction majorant: exact extinction(2.0) * d_hi(1.5) = 3.0, and ~0 in empty tiles.
        let ext = eval.extinction_bound(&words, &tile_ranges(1.5, 1400., 1.0), tile, None, [0., 0.])?;
        assert!(ext >= 2.99 && ext <= 3.05, "expected tight extinction majorant in [2.99, 3.05], got {ext}");
        let empty = eval.extinction_bound(&words, &tile_ranges(0.0, 0.0, 0.0), tile, None, [0., 0.])?;
        assert!(empty <= 1e-30, "empty tile must certify near-zero extinction, got {empty}");
        // Cool smoke tile (T <= 700 K) emits negligible light compared to blazing flame tile (T = 1600 K)
        let cool = eval.emission_guide(&words, &tile_ranges(1.5, 400., 0.0), tile, None, [0., 0.])?;
        let hot = eval.emission_guide(&words, &tile_ranges(1.5, 1300., 1.0), tile, None, [0., 0.])?;
        assert!(hot > 20.0 && hot.is_finite(), "expected luminous hot flame guide, got {hot}");
        assert!(cool < hot * 1e-4, "cool smoke should separate cleanly from flame: cool={cool} hot={hot}");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn stock_smoke_medium_certifies_tight_extinction_bound_with_dual_rest_detail() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let source = include_str!("../../../libraries/sim/smoke/medium.slang");
        let program = Compiler::discover().compile_medium(&abi, source, Path::new("medium.slang"), "stocksmoke")?;
        let eval = program.bounds_evaluator(&abi)?;
        let base = program.inputs.words;
        let mut grid_slot = base;
        let mut slots = BTreeMap::new();
        let mut words = program.inputs.pack(
            &BTreeMap::from([
                ("density".into(), serde_json::json!({"grid": "d"})),
                ("temperature".into(), serde_json::json!({"grid": "t"})),
                ("extinction".into(), serde_json::json!(3.0)),
                ("emission".into(), serde_json::json!([0.0, 0.0, 0.0])),
            ]),
            |name, _| {
                let s = grid_slot;
                slots.insert(name.to_owned(), s);
                grid_slot += 6;
                Ok(s as u32)
            },
        )?;
        for name in ["density", "temperature"] {
            let s = slots[name];
            if words.len() < s + 6 { words.resize(s + 6, 0); }
            let (lo, hi) = (0f32, 2.0f32);
            words[s..s + 6].copy_from_slice(&[u32::MAX, 16, 16, 16, lo.to_bits(), hi.to_bits()]);
        }
        let words = words.into_iter().map(Some).collect::<Vec<_>>();
        let tile = [[-1., 0.]; 3];
        let tile_ranges = |d_hi: f32| BTreeMap::from([
            (slots["density"], MediumInputRange::GridTile { position: tile, values: [0., d_hi] }),
            (slots["temperature"], MediumInputRange::GridTile { position: tile, values: [0., 100.] }),
        ]);
        // Tight extinction majorant: exact extinction(3.0) * d_hi(1.0) = 3.0, and ~0 in empty tiles.
        let ext = eval.extinction_bound(&words, &tile_ranges(1.0), tile, None, [0., 0.])?;
        assert!(ext >= 2.99 && ext <= 3.05, "expected tight smoke extinction majorant in [2.99, 3.05], got {ext}");
        let empty = eval.extinction_bound(&words, &tile_ranges(0.0), tile, None, [0., 0.])?;
        assert!(empty <= 1e-30, "empty smoke tile must certify near-zero extinction, got {empty}");
        Ok(())
    }

    #[test]
    #[ignore="requires pinned Slang"]
    fn warped_grid_lookup_keeps_global_emission_support()->Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let tile=[[-1.,-0.5];3];
        for (tag,pos,expected) in [("local","c.position",2.),("warped","-c.position",10.)] {
            let source=format!("import std.grid; struct Inputs {{FloatGrid heat;}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m; m.emission=float3(sample_grid(i.heat,{pos})); return m;}}");
            let p=Compiler::discover().compile_medium(&abi,&source,Path::new("emission-range.slang"),tag)?;
            let slot=p.inputs.words;
            let mut words=p.inputs.pack(&BTreeMap::from([("heat".into(),serde_json::json!({"grid":"h"}))]),|_,_|Ok(slot as u32))?;
            words.extend([u32::MAX,16,16,16,0,10f32.to_bits()]);
            let proof=words.into_iter().map(Some).collect::<Vec<_>>();
            let ranges=BTreeMap::from([(slot,MediumInputRange::GridTile {position:tile,values:[0.,2.]})]);
            let result=p.carrier_emission_bound_with_inputs(&abi,&proof,&ranges,tile,None,[0.,1.])?;
            assert_eq!(result,expected,"{tag}");
        }
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang"]
    fn dense_interpolation_encloses_complete_nonlinear_expression()->Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="import std.grid; struct Inputs {FloatGrid density;}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;float d=sample_grid(i.density,c.position);m.absorption=float3(d*(1.-d));return m;}";
        let p=Compiler::discover().compile_medium(&abi,source,Path::new("dense-proof.slang"),"denseproof")?;
        let mut words=p.inputs.pack(&BTreeMap::from([("density".into(),serde_json::json!({"grid":"d"}))]),|_,_|Ok(p.inputs.words as u32))?;
        words.extend([u32::MAX,2,2,2,0f32.to_bits(),1f32.to_bits()]);words.extend([0;8]);
        let proof=words.iter().copied().map(Some).collect::<Vec<_>>();
        assert!(!p.homogeneous_for_inputs(&abi,&proof)?);
        let bound=p.extinction_majorant(&abi,&proof,[[-1.,1.];3],[0.,1.])?;
        assert!(bound>=0.25 && bound<1.001,"{bound}");
        // Replacing a grid by its maximum would incorrectly certify zero.
        let mut corrupt=proof;corrupt[p.inputs.words+5]=Some(f32::NAN.to_bits());
        assert!(p.extinction_majorant(&abi,&corrupt,[[-1.,1.];3],[0.,1.]).is_err());
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang"]
    fn smoothstep_pow_and_hash_noise_density_certify_tight_majorants() -> Result<()> {
        // Issue #6322: Forge smoothstep / pow density shaping and Cabin 3D bit-hash noise.
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let certify_grid = |tag: &str, source: &str, d_hi: f32| -> Result<f32> {
            let p = Compiler::discover().compile_medium(&abi, source, Path::new("issue6322.slang"), tag)?;
            let slot = p.inputs.words;
            let mut words = p.inputs.pack(
                &BTreeMap::from([("density".into(), serde_json::json!({"grid": "d"}))]),
                |_, _| Ok(slot as u32),
            )?;
            words.extend([u32::MAX, 4, 4, 4, 0f32.to_bits(), d_hi.to_bits()]);
            let proof = words.into_iter().map(Some).collect::<Vec<_>>();
            let tile = [[-1., 1.]; 3];
            let ranges = BTreeMap::from([(slot, MediumInputRange::GridTile { position: tile, values: [0., d_hi] })]);
            p.carrier_extinction_majorant_with_inputs(&abi, &proof, &ranges, tile, None, [0., 1.])
                .with_context(|| format!("{tag}: {}", p.wgsl))
        };
        let forge_smoothstep = "import std.grid; struct Inputs { FloatGrid density; float extinction = 16.4; };
            MediumCoefficients medium(MediumContext c, Inputs i) {
                float d_raw = max(sample_grid(i.density, c.position), 0.0);
                float d = d_raw * smoothstep(0.010, 0.12, d_raw);
                MediumCoefficients m = {}; m.absorption = float3(i.extinction * d); return m;
            }";
        let bound = certify_grid("forgess", forge_smoothstep, 1.0)?;
        assert!(bound >= 16.4 && bound < 16.41, "smoothstep inflated bound: {bound}");
        assert_eq!(certify_grid("forgessempty", forge_smoothstep, 0.0)?, 0.);

        let forge_pow = "import std.grid; struct Inputs { FloatGrid density; float extinction = 16.4; };
            MediumCoefficients medium(MediumContext c, Inputs i) {
                float d_raw = max(sample_grid(i.density, c.position), 0.0);
                float d = pow(max(d_raw - 0.012, 0.0), 1.12);
                MediumCoefficients m = {}; m.absorption = float3(i.extinction * d); return m;
            }";
        let bound = certify_grid("forgepow", forge_pow, 1.0)?;
        let expected = 16.4f32 * (1.0f32 - 0.012).powf(1.12);
        assert!(bound >= expected && bound < expected * 1.002, "pow bound: {bound} vs {expected}");
        assert_eq!(certify_grid("forgepowempty", forge_pow, 0.0)?, 0.);

        let cabin_hash = "import std.grid; struct Inputs { FloatGrid density; float extinction = 16.4; };
            float hash3(int3 p) {
                uint3 q = asuint(p) * uint3(1597334677u, 3812015801u, 2798796415u);
                uint n = (q.x ^ q.y ^ q.z) * 2246822519u;
                n ^= n >> 13u;
                return float(n & 0x00ffffffu) / 16777215.0;
            }
            float vnoise(float3 x) {
                float3 fl = floor(x);
                int3 p = int3(fl);
                float3 u = smoothstep(float3(0.0), float3(1.0), x - fl);
                float c000 = hash3(p + int3(0,0,0)), c100 = hash3(p + int3(1,0,0));
                float c010 = hash3(p + int3(0,1,0)), c110 = hash3(p + int3(1,1,0));
                float c001 = hash3(p + int3(0,0,1)), c101 = hash3(p + int3(1,0,1));
                float c011 = hash3(p + int3(0,1,1)), c111 = hash3(p + int3(1,1,1));
                return lerp(lerp(lerp(c000, c100, u.x), lerp(c010, c110, u.x), u.y),
                            lerp(lerp(c001, c101, u.x), lerp(c011, c111, u.x), u.y), u.z);
            }
            MediumCoefficients medium(MediumContext c, Inputs i) {
                float d_raw = max(sample_grid(i.density, c.position), 0.0);
                float flicker = 0.75 + 0.5 * vnoise(c.position * 4.0);
                MediumCoefficients m = {}; m.absorption = float3(i.extinction * d_raw * flicker); return m;
            }";
        let bound = certify_grid("cabinhash", cabin_hash, 1.0)?;
        assert!(bound >= 20.5 && bound < 20.55, "cabin hash noise inflated bound: {bound}");
        Ok(())
    }
}

impl MediumProgram {
    pub fn needs_spectral(&self, abi: &Abi, words: &[Option<u32>]) -> Result<bool> {
        let entry=&self.coefficient_entry;
        effects::scalar_argument_spectral(&validated_module(&self.wgsl,abi)?,entry,4,2,words)
    }
}

#[cfg(test)]
mod renamed_native_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn native_alias_does_not_change_analysis_entry() -> Result<()> {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let source="struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;m.absorption=float3(.5+clamp(c.position.y,0.,1.));return m;}";
        let mut p=Compiler::discover().compile_medium(&abi,source,Path::new("alias-medium.slang"),"alias")?;
        p.native_point=format!("{}_{}",p.native_point,"installed".repeat(20));
        assert!(!p.homogeneous_for_inputs(&abi,&[])?);
        assert!(p.emission_free_for_inputs(&abi,&[])?);
        assert!(!p.needs_spectral(&abi,&[])?);
        assert!(p.extinction_majorant(&abi,&[],[[-1.,1.];3],[0.,1.])? >= 1.5);
        Ok(())
    }
}

impl MediumProgram {
    /// Conservative callback instruction count, separate from coefficient bounds.
    pub fn bounded_work_for_inputs(&self,abi:&Abi,words:&[Option<u32>])->Result<u32> {
        ensure!(self.work_source_stable,"medium work proof refuses target-dependent preprocessing or unreadable imports");
        ensure!(self.inputs.fields.iter().all(|field|!matches!(field.ty,Type::Geometry|Type::Image)),"medium work proof does not yet admit geometry or image inputs");
        let module=validated_module(&self.wgsl,abi)?;
        effects::medium_work(&module,&self.coefficient_entry,words)
    }
}

#[cfg(test)]
mod include_tests {
    use super::*;

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn medium_work_proof_checks_transitive_local_includes() -> Result<()> {
        let root = Workspace::new()?;
        let origin = root.0.join("medium.slang");
        let header = root.0.join("density.slang");
        fs::write(root.0.join("shared.slang"), "#include \"density.slang\"\n")?;
        let source = r#"
    #include "shared.slang"
    struct Inputs {};
    MediumCoefficients medium(MediumContext c, Inputs i) {
        MediumCoefficients m = {};
        m.absorption = float3(density(c.position.x));
        return m;
    }
    "#;
        let compiler = Compiler::discover();
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        fs::write(&header, "float density(float x) { return abs(sin(x)); }")?;
        let first = compiler.prepare_program(&abi, source, &origin)?.receipt();
        let program = compiler.with_identity(&first).compile_medium(&abi, source, &origin, "included")?;
        assert!(program.bounded_work_for_inputs(&abi, &[])? > 0);
        assert!(!program.native.contains("#include"));
        assert!(program.dependencies.iter().any(|p| p.ends_with("density.slang")));

        fs::write(&header, "float density(float x) { float v=0.; while(v<x){v+=1.;} return clamp(v,0.,1.); }")?;
        assert!(!first.valid());
        let second = compiler.prepare_program(&abi, source, &origin)?.receipt();
        assert_ne!(first.identity, second.identity);
        let program = compiler.with_identity(&second).compile_medium(&abi, source, &origin, "included")?;
        let error = program.bounded_work_for_inputs(&abi, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("loop count is not provably finite"), "{error:#}");

        fs::write(&header, "#define SCALE 1.0\nfloat density(float x) { return SCALE; }")?;
        let program = compiler.compile_medium(&abi, source, &origin, "included")?;
        let error = program.bounded_work_for_inputs(&abi, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("target-dependent preprocessing"), "{error:#}");
        Ok(())
    }

    #[test]
    fn work_source_stability_ignores_comments_without_weakening_guards() {
        // Comments with '#', preprocessor-looking text, or reserved target names
        // are not directives and do not trigger include expansion.
        let commented = r#"
// Hearth coal fire medium (sim-look Rank #1):
/// Doc comment #2 mentioning SLANG, VORK_NATIVE_MEDIUM, __target_switch, 50%:
/* Block comment:
   #define FAKE 1
   #ifdef VORK_NATIVE_MEDIUM
   SLANG_SPIRV, "unterminated quote, 'unterminated char, 50%:
*/
struct Inputs {};
MediumCoefficients medium(MediumContext c, Inputs i) {
    MediumCoefficients m = {};
    // trailing comment with #3 and don't worry about quotes
    m.scattering = float3(0.02); /* inline #4 */
    return m;
}
"#;
        assert_eq!(
            analyze_work_source(commented),
            WorkSource { stable: true, has_include: false }
        );
        // Comment-only '#' must not force the ordered-math macro prelude.
        let text = program_text(commented, Path::new("hearth_fire_medium.slang"));
        assert!(!text.contains("vork_medium_pow"), "{text}");

        // Literal includes with surrounding/inline comments remain stable and request expansion.
        for valid_include in [
            "#include \"shared.slang\" // Rank #1\n",
            "#include \"shared.slang\" /* Rank #1 */\n",
            "/* header #1 */ #include /* local */ \"shared.slang\" /* SLANG */\n",
            "/* multi-line\n   comment #1 */ #include \"shared.slang\"\n",
            "#include \"sub//shared.slang\"\n",
        ] {
            assert_eq!(
                analyze_work_source(valid_include),
                WorkSource { stable: true, has_include: true },
                "{valid_include:?}"
            );
        }

        // String/char literals before comments still work normally.
        assert_eq!(
            analyze_work_source("static const string s = \"\\\\\"; /* #1 */\n"),
            WorkSource { stable: true, has_include: false }
        );
        assert_eq!(
            analyze_work_source("static const int c = '\"'; /* #1 */\n"),
            WorkSource { stable: true, has_include: false }
        );

        // Actual directives, target switches, target macros, and comment-smuggling
        // attempts remain rejected.
        for rejected in [
            "#define X 1\n",
            "#ifdef VORK_NATIVE_MEDIUM\n#endif\n",
            "#include <shared.slang>\n",
            "#include \"shared.slang\" #define X 1\n",
            "#include \"shared.slang\" extra\n",
            "/* outer /* inner */ #define X 1\n// */\n",
            "/* multi\nline */ #ifdef FOO\n#endif\n",
            "float x = VORK_NATIVE_MEDIUM;\n",
            "float x = SLANG_SPIRV;\n",
            "void f() { __target_switch {} }\n",
            "%:define X 1\n",
            "??=define X 1\n",
            "#def\\\nine X 1\n",
            "// comment \\\n#define X 1\n",
            "/\\\n/ comment\n",
            "static const string s = \"/*\";\n#define X 1\n// */\n",
            "static const string s = \"\\\"/*\";\n#define X 1\n// */\n",
            "static const int c = '/*';\n#define X 1\n// */\n",
            "static const string s = R\"(\"/*)\";\n#define X 1\n// */\n",
            "static const string s = R\"tag(\"/*)tag\";\n#define X 1\n// */\n",
            "/* unterminated block comment\n",
            "static const string s = \"unterminated;\n",
            "static const string s = R\"(unterminated;\n",
        ] {
            assert!(
                !work_source_stable(rejected),
                "expected rejection for: {rejected:?}"
            );
        }
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn medium_work_proof_accepts_hash_and_target_words_in_comments() -> Result<()> {
        let root = Workspace::new()?;
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let compiler = Compiler::discover();

        let standalone = r#"
// Hearth coal fire medium (sim-look Rank #1):
/* Notes mentioning SLANG, VORK_NATIVE_MEDIUM, __target_switch, and 50%: */
struct Inputs {};
MediumCoefficients medium(MediumContext c, Inputs i) {
    MediumCoefficients m = {};
    m.scattering = float3(0.02); // Channel #0..#2
    return m;
}
"#;
        let standalone_origin = root.0.join("hearth_fire_medium.slang");
        let program = compiler.compile_medium(&abi, standalone, &standalone_origin, "hearthcomment")?;
        assert!(program.bounded_work_for_inputs(&abi, &[])? > 0);
        // Comment-only '#' must not trigger unnecessary -E native expansion.
        assert!(program.native.contains("Rank #1"));

        let header = root.0.join("shared_comment.slang");
        fs::write(&header, "// Helper Rank #2 (SLANG / VORK_ comment)\nfloat density(float x) { return abs(sin(x)); }\n")?;
        let with_include = r#"
/* Hearth coal fire medium (Rank #1) */
#include "shared_comment.slang" // Include #1
struct Inputs {};
MediumCoefficients medium(MediumContext c, Inputs i) {
    MediumCoefficients m = {};
    m.absorption = float3(density(c.position.x));
    return m;
}
"#;
        let include_origin = root.0.join("included_comment.slang");
        let program = compiler.compile_medium(&abi, with_include, &include_origin, "includecomment")?;
        assert!(program.bounded_work_for_inputs(&abi, &[])? > 0);
        assert!(!program.native.contains("#include"));
        Ok(())
    }
}
