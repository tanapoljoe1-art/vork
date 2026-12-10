//! Recover enum identity erased by Slang's JSON scalar reflection. The pinned
//! compiler's AST supplies declarations and source spans, never a source regex.
use super::*;
use crate::ast::{Ast, Record};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputEnum {
    pub ty: String,
    pub cases: Vec<String>,
}

/// The dumps the compiler wrote into the workspace, by name. Each consumer
/// reads and parses one at a time, so only one dump's text is resident and an
/// early answer leaves the rest unread.
fn dump_paths(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "slang-ast") {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// The records of a kind with a given name.
fn named<'s, 'a>(ast: &'s Ast<'a>, kind: &'s str, name: &'s str) -> Result<Vec<&'s Record<'a>>> {
    let mut found = Vec::new();
    for record in ast.of_kind(kind) {
        if record.name()? == name {
            found.push(record);
        }
    }
    Ok(found)
}

impl Compiler {
    /// Read initialized public fields of selected structs in a standalone module.
    /// Keep the declaration's source spelling for help (including its literals).
    pub fn initialized_fields(
        &self,
        source: &str,
        select: impl Fn(&str) -> bool,
    ) -> Result<BTreeMap<String, Vec<(String, String)>>> {
        self.version()?;
        let work = Workspace::new()?;
        for &(name, body) in KERNEL_MODULES {
            fs::write(work.0.join(format!("{name}.slang")), body)?;
        }
        fs::write(work.0.join("help.slang"), source)?;
        let output = compiler_output(
            Command::new(&self.executable)
                .current_dir(&work.0)
                .args(["help.slang", "-no-codegen", "-dump-ast"]),
        )?;
        ensure!(
            output.status.success(),
            "Slang help declarations: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let path = work.0.join("help.slang-ast");
        let text = read_compiler_text(&path)?;
        let ast = Ast::parse(&text, &path)?;
        let module = ast.module()?;
        // The module's location is its first token, past leading comments.
        let first = first_token(source);
        let line = source[..first].matches('\n').count() + 1;
        ensure!(module.loc()?.line == Some(line as u32),
            "Slang help declarations: the module's first token is not on line {line}; help sources start with a declaration");
        let base = module.loc()?.offset.checked_sub(first).context("invalid Slang module span")?;
        let span = |record: &Record<'_>| -> Result<usize> {
            record.loc()?.offset.checked_sub(base).context("invalid Slang source span")
        };
        let mut structs = BTreeMap::new();
        for declaration in ast.members(module)? {
            if declaration.kind != "StructDecl" {
                continue;
            }
            let ty = declaration.name()?;
            if !select(ty) {
                continue;
            }
            let mut fields = Vec::new();
            for record in ast.members(declaration)? {
                if record.kind != "VarDecl" || !record.modifier_kinds()?.contains(&"PublicModifier") {
                    continue;
                }
                let field_name = record.name()?;
                let initializer = ast.reference(record, "initExpr")?
                    .with_context(|| format!("{ty}.{field_name} needs a field initializer"))?;
                let start = span(ast.type_expression(record)?)?;
                let name_start = span(record)?;
                ensure!(
                    source.get(name_start..).is_some_and(|tail| tail.starts_with(field_name)),
                    "{ty}.{field_name}: Slang AST field span disagrees with the source"
                );
                // The dump records where each node starts, not where the
                // declaration ends: that is its first `;` token, which every
                // node of the initializer must precede.
                let (end, spelling) = declaration_text(source, start)
                    .with_context(|| format!("{ty}.{field_name}: no `;` ends the declaration"))?;
                ensure!(span(initializer)? < end, "{ty}.{field_name}: the declaration ends before its initializer");
                for node in ast.reachable(initializer)? {
                    ensure!(span(node)? < end, "{ty}.{field_name}: the initializer continues past its `;` ({})", node.id);
                }
                fields.push((start, field_name.to_owned(), spelling));
            }
            fields.sort_by_key(|(start, ..)| *start);
            structs.insert(
                ty.to_owned(),
                fields.into_iter().map(|(_, field, spelling)| (field, spelling)).collect(),
            );
        }
        Ok(structs)
    }
}

/// Where the comment that starts at `at` ends, or None when none starts there.
/// An unclosed block comment runs to the end of the source.
fn comment_end(source: &str, at: usize) -> Option<usize> {
    let rest = source.get(at..)?;
    if rest.starts_with("//") {
        Some(rest.find('\n').map_or(source.len(), |line| at + line))
    } else if let Some(body) = rest.strip_prefix("/*") {
        Some(body.find("*/").map_or(source.len(), |end| at + 2 + end + 2))
    } else {
        None
    }
}

/// The offset of the source's first token: whitespace and comments skipped.
fn first_token(source: &str) -> usize {
    let mut at = 0;
    loop {
        at = source.len() - source[at..].trim_start().len();
        match comment_end(source, at) {
            Some(end) => at = end,
            None => return at,
        }
    }
}

/// The declaration that starts at the token at `start`: the offset of its
/// first `;` token and its spelling, comments dropped and whitespace collapsed.
/// Slang's lexical grammar decides what is a token, so a `;` inside a comment
/// or a quoted literal ends nothing. (metal_source's lexer skips quoted
/// literals, which help must keep, and is hashed into every shader's identity.)
fn declaration_text(source: &str, start: usize) -> Option<(usize, String)> {
    let bytes = source.as_bytes();
    let mut code = String::new();
    let (mut at, mut kept) = (start, start);
    while let Some(&byte) = bytes.get(at) {
        if let Some(end) = comment_end(source, at) {
            code.push_str(source.get(kept..at)?);
            code.push(' ');
            (at, kept) = (end, end);
            continue;
        }
        match byte {
            b';' => {
                code.push_str(source.get(kept..at)?);
                return Some((at, code.split_whitespace().collect::<Vec<_>>().join(" ")));
            }
            quote @ (b'"' | b'\'') => {
                at += 1;
                while *bytes.get(at)? != quote {
                    at += if bytes[at] == b'\\' { 2 } else { 1 };
                }
                at += 1;
            }
            _ => at += 1,
        }
    }
    None
}

fn declarations(ast: &Ast<'_>) -> Result<BTreeMap<String, Vec<String>>> {
    let mut enums = BTreeMap::new();
    for record in ast.of_kind("EnumDecl") {
        let mut cases = Vec::new();
        for case in ast.members(record)? {
            if case.kind == "EnumCaseDecl" {
                cases.push(case.name()?.to_owned());
            }
        }
        if !cases.is_empty() {
            enums.insert(record.name()?.to_owned(), cases);
        }
    }
    Ok(enums)
}

/// Missing enum members use the same supported-name diagnostic as authored enum
/// inputs. Slang supplies both the failed lookup and the actual declarations;
/// authored source is never scanned or rewritten.
pub(super) fn missing_members(directory: &Path, diagnostics: &str) -> Result<Option<String>> {
    let mut missing = BTreeSet::new();
    let mut errors = 0;
    let mut lookups = 0;
    let mut location = "";
    for line in diagnostics.lines() {
        if line.starts_with("error[") {
            if !line.starts_with("error[E30027]:") { return Ok(None); }
            errors += 1;
        }
        if let Some(path) = line.trim().strip_prefix("--> ") { location = path; }
        let Some((marker, message)) = line.trim().strip_prefix('|')
            .and_then(|s| s.trim().split_once(" '")) else { continue };
        if marker.is_empty() || !marker.chars().all(|c| c == '^' || c == '~') { continue; }
        let Some((member, ty)) = message.split_once("' is not a member of 'typeof(") else { continue };
        let Some(ty) = ty.strip_suffix(")'.") else { continue };
        missing.insert((location, ty, member));
        lookups += 1;
    }
    if errors == 0 || errors != lookups { return Ok(None); }
    let needed: BTreeSet<_> = missing.iter().map(|(_, ty, _)| *ty).collect();
    let mut enums = BTreeMap::new();
    for path in dump_paths(directory)? {
        let text = read_compiler_text(&path)?;
        for (ty, cases) in declarations(&Ast::parse(&text, &path)?)? {
            if !needed.contains(ty.as_str()) { continue; }
            if enums.get(&ty).is_some_and(|previous| previous != &cases) { return Ok(None); }
            enums.insert(ty, cases);
        }
    }
    let mut messages = Vec::new();
    for (location, ty, member) in missing {
        let Some(cases) = enums.get(ty) else { return Ok(None) };
        messages.push(format!("{location}: {ty}: {}", vork_scene::diagnostics::unknown("member", member, cases.iter().map(String::as_str))));
    }
    Ok(Some(messages.join("; ")))
}

/// Enum identity annotates reflected fields. An empty layout has nothing to
/// recover, so its AST is never read.
pub(super) fn reflect(directory: &Path, inputs: &mut InputLayout) -> Result<()> {
    if !inputs.fields.iter().any(|field| matches!(field.ty, Type::Int | Type::Uint)) {
        return Ok(());
    }
    let mut enums = BTreeMap::<String, Vec<String>>::new();
    let mut fields = Vec::new();
    for path in dump_paths(directory)? {
        let text = read_compiler_text(&path)?;
        let ast = Ast::parse(&text, &path)?;
        let module = ast.module()?;
        enums.extend(declarations(&ast)?);
        let Some(&input) = named(&ast, "StructDecl", "Inputs")?.first() else {
            continue;
        };
        let members = ast.members(input)?;
        let source_path = directory.join(format!("{}.slang", module.name()?));
        let source_path = if source_path.exists() {
            source_path
        } else {
            PathBuf::from(module.loc()?.file.context("Slang AST module source missing")?)
        };
        let source = fs::read_to_string(&source_path)
            .with_context(|| format!("read enum probe source {}", source_path.display()))?;
        let base = module.loc()?.offset;
        for record in members {
            if record.kind != "VarDecl" {
                continue;
            }
            let start = ast.type_expression(record)?.loc()?.offset
                .checked_sub(base)
                .context("invalid Slang source span")?;
            let text = source
                .get(start..)
                .context("Slang enum source span outside module")?;
            let ty: String = text
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            fields.push((record.name()?.to_owned(), ty));
        }
    }
    for (name, ty) in fields {
        if let Some(cases) = enums.get(&ty) {
            if let Some(field) = inputs.fields.iter_mut().find(|f| f.name == name) {
                ensure!(
                    matches!(field.ty, Type::Int | Type::Uint),
                    "enum input {name} has unsupported storage"
                );
                let mut tokens = BTreeSet::new();
                ensure!(
                    cases
                        .iter()
                        .all(|case| tokens.insert(case.to_ascii_lowercase())),
                    "enum input {name}: case tokens collide after lowercasing"
                );
                field.enumeration = Some(InputEnum {
                    ty,
                    cases: cases.clone(),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn enum_tokens_preserve_explicit_values_and_author_defaults() -> Result<()> {
        let abi = Abi { aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let source = "// enum values are intentionally nonsequential\nenum Finish { Matte = 17, Glossy = -3 }; struct Inputs { Finish finish=Finish::Glossy; }; Closure surface(ShadingContext ctx, Inputs inputs) { Closure c={}; c.base_weight=float(int(inputs.finish)); return c; }";
        let program = Compiler::discover().compile_surface(
            &abi,
            source,
            Path::new("enum-test.slang"),
            "enumtest",
        )?;
        let layout = &program.inputs;
        assert_eq!(
            layout.fields[0]
                .enumeration
                .as_ref()
                .context("enum metadata")?
                .cases,
            ["Matte", "Glossy"]
        );
        for (token, index) in [("matte", 0), ("glossy", 1)] {
            let words = layout.pack(
                &[("finish".into(), Value::from(token))].into(),
                |_, _| unreachable!(),
            )?;
            assert_eq!(words[layout.fields[0].offset], index);
        }
        for bad in [Value::from(17), Value::from("Glossy"), Value::from("other")] {
            assert!(
                layout
                    .pack(&[("finish".into(), bad)].into(), |_, _| unreachable!())
                    .is_err()
            );
        }
        assert_eq!(layout.pack(&BTreeMap::new(), |_, _| unreachable!())?[0], 0);
        Ok(())
    }

    /// A probe's dump of `enum Finish { Matte, Glossy }; struct Inputs { Finish finish; };`
    /// as Slang 2026.21 writes it; `type` is the field's type-expression pair.
    fn finish_probe(work: &Path, ty: &str) -> Result<InputLayout> {
        let source = "enum Finish { Matte, Glossy }; struct Inputs { Finish finish; };";
        let at = |text: &str| 1000 + source.find(text).unwrap();
        fs::write(work.join("program.slang"), source)?;
        fs::write(work.join("program.slang-ast"), format!("ModuleDecl:0 {{
    loc : SourceLoc(1000) program.slang:1
    parentDecl : null
    nameAndLoc : NameLoc{{\"program\", SourceLoc(0) }}
    _directMemberDecls :  {{ 
        EnumDecl:1,
        StructDecl:2}}
}}
EnumDecl:1 {{
    loc : SourceLoc({}) program.slang:1
    parentDecl : ModuleDecl:0
    nameAndLoc : NameLoc{{\"Finish\", SourceLoc({0}) program.slang:1 }}
    _directMemberDecls :  {{ 
        EnumCaseDecl:3,
        EnumCaseDecl:4}}
}}
StructDecl:2 {{
    loc : SourceLoc({}) program.slang:1
    parentDecl : ModuleDecl:0
    nameAndLoc : NameLoc{{\"Inputs\", SourceLoc({1}) program.slang:1 }}
    _directMemberDecls :  {{ 
        VarDecl:5}}
}}
EnumCaseDecl:3 {{
    loc : SourceLoc({}) program.slang:1
    parentDecl : EnumDecl:1
    nameAndLoc : NameLoc{{\"Matte\", SourceLoc({2}) program.slang:1 }}
    tagExpr : null
}}
EnumCaseDecl:4 {{
    loc : SourceLoc({}) program.slang:1
    parentDecl : EnumDecl:1
    nameAndLoc : NameLoc{{\"Glossy\", SourceLoc({3}) program.slang:1 }}
    tagExpr : null
}}
VarDecl:5 {{
    loc : SourceLoc({}) program.slang:1
    parentDecl : StructDecl:2
    nameAndLoc : NameLoc{{\"finish\", SourceLoc({4}) program.slang:1 }}
{ty}
    initExpr : null
}}
VarExpr:6 {{
    loc : SourceLoc({}) program.slang:1
    type : rvalue null
    declRef : 
}}
", at("Finish {"), at("Inputs"), at("Matte"), at("Glossy"), at("finish;"), at("Finish finish"), ty = ty))?;
        let mut layout = InputLayout { fields: vec![InputField { enumeration: None, range: None, name: "finish".into(), ty: Type::Int, offset: 0 }], words: 1 };
        reflect(work, &mut layout)?;
        Ok(layout)
    }

    #[test]
    fn an_unrecognized_record_shape_is_named_not_skipped() -> Result<()> {
        let work = Workspace::new()?;
        let layout = finish_probe(&work.0, "    type :  { \n        VarExpr:6,\n        null\n    }")?;
        let finish = layout.fields[0].enumeration.as_ref().context("enum identity")?;
        assert_eq!((finish.ty.as_str(), finish.cases.as_slice()), ("Finish", ["Matte", "Glossy"].map(String::from).as_slice()));
        // The type pair written on one line: base skipped the field, so the
        // input silently lost its enum identity.
        let error = finish_probe(&work.0, "    type : VarExpr:6").map(|layout| layout.fields[0].enumeration.clone());
        let message = format!("{:#}", error.as_ref().err().context(format!("unrecognized type shape accepted: {error:?}"))?);
        assert!(message.contains("VarDecl:5") && message.contains("expected a list"), "{message}");
        // A record line outside the grammar names its file and line.
        let error = finish_probe(&work.0, "  type :  { \n        VarExpr:6,\n        null\n    }").err().context("bad indent accepted")?;
        assert!(format!("{error:#}").contains("program.slang-ast line 40"), "{error:#}");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn a_semicolon_in_an_initializer_comment_ends_nothing() -> Result<()> {
        // Legal Slang: each `;` here is inside a comment, not a token.
        let source = "// Options; with a comment first.\n/* and; a block */ public struct ShapeOptions {\n    public float2 size = float2(1 /* ; */, 2);\n    public float3 tint = float3(1, // a; b\n        0.5, 0.25);\n    public int count = 3;\n};\n";
        let fields = Compiler::discover().initialized_fields(source, |ty| ty.ends_with("Options"))?;
        let shape: Vec<_> = fields["ShapeOptions"].iter().map(|(name, spelling)| (name.as_str(), spelling.as_str())).collect();
        assert_eq!(shape, [
            ("size", "float2 size = float2(1 , 2)"),
            ("tint", "float3 tint = float3(1, 0.5, 0.25)"),
            ("count", "int count = 3"),
        ]);
        Ok(())
    }

    #[test]
    fn declarations_end_at_their_first_semicolon_token() {
        let end = |source: &str| declaration_text(source, 0);
        assert_eq!(end("int a = 1; int b;"), Some((9, "int a = 1".into())));
        assert_eq!(end("float2 a = f(1 /* ; */, 2);"), Some((26, "float2 a = f(1 , 2)".into())));
        assert_eq!(end("float a = f(1, // ;\n 2);"), Some((23, "float a = f(1, 2)".into())));
        assert_eq!(end("int a = g(\"x;\\\"y\", 'z', ';');"), Some((28, "int a = g(\"x;\\\"y\", 'z', ';')".into())));
        assert_eq!(first_token("  // a;\n /* b; */ /**/ int a;"), 23);
        assert_eq!(first_token("/* unclosed"), 11);
        // An unterminated comment or literal, or no `;` at all, ends nothing.
        for open in ["int a = 1 /* ;", "int a = \"1;", "int a = 1"] {
            assert_eq!(end(open), None, "{open}");
        }
    }

    #[test]
    fn empty_layout_never_reads_the_ast() -> Result<()> {
        let work = Workspace::new()?;
        // An AST path that cannot be read: any read fails the recovery.
        fs::create_dir(work.0.join("program.slang-ast"))?;
        let mut empty = InputLayout { fields: Vec::new(), words: 0 };
        reflect(&work.0, &mut empty)?;
        let mut one = InputLayout { fields: vec![InputField { enumeration: None, range: None, name: "mode".into(), ty: Type::Uint, offset: 1 }], words: 2 };
        assert!(reflect(&work.0, &mut one).is_err());
        Ok(())
    }
}
