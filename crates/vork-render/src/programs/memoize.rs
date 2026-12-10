//! Precompute pure multi-caller material helpers at zero offset so pull-based
//! shading graphs (bump + albedo, multi-lobe Blend branches) evaluate shared
//! subgraphs once per hit instead of re-evaluating noise/bump/textures 2x-4x.
//!
//! Each selected helper is evaluated once into a single-store invocation-private
//! value right before `surface(ctx, inputs)` inside `vork_surface_<tag>()`.
//! Helpers that are never called with a non-zero offset return that cached value
//! unconditionally (zero extra code copy); helpers also called from `BumpHeight`
//! finite differences return the cached value when `all(off == float2(0.))` and
//! call the original implementation for non-zero offsets.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

const VALUE_RETURN_TYPES: &[&str] = &[
    "float", "float2", "float3", "float4",
    "int", "int2", "int3", "int4",
    "uint", "uint2", "uint3", "uint4",
    "bool",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamKind {
    ShadingContext,
    Inputs,
    Float2,
    Other,
}

#[derive(Debug, Clone)]
struct ParamInfo {
    kind: ParamKind,
    name: String,
    is_mut_ref: bool,
    unmodified: bool,
}

#[derive(Debug)]
struct FnInfo {
    ret: String,
    name: String,
    params: Option<Vec<ParamInfo>>,
    ctx_param: Option<String>,
    inputs_param: Option<String>,
    off_param: Option<String>,
    fn_start: usize,
    name_start: usize,
    name_end: usize,
    body_start: usize,
    body_end: usize,
    fn_end: usize,
    pure_candidate: bool,
    mutates_off: bool,
    has_control_flow: bool,
    has_preprocessor: bool,
    has_any_mut_ref: bool,
    is_surface_side: bool,
}

#[derive(Debug)]
struct StructInfo {
    name: Option<String>,
    struct_start: usize,
    struct_end: usize,
    method_bodies: Vec<(usize, usize)>,
    has_preprocessor: bool,
    has_any_mut_ref: bool,
    ctx_field: Option<String>,
    inputs_field: Option<String>,
    ctx_aliases: HashSet<String>,
    inputs_aliases: HashSet<String>,
    ctx_sources: Option<Vec<(usize, String)>>,
    inputs_sources: Option<Vec<(usize, String)>>,
}

fn parse_inputs_attributes(body: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    for decl in body.split(';') {
        let mut s = decl.trim();
        for kw in ["public", "internal"] {
            if let Some(rest) = s.strip_prefix(kw) {
                if rest.starts_with(char::is_whitespace) {
                    s = rest.trim_start();
                }
            }
        }
        let Some(rest) = s.strip_prefix("Attribute") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(rest) = rest.strip_prefix('<') else {
            continue;
        };
        let Some((ty_raw, after_gt)) = rest.split_once('>') else {
            continue;
        };
        let ty = ty_raw.trim();
        if !VALUE_RETURN_TYPES.contains(&ty) || ty == "bool" {
            continue;
        }
        let after_gt = after_gt.trim();
        let field_name = after_gt.split(|c: char| c.is_whitespace() || c == '=').next().unwrap_or("");
        if is_plain_ident(field_name) {
            attrs.push((field_name.to_owned(), ty.to_owned()));
        }
    }
    attrs
}

fn parse_read_attribute_args<'a>(args: &[&'a str]) -> Option<(&'a str, &'a str, &'a str)> {
    if args.len() != 2 {
        return None;
    }
    let ctx_ident = args[1].trim();
    if !is_plain_ident(ctx_ident) {
        return None;
    }
    let b0 = args[0].as_bytes();
    let (obj, p1) = read_ident(b0, 0)?;
    let dot = skip_ws(b0, p1);
    if dot >= b0.len() || b0[dot] != b'.' {
        return None;
    }
    let (field, p2) = read_ident(b0, dot + 1)?;
    if skip_ws(b0, p2) != b0.len() {
        return None;
    }
    Some((obj, field, ctx_ident))
}

fn find_proven_read_attribute_calls(
    scope: &str,
    base_offset: usize,
    attr_map: &HashMap<&str, &str>,
    entry_inputs_params: &[&str],
    entry_ctx_params: &[&str],
) -> Vec<(usize, usize, String)> {
    let b = scope.as_bytes();
    let needle = b"read_attribute";
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + needle.len() < b.len() {
        if &b[pos..pos + needle.len()] == needle {
            let before_ok = pos == 0 || (!is_ident_cont(b[pos - 1]) && prev_non_ws(b, pos) != Some(b'.'));
            let after = pos + needle.len();
            let after_ok = after < b.len() && !is_ident_cont(b[after]);
            if before_ok && after_ok {
                let open = skip_ws(b, after);
                if open < b.len() && b[open] == b'(' {
                    if let Some(close) = find_matching(b, open, b'(', b')') {
                        let args = split_top_level_commas(&scope[open + 1..close]);
                        if let Some((obj, field, ctx_ident)) = parse_read_attribute_args(&args) {
                            if entry_inputs_params.contains(&obj)
                                && attr_map.contains_key(field)
                                && entry_ctx_params.contains(&ctx_ident)
                            {
                                out.push((base_offset + pos, base_offset + close + 1, field.to_owned()));
                                pos = close + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        pos += 1;
    }
    out
}

fn mask_source(src: &str) -> Vec<u8> {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    while i < b.len() {
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            out[i] = b' ';
            out[i + 1] = b' ';
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if out[i] != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
            if i + 1 < b.len() {
                out[i] = b' ';
                out[i + 1] = b' ';
                i += 2;
            }
        } else if b[i] == b'"' {
            out[i] = b' ';
            i += 1;
            while i < b.len() {
                let c = b[i];
                if c != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
                if c == b'\\' && i < b.len() {
                    if b[i] != b'\n' {
                        out[i] = b' ';
                    }
                    i += 1;
                } else if c == b'"' {
                    break;
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

fn is_ident_cont(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn read_ident(b: &[u8], start: usize) -> Option<(&str, usize)> {
    let i = skip_ws(b, start);
    if i >= b.len() || !is_ident_start(b[i]) {
        return None;
    }
    let mut end = i + 1;
    while end < b.len() && is_ident_cont(b[end]) {
        end += 1;
    }
    std::str::from_utf8(&b[i..end]).ok().map(|s| (s, end))
}

fn find_matching(b: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    if open_idx >= b.len() || b[open_idx] != open {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < b.len() {
        if b[i] == open {
            depth += 1;
        } else if b[i] == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn contains_ident(text: &str, ident: &str) -> bool {
    let b = text.as_bytes();
    let needle = ident.as_bytes();
    let mut i = 0;
    while i + needle.len() <= b.len() {
        if &b[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !is_ident_cont(b[i - 1]);
            let after_ok = i + needle.len() == b.len() || !is_ident_cont(b[i + needle.len()]);
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn prev_non_ws(b: &[u8], mut i: usize) -> Option<u8> {
    while i > 0 && b[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    if i > 0 { Some(b[i - 1]) } else { None }
}

fn is_assignment_op(b: &[u8], j: usize) -> bool {
    if j >= b.len() {
        return false;
    }
    let c = b[j];
    let next = b.get(j + 1).copied().unwrap_or(0);
    let next2 = b.get(j + 2).copied().unwrap_or(0);
    if c == b'=' && next != b'=' {
        return true;
    }
    if matches!(c, b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^') && next == b'=' {
        return true;
    }
    if ((c == b'<' && next == b'<') || (c == b'>' && next == b'>')) && next2 == b'=' {
        return true;
    }
    (c == b'+' && next == b'+') || (c == b'-' && next == b'-')
}

/// Returns true if `body` mutates or shadows parameter `var` (including
/// redeclaration like `Inputs var = ...` / `let var = ...`, field/index
/// writes, parenthesized lvalues `(var).x = ...`, or nested `struct` blocks).
fn mutates_or_shadows_param(body: &str, var: &str) -> bool {
    if contains_ident(body, "struct") {
        return true;
    }
    let b = body.as_bytes();
    let needle = var.as_bytes();
    let mut i = 0;
    while i + needle.len() <= b.len() {
        if &b[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !is_ident_cont(b[i - 1]);
            let after_ok = i + needle.len() == b.len() || !is_ident_cont(b[i + needle.len()]);
            if before_ok && after_ok {
                let mut prev = i;
                while prev > 0 && b[prev - 1].is_ascii_whitespace() {
                    prev -= 1;
                }
                if prev > 0 && b[prev - 1] == b'.' {
                    i += 1;
                    continue;
                }
                if prev >= 2
                    && ((b[prev - 2] == b'+' && b[prev - 1] == b'+')
                        || (b[prev - 2] == b'-' && b[prev - 1] == b'-'))
                {
                    return true;
                }
                let mut prev_start = prev;
                while prev_start > 0 && is_ident_cont(b[prev_start - 1]) {
                    prev_start -= 1;
                }
                let prev_word = std::str::from_utf8(&b[prev_start..prev]).unwrap_or("");
                if !prev_word.is_empty()
                    && !matches!(prev_word, "return" | "else" | "case" | "new" | "in")
                {
                    return true;
                }

                let mut open_parens_before = 0usize;
                let mut p = prev;
                while p > 0 && b[p - 1] == b'(' {
                    open_parens_before += 1;
                    p -= 1;
                    while p > 0 && b[p - 1].is_ascii_whitespace() {
                        p -= 1;
                    }
                }
                let mut j = i + needle.len();
                loop {
                    j = skip_ws(b, j);
                    if j < b.len() && b[j] == b'.' {
                        j = skip_ws(b, j + 1);
                        while j < b.len() && is_ident_cont(b[j]) {
                            j += 1;
                        }
                    } else if j < b.len() && b[j] == b'[' {
                        let Some(close) = find_matching(b, j, b'[', b']') else {
                            return true;
                        };
                        j = close + 1;
                    } else if j < b.len() && b[j] == b')' && open_parens_before > 0 {
                        open_parens_before -= 1;
                        j += 1;
                    } else {
                        break;
                    }
                }
                j = skip_ws(b, j);
                if is_assignment_op(b, j) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let b = s.as_bytes();
    let mut depth = 0usize;
    let mut start = 0;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !parts.is_empty() {
        parts.push(tail);
    }
    parts
}

fn strip_top_level_default(s: &str) -> &str {
    let b = s.as_bytes();
    let mut depth = 0usize;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' | b'<' => depth += 1,
            b')' | b']' | b'}' | b'>' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => return s[..i].trim(),
            _ => {}
        }
    }
    s.trim()
}

fn is_plain_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && is_ident_start(b[0]) && b[1..].iter().all(|&c| is_ident_cont(c))
}

fn is_zero_float2(s: &str) -> bool {
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    matches!(
        compact.as_str(),
        "float2(0.)" | "float2(0.0)" | "float2(0)" | "float2(0.,0.)" | "float2(0.0,0.0)" | "float2(0,0)"
    )
}

fn is_entry_point_name(name: &str) -> bool {
    matches!(
        name,
        "surface"
            | "displace"
            | "displacement"
            | "lit"
            | "aov"
            | "medium"
            | "camera"
            | "sky"
            | "volume"
    )
}

/// Parse all parameters of a function or struct method.
/// Returns `(parsed_params, has_sensitive_mut_ref, has_any_mut_ref)`.
fn parse_all_params(params: &str) -> (Option<Vec<ParamInfo>>, bool, bool) {
    let trimmed = params.trim();
    if trimmed.is_empty() {
        return (Some(Vec::new()), false, false);
    }
    let mut out = Vec::new();
    let mut parsed_ok = true;
    let mut has_sensitive_mut_ref = false;
    let mut has_any_mut_ref = false;

    for raw_part in split_top_level_commas(trimmed) {
        let part = strip_top_level_default(raw_part);
        let tokens: Vec<&str> = part.split_whitespace().collect();
        let is_mut_ref = tokens.iter().any(|t| matches!(*t, "out" | "inout" | "ref"));
        if is_mut_ref {
            has_any_mut_ref = true;
            if tokens
                .iter()
                .any(|t| matches!(*t, "ShadingContext" | "Inputs") || t.starts_with("Attribute"))
            {
                has_sensitive_mut_ref = true;
            }
        }
        let non_qual: Vec<&str> = tokens
            .iter()
            .copied()
            .filter(|t| !matches!(*t, "in" | "out" | "inout" | "ref" | "const" | "uniform"))
            .collect();
        if non_qual.len() < 2 {
            parsed_ok = false;
            continue;
        }
        let last = non_qual[non_qual.len() - 1];
        let ty_tokens = &non_qual[..non_qual.len() - 1];
        if let Some(bracket) = last.find('[') {
            let base = &last[..bracket];
            if is_plain_ident(base) {
                out.push(ParamInfo {
                    kind: ParamKind::Other,
                    name: base.to_owned(),
                    is_mut_ref,
                    unmodified: false,
                });
            } else {
                parsed_ok = false;
            }
            continue;
        }
        if !is_plain_ident(last) {
            parsed_ok = false;
            continue;
        }
        let kind = if ty_tokens == ["ShadingContext"] {
            ParamKind::ShadingContext
        } else if ty_tokens == ["Inputs"] {
            ParamKind::Inputs
        } else if ty_tokens == ["float2"] {
            ParamKind::Float2
        } else {
            ParamKind::Other
        };
        out.push(ParamInfo {
            kind,
            name: last.to_owned(),
            is_mut_ref,
            unmodified: false,
        });
    }
    (if parsed_ok { Some(out) } else { None }, has_sensitive_mut_ref, has_any_mut_ref)
}

fn parse_params(params: &str) -> Option<(String, String, Option<String>)> {
    let parts = split_top_level_commas(params);
    if parts.len() != 2 && parts.len() != 3 {
        return None;
    }
    let parse_one = |p: &str, expected_ty: &str| -> Option<String> {
        let tokens: Vec<&str> = p.split_whitespace().collect();
        if tokens.len() != 2 || tokens[0] != expected_ty || !is_plain_ident(tokens[1]) {
            return None;
        }
        Some(tokens[1].to_owned())
    };
    let ctx = parse_one(parts[0], "ShadingContext")?;
    let inputs = parse_one(parts[1], "Inputs")?;
    let off = if parts.len() == 3 {
        Some(parse_one(parts[2], "float2")?)
    } else {
        None
    };
    Some((ctx, inputs, off))
}

fn has_branch_or_loop(body: &str) -> bool {
    body.contains('?')
        || contains_ident(body, "if")
        || contains_ident(body, "for")
        || contains_ident(body, "while")
        || contains_ident(body, "switch")
}

/// Find every call `<callee>(args...)` inside `scope` (excluding `decl_start`).
fn find_calls<'a>(scope: &'a str, base_offset: usize, callee: &str, decl_start: usize) -> Option<Vec<Vec<&'a str>>> {
    let b = scope.as_bytes();
    let needle = callee.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + needle.len() < b.len() {
        if &b[pos..pos + needle.len()] == needle {
            let before_ok = pos == 0 || (!is_ident_cont(b[pos - 1]) && prev_non_ws(b, pos) != Some(b'.'));
            let after = pos + needle.len();
            let after_ok = after < b.len() && !is_ident_cont(b[after]);
            if before_ok && after_ok && base_offset + pos != decl_start {
                let open = skip_ws(b, after);
                if open < b.len() && b[open] == b'(' {
                    let close = find_matching(b, open, b'(', b')')?;
                    out.push(split_top_level_commas(&scope[open + 1..close]));
                }
            }
        }
        pos += 1;
    }
    Some(out)
}

/// Collect identifiers inside `method_bodies` proven to be unmodified local copies
/// of struct field `field` (initialized strictly as `let <id> = <field>;` or
/// `<ty_name> <id> = <field>;` and never mutated or redeclared anywhere in the struct).
fn collect_struct_field_aliases(
    method_bodies: &[&str],
    method_param_names: &HashSet<String>,
    field: &str,
    ty_name: &str,
) -> HashSet<String> {
    let mut aliases = HashSet::new();
    aliases.insert(field.to_owned());

    let mut candidates: HashSet<String> = HashSet::new();
    for &body in method_bodies {
        let b = body.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if let Some((kw, after_kw)) = read_ident(b, i) {
                if kw == "let" || kw == ty_name {
                    if let Some((id, after_id)) = read_ident(b, after_kw) {
                        let eq = skip_ws(b, after_id);
                        if eq < b.len() && b[eq] == b'=' && b.get(eq + 1) != Some(&b'=') {
                            if let Some((rhs, after_rhs)) = read_ident(b, eq + 1) {
                                let semi = skip_ws(b, after_rhs);
                                if rhs == field && semi < b.len() && b[semi] == b';' {
                                    if id != field && !method_param_names.contains(id) {
                                        candidates.insert(id.to_owned());
                                    }
                                    i = semi + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
                i = after_kw;
            } else {
                i += 1;
            }
        }
    }

    for cand in candidates {
        let mut ok = true;
        for &body in method_bodies {
            if contains_ident(body, "struct") {
                ok = false;
                break;
            }
            let b = body.as_bytes();
            let needle = cand.as_bytes();
            let mut i = 0;
            while i + needle.len() <= b.len() {
                if &b[i..i + needle.len()] == needle {
                    let before_ok = i == 0 || !is_ident_cont(b[i - 1]);
                    let after_ok =
                        i + needle.len() == b.len() || !is_ident_cont(b[i + needle.len()]);
                    if before_ok && after_ok {
                        let mut prev = i;
                        while prev > 0 && b[prev - 1].is_ascii_whitespace() {
                            prev -= 1;
                        }
                        if prev > 0 && b[prev - 1] == b'.' {
                            i += 1;
                            continue;
                        }
                        if prev >= 2
                            && ((b[prev - 2] == b'+' && b[prev - 1] == b'+')
                                || (b[prev - 2] == b'-' && b[prev - 1] == b'-'))
                        {
                            ok = false;
                            break;
                        }
                        let mut prev_start = prev;
                        while prev_start > 0 && is_ident_cont(b[prev_start - 1]) {
                            prev_start -= 1;
                        }
                        let prev_word = std::str::from_utf8(&b[prev_start..prev]).unwrap_or("");
                        let is_valid_init = if prev_word == "let" || prev_word == ty_name {
                            let eq = skip_ws(b, i + needle.len());
                            if eq < b.len() && b[eq] == b'=' && b.get(eq + 1) != Some(&b'=') {
                                if let Some((rhs, after_rhs)) = read_ident(b, eq + 1) {
                                    let semi = skip_ws(b, after_rhs);
                                    rhs == field && semi < b.len() && b[semi] == b';'
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if is_valid_init {
                            i += needle.len();
                            continue;
                        }
                        if !prev_word.is_empty()
                            && !matches!(prev_word, "return" | "else" | "case" | "new" | "in")
                        {
                            ok = false;
                            break;
                        }
                        let mut open_parens_before = 0usize;
                        let mut p = prev;
                        while p > 0 && b[p - 1] == b'(' {
                            open_parens_before += 1;
                            p -= 1;
                            while p > 0 && b[p - 1].is_ascii_whitespace() {
                                p -= 1;
                            }
                        }
                        let mut j = i + needle.len();
                        loop {
                            j = skip_ws(b, j);
                            if j < b.len() && b[j] == b'.' {
                                j = skip_ws(b, j + 1);
                                while j < b.len() && is_ident_cont(b[j]) {
                                    j += 1;
                                }
                            } else if j < b.len() && b[j] == b'[' {
                                let Some(close) = find_matching(b, j, b'[', b']') else {
                                    ok = false;
                                    break;
                                };
                                j = close + 1;
                            } else if j < b.len() && b[j] == b')' && open_parens_before > 0 {
                                open_parens_before -= 1;
                                j += 1;
                            } else {
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                        j = skip_ws(b, j);
                        if is_assignment_op(b, j) {
                            ok = false;
                            break;
                        }
                    }
                }
                i += 1;
            }
            if !ok {
                break;
            }
        }
        if ok {
            aliases.insert(cand);
        }
    }
    aliases
}

/// Parse a non-`Inputs` struct body into its `ShadingContext`/`Inputs` fields,
/// method bodies, and verified unmodified aliases inside its methods.
/// Returns `(StructInfo, has_sensitive_mut_ref)`.
fn parse_struct_info(
    masked_str: &str,
    user_src: &str,
    name: Option<String>,
    struct_start: usize,
    body_start: usize,
    body_end: usize,
    struct_end: usize,
) -> Option<(StructInfo, bool)> {
    let body = &masked_str[body_start..body_end];
    let raw_body = &user_src[body_start..body_end];
    let b = body.as_bytes();
    let has_preprocessor = raw_body.contains('#');

    let mut method_bodies: Vec<(usize, usize)> = Vec::new();
    let mut method_param_names: HashSet<String> = HashSet::new();
    let mut has_sensitive_mut_ref = false;
    let mut has_any_mut_ref = false;
    let mut ctx_fields: Vec<String> = Vec::new();
    let mut inputs_fields: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < b.len() {
        i = skip_ws(b, i);
        if i >= b.len() {
            break;
        }
        if b[i] == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'[' {
            let close = find_matching(b, i, b'[', b']')?;
            i = close + 1;
            continue;
        }
        let stmt_start = i;
        while i < b.len() && b[i] != b';' && b[i] != b'{' && b[i] != b'(' {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] == b';' {
            let decl = body[stmt_start..i].trim();
            if !decl.contains('=') && !decl.contains('[') {
                let tokens: Vec<&str> = decl
                    .split_whitespace()
                    .filter(|t| !matches!(*t, "public" | "internal" | "private"))
                    .collect();
                if tokens.len() == 2 && is_plain_ident(tokens[1]) {
                    if tokens[0] == "ShadingContext" {
                        ctx_fields.push(tokens[1].to_owned());
                    } else if tokens[0] == "Inputs" {
                        inputs_fields.push(tokens[1].to_owned());
                    }
                }
            }
            i += 1;
        } else if b[i] == b'(' {
            let close_paren = find_matching(b, i, b'(', b')')?;
            let params_str = &body[i + 1..close_paren];
            let (parsed_params, sens, any_mr) = parse_all_params(params_str);
            has_sensitive_mut_ref |= sens;
            has_any_mut_ref |= any_mr;
            if let Some(params) = parsed_params {
                for p in params {
                    method_param_names.insert(p.name);
                }
            }
            let next = skip_ws(b, close_paren + 1);
            if next < b.len() && b[next] == b'{' {
                let close_brace = find_matching(b, next, b'{', b'}')?;
                method_bodies.push((body_start + next + 1, body_start + close_brace));
                i = close_brace + 1;
            } else {
                while i < b.len() && b[i] != b';' {
                    i += 1;
                }
                i = (i + 1).min(b.len());
            }
        } else if b[i] == b'{' {
            let close_brace = find_matching(b, i, b'{', b'}')?;
            i = close_brace + 1;
        }
    }

    let method_strs: Vec<&str> = method_bodies
        .iter()
        .map(|&(s, e)| &masked_str[s..e])
        .collect();

    let ctx_field = if !has_preprocessor && !has_any_mut_ref && ctx_fields.len() == 1 {
        let f = &ctx_fields[0];
        if !method_param_names.contains(f)
            && method_strs.iter().all(|mb| !mutates_or_shadows_param(mb, f))
        {
            Some(f.clone())
        } else {
            None
        }
    } else {
        None
    };

    let inputs_field = if !has_preprocessor && !has_any_mut_ref && inputs_fields.len() == 1 {
        let f = &inputs_fields[0];
        if !method_param_names.contains(f)
            && method_strs.iter().all(|mb| !mutates_or_shadows_param(mb, f))
        {
            Some(f.clone())
        } else {
            None
        }
    } else {
        None
    };

    let ctx_aliases = match ctx_field.as_deref() {
        Some(f) => collect_struct_field_aliases(&method_strs, &method_param_names, f, "ShadingContext"),
        None => HashSet::new(),
    };
    let inputs_aliases = match inputs_field.as_deref() {
        Some(f) => collect_struct_field_aliases(&method_strs, &method_param_names, f, "Inputs"),
        None => HashSet::new(),
    };

    Some((
        StructInfo {
            name,
            struct_start,
            struct_end,
            method_bodies,
            has_preprocessor,
            has_any_mut_ref,
            ctx_field,
            inputs_field,
            ctx_aliases,
            inputs_aliases,
            ctx_sources: None,
            inputs_sources: None,
        },
        has_sensitive_mut_ref,
    ))
}

/// Check if identifier at `pos` inside `body` is the first argument of `bump(<var>, ...)`.
fn is_bump_first_arg(body: &[u8], pos: usize, ident_len: usize) -> bool {
    let mut prev = pos;
    while prev > 0 && body[prev - 1].is_ascii_whitespace() {
        prev -= 1;
    }
    if prev == 0 || body[prev - 1] != b'(' {
        return false;
    }
    let mut p = prev - 1;
    while p > 0 && body[p - 1].is_ascii_whitespace() {
        p -= 1;
    }
    let mut word_start = p;
    while word_start > 0 && is_ident_cont(body[word_start - 1]) {
        word_start -= 1;
    }
    if &body[word_start..p] != b"bump" {
        return false;
    }
    if word_start > 0 && prev_non_ws(body, word_start) == Some(b'.') {
        return false;
    }
    let after = skip_ws(body, pos + ident_len);
    after < body.len() && (body[after] == b',' || body[after] == b')')
}

/// Verify every instantiation and use of `struct S` across `masked_str` so we know
/// whether its `ShadingContext` and `Inputs` fields are exclusively initialized from
/// plain identifiers in calling functions (with no aliasing copy `let h2 = h;`,
/// sub-field mutation `h.parameters.uv_0 = ...`, or unverified construction).
fn verify_struct_carrier(
    s: &mut StructInfo,
    masked_str: &str,
    fns: &[FnInfo],
    fn_calls_mut_ref: &[bool],
    struct_counts: &HashMap<String, usize>,
) {
    let Some(struct_name) = s.name.as_deref() else {
        return;
    };
    if struct_counts.get(struct_name).copied().unwrap_or(0) != 1
        || s.has_preprocessor
        || s.has_any_mut_ref
        || (s.ctx_field.is_none() && s.inputs_field.is_none())
    {
        return;
    }

    let b = masked_str.as_bytes();
    let needle = struct_name.as_bytes();
    let mut instantiations: Vec<(usize, String, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos + needle.len() <= b.len() {
        if &b[pos..pos + needle.len()] == needle {
            let before_ok = pos == 0 || !is_ident_cont(b[pos - 1]);
            let after_ok = pos + needle.len() == b.len() || !is_ident_cont(b[pos + needle.len()]);
            if before_ok && after_ok {
                if pos >= s.struct_start && pos < s.struct_end {
                    pos += needle.len();
                    continue;
                }
                // Must appear strictly inside a parsed function body as `S <var> = {};` or `S <var>;`.
                let Some(caller_idx) = fns
                    .iter()
                    .position(|f| pos >= f.body_start && pos + needle.len() <= f.body_end)
                else {
                    return;
                };
                let caller = &fns[caller_idx];
                if caller.has_preprocessor || fn_calls_mut_ref[caller_idx] {
                    return;
                }
                let rel_pos = pos - caller.body_start;
                let caller_body = &masked_str[caller.body_start..caller.body_end];
                let cb = caller_body.as_bytes();
                let prev_ch = prev_non_ws(cb, rel_pos);
                if !matches!(prev_ch, None | Some(b';') | Some(b'{') | Some(b'}')) {
                    return;
                }
                let Some((var_name, after_var)) = read_ident(cb, rel_pos + needle.len()) else {
                    return;
                };
                let var_rel_start = after_var - var_name.len();
                let next = skip_ws(cb, after_var);
                if next >= cb.len() {
                    return;
                }
                let decl_ok = if cb[next] == b';' {
                    true
                } else if cb[next] == b'=' && cb.get(next + 1) != Some(&b'=') {
                    let ob = skip_ws(cb, next + 1);
                    if ob < cb.len() && cb[ob] == b'{' {
                        let cb_idx = skip_ws(cb, ob + 1);
                        if cb_idx < cb.len() && cb[cb_idx] == b'}' {
                            let semi = skip_ws(cb, cb_idx + 1);
                            semi < cb.len() && cb[semi] == b';'
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !decl_ok {
                    return;
                }
                instantiations.push((caller_idx, var_name.to_owned(), var_rel_start));
            }
        }
        pos += 1;
    }

    if instantiations.is_empty() {
        return;
    }

    let mut ctx_ok = s.ctx_field.is_some();
    let mut inputs_ok = s.inputs_field.is_some();
    let mut ctx_sources: Vec<(usize, String)> = Vec::new();
    let mut inputs_sources: Vec<(usize, String)> = Vec::new();

    // Ensure no two instantiations in the same caller reuse the same variable name.
    let mut seen_caller_vars: HashSet<(usize, &str)> = HashSet::new();
    for (caller_idx, var_name, _) in &instantiations {
        if !seen_caller_vars.insert((*caller_idx, var_name.as_str())) {
            return;
        }
    }

    for &(caller_idx, ref var_name, decl_rel_pos) in &instantiations {
        let caller = &fns[caller_idx];
        let caller_body = &masked_str[caller.body_start..caller.body_end];
        if contains_ident(caller_body, "struct") {
            return;
        }
        let cb = caller_body.as_bytes();
        let vneedle = var_name.as_bytes();
        let mut wrote_ctx = false;
        let mut wrote_inputs = false;

        let mut i = 0usize;
        while i + vneedle.len() <= cb.len() {
            if &cb[i..i + vneedle.len()] == vneedle {
                let before_ok = i == 0 || !is_ident_cont(cb[i - 1]);
                let after_ok =
                    i + vneedle.len() == cb.len() || !is_ident_cont(cb[i + vneedle.len()]);
                if before_ok && after_ok {
                    if i == decl_rel_pos {
                        i += vneedle.len();
                        continue;
                    }
                    if prev_non_ws(cb, i) == Some(b'.') {
                        i += 1;
                        continue;
                    }
                    // Reject any shadowing or prefix inc/dec.
                    let mut prev = i;
                    while prev > 0 && cb[prev - 1].is_ascii_whitespace() {
                        prev -= 1;
                    }
                    if prev >= 2
                        && ((cb[prev - 2] == b'+' && cb[prev - 1] == b'+')
                            || (cb[prev - 2] == b'-' && cb[prev - 1] == b'-'))
                    {
                        return;
                    }
                    let mut prev_start = prev;
                    while prev_start > 0 && is_ident_cont(cb[prev_start - 1]) {
                        prev_start -= 1;
                    }
                    let prev_word = std::str::from_utf8(&cb[prev_start..prev]).unwrap_or("");
                    if !prev_word.is_empty()
                        && !matches!(prev_word, "return" | "else" | "case" | "new" | "in")
                    {
                        return;
                    }

                    let after = skip_ws(cb, i + vneedle.len());
                    if after < cb.len() && cb[after] == b'.' {
                        let Some((field, after_field)) = read_ident(cb, after + 1) else {
                            return;
                        };
                        let mut j = after_field;
                        let mut has_nested_postfix = false;
                        loop {
                            j = skip_ws(cb, j);
                            if j < cb.len() && cb[j] == b'.' {
                                has_nested_postfix = true;
                                j = skip_ws(cb, j + 1);
                                while j < cb.len() && is_ident_cont(cb[j]) {
                                    j += 1;
                                }
                            } else if j < cb.len() && cb[j] == b'[' {
                                has_nested_postfix = true;
                                let Some(close) = find_matching(cb, j, b'[', b']') else {
                                    return;
                                };
                                j = close + 1;
                            } else {
                                break;
                            }
                        }
                        j = skip_ws(cb, j);
                        if is_assignment_op(cb, j) {
                            let is_ctx = s.ctx_field.as_deref() == Some(field);
                            let is_inputs = s.inputs_field.as_deref() == Some(field);
                            if is_ctx || is_inputs {
                                let plain_eq = !has_nested_postfix
                                    && cb[j] == b'='
                                    && cb.get(j + 1) != Some(&b'=');
                                let rhs_ok = if plain_eq {
                                    if let Some((rhs, after_rhs)) = read_ident(cb, j + 1) {
                                        let semi = skip_ws(cb, after_rhs);
                                        if semi < cb.len() && cb[semi] == b';' {
                                            Some(rhs.to_owned())
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                match rhs_ok {
                                    Some(rhs_id) => {
                                        if is_ctx {
                                            ctx_sources.push((caller_idx, rhs_id));
                                            wrote_ctx = true;
                                        } else {
                                            inputs_sources.push((caller_idx, rhs_id));
                                            wrote_inputs = true;
                                        }
                                    }
                                    None => {
                                        if is_ctx {
                                            ctx_ok = false;
                                        }
                                        if is_inputs {
                                            inputs_ok = false;
                                        }
                                    }
                                }
                            }
                        }
                    } else if is_bump_first_arg(cb, i, vneedle.len()) {
                        // Passing `h` directly to `bump(h, ...)` does not escape or mutate `h`.
                    } else {
                        // Any other use (`let h2 = h;`, `foo(h)`, `h = ...`) could alias or mutate.
                        return;
                    }
                }
            }
            i += 1;
        }
        if !wrote_ctx {
            ctx_ok = false;
        }
        if !wrote_inputs {
            inputs_ok = false;
        }
    }

    if ctx_ok && !ctx_sources.is_empty() {
        s.ctx_sources = Some(ctx_sources);
    }
    if inputs_ok && !inputs_sources.is_empty() {
        s.inputs_sources = Some(inputs_sources);
    }
}

/// Rewrite pure multi-caller helpers in `program_{tag}` to precompute their
/// zero-offset evaluation once per `vork_surface_{tag}` call.
/// Returns `Some(rewritten_source)` if at least one helper or attribute was precomputed.
pub(crate) fn memoize_surface_helpers(source: &str, tag: &str) -> Option<String> {
    let wrapper_line = "\n#line 1 \"<vork program wrapper>\"\n";
    let user_end = if let Some(pos) = source.rfind(wrapper_line) {
        pos + 1
    } else {
        let wrapper_marker = format!("vork_surface_{tag}");
        let wrapper_pos = source.find(&wrapper_marker)?;
        source[..wrapper_pos].rfind('\n').map_or(0, |n| n + 1)
    };
    let user_src = &source[..user_end];
    let masked = mask_source(user_src);
    let masked_str = std::str::from_utf8(&masked).ok()?;

    let mut i = 0usize;
    let mut fn_counts: HashMap<String, usize> = HashMap::new();
    let mut struct_counts: HashMap<String, usize> = HashMap::new();
    let mut fns: Vec<FnInfo> = Vec::new();
    let mut structs: Vec<StructInfo> = Vec::new();
    let mut inputs_attrs: Vec<(String, String)> = Vec::new();
    let mut inputs_struct_end: Option<usize> = None;
    let mut inputs_struct_count = 0usize;
    let mut inputs_has_preprocessor = false;
    let mut inputs_has_methods = false;

    while i < masked.len() {
        i = skip_ws(&masked, i);
        if i >= masked.len() {
            break;
        }
        if masked[i] == b'#' {
            while i < masked.len() && masked[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if masked[i] == b'[' {
            let close = find_matching(&masked, i, b'[', b']')?;
            i = close + 1;
            continue;
        }
        let item_start = i;
        let Some((first_tok, mut pos)) = read_ident(&masked, i) else {
            i += 1;
            continue;
        };
        if matches!(first_tok, "import" | "__exported" | "typedef" | "using") {
            while pos < masked.len() && masked[pos] != b';' {
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        }
        if first_tok == "static" {
            let next = read_ident(&masked, pos).map(|(t, _)| t);
            if next != Some("const") {
                return None;
            }
            while pos < masked.len() && masked[pos] != b';' {
                if masked[pos] == b'{' {
                    pos = find_matching(&masked, pos, b'{', b'}')?;
                }
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        }
        if matches!(first_tok, "struct" | "enum" | "interface") {
            let struct_name = if first_tok == "struct" {
                read_ident(&masked, pos).map(|(n, _)| n.to_owned())
            } else {
                None
            };
            let mut brace = pos;
            while brace < masked.len() && masked[brace] != b'{' && masked[brace] != b';' {
                brace += 1;
            }
            if brace < masked.len() && masked[brace] == b'{' {
                let close = find_matching(&masked, brace, b'{', b'}')?;
                let body = &masked_str[brace + 1..close];
                let raw_body = &user_src[brace + 1..close];
                pos = skip_ws(&masked, close + 1);
                if pos < masked.len() && masked[pos] == b';' {
                    pos += 1;
                }
                if struct_name.as_deref() == Some("Inputs") {
                    inputs_struct_count += 1;
                    inputs_has_preprocessor |= raw_body.contains('#');
                    inputs_has_methods |= body.contains('{');
                    inputs_attrs = parse_inputs_attributes(body);
                    inputs_struct_end = Some(pos);
                } else {
                    if let Some(ref sn) = struct_name {
                        *struct_counts.entry(sn.clone()).or_insert(0) += 1;
                    }
                    let (sinfo, sens_mut_ref) = parse_struct_info(
                        masked_str,
                        user_src,
                        struct_name,
                        item_start,
                        brace + 1,
                        close,
                        pos,
                    )?;
                    if sens_mut_ref {
                        return None;
                    }
                    structs.push(sinfo);
                }
                i = pos;
            } else {
                i = (brace + 1).min(masked.len());
            }
            continue;
        }
        let mut ret_tok = first_tok;
        if matches!(ret_tok, "public" | "internal" | "export" | "inline") {
            let (t, next_pos) = read_ident(&masked, pos)?;
            ret_tok = t;
            pos = next_pos;
            if matches!(ret_tok, "struct" | "enum" | "interface" | "static") {
                i = pos - ret_tok.len();
                continue;
            }
        }
        let name_start = skip_ws(&masked, pos);
        let Some((name, after_name)) = read_ident(&masked, name_start) else {
            while pos < masked.len() && masked[pos] != b';' {
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        };
        let paren = skip_ws(&masked, after_name);
        if paren >= masked.len() || masked[paren] != b'(' {
            while pos < masked.len() && masked[pos] != b';' {
                if masked[pos] == b'{' {
                    pos = find_matching(&masked, pos, b'{', b'}')?;
                }
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        }
        let close_paren = find_matching(&masked, paren, b'(', b')')?;
        let brace = skip_ws(&masked, close_paren + 1);
        if brace >= masked.len() || masked[brace] != b'{' {
            i = (brace + 1).min(masked.len());
            continue;
        }
        let close_brace = find_matching(&masked, brace, b'{', b'}')?;
        let fn_end = close_brace + 1;
        *fn_counts.entry(name.to_owned()).or_insert(0) += 1;

        let params_str = &masked_str[paren + 1..close_paren];
        let body_str = &masked_str[brace + 1..close_brace];
        let raw_body = &user_src[brace + 1..close_brace];
        let has_preprocessor = raw_body.contains('#');

        let (mut all_params, has_sensitive_mut_ref, has_any_mut_ref) = parse_all_params(params_str);
        if has_sensitive_mut_ref {
            return None;
        }
        if let Some(ref mut ps) = all_params {
            for p in ps.iter_mut() {
                p.unmodified = !p.is_mut_ref
                    && !has_preprocessor
                    && !mutates_or_shadows_param(body_str, &p.name);
            }
        }

        let parsed = parse_params(params_str);
        let (ctx_param, inputs_param, off_param) = match parsed {
            Some((c, inp, o)) => (Some(c), Some(inp), o),
            None => (None, None, None),
        };
        let mutates_off = off_param
            .as_deref()
            .is_some_and(|o| mutates_or_shadows_param(body_str, o));
        let pure_candidate = VALUE_RETURN_TYPES.contains(&ret_tok)
            && ctx_param.is_some()
            && !is_entry_point_name(name)
            && !name.starts_with("vork_")
            && !name.starts_with("_vork_")
            && !has_preprocessor
            && body_str.contains('(')
            && !contains_ident(body_str, "trace")
            && !contains_ident(body_str, "blend")
            && !contains_ident(body_str, "add")
            && !body_str.contains("vork_")
            && !ctx_param
                .as_deref()
                .is_some_and(|c| mutates_or_shadows_param(body_str, c))
            && !inputs_param
                .as_deref()
                .is_some_and(|p| mutates_or_shadows_param(body_str, p));

        let is_surface_side = !matches!(name, "displace" | "displacement" | "lit" | "aov")
            && !contains_ident(params_str, "DisplacementContext")
            && !contains_ident(params_str, "Lighting");

        fns.push(FnInfo {
            ret: ret_tok.to_owned(),
            name: name.to_owned(),
            params: all_params,
            ctx_param,
            inputs_param,
            off_param,
            fn_start: item_start,
            name_start,
            name_end: after_name,
            body_start: brace + 1,
            body_end: close_brace,
            fn_end,
            pure_candidate,
            mutates_off,
            has_control_flow: has_branch_or_loop(body_str),
            has_preprocessor,
            has_any_mut_ref,
            is_surface_side,
        });
        i = fn_end;
    }

    if !fns.iter().any(|f| f.pure_candidate) && inputs_attrs.is_empty() {
        return None;
    }

    // If a function body calls any user-defined function that has an `out`/`inout`/`ref`
    // parameter (e.g. `void tweak(inout float3 p)` called on `ctx.POSITION`), we cannot
    // assume its `ShadingContext`/`Inputs` parameters remain unmodified.
    let mut_ref_fn_names: Vec<String> = fns
        .iter()
        .filter(|f| f.has_any_mut_ref)
        .map(|f| f.name.clone())
        .collect();
    let fn_calls_mut_ref: Vec<bool> = fns
        .iter()
        .map(|f| {
            let body = &masked_str[f.body_start..f.body_end];
            mut_ref_fn_names.iter().any(|mn| contains_ident(body, mn))
        })
        .collect();
    for (idx, f) in fns.iter_mut().enumerate() {
        if fn_calls_mut_ref[idx] {
            if let Some(ref mut ps) = f.params {
                for p in ps.iter_mut() {
                    p.unmodified = false;
                }
            }
        }
    }

    let fn_index: HashMap<&str, usize> = fns
        .iter()
        .enumerate()
        .filter(|(_, f)| fn_counts.get(&f.name).copied().unwrap_or(0) == 1)
        .map(|(idx, f)| (f.name.as_str(), idx))
        .collect();

    // Verify carrier structs (e.g. `Bump_0 : BumpHeight`) whose `ShadingContext` and
    // `Inputs` fields are proven to be initialized solely from calling functions' identifiers.
    for s in &mut structs {
        let struct_calls_mut_ref = s.method_bodies.iter().any(|&(ms, me)| {
            let mb = &masked_str[ms..me];
            mut_ref_fn_names.iter().any(|mn| contains_ident(mb, mn))
        });
        if struct_calls_mut_ref {
            s.ctx_aliases.clear();
            s.inputs_aliases.clear();
        } else {
            verify_struct_carrier(s, masked_str, &fns, &fn_calls_mut_ref, &struct_counts);
        }
    }

    // Collect every call site to each top-level function from function bodies and struct
    // method bodies, and verify that no unaccounted call sites exist elsewhere in `masked_str`.
    let mut fn_calls_to: Vec<Vec<(usize, Vec<&str>)>> = vec![Vec::new(); fns.len()];
    let mut struct_calls_to: Vec<Vec<(usize, Vec<&str>)>> = vec![Vec::new(); fns.len()];
    let mut struct_callees: Vec<Vec<usize>> = vec![Vec::new(); structs.len()];
    let mut callees: Vec<Vec<(usize, bool)>> = vec![Vec::new(); fns.len()];
    let mut may_nonzero: HashSet<usize> = HashSet::new();
    let mut struct_called: HashSet<usize> = HashSet::new();

    for (s_idx, s) in structs.iter().enumerate() {
        for &(ms, me) in &s.method_bodies {
            let mb = &masked_str[ms..me];
            for (callee_idx, callee) in fns.iter().enumerate() {
                if !contains_ident(mb, &callee.name) {
                    continue;
                }
                let Some(calls) = find_calls(mb, ms, &callee.name, callee.name_start) else {
                    continue;
                };
                if calls.is_empty() {
                    continue;
                }
                struct_called.insert(callee_idx);
                may_nonzero.insert(callee_idx);
                struct_callees[s_idx].push(callee_idx);
                for args in calls {
                    struct_calls_to[callee_idx].push((s_idx, args));
                }
            }
        }
        struct_callees[s_idx].sort_unstable();
        struct_callees[s_idx].dedup();
    }

    for (caller_idx, caller) in fns.iter().enumerate() {
        let body = &masked_str[caller.body_start..caller.body_end];
        for (callee_idx, callee) in fns.iter().enumerate() {
            if !contains_ident(body, &callee.name) {
                continue;
            }
            let Some(calls) = find_calls(body, caller.body_start, &callee.name, callee.name_start) else {
                continue;
            };
            if calls.is_empty() {
                continue;
            }
            let mut direct_nonzero = false;
            if callee.off_param.is_some() {
                for args in &calls {
                    if args.len() == 3 {
                        let off_arg = args[2];
                        let passes_unmodified_caller_off = !caller.mutates_off
                            && caller.off_param.as_deref() == Some(off_arg);
                        if !is_zero_float2(off_arg) && !passes_unmodified_caller_off {
                            direct_nonzero = true;
                        }
                    } else {
                        direct_nonzero = true;
                    }
                }
            }
            if direct_nonzero {
                may_nonzero.insert(callee_idx);
            }
            for args in calls {
                fn_calls_to[callee_idx].push((caller_idx, args));
            }
            if caller_idx != callee_idx {
                callees[caller_idx].push((callee_idx, direct_nonzero));
            }
        }
    }

    let unaccounted_calls: Vec<bool> = fns
        .iter()
        .enumerate()
        .map(|(idx, f)| {
            let Some(all) = find_calls(masked_str, 0, &f.name, f.name_start) else {
                return true;
            };
            all.len() != fn_calls_to[idx].len() + struct_calls_to[idx].len()
        })
        .collect();

    // Propagate `may_nonzero` transitively.
    let mut changed = true;
    while changed {
        changed = false;
        for (caller_idx, edges) in callees.iter().enumerate() {
            if may_nonzero.contains(&caller_idx) {
                for &(callee_idx, _) in edges {
                    if may_nonzero.insert(callee_idx) {
                        changed = true;
                    }
                }
            }
        }
    }

    // Compute reachability (all reachable AND unconditionally reachable) from `surface`.
    let surf_idx_opt = fn_index.get("surface").copied();
    let mut reachable: HashSet<usize> = HashSet::new();
    let mut uncond_reachable: HashSet<usize> = HashSet::new();
    if let Some(surf_idx) = surf_idx_opt {
        reachable.insert(surf_idx);
        let mut stack = vec![surf_idx];
        while let Some(u) = stack.pop() {
            for &(v, _) in &callees[u] {
                if reachable.insert(v) {
                    stack.push(v);
                }
            }
            let u_body = &masked_str[fns[u].body_start..fns[u].body_end];
            for (s_idx, s) in structs.iter().enumerate() {
                if s.name.as_deref().is_some_and(|sn| contains_ident(u_body, sn)) {
                    for &v in &struct_callees[s_idx] {
                        if reachable.insert(v) {
                            stack.push(v);
                        }
                    }
                }
            }
        }

        uncond_reachable.insert(surf_idx);
        let mut ustack = vec![surf_idx];
        while let Some(u) = ustack.pop() {
            if fns[u].has_control_flow || fns[u].has_preprocessor {
                continue;
            }
            for &(v, _) in &callees[u] {
                if uncond_reachable.insert(v) {
                    ustack.push(v);
                }
            }
            let u_body = &masked_str[fns[u].body_start..fns[u].body_end];
            if contains_ident(u_body, "bump") {
                for (s_idx, s) in structs.iter().enumerate() {
                    if s.name.as_deref().is_some_and(|sn| contains_ident(u_body, sn)) {
                        for &v in &struct_callees[s_idx] {
                            if uncond_reachable.insert(v) {
                                ustack.push(v);
                            }
                        }
                    }
                }
            }
        }
    }

    // Greatest fixed point proving which function parameters and carrier-struct fields
    // carry the unmodified `surface` entry `ShadingContext` and `Inputs` at EVERY call site.
    let mut entry_ctx: Vec<Vec<bool>> = fns
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let Some(ref ps) = f.params else {
                return Vec::new();
            };
            let is_surf = surf_idx_opt == Some(fi);
            let eligible_fn = if is_surf {
                ps.len() == 2
                    && ps[0].kind == ParamKind::ShadingContext
                    && ps[1].kind == ParamKind::Inputs
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            } else {
                reachable.contains(&fi)
                    && fn_counts.get(&f.name).copied().unwrap_or(0) == 1
                    && !is_entry_point_name(&f.name)
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            };
            ps.iter()
                .enumerate()
                .map(|(pi, p)| {
                    eligible_fn
                        && p.kind == ParamKind::ShadingContext
                        && p.unmodified
                        && (!is_surf || pi == 0)
                })
                .collect()
        })
        .collect();

    let inputs_struct_ok =
        inputs_struct_count == 1 && !inputs_has_preprocessor && !inputs_has_methods;
    let mut entry_inputs: Vec<Vec<bool>> = fns
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let Some(ref ps) = f.params else {
                return Vec::new();
            };
            let is_surf = surf_idx_opt == Some(fi);
            let eligible_fn = if is_surf {
                inputs_struct_ok
                    && ps.len() == 2
                    && ps[0].kind == ParamKind::ShadingContext
                    && ps[1].kind == ParamKind::Inputs
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            } else {
                inputs_struct_ok
                    && reachable.contains(&fi)
                    && fn_counts.get(&f.name).copied().unwrap_or(0) == 1
                    && !is_entry_point_name(&f.name)
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            };
            ps.iter()
                .enumerate()
                .map(|(pi, p)| {
                    eligible_fn
                        && p.kind == ParamKind::Inputs
                        && p.unmodified
                        && (!is_surf || pi == 1)
                })
                .collect()
        })
        .collect();

    let mut struct_entry_ctx: Vec<bool> = structs.iter().map(|s| s.ctx_sources.is_some()).collect();
    let mut struct_entry_inputs: Vec<bool> = structs
        .iter()
        .map(|s| inputs_struct_ok && s.inputs_sources.is_some())
        .collect();

    let param_is_proven = |proven: &[Vec<bool>], caller_idx: usize, ident: &str| -> bool {
        let Some(ref ps) = fns[caller_idx].params else {
            return false;
        };
        ps.iter()
            .enumerate()
            .any(|(pi, p)| proven[caller_idx].get(pi).copied().unwrap_or(false) && p.name == ident)
    };

    let mut fp_changed = true;
    while fp_changed {
        fp_changed = false;
        for (si, s) in structs.iter().enumerate() {
            if struct_entry_ctx[si] {
                let ok = s.ctx_sources.as_ref().is_some_and(|srcs| {
                    srcs.iter()
                        .all(|(cidx, rhs)| param_is_proven(&entry_ctx, *cidx, rhs))
                });
                if !ok {
                    struct_entry_ctx[si] = false;
                    fp_changed = true;
                }
            }
            if struct_entry_inputs[si] {
                let ok = s.inputs_sources.as_ref().is_some_and(|srcs| {
                    srcs.iter()
                        .all(|(cidx, rhs)| param_is_proven(&entry_inputs, *cidx, rhs))
                });
                if !ok {
                    struct_entry_inputs[si] = false;
                    fp_changed = true;
                }
            }
        }
        for fi in 0..fns.len() {
            let Some(ref ps) = fns[fi].params else {
                continue;
            };
            let arity = ps.len();
            for pi in 0..arity {
                if entry_ctx[fi][pi] {
                    let fn_ok = fn_calls_to[fi].iter().all(|(cidx, args)| {
                        args.len() == arity
                            && is_plain_ident(args[pi])
                            && param_is_proven(&entry_ctx, *cidx, args[pi])
                    });
                    let struct_ok = struct_calls_to[fi].iter().all(|(si, args)| {
                        args.len() == arity
                            && struct_entry_ctx[*si]
                            && is_plain_ident(args[pi])
                            && structs[*si].ctx_aliases.contains(args[pi])
                    });
                    if !fn_ok || !struct_ok {
                        entry_ctx[fi][pi] = false;
                        fp_changed = true;
                    }
                }
                if entry_inputs[fi][pi] {
                    let fn_ok = fn_calls_to[fi].iter().all(|(cidx, args)| {
                        args.len() == arity
                            && is_plain_ident(args[pi])
                            && param_is_proven(&entry_inputs, *cidx, args[pi])
                    });
                    let struct_ok = struct_calls_to[fi].iter().all(|(si, args)| {
                        args.len() == arity
                            && struct_entry_inputs[*si]
                            && is_plain_ident(args[pi])
                            && structs[*si].inputs_aliases.contains(args[pi])
                    });
                    if !fn_ok || !struct_ok {
                        entry_inputs[fi][pi] = false;
                        fp_changed = true;
                    }
                }
            }
        }
    }

    // Select candidates that are pure, single-definition, unconditionally reached
    // from `surface`, proven to receive unmodified entry `(ctx, inputs)` at every
    // call site, and called >= 2 times.
    let mut selected: Vec<usize> = Vec::new();
    for (idx, cand) in fns.iter().enumerate() {
        if !cand.pure_candidate
            || fn_counts.get(&cand.name).copied().unwrap_or(0) != 1
            || !uncond_reachable.contains(&idx)
            || !entry_ctx[idx].first().copied().unwrap_or(false)
            || !entry_inputs[idx].get(1).copied().unwrap_or(false)
        {
            continue;
        }
        let total_calls = fn_calls_to[idx].len() + struct_calls_to[idx].len();
        if total_calls >= 2 {
            selected.push(idx);
        }
    }

    // Select `Attribute<T>` fields of `Inputs` that are unconditionally read on
    // every `surface()` call and read >= 2 times (either statically or inside a
    // multi-caller helper / bump height), restricting both counting and span
    // replacement strictly to calls whose `(inputs, ctx)` operands are proven
    // unmodified entry bindings at every call site.
    let mut selected_attrs: Vec<(String, String)> = Vec::new();
    let mut attr_replacements: Vec<(usize, usize, String)> = Vec::new();
    if inputs_struct_ok && inputs_struct_end.is_some() {
        if !inputs_attrs.is_empty()
            && !fn_counts.contains_key("read_attribute")
            && !fn_index.contains_key("lit")
            && !fn_index.contains_key("aov")
        {
            let attr_map: HashMap<&str, &str> = inputs_attrs
                .iter()
                .map(|(n, ty)| (n.as_str(), ty.as_str()))
                .collect();
            let mut static_counts: HashMap<String, usize> = HashMap::new();
            let mut dynamic_multi: HashSet<String> = HashSet::new();
            let mut uncond_read: HashSet<String> = HashSet::new();
            let mut all_spans: Vec<(usize, usize, String)> = Vec::new();

            // Count incoming calls to each function so an attribute read inside a
            // helper called >= 2 times (like `image_uv_0` or bump height) is detected.
            let mut fn_call_counts: Vec<usize> = vec![0; fns.len()];
            for idx in 0..fns.len() {
                fn_call_counts[idx] = fn_calls_to[idx].len() + struct_calls_to[idx].len();
                if struct_called.contains(&idx) {
                    fn_call_counts[idx] = fn_call_counts[idx].max(2);
                }
            }
            // Propagate multi-call status down the call graph (if caller is called >= 2x,
            // callees are executed >= 2x dynamically).
            let mut multi_exec: HashSet<usize> = (0..fns.len())
                .filter(|&idx| fn_call_counts[idx] >= 2)
                .collect();
            let mut prop = true;
            while prop {
                prop = false;
                for (caller_idx, edges) in callees.iter().enumerate() {
                    if multi_exec.contains(&caller_idx) {
                        for &(callee_idx, _) in edges {
                            if multi_exec.insert(callee_idx) {
                                prop = true;
                            }
                        }
                    }
                }
            }

            for (idx, f) in fns.iter().enumerate() {
                if !f.is_surface_side || f.has_preprocessor {
                    continue;
                }
                let Some(ref ps) = f.params else {
                    continue;
                };
                let entry_inputs_names: Vec<&str> = ps
                    .iter()
                    .enumerate()
                    .filter(|(pi, _)| entry_inputs[idx].get(*pi).copied().unwrap_or(false))
                    .map(|(_, p)| p.name.as_str())
                    .collect();
                let entry_ctx_names: Vec<&str> = ps
                    .iter()
                    .enumerate()
                    .filter(|(pi, _)| entry_ctx[idx].get(*pi).copied().unwrap_or(false))
                    .map(|(_, p)| p.name.as_str())
                    .collect();
                if entry_inputs_names.is_empty() || entry_ctx_names.is_empty() {
                    continue;
                }
                let body = &masked_str[f.body_start..f.body_end];
                if !body.contains("read_attribute") {
                    continue;
                }
                let spans = find_proven_read_attribute_calls(
                    body,
                    f.body_start,
                    &attr_map,
                    &entry_inputs_names,
                    &entry_ctx_names,
                );
                let is_uncond = uncond_reachable.contains(&idx) && !f.has_control_flow;
                let is_multi = multi_exec.contains(&idx);
                for (s, e, field) in spans {
                    *static_counts.entry(field.clone()).or_insert(0) += 1;
                    if is_uncond {
                        uncond_read.insert(field.clone());
                    }
                    if is_multi {
                        dynamic_multi.insert(field.clone());
                    }
                    all_spans.push((s, e, field));
                }
            }

            let mut chosen_set: HashSet<String> = HashSet::new();
            for (field, ty) in &inputs_attrs {
                let sc = static_counts.get(field).copied().unwrap_or(0);
                if uncond_read.contains(field) && (sc >= 2 || dynamic_multi.contains(field)) {
                    chosen_set.insert(field.clone());
                    selected_attrs.push((field.clone(), ty.clone()));
                }
            }
            for (s, e, field) in all_spans {
                if chosen_set.contains(&field) {
                    attr_replacements.push((s, e, format!("_vork_mattr_{field}")));
                }
            }
        }
    }

    if selected.is_empty() && selected_attrs.is_empty() {
        return None;
    }

    // Locate the insertion point inside `vork_surface_<tag>` right before `surface(ctx, inputs)` is called.
    // In `vork-slang`, `vork_surface_<tag>` decodes `ctx` and `inputs` and then runs either:
    //   `vork_begin_blend(0xffffffffu);` or `Closure c = surface(ctx, inputs);` or `Hair c = surface(ctx, inputs);`.
    let wrapper_tail = &source[user_end..];
    let call_anchors = [
        "    vork_begin_blend(0xffffffffu);",
        "    Closure c = surface(ctx, inputs);",
        "    Hair c = surface(ctx, inputs);",
    ];
    let mut insert_offsets: Vec<usize> = Vec::new();
    for anchor in call_anchors {
        let mut search = 0;
        while let Some(rel) = wrapper_tail[search..].find(anchor) {
            insert_offsets.push(user_end + search + rel);
            search += rel + anchor.len();
        }
    }
    if insert_offsets.is_empty() {
        return None;
    }
    insert_offsets.sort_unstable();
    insert_offsets.dedup();

    // Build `_vork_precompute_memo(ctx, inputs)`: first precompute repeated attributes,
    // then precompute selected helper functions in source (bottom-up topological) order.
    selected.sort_unstable();
    let mut precompute = String::from("\nvoid _vork_precompute_memo(ShadingContext ctx,Inputs inputs) {");
    for (field, _) in &selected_attrs {
        let _ = write!(
            precompute,
            "_vork_mattr_{field}=read_attribute(inputs.{field},ctx);"
        );
    }
    for &idx in &selected {
        let cand = &fns[idx];
        if cand.off_param.is_some() {
            let _ = write!(
                precompute,
                "_vork_mval_{name}=_vork_mimpl_{name}(ctx,inputs,float2(0.));",
                name = cand.name
            );
        } else {
            let _ = write!(
                precompute,
                "_vork_mval_{name}=_vork_mimpl_{name}(ctx,inputs);",
                name = cand.name
            );
        }
    }
    precompute.push_str("}\n");

    // Collect all non-overlapping edits and apply from highest byte offset to lowest.
    let mut edits: Vec<(usize, usize, u8, String)> = Vec::new();
    if let Some(inputs_end) = inputs_struct_end {
        if !selected_attrs.is_empty() {
            let mut decls = String::from("\n");
            for (field, ty) in &selected_attrs {
                let _ = writeln!(decls, "static AttributeSample<{ty}> _vork_mattr_{field};");
            }
            edits.push((inputs_end, inputs_end, 0, decls));
        }
    }
    for (s, e, rep) in attr_replacements {
        edits.push((s, e, 1, rep));
    }
    for &idx in &selected {
        let cand = &fns[idx];
        let ctx = cand.ctx_param.as_deref().unwrap();
        let inputs = cand.inputs_param.as_deref().unwrap();
        let wrapper = if let Some(off) = &cand.off_param {
            if may_nonzero.contains(&idx) {
                format!(
                    "\n{ret} {name}(ShadingContext {ctx},Inputs {inputs},float2 {off}) {{\
                    if({off}.x==0. && {off}.y==0.) return _vork_mval_{name};\
                    return _vork_mimpl_{name}({ctx},{inputs},{off});\
                    }}\n",
                    ret = cand.ret,
                    name = cand.name,
                )
            } else {
                format!(
                    "\n{ret} {name}(ShadingContext {ctx},Inputs {inputs},float2 {off}) {{\
                    return _vork_mval_{name};\
                    }}\n",
                    ret = cand.ret,
                    name = cand.name,
                )
            }
        } else {
            format!(
                "\n{ret} {name}(ShadingContext {ctx},Inputs {inputs}) {{\
                return _vork_mval_{name};\
                }}\n",
                ret = cand.ret,
                name = cand.name,
            )
        };
        let global = format!("static {ret} _vork_mval_{name};\n", ret = cand.ret, name = cand.name);
        let impl_name = format!("_vork_mimpl_{}", cand.name);
        edits.push((cand.fn_start, cand.fn_start, 0, global));
        edits.push((cand.name_start, cand.name_end, 1, impl_name));
        edits.push((cand.fn_end, cand.fn_end, 2, wrapper));
    }
    edits.push((user_end, user_end, 3, precompute));
    for &offset in &insert_offsets {
        edits.push((offset, offset, 4, "    _vork_precompute_memo(ctx, inputs);\n".to_owned()));
    }
    edits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)));

    let mut out = source.to_owned();
    for (s, e, _, rep) in edits {
        out.replace_range(s..e, &rep);
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precomputes_multi_caller_pure_helpers_zero_only_without_branch() {
        let src = r#"
import vork;
struct Inputs { Image tex; };
float4 blender_image(Image image, float2 uv, ShadingContext ctx) {
    ctx.duv_dx[0] = float2(0.);
    return sample(image, uv, ctx);
}
float3 node_a(ShadingContext ctx, Inputs inputs, float2 off) {
    return blender_image(inputs.tex, off, ctx).rgb;
}
float3 node_b(ShadingContext ctx, Inputs inputs, float2 off) {
    return node_a(ctx, inputs, off) * 0.5;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 x = node_a(ctx, inputs, float2(0.)) + node_b(ctx, inputs, float2(0.));
    Closure c = {}; c.base_color = x; return c;
}
public void vork_surface_abc(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src, "abc").expect("node_a should be memoized");
        assert!(rewritten.contains("static float3 _vork_mval_node_a;"));
        assert!(rewritten.contains("return _vork_mval_node_a;"));
        assert!(!rewritten.contains("off.x==0. && off.y==0."), "zero-only node_a needs no branch");
        assert!(!rewritten.contains("_vork_mval_node_b"), "single-caller node_b skipped");
        assert!(rewritten.contains("_vork_precompute_memo(ctx, inputs);"));
    }

    #[test]
    fn precomputes_shared_bump_and_albedo_helper_with_offset_guard() {
        let src = r#"
import vork;
struct Inputs { Image tex; };
float3 node_h(ShadingContext ctx, Inputs inputs, float2 off) {
    return float3(sample(inputs.tex, off, ctx).r);
}
struct Bump_0 : BumpHeight {
    ShadingContext context; Inputs parameters; float2 origin;
    float evaluate(float2 delta) {
        let ctx = context; let inputs = parameters; let off = origin + delta;
        return node_h(ctx, inputs, off).x;
    }
};
float3 node_n(ShadingContext ctx, Inputs inputs, float2 off) {
    Bump_0 h = {}; h.context = ctx; h.parameters = inputs; h.origin = off;
    return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.geometry_normal = node_n(ctx, inputs, float2(0.));
    c.base_color = node_h(ctx, inputs, float2(0.));
    return c;
}
public void vork_surface_bmp(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src, "bmp").expect("node_h should be memoized");
        assert!(rewritten.contains("static float3 _vork_mval_node_h;"));
        assert!(rewritten.contains("if(off.x==0. && off.y==0.) return _vork_mval_node_h;"));
        assert!(rewritten.contains("_vork_precompute_memo(ctx, inputs);"));
    }

    #[test]
    fn skips_helper_when_caller_mutates_context() {
        let src = r#"
struct Inputs {};
float3 helper(ShadingContext ctx, Inputs inputs) {
    return float3(ctx.POSITION.x);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 a = helper(ctx, inputs);
    ctx.POSITION += float3(1.);
    float3 b = helper(ctx, inputs);
    Closure c = {}; c.base_color = a + b; return c;
}
public void vork_surface_mut(float4 a[4], uint base, out float4 r[4]) {
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(src, "mut").is_none());
    }

    #[test]
    fn places_precompute_before_outlined_wrapper_directives() {
        let src = r#"
import vork;
struct Inputs { Image tex; };
float3 node_a(ShadingContext ctx, Inputs inputs, float2 off) {
    return sample(inputs.tex, off, ctx).rgb;
}
Blend surface(ShadingContext ctx, Inputs inputs) {
    Closure a = {}; a.base_color = node_a(ctx, inputs, float2(0.));
    Closure b = {}; b.base_color = node_a(ctx, inputs, float2(0.)) * 0.5;
    return blend(a, b, 0.25);
}
#line 1 "<vork program wrapper>"
#ifdef VORK_PATH_SLANG_OUTLINE
public void vork_surface_out(float4 a[4], uint base, uint lobe, float u, out float4 r[4], out float4 lobes) {
    ShadingContext ctx = {}; Inputs inputs = {};
    vork_begin_blend(0xffffffffu);
}
#else
public void vork_surface_out(float4 a[4], uint base, uint lobe, float u, out float4 r[4], out float4 lobes) {
    ShadingContext ctx = {}; Inputs inputs = {};
    vork_begin_blend(0xffffffffu);
}
#endif
"#;
        let rewritten = memoize_surface_helpers(src, "out").expect("node_a should be memoized");
        let pre_pos = rewritten.find("void _vork_precompute_memo(").unwrap();
        let ifdef_pos = rewritten.find("#ifdef VORK_PATH_SLANG_OUTLINE").unwrap();
        assert!(pre_pos < ifdef_pos, "_vork_precompute_memo must be defined outside #ifdef VORK_PATH_SLANG_OUTLINE");
        assert_eq!(rewritten.matches("_vork_precompute_memo(ctx, inputs);").count(), 2);
    }

    #[test]
    fn precomputes_repeated_attribute_reads() {
        let src = r#"
import vork;
struct Inputs { Image tex; Attribute<float2> uv_0; };
float3 image_uv(ShadingContext ctx, Inputs inputs, float2 off) {
    let uv = read_attribute(inputs.uv_0, ctx);
    float2 p = uv.value + uv.dx * off.x + uv.dy * off.y;
    return float3(p, 0.);
}
float3 sample_tex(ShadingContext ctx, Inputs inputs, float2 off) {
    float3 p = image_uv(ctx, inputs, off);
    off.x += 1.; float3 px = image_uv(ctx, inputs, off); off.x -= 1.;
    off.y += 1.; float3 py = image_uv(ctx, inputs, off); off.y -= 1.;
    return sample(inputs.tex, p.xy, ctx).rgb + px * 0. + py * 0.;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {}; c.base_color = sample_tex(ctx, inputs, float2(0.)); return c;
}
#line 1 "<vork program wrapper>"
public void vork_surface_attr(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src, "attr").expect("uv_0 should be precomputed");
        assert!(rewritten.contains("static AttributeSample<float2> _vork_mattr_uv_0;"));
        assert!(rewritten.contains("_vork_mattr_uv_0=read_attribute(inputs.uv_0,ctx);"));
        assert!(rewritten.contains("let uv = _vork_mattr_uv_0;"));
        assert_eq!(rewritten.matches("read_attribute(inputs.uv_0").count(), 1);
    }

    #[test]
    fn preserves_modified_inputs_copy_and_helper_called_with_modified_copy() {
        // Case 1: Only one proven read of `inputs.uv_0` alongside `copied.uv_0` and
        // a helper called with both `inputs` and a modified copy `alt` -> nothing rewritten.
        let src_once = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
float2 read_both(ShadingContext ctx, Inputs inputs) {
    Inputs copied = inputs;
    copied.uv_0 = inputs.uv_1;
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = read_attribute(copied.uv_0, ctx).value.x;
    return float2(a, b);
}
float read_uv0(ShadingContext ctx, Inputs inputs) {
    return read_attribute(inputs.uv_0, ctx).value.x;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float2 both = read_both(ctx, inputs);
    Inputs alt = inputs;
    alt.uv_0 = inputs.uv_1;
    float c0 = read_uv0(ctx, inputs);
    float c1 = read_uv0(ctx, alt);
    return unlit(float3(both.x + (c0 - both.x), both.y, c1));
}
#line 1 "<vork program wrapper>"
public void vork_surface_copy(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(src_once, "copy").is_none(),
            "modified Inputs copy and helper with modified copy must not be memoized or aliased"
        );

        // Case 2: Two proven reads of `inputs.uv_0` (surface + read_both) CAN precompute
        // `_vork_mattr_uv_0`, while `read_attribute(copied.uv_0, ctx)` and `read_uv0`
        // (called with `alt`) must remain untouched.
        let src_mixed = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
float2 read_both(ShadingContext ctx, Inputs inputs) {
    Inputs copied = inputs;
    copied.uv_0 = inputs.uv_1;
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = read_attribute(copied.uv_0, ctx).value.x;
    return float2(a, b);
}
float read_uv0(ShadingContext ctx, Inputs inputs) {
    return read_attribute(inputs.uv_0, ctx).value.x;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float direct = read_attribute(inputs.uv_0, ctx).value.x;
    float2 both = read_both(ctx, inputs);
    Inputs alt = inputs;
    alt.uv_0 = inputs.uv_1;
    float c0 = read_uv0(ctx, inputs);
    float c1 = read_uv0(ctx, alt);
    return unlit(float3(direct + both.x + c0, both.y, c1));
}
#line 1 "<vork program wrapper>"
public void vork_surface_mix(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src_mixed, "mix")
            .expect("proven unmodified reads of uv_0 should still precompute");
        assert!(rewritten.contains("static AttributeSample<float2> _vork_mattr_uv_0;"));
        assert!(
            rewritten.contains("float a = _vork_mattr_uv_0.value.x;"),
            "proven read inside read_both should use cached uv_0"
        );
        assert!(
            rewritten.contains("float direct = _vork_mattr_uv_0.value.x;"),
            "proven read in surface should use cached uv_0"
        );
        assert!(
            rewritten.contains("float b = read_attribute(copied.uv_0, ctx).value.x;"),
            "read from modified Inputs copy must remain untouched"
        );
        assert!(
            rewritten.contains("float read_uv0(ShadingContext ctx, Inputs inputs) {\n    return read_attribute(inputs.uv_0, ctx).value.x;\n}"),
            "helper called with modified Inputs copy must neither be memoized nor have its read rewritten"
        );
        assert!(!rewritten.contains("_vork_mval_read_uv0"));
    }

    #[test]
    fn preserves_distinct_shading_contexts() {
        let src = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; };
float read_uv(ShadingContext ctx, Inputs inputs) {
    return read_attribute(inputs.uv_0, ctx).value.x;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    ShadingContext alt_ctx = ctx;
    alt_ctx.POSITION += float3(1., 0., 0.);
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = read_attribute(inputs.uv_0, alt_ctx).value.x;
    float c0 = read_uv(ctx, inputs);
    float c1 = read_uv(alt_ctx, inputs);
    return unlit(float3(a + c0, b, c1));
}
#line 1 "<vork program wrapper>"
public void vork_surface_ctx(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(src, "ctx").is_none(),
            "reads and helpers using a distinct ShadingContext must not be conflated"
        );
    }

    #[test]
    fn skips_mutated_or_shadowed_inputs_and_struct_body_reads() {
        let mutated_inputs = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    inputs.uv_0 = inputs.uv_1;
    float b = read_attribute(inputs.uv_0, ctx).value.x;
    return unlit(float3(a, b, 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_mi(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(mutated_inputs, "mi").is_none());

        let shadowed_inputs = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = 0.;
    {
        Inputs inputs = inputs;
        inputs.uv_0 = inputs.uv_1;
        b = read_attribute(inputs.uv_0, ctx).value.x;
    }
    return unlit(float3(a, b, 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_sh(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(shadowed_inputs, "sh").is_none());

        let paren_mutated = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    (inputs).uv_0 = inputs.uv_1;
    float b = read_attribute(inputs.uv_0, ctx).value.x;
    return unlit(float3(a, b, 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_pm(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(paren_mutated, "pm").is_none());

        let struct_body_read = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
struct Reader {
    ShadingContext ctx; Inputs inputs;
    float eval() { return read_attribute(inputs.uv_0, ctx).value.x; }
};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    Reader r = {}; r.ctx = ctx; r.inputs = inputs; r.inputs.uv_0 = inputs.uv_1;
    return unlit(float3(a, r.eval(), 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_sb(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(struct_body_read, "sb").is_none(),
            "direct read_attribute inside struct body must never be rewritten"
        );
    }

    #[test]
    fn verifies_bump_carrier_inputs_and_rejects_modified_bump_carrier() {
        let modified_bump = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
float3 node_h(ShadingContext ctx, Inputs inputs, float2 off) {
    let uv = read_attribute(inputs.uv_0, ctx);
    return float3(uv.value + off, 0.);
}
struct Bump_0 : BumpHeight {
    ShadingContext context; Inputs parameters; float2 origin;
    float evaluate(float2 delta) {
        let ctx = context; let inputs = parameters; let off = origin + delta;
        return node_h(ctx, inputs, off).x;
    }
};
float3 node_n(ShadingContext ctx, Inputs inputs, float2 off) {
    Inputs copied = inputs;
    copied.uv_0 = inputs.uv_1;
    Bump_0 h = {}; h.context = ctx; h.parameters = copied; h.origin = off;
    return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.geometry_normal = node_n(ctx, inputs, float2(0.));
    c.base_color = node_h(ctx, inputs, float2(0.));
    return c;
}
#line 1 "<vork program wrapper>"
public void vork_surface_mbmp(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(modified_bump, "mbmp").is_none(),
            "BumpHeight carrier constructed with modified Inputs must disqualify callee memoization"
        );

        let valid_bump = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; };
float3 node_h(ShadingContext ctx, Inputs inputs, float2 off) {
    let uv = read_attribute(inputs.uv_0, ctx);
    return float3(uv.value + off, 0.);
}
struct Bump_0 : BumpHeight {
    ShadingContext context; Inputs parameters; float2 origin;
    float evaluate(float2 delta) {
        let ctx = context; let inputs = parameters; let off = origin + delta;
        return node_h(ctx, inputs, off).x;
    }
};
float3 node_n(ShadingContext ctx, Inputs inputs, float2 off) {
    Bump_0 h = {}; h.context = ctx; h.parameters = inputs; h.origin = off;
    return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.geometry_normal = node_n(ctx, inputs, float2(0.));
    c.base_color = node_h(ctx, inputs, float2(0.));
    return c;
}
#line 1 "<vork program wrapper>"
public void vork_surface_vbmp(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(valid_bump, "vbmp")
            .expect("proven BumpHeight carrier should allow uv_0 and node_h memoization");
        assert!(rewritten.contains("static AttributeSample<float2> _vork_mattr_uv_0;"));
        assert!(rewritten.contains("let uv = _vork_mattr_uv_0;"));
        assert!(rewritten.contains("static float3 _vork_mval_node_h;"));
    }
}
