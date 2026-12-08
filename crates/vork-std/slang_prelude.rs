/// Replace only the quoted include operand, preserving the generated source around it.
pub fn resolve(source: &str) -> Result<String, &'static str> {
    let mut operand = None;
    let mut offset = 0;
    for line in source.split_inclusive('\n') {
        if let Some(rest) = line.trim_start().strip_prefix('#')
            && let Some(rest) = rest.trim_start().strip_prefix("include")
            && let Some(path_start) = rest.trim_start().strip_prefix('"')
            && let Some((path, _)) = path_start.split_once('"')
            && path.rsplit(['/', '\\']).next() == Some("slang-cpp-prelude.h")
        {
            let start = offset + line.len() - path_start.len() - 1;
            if operand.replace(start..start + path.len() + 2).is_some() {
                return Err("multiple quoted includes of slang-cpp-prelude.h");
            }
        }
        offset += line.len();
    }
    let mut output = source.to_owned();
    output.replace_range(
        operand.ok_or("missing quoted include of slang-cpp-prelude.h")?,
        "<slang-cpp-prelude.h>",
    );
    Ok(output)
}
