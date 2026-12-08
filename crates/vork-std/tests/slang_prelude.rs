#[path = "../slang_prelude.rs"]
mod slang_prelude;

#[test]
fn resolves_only_the_prelude_after_a_generated_banner() {
    let template = "// generated C++\r\n// #include \"slang-cpp-prelude.h\"\r\n#include \"other-slang-cpp-prelude.h\"\r\n  # include HEADER // runtime\r\nint value;";
    for header in [
        r#""/build/include/slang-cpp-prelude.h""#,
        r#""C:\build\slang-cpp-prelude.h""#,
        r#""slang-cpp-prelude.h""#,
    ] {
        assert_eq!(
            slang_prelude::resolve(&template.replace("HEADER", header)).unwrap(),
            template.replace("HEADER", "<slang-cpp-prelude.h>")
        );
    }
}

#[test]
fn requires_one_quoted_prelude_include() {
    let include = "#include \"slang-cpp-prelude.h\"";
    assert!(slang_prelude::resolve("// slang-cpp-prelude.h").is_err());
    assert!(slang_prelude::resolve(&format!("{include}\n{include}")).is_err());
}
