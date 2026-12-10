//! Forgiving CSS color parsing for the text pipeline:
//!
//!   `css_color_to_normalized_rgba` = `moda_color::css::parse_color_input` → normalized `[0, 1]`
//!
//! and the run-color quantization round-trip
//! (`normalize_run_color` → `rgba_normalized_array_to_css` → re-parse at draw).
//!
//! Notable parsing rules (implemented in `moda_color::css`, deliberately more forgiving
//! than the path-fill parser in `moda-scene/src/color.rs`, which rejects named colors):
//! - all 148 CSS Color Module 4 named colors parse here;
//! - `transparent` → rgba(0,0,0,0);
//! - rgb()/rgba() accepts integer rgb components only (regex `\d+`), alpha
//!   `[\d.]+`; out-of-range rejects;
//! - hex uses prefix parsing (`parseInt(s, 16)`): `"#1g2733"` parses r from
//!   `"1g"` → 1 (stops at the first non-hex char, empty prefix → None);
//! - bare hex without `#` is accepted when it matches `^[0-9a-f]{3|4|6|8}$`;
//! - hsl()/hsla() comma and modern space syntax, s/l clamped 0-100, hue
//!   wrapped mod 360;
//! - `css_color_to_normalized_rgba` rejects non-finite / out-of-[0,1] channels.

use moda_color::css::{hex_to_rgba, parse_color_input, parse_rgba_color};

/// Strict color parse used by gradient-stop parsing: hex or
/// integer-rgb()/rgba() only — named colors, `transparent`, bare hex, and
/// `hsl()` do not apply on this path.
pub fn strict_color_to_normalized_rgba(color: &str) -> Option<[f64; 4]> {
    if let Some((r, g, b, a)) = hex_to_rgba(color) {
        return Some([r / 255.0, g / 255.0, b / 255.0, a]);
    }
    if let Some((r, g, b, a)) = parse_rgba_color(color) {
        return Some([r / 255.0, g / 255.0, b / 255.0, a]);
    }
    None
}

/// Forgiving CSS color parse normalized to `[0, 1]` floats; returns `None` on
/// failure or out-of-range channels.
pub fn css_color_to_normalized_rgba(color: &str) -> Option<[f64; 4]> {
    let (r, g, b, a) = parse_color_input(color)?;
    let (r, g, b) = (r / 255.0, g / 255.0, b / 255.0);
    for v in [r, g, b, a] {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return None;
        }
    }
    Some([r, g, b, a])
}

/// Parse `color` (defaulting empty to `"#000"`) into normalized `[r, g, b, a]`,
/// falling back to opaque black `[0, 0, 0, 1]`.
pub fn normalize_run_color(color: &str) -> [f64; 4] {
    let input = if color.is_empty() { "#000" } else { color };
    match parse_color_input(input) {
        Some((r, g, b, a)) => [r / 255.0, g / 255.0, b / 255.0, a],
        None => [0.0, 0.0, 0.0, 1.0],
    }
}

/// Format normalized `[r, g, b, a]` as a CSS `rgba(...)` string: RGB channels
/// are quantized via `round(c * 255)` and alpha passes through. Used as
/// `InlineStyle.color` (group keys for decoration draws).
pub fn rgba_normalized_array_to_css(rgba: [f64; 4]) -> String {
    let r = (rgba[0] * 255.0).round();
    let g = (rgba[1] * 255.0).round();
    let b = (rgba[2] * 255.0).round();
    format!("rgba({}, {}, {}, {})", r, g, b, fmt_js_number(rgba[3]))
}

/// Shortest round-trip number formatting ("1" rather than "1.0").
fn fmt_js_number(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e21 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_forms() {
        assert_eq!(
            css_color_to_normalized_rgba("#1d2733").unwrap(),
            [29.0 / 255.0, 39.0 / 255.0, 51.0 / 255.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("#fff").unwrap(),
            [1.0, 1.0, 1.0, 1.0]
        );
        // 8-digit alpha
        let c = css_color_to_normalized_rgba("#ff000080").unwrap();
        assert!((c[3] - 128.0 / 255.0).abs() < 1e-12);
        // bare hex (parse_color_input adds '#')
        assert_eq!(
            css_color_to_normalized_rgba("ff0000").unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn named_and_transparent() {
        assert_eq!(
            css_color_to_normalized_rgba("black").unwrap(),
            [0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("RED").unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("  RebeccaPurple ").unwrap(),
            [102.0 / 255.0, 51.0 / 255.0, 153.0 / 255.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("transparent").unwrap(),
            [0.0, 0.0, 0.0, 0.0]
        );
        // Strict gradient-stop path rejects named colors, transparent and hsl().
        assert!(strict_color_to_normalized_rgba("red").is_none());
        assert!(strict_color_to_normalized_rgba("transparent").is_none());
        assert!(strict_color_to_normalized_rgba("hsl(0, 100%, 50%)").is_none());
    }

    #[test]
    fn rgba_forms() {
        assert_eq!(
            css_color_to_normalized_rgba("rgba(255, 0, 0, 0.5)").unwrap(),
            [1.0, 0.0, 0.0, 0.5]
        );
        assert_eq!(
            css_color_to_normalized_rgba("rgb(0,128,255)").unwrap(),
            [0.0, 128.0 / 255.0, 1.0, 1.0]
        );
        // prefix float alpha accepts in-range prefix, rejects out-of-range prefix
        assert_eq!(
            css_color_to_normalized_rgba("rgba(10, 20, 30, 0.2.3)").unwrap(),
            [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 0.2]
        );
        assert!(css_color_to_normalized_rgba("rgba(10, 20, 30, 1.2.3)").is_none());
        // float rgb components rejected (regex \d+)
        assert!(css_color_to_normalized_rgba("rgb(1.5, 0, 0)").is_none());
        // out-of-range rgb and alpha rejected
        assert!(css_color_to_normalized_rgba("rgb(300, 0, 0)").is_none());
        assert!(css_color_to_normalized_rgba("rgb(256, 0, 0)").is_none());
        assert!(css_color_to_normalized_rgba("rgba(0, 0, 0, 1.5)").is_none());
        assert!(css_color_to_normalized_rgba("rgb(-1, 0, 0)").is_none());
        // uppercase prefix rejected
        assert!(css_color_to_normalized_rgba("RGB(255, 0, 0)").is_none());
    }

    #[test]
    fn parse_int_prefix_quirk() {
        // Prefix hex parsing stops at the first non-hex char ("1g" → 1).
        assert_eq!(
            css_color_to_normalized_rgba("#1g2733").unwrap(),
            [1.0 / 255.0, 39.0 / 255.0, 51.0 / 255.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("1g2733").unwrap(),
            [1.0 / 255.0, 39.0 / 255.0, 51.0 / 255.0, 1.0]
        );
        // Leading non-hex digit has an empty hex prefix -> None.
        assert!(css_color_to_normalized_rgba("#g12733").is_none());
        assert!(css_color_to_normalized_rgba("##ff000").is_none());
    }

    #[test]
    fn quantization_round_trip() {
        // run color: raw css → normalize_run_color → rgba_normalized_array_to_css →
        // css_color_to_normalized_rgba (the draw-time chain).
        let n = normalize_run_color("#1d2733");
        let css = rgba_normalized_array_to_css(n);
        assert_eq!(css, "rgba(29, 39, 51, 1)");
        assert_eq!(
            css_color_to_normalized_rgba(&css).unwrap(),
            [29.0 / 255.0, 39.0 / 255.0, 51.0 / 255.0, 1.0]
        );
        // unparsable and out-of-range rgb fall back to opaque black [0,0,0,1]
        assert_eq!(normalize_run_color("nonsense"), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(normalize_run_color("rgb(300, 0, 0)"), [0.0, 0.0, 0.0, 1.0]);
        // empty defaults to black
        assert_eq!(normalize_run_color(""), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn hsl_forms() {
        assert_eq!(
            css_color_to_normalized_rgba("hsl(0, 100%, 50%)").unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("hsl(360, 100%, 50%)").unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("hsl(-120, 100%, 50%)").unwrap(),
            [0.0, 0.0, 1.0, 1.0]
        );
        assert_eq!(
            css_color_to_normalized_rgba("hsl(480deg, 100%, 50%)").unwrap(),
            [0.0, 1.0, 0.0, 1.0]
        );
        let c = css_color_to_normalized_rgba("hsl(120 100% 50% / 50%)").unwrap();
        assert_eq!(c[1], 1.0);
        assert_eq!(c[3], 0.5);
    }
}
