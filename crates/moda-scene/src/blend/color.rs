//! Colour parsing and formatting for blends and the v3 `color` channel.
//!
//! Forgiving CSS color parsing lives in `moda_color::css` (shared with `moda-text`).

pub use moda_color::css::named_color;

/// RGBA color with 0-255 channels and 0-1 alpha.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rgba255 {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

/// Round half toward +infinity.
pub(crate) fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// Format a number with shortest-round-trip precision, emitting whole numbers without decimals.
fn fmt_js(x: f64) -> String {
    if x == x.floor() && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

/// Parse a color string into `Rgba255`, or `None` if empty or invalid.
pub(crate) fn parse_rgba_string(input: Option<&str>) -> Option<Rgba255> {
    let (r, g, b, a) = moda_color::css::parse_color_input(input?)?;
    Some(Rgba255 { r, g, b, a })
}

/// Format an `Rgba255` color as a CSS `rgba(r, g, b, a)` string.
pub(crate) fn rgba_to_css(c: Rgba255) -> String {
    format!(
        "rgba({}, {}, {}, {})",
        fmt_js(js_round(c.r)),
        fmt_js(js_round(c.g)),
        fmt_js(js_round(c.b)),
        fmt_js(c.a)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::paint_lerp::lerp_paint;
    use crate::paint::{Paint, SolidPaint};
    use crate::value::json;

    #[test]
    fn named_colors_and_transparent() {
        assert_eq!(
            parse_rgba_string(Some("rebeccapurple")),
            Some(Rgba255 {
                r: 102.0,
                g: 51.0,
                b: 153.0,
                a: 1.0,
            })
        );
        assert_eq!(
            parse_rgba_string(Some("  RED ")),
            Some(Rgba255 {
                r: 255.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            })
        );
        assert_eq!(
            parse_rgba_string(Some("transparent")),
            Some(Rgba255 {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            })
        );
        assert_eq!(named_color("coral"), Some("#ff7f50"));
        assert_eq!(parse_rgba_string(None), None);
        assert_eq!(parse_rgba_string(Some("")), None);
    }

    #[test]
    fn malformed_hex_prefixes_preserve_forgiving_semantics() {
        assert_eq!(
            parse_rgba_string(Some("#1g2733")),
            Some(Rgba255 {
                r: 1.0,
                g: 39.0,
                b: 51.0,
                a: 1.0,
            })
        );
        assert_eq!(
            parse_rgba_string(Some("1g2733")),
            Some(Rgba255 {
                r: 1.0,
                g: 39.0,
                b: 51.0,
                a: 1.0,
            })
        );
        assert_eq!(parse_rgba_string(Some("#g12733")), None);
        assert_eq!(parse_rgba_string(Some("##ff000")), None);
    }

    #[test]
    fn out_of_range_and_malformed_rgb_rejected() {
        assert_eq!(
            parse_rgba_string(Some("rgba(10, 20, 30, 0.2.3)")),
            Some(Rgba255 {
                r: 10.0,
                g: 20.0,
                b: 30.0,
                a: 0.2,
            })
        );
        assert_eq!(parse_rgba_string(Some("rgba(10, 20, 30, 1.2.3)")), None);
        assert_eq!(parse_rgba_string(Some("rgb(256, 0, 0)")), None);
        assert_eq!(parse_rgba_string(Some("rgb(300, 0, 0)")), None);
        assert_eq!(parse_rgba_string(Some("rgba(0, 0, 0, 1.5)")), None);
        assert_eq!(parse_rgba_string(Some("rgb(-1, 0, 0)")), None);
        assert_eq!(parse_rgba_string(Some("rgb(1.5, 0, 0)")), None);
        assert_eq!(parse_rgba_string(Some("RGB(255, 0, 0)")), None);
    }

    #[test]
    fn wrapped_hsl_hues_and_blend_interpolation() {
        assert_eq!(
            parse_rgba_string(Some("hsl(360, 100%, 50%)")),
            Some(Rgba255 {
                r: 255.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            })
        );
        assert_eq!(
            parse_rgba_string(Some("hsl(-120, 100%, 50%)")),
            Some(Rgba255 {
                r: 0.0,
                g: 0.0,
                b: 255.0,
                a: 1.0,
            })
        );
        assert_eq!(
            parse_rgba_string(Some("hsl(480deg 100% 50% / 50%)")),
            Some(Rgba255 {
                r: 0.0,
                g: 255.0,
                b: 0.0,
                a: 0.5,
            })
        );

        // Blend interpolation stays in moda-scene and honors the shared parser.
        let red_hsl = Paint::Solid(SolidPaint::new(json!("hsl(720, 100%, 50%)")));
        let blue_named = Paint::Solid(SolidPaint::new(json!("blue")));
        let mid = lerp_paint(&red_hsl, &blue_named, 0.5);
        assert_eq!(mid, Paint::Solid(SolidPaint::new(json!("rgba(128, 0, 128, 1)"))));

        // Malformed hex prefix interpolates; out-of-range rgb falls back to the nearer side.
        let prefixed = Paint::Solid(SolidPaint::new(json!("#1g2733")));
        let white = Paint::Solid(SolidPaint::new(json!("#ffffff")));
        let mid_hex = lerp_paint(&prefixed, &white, 0.5);
        assert_eq!(
            mid_hex,
            Paint::Solid(SolidPaint::new(json!("rgba(128, 147, 153, 1)")))
        );

        let invalid = Paint::Solid(SolidPaint::new(json!("rgb(300, 0, 0)")));
        assert_eq!(lerp_paint(&invalid, &blue_named, 0.25), invalid);
        assert_eq!(lerp_paint(&invalid, &blue_named, 0.75), blue_named);
    }
}
