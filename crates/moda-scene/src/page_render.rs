//! Page-quad solid fill resolution.
//!
//! Determines the solid background color drawn on a page quad beneath any
//! page background fill layers.

use crate::types::RawPage;

/// Default page background color.
pub const PAGE_DEFAULT_BACKGROUND: &str = "#ffffff";

/// Resolve a page quad's solid fill color.
///
/// The top visible background layer decides: an opaque solid uses its color
/// string, while a multi-layer stack whose top layer does not fully cover the
/// layers below (or a gradient/image fill, which draws on the page background
/// rectangle above the quad) falls back to [`PAGE_DEFAULT_BACKGROUND`]. A page
/// with no visible background layer returns the empty string so the renderer
/// skips drawing the quad.
/// A colour string that may carry alpha (`#rgba`, `#rrggbbaa`, `rgba()`, `hsla()`, `transparent`).
fn may_be_translucent(color: &str) -> bool {
    let c = color.trim().to_ascii_lowercase();
    let hex = c.strip_prefix('#').map(str::len);
    matches!(hex, Some(4 | 8)) || c.starts_with("rgba") || c.starts_with("hsla") || c == "transparent"
}

pub fn page_render_fill(page: &RawPage) -> String {
    let Some(fill) = crate::paint::top_page_fill(page) else {
        return String::new();
    };
    // A stack of background layers (E3.1 P6) draws on the page's background
    // rectangle, over the default: unless its top layer is an opaque solid
    // (which hides the rest), the quad must not show the top layer under the
    // layers below it.
    let visible = crate::paint::page_fills(page)
        .iter()
        .filter(|f| crate::paint::shown(f.visible, f.opacity))
        .count();
    let top_covers = fill.opacity.unwrap_or(1.0) >= 1.0
        && fill.blend_mode.as_deref().is_none_or(|m| m == "normal")
        && crate::paint::solid_color(&fill.paint).is_some_and(|c| !may_be_translucent(c));
    if visible > 1 && !top_covers {
        return PAGE_DEFAULT_BACKGROUND.to_string();
    }
    match &fill.paint {
        crate::paint::Paint::Solid(s) => s
            .color
            .as_str()
            .map_or_else(|| PAGE_DEFAULT_BACKGROUND.to_string(), str::to_string),

        _ => PAGE_DEFAULT_BACKGROUND.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{json, Value};

    fn page(v: Value) -> RawPage {
        RawPage(v.as_object().unwrap().clone())
    }

    /// A page whose background is the one `paint`.
    fn page_with(paint: Value) -> RawPage {
        page(json!({"id": "p", "fills": [{"id": "fill-0", "paint": paint}]}))
    }

    #[test]
    fn a_background_stack_draws_over_the_default() {
        let p = page(json!({"id": "p", "fills": [
            {"id": "a", "paint": {"type": "solid", "color": "#0b0c10"}},
            {"id": "b", "paint": {"type": "solid", "color": "rgba(255,0,0,0.5)"}}]}));
        assert_eq!(page_render_fill(&p), PAGE_DEFAULT_BACKGROUND);
    }

    #[test]
    fn solid_background_uses_its_color() {
        let p = page_with(json!({"type": "solid", "color": "#0b0c10"}));
        assert_eq!(page_render_fill(&p), "#0b0c10");
    }

    #[test]
    fn solid_non_string_color_is_white() {
        // Non-string color (e.g. an unresolved variable reference) falls back to white.
        let p = page_with(json!({"type": "solid", "color": {"type": "variable", "variableId": "v1"}}));
        assert_eq!(page_render_fill(&p), "#ffffff");
    }

    #[test]
    fn the_top_visible_layer_decides() {
        let p = page(json!({"id": "p", "fills": [
            {"id": "fill-0", "paint": {"type": "solid", "color": "#111111"}},
            {"id": "fill-1", "paint": {"type": "solid", "color": "#222222"}},
            {"id": "fill-2", "visible": false, "paint": {"type": "solid", "color": "#333333"}}
        ]}));
        assert_eq!(page_render_fill(&p), "#222222");
    }

    #[test]
    fn gradient_and_image_backgrounds_are_white() {
        let stops = json!([{"offset": 0.0, "color": "#0b0c10"}, {"offset": 1.0, "color": "#ffffff"}]);
        for paint in [
            json!({"type": "linear", "start": {"x": 0.0, "y": 50.0}, "end": {"x": 100.0, "y": 50.0}, "stops": stops}),
            json!({"type": "radial", "center": {"x": 50.0, "y": 50.0}, "radiusX": 50.0, "radiusY": 50.0, "rotation": 0.0, "stops": stops}),
            json!({"type": "conic", "center": {"x": 50.0, "y": 50.0}, "angle": 0.0, "stops": stops}),
            json!({"type": "image", "src": "a.png", "placement": {}}),
        ] {
            assert_eq!(page_render_fill(&page_with(paint.clone())), "#ffffff", "paint {paint}");
        }
    }

    #[test]
    fn no_background_has_no_quad() {
        // An empty string causes the renderer to skip the page quad. A page
        // with no visible background layer (`fills: []` or all layers hidden)
        // has no quad.
        assert_eq!(page_render_fill(&page(json!({"id": "p", "fills": []}))), "");
        let hidden = page(json!({"id": "p", "fills": [
            {"id": "fill-0", "visible": false, "paint": {"type": "solid", "color": "#123456"}}
        ]}));
        assert_eq!(page_render_fill(&hidden), "");
    }

    #[test]
    fn empty_string_color_passes_through() {
        // The rule returns an empty solid colour verbatim (the engine skips it).
        let p = page_with(json!({"type": "solid", "color": ""}));
        assert_eq!(page_render_fill(&p), "");
    }
}
