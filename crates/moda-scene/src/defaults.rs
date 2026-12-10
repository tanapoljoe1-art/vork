//! Render-time defaults table as typed accessors over `RawNode`.
//!
//! Creation-time defaults (e.g. `strokeWidth`) differ from render-time defaults:
//! at render time an absent stroke field simply means "no stroke". Accessors here
//! implement the render-time defaults.

use crate::types::PlacementField;
use crate::types::RawNode;
use crate::value::Value;

impl RawNode {
    /// Node opacity (`opacity ?? 1.0`).
    pub fn opacity(&self) -> f64 {
        self.placement_number(PlacementField::Opacity).unwrap_or(1.0)
    }

    /// Whether the node is hidden (`hidden ?? false`).
    pub fn hidden(&self) -> bool {
        self.bool("hidden").unwrap_or(false)
    }

    /// Whether the node is locked (`locked ?? false`).
    pub fn locked(&self) -> bool {
        self.bool("locked").unwrap_or(false)
    }

    /// Rotation in degrees (`rotation ?? 0.0`).
    pub fn rotation(&self) -> f64 {
        self.placement_number(PlacementField::Rotation).unwrap_or(0.0)
    }

    /// Horizontal skew in degrees, clamped to `[-89, 89]` (0 when absent or not finite).
    pub fn skew_x(&self) -> f64 {
        match self.placement_number(PlacementField::SkewX) {
            Some(v) if v.is_finite() => v.clamp(-89.0, 89.0),
            _ => 0.0,
        }
    }

    /// Uniform scale (`scale`, defaulting absent or `0` to `1.0`).
    pub fn scale(&self) -> f64 {
        let s = self.placement_number(PlacementField::Scale).unwrap_or(1.0);
        if s == 0.0 {
            1.0 // 0 coerces to 1.0
        } else {
            s
        }
    }

    /// Group/axis scale (`scaleX`/`scaleY`, defaulting absent or `0` to `1.0`, or falling back to uniform `scale`).
    pub fn scale_xy(&self) -> (f64, f64) {
        if self.placement_field(PlacementField::ScaleX).is_some() || self.placement_field(PlacementField::ScaleY).is_some() {
            let sx = self.placement_number(PlacementField::ScaleX).unwrap_or(1.0);
            let sy = self.placement_number(PlacementField::ScaleY).unwrap_or(1.0);
            (
                if sx == 0.0 { 1.0 } else { sx },
                if sy == 0.0 { 1.0 } else { sy },
            )
        } else {
            let s = self.scale();
            (s, s)
        }
    }

    /// Corner radii `[tl, tr, br, bl]`: a scalar broadcasts to all four corners;
    /// array entries beyond the array length default to `0.0`.
    pub fn corner_radii(&self) -> [f64; 4] {
        match self.json_field("cornerRadius") {
            Some(Value::Number(n)) => {
                let r = n.as_f64().unwrap_or(0.0);
                [r, r, r, r]
            }
            Some(Value::Array(a)) => {
                let g = |i: usize| a.get(i).and_then(Value::as_f64).unwrap_or(0.0);
                [g(0), g(1), g(2), g(3)]
            }
            _ => [0.0; 4],
        }
    }

    /// The top stroke's alignment (`align ?? "center"`).
    pub fn stroke_align(&self) -> String {
        crate::paint::top_stroke(self)
            .and_then(|s| s.align)
            .unwrap_or_else(|| "center".to_string())
    }

    /// Path fill rule (`fillRule ?? "nonzero"`).
    pub fn fill_rule(&self) -> &str {
        self.str("fillRule").unwrap_or("nonzero")
    }

    /// Line routing mode (`routing ?? "straight"`).
    pub fn line_routing(&self) -> &str {
        self.str("routing").unwrap_or("straight")
    }

    /// Arrowhead `pointerLength` / `pointerWidth` render default (`10.0` when absent).
    pub fn pointer_length(&self) -> f64 {
        self.f64("pointerLength").unwrap_or(10.0)
    }
    pub fn pointer_width(&self) -> f64 {
        self.f64("pointerWidth").unwrap_or(10.0)
    }

    /// Shape text frame: `textPadding ?? default`, where the default is capped at
    /// `floor(min(width, height) * 0.15)` so a badge-sized shape keeps a usable text area.
    /// A flat 8 eats the whole inscribed rect of a 36px circle. The cap reaches 8 at ~54px,
    /// so larger shapes are unchanged, and an explicit `textPadding` is always used as given.
    ///
    /// Paths are exempt: they carry no width/height, and their text box comes from the
    /// centroid's distance to the nearest edge rather than from a bounding box.
    pub fn text_frame_padding(&self) -> f64 {
        const BASE: f64 = 8.0;
        if let Some(explicit) = self.f64("textPadding") {
            return explicit;
        }
        if self.node_type() == "path" {
            return BASE;
        }
        // Validate each dimension before taking the minimum: `f64::min` ignores NaN
        // (`NAN.min(10.0) == 10.0`), so folding first and checking after would let a
        // NaN dimension cap the padding instead of falling back to BASE.
        let w = self.f64("width").unwrap_or(0.0);
        let h = self.f64("height").unwrap_or(0.0);
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return BASE;
        }
        BASE.min((w.min(h) * 0.15).floor())
    }

    /// Frame horizontal text alignment (`textHorizontalAlign ?? "center"`).
    pub fn text_frame_h_align(&self) -> &str {
        self.str("textHorizontalAlign").unwrap_or("center")
    }

    /// Frame vertical text alignment (`textVerticalAlign ?? "middle"`).
    pub fn text_frame_v_align(&self) -> &str {
        self.str("textVerticalAlign").unwrap_or("middle")
    }

    /// Frame text resize mode (`textResizeMode ?? "no-resize"`).
    pub fn text_frame_resize_mode(&self) -> &str {
        self.str("textResizeMode").unwrap_or("no-resize")
    }

    /// Rich-text vertical alignment (`verticalAlign ?? "top"`).
    pub fn richtext_vertical_align(&self) -> &str {
        self.str("verticalAlign").unwrap_or("top")
    }

    /// Blend mode (`blendMode ?? "normal"`).
    pub fn blend_mode(&self) -> &str {
        self.str("blendMode").unwrap_or("normal")
    }

    /// Connector label position (`textPosition ?? 0.5`).
    pub fn connector_text_position(&self) -> f64 {
        self.f64("textPosition").unwrap_or(0.5)
    }

    /// Connector label padding (`textPadding ?? 4.0`).
    pub fn connector_text_padding(&self) -> f64 {
        self.f64("textPadding").unwrap_or(4.0)
    }

    // Drop / inner shadow param defaults (a missing `opacity` is 1, a missing
    // `spread` 0) live on the effect types: `effect::DropShadow::opacity`,
    // `effect::InnerShadow::opacity` / `spread`.

    /// The top stroke's `miterLimit` — absent ⇒ 4, clamped to 1–500.
    pub fn miter_limit(&self) -> f64 {
        crate::paint::top_stroke(self)
            .and_then(|s| s.miter_limit)
            .filter(|v| v.is_finite())
            .map_or(4.0, |v| v.clamp(1.0, 500.0))
    }

}

/// Page defaults.
pub mod page {
    /// Default spacing between pages in freeform/canvas layout.
    pub const PAGE_SPACING: f64 = 100.0;
    /// Spacing forced between pages when `layoutMode == "pages"`.
    pub const PAGES_LAYOUT_SPACING: f64 = 2500.0;
}

#[cfg(test)]
mod tests {
    use crate::types::RawNode;
    use crate::value::json;

    fn node(v: crate::value::Value) -> RawNode {
        RawNode::from_value(v).unwrap()
    }

    #[test]
    fn opacity_defaults_to_1() {
        // Default opacity is 1.0 when absent.
        assert_eq!(node(json!({"id":"a","type":"rectangle"})).opacity(), 1.0);
        assert_eq!(
            node(json!({"id":"a","type":"rectangle","opacity":0.25})).opacity(),
            0.25
        );
    }

    #[test]
    fn hidden_and_locked_default_false() {
        let n = node(json!({"id":"a","type":"rectangle"}));
        assert!(!n.hidden());
        assert!(!n.locked());
    }

    #[test]
    fn rotation_defaults_to_0_and_scale_to_1() {
        let n = node(json!({"id":"a","type":"rectangle"}));
        assert_eq!(n.rotation(), 0.0);
        assert_eq!(n.scale(), 1.0);
        // `scale: 0` coerces to 1.0.
        assert_eq!(
            node(json!({"id":"a","type":"rectangle","scale":0})).scale(),
            1.0
        );
    }

    #[test]
    fn group_scale_xy_defaults() {
        let n = node(json!({"id":"g","type":"group","scaleX":2.0}));
        assert_eq!(n.scale_xy(), (2.0, 1.0));
    }

    #[test]
    fn corner_radius_scalar_array_and_short_array() {
        // Short arrays read missing entries as 0.0.
        assert_eq!(
            node(json!({"id":"a","type":"rectangle"})).corner_radii(),
            [0.0; 4]
        );
        assert_eq!(
            node(json!({"id":"a","type":"rectangle","cornerRadius":5})).corner_radii(),
            [5.0, 5.0, 5.0, 5.0]
        );
        assert_eq!(
            node(json!({"id":"a","type":"rectangle","cornerRadius":[1,2]})).corner_radii(),
            [1.0, 2.0, 0.0, 0.0]
        );
    }

    #[test]
    fn stroke_align_defaults_to_center() {
        assert_eq!(
            node(json!({"id":"a","type":"rectangle"})).stroke_align(),
            "center"
        );
    }

    #[test]
    fn path_defaults() {
        let n = node(json!({"id":"p","type":"path","points":[]}));
        assert_eq!(n.fill_rule(), "nonzero");
        assert!(!n.path_closure().at(0));
    }

    #[test]
    fn line_defaults() {
        // Render defaults: routing "straight", pointerLength/Width 10.0.
        let n = node(json!({"id":"l","type":"line","points":[0,0,1,1]}));
        assert_eq!(n.line_routing(), "straight");
        assert_eq!(n.pointer_length(), 10.0);
        assert_eq!(n.pointer_width(), 10.0);
    }

    #[test]
    fn text_frame_defaults() {
        // Defaults: padding 8, h center, v middle, no-resize.
        let n = node(json!({"id":"a","type":"rectangle","textContent":"<p>x</p>"}));
        assert_eq!(n.text_frame_padding(), 8.0);
        assert_eq!(n.text_frame_h_align(), "center");
        assert_eq!(n.text_frame_v_align(), "middle");
        assert_eq!(n.text_frame_resize_mode(), "no-resize");
    }

    /// Default padding is capped at `floor(min(w, h) * 0.15)` so badge-sized shapes keep a
    /// usable text area.
    #[test]
    fn text_frame_padding_small_shape_cap() {
        let big = node(json!({"id":"a","type":"ellipse","width":100.0,"height":100.0}));
        assert_eq!(big.text_frame_padding(), 8.0);

        // 54px is the first size where floor(0.15 * side) reaches the flat 8.
        let at_cap = node(json!({"id":"b","type":"ellipse","width":54.0,"height":54.0}));
        assert_eq!(at_cap.text_frame_padding(), 8.0);
        let below_cap = node(json!({"id":"c","type":"ellipse","width":53.0,"height":53.0}));
        assert_eq!(below_cap.text_frame_padding(), 7.0);

        // 36px badge: 5, not 8 — the reported floor-to-8px-numeral case.
        let badge = node(json!({"id":"d","type":"ellipse","width":36.0,"height":36.0}));
        assert_eq!(badge.text_frame_padding(), 5.0);

        // The SHORTER side drives the cap.
        let wide = node(json!({"id":"e","type":"rectangle","width":400.0,"height":20.0}));
        assert_eq!(wide.text_frame_padding(), 3.0);

        // An explicit textPadding is never capped, and 0 stays 0.
        let explicit =
            node(json!({"id":"f","type":"ellipse","width":36.0,"height":36.0,"textPadding":8.0}));
        assert_eq!(explicit.text_frame_padding(), 8.0);
        let zero =
            node(json!({"id":"g","type":"ellipse","width":36.0,"height":36.0,"textPadding":0.0}));
        assert_eq!(zero.text_frame_padding(), 0.0);

        // Paths (no width/height) and degenerate sizes fall back to the flat default.
        let path = node(json!({"id":"h","type":"path","points":[{"x":0.0,"y":0.0}]}));
        assert_eq!(path.text_frame_padding(), 8.0);
        let zero_size = node(json!({"id":"i","type":"rectangle","width":0.0,"height":0.0}));
        assert_eq!(zero_size.text_frame_padding(), 8.0);

        // One non-positive or missing dimension is enough to fall back to the flat default.
        let one_bad = node(json!({"id":"j","type":"rectangle","width":40.0,"height":0.0}));
        assert_eq!(one_bad.text_frame_padding(), 8.0);
        let missing_height = node(json!({"id":"k","type":"rectangle","width":40.0}));
        assert_eq!(missing_height.text_frame_padding(), 8.0);
    }

    #[test]
    fn connector_text_defaults() {
        let n = node(json!({"id":"l","type":"line","points":[0,0,1,1],"textContent":"hi"}));
        assert_eq!(n.connector_text_position(), 0.5);
        assert_eq!(n.connector_text_padding(), 4.0);
    }

    #[test]
    fn richtext_vertical_align_defaults_top() {
        assert_eq!(
            node(json!({"id":"t","type":"richtext","htmlContent":"<p></p>"}))
                .richtext_vertical_align(),
            "top"
        );
    }

    #[test]
    fn blend_mode_defaults_normal() {
        assert_eq!(
            node(json!({"id":"a","type":"rectangle"})).blend_mode(),
            "normal"
        );
    }

}
