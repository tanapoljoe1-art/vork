//! Known-field tables per node type for permissive-serde spillover detection.
//!
//! A field on a node that is not in its type's table is reported as the
//! manifest axis `unknown:node-field` with status `unknown`. There are no
//! load-time migrations, so retired field names are not listed: a document
//! still carrying one reports it as unknown.

/// Common node properties shared across all node types, plus transient render-time fields.
const BASE: &[&str] = &[
    "id",
    "type",
    "locked",
    "hidden",
    "opacity",
    // Node-level normalized pivot in [0,1] (`pivotX`/`pivotY`) — the
    // rotation/scale origin. Omitting them here would report unknown fields
    // on docs that set a node pivot.
    "pivotX",
    "pivotY",
    // The node's shear in degrees (`skewX`, BaseNodeProperties): `T · R · Shear · S`, read by
    // `Scene::accumulated_affine` (transform::from_trsk), so every lane draws it.
    "skewX",
    // Saved export rows (`exportSettings`, BaseNodeProperties) — the Details panel's
    // Export section. Editor-only: what to export, never how the node renders.
    "exportSettings",
    // Component property bindings of a main's layer (`propertyRefs`, design-systems.md §6.2). The editor applies
    // property values into an instance's stored layers, so nothing here reads it.
    "propertyRefs",
    // Figma's "Ignore auto layout" (`layoutPositioning: 'absolute'`, BaseNodeProperties, E2.3).
    // Auto layout is resolved in the editor and baked into each child's x/y before a doc
    // reaches us, so nothing here reads it; an absolute child simply renders at its own x/y.
    "layoutPositioning",
    // Auto-layout sizing (`widthMode` / `heightMode`, BaseNodeProperties since E2.2): a leaf
    // shape can Fill its auto-layout parent. Resolved in the editor and baked into width/height
    // before a doc reaches us, like layoutPositioning, so nothing here reads it.
    "widthMode",
    "heightMode",
    // Figma's min / max width and height (`minWidth` … `maxHeight`, BaseNodeProperties): limits the
    // editor's auto layout clamps sizes to. Baked into width/height before a doc reaches us.
    "minWidth",
    "maxWidth",
    "minHeight",
    "maxHeight",
    // A child's cell, spans and cell alignment in a Grid auto-layout frame (`gridColumn` … `gridAlignY`,
    // BaseNodeProperties). The editor's grid layout bakes them into x/y and width/height.
    "gridColumn",
    "gridRow",
    "gridColumnSpan",
    "gridRowSpan",
    "gridAlignX",
    "gridAlignY",
    // Figma's constraints (`constraints: { horizontal, vertical }`, BaseNodeProperties, E2.7): how
    // a frame's child follows the frame when it is resized. Applied in the editor at resize time
    // and baked into x/y/size, so nothing here reads it.
    "constraints",
    // Clip to the layer below (`clipToBelow`, BaseNodeProperties; Photoshop's clipping mask): the engine draws the
    // layer only where its base (`Scene::clip_below_base`) has alpha, the base still visible.
    "clipToBelow",
    // The overprint mode (`overprintMode`, BaseNodeProperties; PDF OPM) of the layer's overprinting fills and
    // strokes: written by the CMYK PDF export, nothing here draws it.
    "overprintMode",
    // Figma's mask types (E7.18): how a group's clip-mask node masks (alpha /
    // vector / luminance). Read by the engine's mask coverage (effects/mask.rs).
    "maskType",
    "maskInvert",
    "maskFeather",
    "bindings",
    // Styles (design-systems.md §5): slot → style id. The styled fields keep the
    // style's values, which are what renders here.
    "styleRefs",
    "metadata",
    "name",
    // Duplicated/pasted node's reference to its source node id. Bookkeeping
    // metadata written when duplicating or pasting to offset copies relative to
    // their original; the renderer never reads it.
    "originalId",
    "_pageClipBoundsOverride",
    "_pageOrigin",
    "_maskContext",
    "_transformSourceId",
    // Natural (intrinsic) dimensions of a pattern-image fill's source image,
    // stashed as UX metadata; the renderer never reads it (render-affecting
    // fields live on the image paint's `src` and `placement.naturalSize` in
    // `fills`).
    //
    // NOTE (why not a blanket "ignore any `_`-prefixed field" rule): the four
    // underscore fields above are declared schema fields AND render-affecting —
    // the engine reads them (e.g. `_transformSourceId` in `scene.rs`
    // `paint_transform_id`; `_pageOrigin` / `_pageClipBoundsOverride` in
    // `frame.rs`). So the `_` prefix is not a reliable non-render-affecting
    // signal; recognize benign internal fields one at a time.
    "_patternImageInfo",
    // Illustrator's Text Wrap: area and box text below this layer flow around its outline
    // (`moda_engine::text_area`).
    "wrapsText",
    // A layer's 2.5D transform (`transform3d`): a plain 2D render ignores it.
    "transform3d",
    // A 3D layer (`model3d`): a plain 2D render draws the layer as it is.
    "model3d",
    // A reference layer (`reference`): editor-only metadata; does not affect rendering.
    "reference",
    // A reference image (`exportExcluded`): callers may strip it before export,
    // while direct renders draw it like any layer.
    "exportExcluded",
    "genKey",
    "genHash",
];

/// The fill stack (`fills`, E3.1 paint stacks; `paint.rs`).
const FILL: &[&str] = &["fills"];

/// The stroke stack (`strokes`): each stroke carries its own width, caps,
/// joins, dashes and arrowheads.
const STROKE: &[&str] = &["strokes"];

/// Illustrator's Appearance order (E8.2, `crate::appearance`): the fill and stroke ids (and a group's
/// `contents`) bottom to top.
const APPEARANCE: &[&str] = &["appearanceOrder"];

/// After-Effects-style stroke trim properties. Scalar fractions of arc length;
/// absent = identity. Carried by strokeable geometric shapes and lines (not
/// container/table/richtext).
const TRIM_PATH: &[&str] = &[
    "trimPathStart",
    "trimPathEnd",
    "trimPathOffset",
    "trimPathMode",
    "trimPathBy",
];

/// Text-in-shape frame properties.
const TEXT_FRAME: &[&str] = &[
    "textContent",
    "textPadding",
    "textHorizontalAlign",
    "textVerticalAlign",
    "textResizeMode",
];

/// AABB geometry shared by most shapes.
const GEOM: &[&str] = &[
    "x",
    "y",
    "width",
    "height",
    "rotation",
    "scale",
    "aspectRatio",
];

/// Unified effect list (drop / inner shadows, blurs, backdrops, shaders, text
/// effects; see `crate::effect`).
const EFFECTS: &[&str] = &["effects"];

// `cornerSmoothing`: Figma's squircle corners (0–1), drawn through
// `corner_smoothing::smoothed_rect_path`.
// `cornerStyle`: live corners (round / inverted / chamfer), drawn through the outline
// (`round_path_corners_with`) instead of the SDF.
const RECTANGLE_ONLY: &[&str] = &["cornerRadius", "cornerSmoothing", "cornerStyle", "blendMode"];

// Canonical planar distortion on distort-capable box types (rendered by
// `moda-engine` `paint::node_distort`).
const DISTORT: &[&str] = &["distort"];

const CONTAINER_ONLY: &[&str] = &[
    // The layer blend mode (Figma's Layer row): the layer's drawn result blends as one layer.
    "blendMode",
    "children",
    "clipContent",
    "cornerRadius",
    "cornerSmoothing",
    "flexLayout",
    // Figma's layout grids (`layoutGrids`): an editor overlay and snapping / constraint aid,
    // never drawn by the renderer (grids don't export).
    "layoutGrids",
    // Ruler guides of a top-level frame (`guides`): an editor overlay and
    // snapping aid, never drawn by the renderer.
    "guides",
    // A top-level frame's print bleed (`bleed`): drawn as an editor guide; a print
    // PDF export grows the page by it before rendering, so the renderer never reads it.
    "bleed",
    // Components: a main component's `component` and an instance's `instance` (source and
    // overrides). An instance's layers are stored as ordinary child nodes, so nothing here
    // reads either: an instance renders as the frame it is.
    "component",
    "instance",
    // A component set (variants): the frame holding the variants and their shared
    // properties. Editor-only; the set renders as the frame it is.
    "componentSet",
    // Optional frame motion graph (`graph`); ignored by static 2D rendering.
    "graph",
    // Optional 2D rig (`rig`: bones, parts, slots, poses); ignored by static 2D rendering.
    "rig",
];

/// Section node: box, children, fill and stroke; no rotation, scale or effects.
/// `contentsHidden` skips its children in the z-order.
const SECTION_ONLY: &[&str] = &[
    "x",
    "y",
    "width",
    "height",
    "children",
    "contentsHidden",
];

const ELLIPSE_ONLY: &[&str] = &[
    "startAngle",
    "sweepAngle",
    "innerRadiusRatio",
    "blendMode",
];

const LINE_ONLY: &[&str] = &[
    // The layer blend mode (Figma's Layer row): the layer's drawn result blends as one layer.
    "blendMode",
    "points",
    "routing",
    "waypoints",
    "cornerRadius",
    "autoRoute",
    "pointerLength",
    "pointerWidth",
    // Arrowheads live on the stroke (`strokes[].startArrow` / `endArrow`, E3.1).
    "startAnchor",
    "endAnchor",
    // Connector label properties
    "textContent",
    "textPosition",
    "textOffsetX",
    "textOffsetY",
    "textPadding",
    "textAlign",
    "textRotation",
    "textBackground",
    "textBackgroundColor",
];

const PATH_ONLY: &[&str] = &[
    "points",
    "fillRule",
    "closed",
    "blendMode",
    // Editable uniform corner rounding, applied to `points` at the
    // single derive point (`moda_engine::tess::path_cmds_for_node`).
    "cornerRadius",
    // Live corners: the path-wide style (round / inverted / chamfer); a point's own
    // `cornerStyle` / `cornerRadius` override it (`round_path_corners_with`).
    "cornerStyle",
    // Figma's vector network (E7.9): authoritative geometry when present;
    // `points` / `closed` / `fillRule` are derived from it. Drawn natively by
    // `moda_engine::tess::network` (fills per region, strokes per segment).
];

const STAR_ONLY: &[&str] = &["numPoints", "innerRadiusRatio", "cornerRadius", "blendMode"];

const POLYGON_ONLY: &[&str] = &["sides", "cornerRadius", "blendMode"];

const GROUP_ONLY: &[&str] = &[
    "x",
    "y",
    "rotation",
    "scaleX",
    "scaleY",
    "children",
    "clipMaskNodeId",
    "clipMode",
    "clipInherit",
    // The group's blend mode (#855): its subtree flattens, then blends over the backdrop.
    "blendMode",
    // Layer filters on the group (#1177): a layer blur blurs its whole content as one layer.
    "effects",
    // Envelope distort (`envelope`, E8.17): a warp preset, mesh or top-object outline that bends the group's
    // content, resolved by `envelope.rs` into transients drawn in place of the children.
    // Repeat objects (`repeat`, Object ▸ Repeat): radial, grid or mirror copies of the group's children, resolved
    // by `repeat.rs` into transients drawn in place of the children.
    // A live Image Trace object's state (`imageTrace`, E8.15): options, stats and the id of the
    // hidden source child. Editor-only: the group renders as its children (paths shown, the
    // source image hidden), so nothing here reads it.
    "imageTrace",
    // A flipbook drawing's exposure in timeline frames (`hold`), read through its flipbook.

];

/// Boolean node: a group-like transform, its children, the operation, and
/// the node's own paint and effects (the EFFECTS / FILL / STROKE tables).
const BOOLEAN_ONLY: &[&str] = &[
    "x",
    "y",
    "rotation",
    "scaleX",
    "scaleY",
    "children",
    "booleanOperation",
    "blendMode",
];

const RICHTEXT_ONLY: &[&str] = &[
    // The layer blend mode (Figma's Layer row): the layer's drawn result blends as one layer.
    "blendMode",
    // Per-glyph kinetic-typography deltas (KineticText). Meant to be
    // TRANSIENT (per-frame animation output, not persisted), but it IS a
    // RichTextNode schema field and the native vector text lane renders it
    // (`build_richtext_item` routes non-empty `unitTransforms` to the vector arm),
    // so a doc that carries it must not spill as `unknown:node-field`.
    "unitTransforms",
    "htmlContent",
    // The glyph colour override (E3.1 paint stacks; absent = the run colours).
    "textFills",
    "paragraphSpacing",
    "maxLines",
    // E6.3 "Truncate text" ('ending'); with maxLines and the box height it
    // hides overflowing lines behind an ellipsis (moda-text `truncation`).
    "textTruncation",
    // F7.2 type on a path: the text runs along this path (moda-text `text_path`).
    "textPath",
    // E8.14 area type: the outline and Area Type Options the text fits (moda-text `area`), and the
    // thread frame this one continues (`moda_engine::text_area`).
    "area",
    "threadPrev",
    "verticalAlign",
    "resizeMode",
    // Opt-in AABB clip of the text render to the node's own box, set by
    // table expansion on cell content nodes so overflowing cell text can't paint
    // over its neighbours. KNOWN schema, HONOURED natively — the frame.rs richtext
    // arm intersects the effective clip rect with the node AABB — so a doc that
    // carries it must not spill as `unknown:node-field` (which would leave the
    // native engine silently ignoring the clip and diverging from the browser).
    "clipTextToBounds",
];

const BLEND_ONLY: &[&str] = &[
    "sourceIds",
    "spineId",
    "spacing",
    "steps",
    "distance",
    "orientation",
    "easeIn",
    "easeOut",
    "reverseStack",
    // Applied to every step (`blend::expand_blend_node`).
    "blendMode",
];

fn contains(groups: &[&[&str]], key: &str) -> bool {
    groups.iter().any(|g| g.contains(&key))
}

/// True when `key` is a known field for node type `node_type`.
/// Unknown node types accept nothing (the type itself is already the signal).
pub fn is_known_field(node_type: &str, key: &str) -> bool {
    let groups: &[&[&str]] = match node_type {
        "rectangle" => &[
            BASE,
            APPEARANCE,
            GEOM,
            EFFECTS,
            FILL,
            STROKE,
            TRIM_PATH,
            TEXT_FRAME,
            DISTORT,
            RECTANGLE_ONLY,
        ],
        "container" => &[
            BASE,
            APPEARANCE,
            GEOM,
            EFFECTS,
            FILL,
            STROKE,
            CONTAINER_ONLY,
        ],
        "section" => &[BASE, FILL, STROKE, SECTION_ONLY],
        "ellipse" => &[
            BASE,
            APPEARANCE,
            GEOM,
            EFFECTS,
            FILL,
            STROKE,
            TRIM_PATH,
            TEXT_FRAME,
            DISTORT,
            ELLIPSE_ONLY,
        ],
        "line" => &[
            BASE,
            APPEARANCE,
            EFFECTS,
            STROKE,
            TRIM_PATH,
            LINE_ONLY,
        ],
        "path" => &[
            BASE,
            APPEARANCE,
            GEOM,
            EFFECTS,
            FILL,
            STROKE,
            TRIM_PATH,
            TEXT_FRAME,
            PATH_ONLY,
        ],
        "star" => &[
            BASE, GEOM, EFFECTS, FILL, STROKE, TRIM_PATH, TEXT_FRAME,
            DISTORT, STAR_ONLY, APPEARANCE,
        ],
        "polygon" => &[
            BASE,
            APPEARANCE,
            GEOM,
            EFFECTS,
            FILL,
            STROKE,
            TRIM_PATH,
            TEXT_FRAME,
            DISTORT,
            POLYGON_ONLY,
        ],
        // Appearance on groups (E8.2): fills and strokes painted on the merged outline of the contents.
        "group" => &[BASE, GROUP_ONLY, FILL, STROKE, APPEARANCE],
        // A boolean draws as its result path, whose paint stack follows the order like any path's.
        "boolean" => &[
            BASE,
            APPEARANCE,
            EFFECTS,
            FILL,
            STROKE,
            BOOLEAN_ONLY,
        ],
        "richtext" => &[BASE, GEOM, EFFECTS, STROKE, FILL, DISTORT, RICHTEXT_ONLY],
        "blend" => &[BASE, BLEND_ONLY],
        _ => return false,
    };
    contains(groups, key)
}

/// Unknown (spillover) fields on a node — feeds `unknown:node-field`.
pub fn unknown_fields(node: &crate::types::RawNode) -> Vec<String> {
    let t = node.node_type();
    node.fields()
        .iter()
        // A `null` value means the field is absent/unset, not schema drift.
        // Serializers that emit unset optionals as `null` carry e.g. `distort: null`;
        // a null carries no renderable data, so it must not spill as `unknown:node-field`.
        // Non-null unknown values still spill.
        .filter(|(k, v)| !v.is_null() && !is_known_field(t, k))
        .map(|(k, _)| k.to_string())
        .collect()
}

/// Known top-level keys of the `canvas_data` envelope.
///
/// Includes core scene fields alongside benign document metadata keys
/// (`kind`, `documentType`, `schemaVersion`, `width`, `height`, `name`,
/// `metadata`) that round-trip through document serialization without
/// affecting rendering.
pub const ENVELOPE_KEYS: &[&str] = &[
    "nodes",
    "pages",
    "category",
    "authoringModel",
    "styles",
    "animations",
    "activeTemplatePackageIds",
    "config",
    "canvasRootNodeIds",
    // Multi-canvas document pages: the scene draws one of them
    // (`activeCanvasId`, else the first) as its canvas root.
    "canvases",
    "activeCanvasId",
    "layoutMode",
    "gridColumns",
    "stateVersion",
    // Benign document metadata from the collab projection (see doc above):
    // `META_KEYS` classification/version/legacy-dims + the round-tripped `name`.
    "kind",
    "documentType",
    "schemaVersion",
    "width",
    "height",
    "name",
    // Arbitrary document-metadata blob. The PPTX import writes it at the top
    // level (`canvas_data["metadata"] = canvas_doc.metadata`,
    // pptx_import_service.py) and the collab projection round-trips it through
    // its `meta` catchall (it is not one of the enumerated `META_KEYS`). The
    // assess walker never reads it, so it is benign; recognizing it stops a
    // residual false-decline measured on live prod traffic.
    "metadata",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RawNode;
    use crate::value::json;

    #[test]
    fn envelope_keys_include_collab_projected_metadata() {
        // The collab projection spreads the `meta` Y.Map to the top level; these
        // benign metadata keys must not spill as `unknown:envelope-field`.
        for k in [
            "kind",
            "documentType",
            "schemaVersion",
            "width",
            "height",
            "name",
            // Arbitrary document-metadata blob round-tripped through the
            // projection's `meta` catchall (PPTX import writes it).
            "metadata",
        ] {
            assert!(
                ENVELOPE_KEYS.contains(&k),
                "envelope key `{k}` must be recognized"
            );
        }
    }

    #[test]
    fn layout_positioning_is_known_on_every_node_type() {
        // Any node can be a child of an auto-layout container, so the E2.3 absolute-position
        // flag must never send a page to the fallback renderer.
        for t in [
            "rectangle", "container", "section", "ellipse", "line", "path", "star", "polygon", "group",
            "richtext", "blend",
        ] {
            assert!(
                is_known_field(t, "layoutPositioning"),
                "layoutPositioning must be known on {t}"
            );
            // E2.2: any auto-layout child can carry a sizing mode (Fill), not just containers.
            assert!(
                is_known_field(t, "widthMode"),
                "widthMode must be known on {t}"
            );
            assert!(
                is_known_field(t, "heightMode"),
                "heightMode must be known on {t}"
            );
            // E2.7: any frame child can carry constraints.
            assert!(
                is_known_field(t, "constraints"),
                "constraints must be known on {t}"
            );
            if t == "container" {
                assert!(
                    is_known_field(t, "layoutGrids"),
                    "layoutGrids must be known on containers"
                );
                assert!(is_known_field(t, "guides"), "ruler guides must be known on containers");
            }
            for f in [
                "minWidth", "maxWidth", "minHeight", "maxHeight", "gridColumn", "gridRow",
                "gridColumnSpan", "gridRowSpan", "gridAlignX", "gridAlignY",
            ] {
                assert!(is_known_field(t, f), "{f} must be known on {t}");
            }
        }
        let node = RawNode::from_value(json!({
            "id": "r1", "type": "rectangle", "x": 4, "y": 6,
            "width": 10, "height": 10, "rotation": 0, "scale": 1,
            "layoutPositioning": "absolute",
            "constraints": { "horizontal": "left-right", "vertical": "bottom" },
            "minWidth": 8, "maxHeight": 40,
            "gridColumn": 2, "gridRow": 1, "gridColumnSpan": 2, "gridAlignX": "center"
        }))
        .unwrap();
        assert!(unknown_fields(&node).is_empty());
    }

    #[test]
    fn unknown_field_spillover_detected() {
        let node = RawNode::from_value(json!({
            "id": "r1", "type": "rectangle", "x": 0, "y": 0,
            "width": 10, "height": 10, "rotation": 0, "scale": 1,
            "futureProp": {"v": 2}
        }))
        .unwrap();
        assert_eq!(unknown_fields(&node), vec!["futureProp".to_string()]);
    }

    #[test]
    fn null_valued_unknown_field_does_not_spill() {
        // A plain node round-tripped through a backend `model_dump()` (no exclude_none) carries
        // `distort: null` and other unset optionals. Null = absent, so it must NOT spill as
        // unknown:node-field — else every saved doc would false-decline over an inert null.
        let with_nulls = RawNode::from_value(json!({
            "id": "r1", "type": "rectangle", "x": 0, "y": 0, "width": 10, "height": 10,
            "rotation": 0, "scale": 1, "distort": null, "futureProp": null
        }))
        .unwrap();
        assert!(unknown_fields(&with_nulls).is_empty());

        // A REAL (non-null) distort is KNOWN schema as of node-distort PR 2 —
        // the native engine renders the warp, so the doc must NOT decline.
        let with_real = RawNode::from_value(json!({
            "id": "r1", "type": "rectangle", "x": 0, "y": 0, "width": 10, "height": 10,
            "rotation": 0, "scale": 1,
            "distort": {"type": "matrix", "matrix": [1, 0, 0, 0, 1, 0, 0.3, 0.1, 1]}
        }))
        .unwrap();
        assert!(unknown_fields(&with_real).is_empty());

        // ...but on a non-capable type it is out-of-schema and still spills
        // (declines to the fallback rather than rendering silently unwarped).
        let on_line = RawNode::from_value(json!({
            "id": "l1", "type": "line", "points": [0, 0, 10, 10],
            "distort": {"type": "matrix", "matrix": [1, 0, 0, 0, 1, 0, 0.3, 0.1, 1]}
        }))
        .unwrap();
        assert_eq!(unknown_fields(&on_line), vec!["distort".to_string()]);
    }
    #[test]
    fn known_fields_accept_documented_schema() {
        assert!(is_known_field("rectangle", "cornerRadius"));
        assert!(is_known_field("rectangle", "cornerSmoothing"));
        assert!(is_known_field("container", "cornerSmoothing"));
        assert!(is_known_field("container", "component"));
        assert!(is_known_field("container", "instance"));
        assert!(is_known_field("container", "componentSet"));
        assert!(is_known_field("rectangle", "propertyRefs"));
        // `path` carries its own uniform cornerRadius now.
        assert!(is_known_field("path", "cornerRadius"));
        assert!(!is_known_field("rectangle", "perspective")); // the old corner-pin field is gone
                                                              // Canonical planar distortion: KNOWN on the five distort-capable
                                                              // box types as of node-distort PR 2 (the native engine renders the warp).
                                                              // Any other kind carrying `distort` is out-of-schema and still spills.
        for t in ["rectangle", "ellipse", "star", "polygon", "richtext"] {
            assert!(
                is_known_field(t, "distort"),
                "distort must be native-known on the capable types ({t})"
            );
        }
        for t in ["line", "group", "container", "path"] {
            assert!(
                !is_known_field(t, "distort"),
                "distort must stay unknown on non-capable types ({t})"
            );
        }
        assert!(is_known_field("richtext", "htmlContent"));
        // E-M.7: one `effects` list on every effect-capable kind; the flat
        // effect keys it replaced spill.
        for t in ["rectangle", "container", "ellipse", "path", "star", "polygon", "line", "richtext"] {
            assert!(is_known_field(t, "effects"), "effects must be known on {t}");
            for flat in ["shadowColor", "shadowBlur", "innerShadowColor", "backgroundBlur", "layerBlur", "shaderEffects"] {
                assert!(!is_known_field(t, flat), "flat effect key {flat} must spill on {t}");
            }
        }
        assert!(is_known_field("group", "effects")); // group layer filters (#1177)
        assert!(!is_known_field("group", "envelope")); // removed envelope schema
        assert!(!is_known_field("group", "repeat")); // removed repeat schema
        assert!(!is_known_field("rectangle", "envelope"));
        assert!(!is_known_field("line", "pointerAtBeginning")); // stored arrowheads are strokes[].startArrow/endArrow
                                                                // E3.1 paint stacks: a line's arrowheads moved onto its stroke.
        assert!(!is_known_field("line", "startArrowShape"));
        assert!(!is_known_field("line", "endArrowShape"));
        assert!(!is_known_field("ellipse", "radiusX")); // the old center+radius form is gone
                                                        // Paint stacks (E3.1): every fillable node stores `fills` (a video is a
                                                        // fill's paint), every strokeable node `strokes`; the flat keys are gone.
        for t in [
            "rectangle",
            "container",
            "ellipse",
            "path",
            "star",
            "polygon",
            "richtext",
        ] {
            assert!(is_known_field(t, "fills"), "fills must be known on {t}");
        }
        for t in [
            "rectangle",
            "container",
            "ellipse",
            "path",
            "star",
            "polygon",
            "richtext",
            "line",
        ] {
            assert!(is_known_field(t, "strokes"), "strokes must be known on {t}");
        }
        for t in ["rectangle", "ellipse", "star", "line", "richtext"] {
            for flat in [
                "fill",
                "fillPriority",
                "fillVideoSrc",
                "fillVideoPosterSrc",
                "fillPatternImageSrc",
                "fillShaderId",
                "stroke",
                "strokeWidth",
                "lineCap",
                "dash",
            ] {
                assert!(
                    !is_known_field(t, flat),
                    "flat key {flat} must spill on {t}"
                );
            }
        }
        assert!(!is_known_field("line", "fills")); // lines carry no fill
        // Appearance on groups (E8.2): a group's fills and strokes paint its merged outline.
        assert!(is_known_field("group", "fills"));
        assert!(is_known_field("group", "strokes"));
        assert!(is_known_field("group", "appearanceOrder"));
        assert!(is_known_field("rectangle", "appearanceOrder"));
        // Rich text's glyph-colour override (its `fills` is the box background).
        assert!(is_known_field("richtext", "textFills"));
        assert!(!is_known_field("rectangle", "textFills"));
        assert!(!is_known_field("rectangle", "futureProp"));

        // Node-level pivot (BaseNodeProperties) — the native v3 evaluator reads
        // these, so every node kind must recognize them (no false decline).
        assert!(is_known_field("rectangle", "pivotX"));
        assert!(is_known_field("richtext", "pivotY"));
        assert!(is_known_field("group", "pivotX"));
        // Benign top-level label bled onto nodes by collab/agent write paths.
        assert!(is_known_field("rectangle", "name"));
        // Duplicated/pasted node's source-node reference — bookkeeping only, no
        // render effect; recognized on every kind (measured live-prod decline).
        assert!(is_known_field("rectangle", "originalId"));
        assert!(is_known_field("group", "originalId"));
        assert!(is_known_field("richtext", "originalId"));
        // Internal pattern-image annotation — non-render-affecting UX metadata;
        // recognized on every kind.
        assert!(is_known_field("rectangle", "_patternImageInfo"));
        assert!(is_known_field("ellipse", "_patternImageInfo"));
        // NARROW fix, NOT a blanket underscore rule: an arbitrary unrecognized
        // `_`-prefixed field STILL spills (the `_` prefix is a render-affecting
        // schema convention here — see BASE doc), so drift stays caught.
        assert!(!is_known_field("rectangle", "_futureInternalProp"));
        // Per-glyph kinetic-typography deltas render on the native vector lane.
        assert!(is_known_field("richtext", "unitTransforms"));
        assert!(!is_known_field("rectangle", "unitTransforms")); // richtext-only

    }

}
