//! Owned CPU allocations reachable from a retained plan. During fitting, remove
//! references from the same inventory that weighed the dense output. Evicting
//! one instance frees its geometry only when the last retained instance leaves.
use super::*;
use crate::seams::*;
use std::mem::{size_of, size_of_val};

pub(crate) fn capacity<T>(v: &Vec<T>) -> usize { v.capacity() * size_of::<T>() }

pub(crate) type RetainedMap<K, V> = hashbrown::HashMap<K, V, rustc_hash::FxBuildHasher>;
pub(crate) type RetainedSet<K> = hashbrown::HashSet<K, rustc_hash::FxBuildHasher>;

pub(super) fn names(v: &Vec<String>) -> usize {
    capacity(v) + v.iter().map(String::capacity).sum::<usize>()
}

pub(super) fn set(v: &RetainedSet<String>) -> usize {
    v.allocation_size() + v.iter().map(String::capacity).sum::<usize>()
}

#[derive(Default)]
enum Shared { #[default] Unique, PerReference, Excluded }

#[derive(Default)]
pub(crate) struct Allocations {
    refs: HashMap<usize, usize>,
    shared: Shared,
    pub removing: bool,
}

impl Allocations {
    pub(super) fn per_reference() -> Self { Self { shared: Shared::PerReference, ..Default::default() } }
    pub(crate) fn owned() -> Self { Self { shared: Shared::Excluded, ..Default::default() } }

    fn charge(&mut self, ptr: usize) -> bool {
        match self.shared {
            Shared::PerReference => return true,
            Shared::Excluded => return false,
            Shared::Unique => {}
        }
        if self.removing {
            let n = self.refs.get_mut(&ptr).expect("allocation measured before eviction");
            *n -= 1;
            if *n != 0 { return false; }
            self.refs.remove(&ptr);
            true
        } else {
            let n = self.refs.entry(ptr).or_default();
            *n += 1;
            *n == 1
        }
    }

    fn shared<T>(&mut self, arc: &Arc<T>, heap: impl FnOnce(&mut Self, &T) -> usize) -> usize {
        if !self.charge(Arc::as_ptr(arc) as usize) { return 0; }
        size_of::<T>() + 2 * size_of::<usize>() + heap(self, arc)
    }

    fn gradient_stops(&mut self, stops: &moda_scene::paint::GradientStops) -> usize {
        if stops.is_empty() || !self.charge(stops.as_ptr() as usize) { return 0; }
        size_of_val(stops.as_ref()) + 2 * size_of::<usize>()
    }

    fn brush_frames(&mut self, brushes: &moda_text::ops::BitmapBrushes) -> usize {
        brushes.frames.iter().map(|frame| self.shared(frame, |_, f| f.resident_bytes())).sum()
    }

    pub(super) fn text_frames(&mut self, batch: &TextQuadBatch, removing: bool) -> usize {
        self.removing = removing;
        let bitmap = batch.degraded.as_ref().and_then(|d| d.raster.paint.as_ref());
        let vector = batch.vector.as_ref().and_then(|v| v.program.as_ref());
        bitmap.map_or(0, |p| self.brush_frames(&p.fixed_fills))
            + vector.map_or(0, |p| self.brush_frames(&p.fixed_fills))
    }

    fn array<T>(&mut self, v: &Arc<Vec<T>>) -> usize { self.shared(v, |_, v| capacity(v)) }

    pub(super) fn mask_reads(&mut self, cell: &MaskAssetReads) -> usize {
        self.shared(cell, |s, cell| cell.reads.lock().unwrap().as_ref().map_or(0,
            |reads| s.shared(reads, |_, reads| reads.retained_bytes())))
    }

    pub(super) fn source_plan(&mut self, plan: &Arc<CoveragePlan>) -> usize {
        self.shared(plan, |s, p| p.page_id.capacity() + s.masks(&p.masks) + s.item_vec(&p.items)
            + p.item_order.as_ref().map_or(0, crate::plan_items::ItemOrder::bytes))
    }

    pub(super) fn masks(&mut self, masks: &Vec<MaskPlan>) -> usize {
        let mut bytes = capacity(masks);
        for mask in masks {
            bytes += mask.source_node_id.capacity() + mask.owner_node_id.capacity() + capacity(&mask.positions) + capacity(&mask.draws);
            for draw in mask.draws.iter() {
                match &draw.paint {
                    MaskPaint::Program { stroke_uv, .. }
                        if !stroke_uv.is_empty() && self.charge(stroke_uv.as_ptr() as usize) => {
                        bytes += size_of_val(stroke_uv.as_ref()) + 2 * size_of::<usize>();
                    }
                    MaskPaint::Gradient { stops, .. } => bytes += self.gradient_stops(stops),
                    _ => {}
                }
            }
            if let Some(image) = &mask.image {
                bytes += image.rgba.capacity() + image.surface.as_ref().map_or(0, String::capacity);
                if let Some(rendered) = &image.rendered {
                    bytes += self.shared(rendered, |s, r| s.shared(&r.source, |s, source| source.node_id.capacity() + capacity(&source.paint_bindings)
                        + capacity(&source.rows) + source.projection.as_ref().map_or(0, |p| s.shared(p, |s, p| p.bytes(&mut |ptr| s.charge(ptr))))
                        + s.shared(&source.document, |s, doc| doc.retained_heap(&mut |p| s.charge(p)))) +
                        r.prepared.lock().unwrap().as_ref().map_or(0, |p| p.bytes(s)) +
                        r.asset_reads.get().map_or(0, |reads| s.mask_reads(reads)));
                }
            }
            if let Some(text) = &mask.text { bytes += self.shared(&text.raster, |s, r| r.rgba.capacity() + r.paint.as_ref().map_or(0, |p| p.heap_bytes() + s.brush_frames(&p.fixed_fills))); }
        }
        bytes
    }

    fn text(&mut self, batch: &TextQuadBatch) -> usize {
        let mut bytes = batch.node_id.capacity() + capacity(&batch.ops);
        for op in &batch.ops { bytes += capacity(&op.verts) + capacity(&op.indices); }
        if let Some(v) = &batch.vector {
            if let Some(program) = &v.program { bytes += self.brush_frames(&program.fixed_fills); }
            bytes += self.array(&v.curve_points) + capacity(&v.ops) + capacity(&v.emojis);
            if let Some(g) = &v.gradient { bytes += self.gradient_stops(&g.stops); }
            for op in &v.ops {
                bytes += self.array(&op.tris) + self.array(&op.records);
                if let Some(g) = &op.gradient { bytes += self.gradient_stops(&g.stops); }
            }
            for emoji in &v.emojis {
                bytes += emoji.cluster.capacity();
                if let Some(run) = &emoji.shaped {
                    bytes += self.shared(run, |_, run| run.glyph_bytes());
                }
            }
        }
        if let Some(d) = &batch.degraded { bytes += self.shared(&d.raster, |s, r| r.rgba.capacity() + r.paint.as_ref().map_or(0, |p| p.heap_bytes() + s.brush_frames(&p.fixed_fills))); }
        bytes
    }

    pub(super) fn items(&mut self, items: &[DrawItem]) -> usize {
        let mut bytes = size_of_val(items);
        for item in items {
            bytes += match item {
                DrawItem::Vacant | DrawItem::PageFill { .. } => 0,
                DrawItem::Body { node_id, instance, geometry, paint, .. } => {
                    let payload = match paint {
                        BodyPaint::Solid | BodyPaint::Program(_) => 0,
                        BodyPaint::Instances { run, .. } => self.shared(run, |w, r| {
                            capacity(&r.occurrences.spans) + r.occurrences.spans.iter().map(|s| w.array(&s.storage)).sum::<usize>()
                                + w.array(&r.colors) + w.array(&r.positions) + w.array(&r.meshes)
                        }),
                        BodyPaint::Gradient(g) => size_of_val(&**g) + self.gradient_stops(&g.fill_stops) + self.gradient_stops(&g.stroke_stops),
                        BodyPaint::Pattern(p) => size_of_val(&**p) + p.texture.key.capacity()
                            + self.array(&p.texture.image.rgba_premultiplied)
                            + p.texture.image.external.as_ref().map_or(0, |e| e.key_capacity()),
                    };
                    node_id.capacity() + size_of_val(&**instance) + payload + self.shared(geometry, |_, g| geometry_heap(g))
                }
                DrawItem::Shadow { node_id, instance, .. } => node_id.capacity() + size_of_val(&**instance),
                DrawItem::SolidShapeSdf { node_id, instance, .. } => node_id.capacity() + size_of_val(&**instance),
                DrawItem::GradientShapeSdf { node_id, instance, stops, .. } => node_id.capacity() + size_of_val(&**instance) + self.gradient_stops(stops),
                DrawItem::Text(batch) => self.shared(batch, |s, b| s.text(b)),
                DrawItem::BackdropSplit(b) => {
                    let geometry = match &b.coverage { CoverageSource::Geometry(g) => geometry_heap(g), _ => 0 };
                    let op = match &b.op {
                        BackdropOp::Adjust(a) => size_of_val(&**a) + self.array(&a.lut),
                        BackdropOp::Filter(f) => size_of_val(&**f),
                        _ => 0,
                    };
                    size_of_val(&**b) + b.node_id.capacity() + geometry + op
                }
                DrawItem::LayerBlurComposite { node_id, group, .. } => node_id.capacity() + self.shared(group, |s, g| {
                    let filters = &g.filters;
                    g.content.binding_bytes() + s.item_vec(&g.items) + s.item_vec(&g.coverage) + s.masks(&g.masks) + capacity(&filters.color_matrices)
                        + capacity(&filters.drop_shadows) + capacity(&filters.noise)
                        + filters.shadow.as_ref().map_or(0, |v| capacity(&v.shadows))
                }),
            };
        }
        bytes
    }

    pub(crate) fn item_vec(&mut self, items: &Vec<DrawItem>) -> usize {
        self.items(items) + (items.capacity() - items.len()) * size_of::<DrawItem>()
    }
}

fn geometry_heap(g: &TessellatedGeometry) -> usize {
    capacity(&g.positions) + capacity(&g.vertex_types) + capacity(&g.stroke_uv)
        + g.fill_dropped.as_ref().map_or(0, String::capacity) + g.stroke_dropped.as_ref().map_or(0, String::capacity)
}
