//! Image indices in a glTF document and in a selection kept in document order.
use serde_json::{Map, Value};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub(crate) enum ImageUse {
    Render,
    ExportDependencies,
}

impl ImageUse {
    pub(crate) fn ignores_alternate(self, extension: &str) -> bool {
        match extension {
            "KHR_texture_basisu" | "EXT_texture_webp" | "MSFT_texture_dds" => true,
            // Character export reads AVIF sidecars and protects their paths at admission.
            "EXT_texture_avif" => matches!(self, Self::Render),
            _ => false,
        }
    }
}

#[derive(Clone)]
pub(crate) enum ImageIndices {
    All(usize),
    Selected(std::sync::Arc<[usize]>),
}

impl Default for ImageIndices {
    fn default() -> Self {
        Self::All(0)
    }
}

impl ImageIndices {
    pub(crate) fn document_index(&self, slot: usize) -> usize {
        match self {
            Self::All(_) => slot,
            Self::Selected(indices) => indices[slot],
        }
    }

    pub(crate) fn for_document(doc: &gltf::Document, usage: ImageUse) -> Self {
        let root = doc.as_json();
        // An opaque extension can reference images from anywhere in its payload.
        // Preserve its index space and admit the same files the writer embeds.
        if matches!(usage, ImageUse::ExportDependencies)
            && doc.extensions_used().any(|name| {
                !usage.ignores_alternate(name)
                    && !matches!(
                        name,
                        "EXT_texture_avif"
                            | "VRMC_vrm"
                            | "EXT_mesh_gpu_instancing"
                            | "KHR_materials_volume"
                            | "KHR_materials_variants"
                    )
                    && !gltf::json::extensions::SUPPORTED_EXTENSIONS.contains(&name)
                    && !crate::materials::GLTF_OPENPBR_EXTENSIONS.contains(&name)
            })
        {
            return Self::All(root.images.len());
        }
        Self::for_textures(
            usage,
            root.images.len(),
            doc.extensions_used(),
            doc.extension_value("VRMC_vrm")
                .and_then(|vrm| vrm.pointer("/meta/thumbnailImage"))
                .and_then(index),
            root.textures.iter().map(|t| {
                (
                    Some(t.source.value()),
                    t.extensions.as_ref().map(|e| &e.others),
                )
            }),
        )
    }

    // Publication edits the original JSON (including opaque extensions).
    pub(crate) fn for_json(doc: &Value) -> Self {
        let array = |key: &str| doc[key].as_array().map_or(&[][..], Vec::as_slice);
        Self::for_textures(
            ImageUse::Render,
            array("images").len(),
            array("extensionsUsed").iter().filter_map(Value::as_str),
            None,
            array("textures")
                .iter()
                .map(|t| (index(&t["source"]), t["extensions"].as_object())),
        )
    }

    fn for_textures<'a>(
        usage: ImageUse,
        count: usize,
        mut used: impl Iterator<Item = &'a str>,
        thumbnail: Option<usize>,
        textures: impl Iterator<Item = (Option<usize>, Option<&'a Map<String, Value>>)> + Clone,
    ) -> Self {
        if !used.any(|name| usage.ignores_alternate(name)) {
            return Self::All(count);
        }
        let mut keep = vec![true; count];
        for extensions in textures.clone().filter_map(|(_, extensions)| extensions) {
            for (name, ext) in extensions {
                if usage.ignores_alternate(name)
                    && let Some(slot) = index(&ext["source"]).and_then(|i| keep.get_mut(i))
                {
                    *slot = false;
                }
            }
        }
        // A dropped alternate and a retained texture extension may share an image.
        if matches!(usage, ImageUse::ExportDependencies) {
            if let Some(slot) = thumbnail.and_then(|i| keep.get_mut(i)) {
                *slot = true;
            }
            for extensions in textures.clone().filter_map(|(_, extensions)| extensions) {
                if let Some(slot) = extensions
                    .get("EXT_texture_avif")
                    .and_then(|ext| index(&ext["source"]))
                    .and_then(|i| keep.get_mut(i))
                {
                    *slot = true;
                }
            }
        }
        for source in textures.filter_map(|(source, _)| source) {
            if let Some(slot) = keep.get_mut(source) {
                *slot = true;
            }
        }
        if keep.iter().all(|&keep| keep) {
            Self::All(keep.len())
        } else {
            Self::Selected(
                keep.into_iter()
                    .enumerate()
                    .filter_map(|(i, keep)| keep.then_some(i))
                    .collect(),
            )
        }
    }

    pub(crate) fn select(self, selected: BTreeSet<usize>) -> Self {
        Self::Selected(
            selected
                .into_iter()
                .filter(|&i| self.slot(i).is_some())
                .collect(),
        )
    }

    pub(crate) fn slot(&self, document_index: usize) -> Option<usize> {
        match self {
            Self::All(count) => (document_index < *count).then_some(document_index),
            Self::Selected(indices) => indices.binary_search(&document_index).ok(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::All(count) => *count,
            Self::Selected(indices) => indices.len(),
        }
    }
}

fn index(value: &Value) -> Option<usize> {
    value.as_u64().and_then(|i| usize::try_from(i).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn gltf_alternate_unrelated_extension_keeps_standalone_images() {
        let doc = json!({
            "asset":{"version":"2.0"}, "extensionsUsed":["KHR_materials_unlit"],
            "materials":[{"extensions":{"KHR_materials_unlit":{}}}],
            "images":[{"uri":"standalone.png"}]
        });
        let typed = gltf::Gltf::from_slice(&serde_json::to_vec(&doc).unwrap()).unwrap();
        for indices in [
            ImageIndices::for_document(&typed, ImageUse::Render),
            ImageIndices::for_json(&doc),
        ] {
            assert_eq!(indices.slot(0), Some(0));
        }
    }

    #[test]
    fn gltf_alternate_selections_agree_for_publication_loading_and_clay() {
        let doc = json!({
            "asset": {"version":"2.0"},
            "images": [{"uri":"a.png"},{"uri":"b.png"},{"uri":"c.png"},{"uri":"d.png"}],
            "extensionsUsed":["EXT_texture_webp","VENDOR_preview"],
            "extensions":{"VENDOR_preview":{"previewImage":0}},
            "textures":[{"source":1,"extensions":{"EXT_texture_webp":{"source":0}}},
                        {"source":3,"extensions":{"EXT_texture_webp":{"source":1}}}]
        });
        let typed = gltf::Gltf::from_slice(&serde_json::to_vec(&doc).unwrap()).unwrap();
        for indices in [
            ImageIndices::for_document(&typed, ImageUse::Render),
            ImageIndices::for_json(&doc),
        ] {
            assert_eq!(indices.len(), 3);
            assert_eq!(
                (indices.slot(0), indices.slot(1), indices.slot(3)),
                (None, Some(0), Some(2))
            );
            let clay = indices.select([0, 3].into());
            assert_eq!(clay.len(), 1);
            assert_eq!(clay.document_index(0), 3);
            assert_eq!(clay.slot(3), Some(0));
        }
    }
}
