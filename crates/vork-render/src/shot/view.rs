//! A session render's view camera: a camera the render call supplies instead of a
//! scene node. It installs as one more root camera selected for that request.
//! An installation drawn through a view
//! keeps that node; a later view moves it in place under the rules of a camera edit
//! through `open`, so a new viewpoint costs a render, not an installation.
use super::*;
use crate::install::InstalledScene;
use vork_scene::v2::{Input, Material, Node, Rotation, Table, Transform};

/// Name written in render sidecars when a session view supplies the camera.
pub const VIEW_CAMERA: &str = "~view";

pub(super) fn fits_scene(view: Option<&View>, canvas: bool) -> bool {
    view.is_none() || !canvas
}

pub(super) fn require_compatible_scene(view: Option<&View>, canvas: bool) -> Result<()> {
    ensure_usage!(fits_scene(view, canvas), "view requires a 3D world; the open scene is a 2D canvas");
    Ok(())
}

/// `std/camera` inputs a retained installation can rewrite in place (the rest feed
/// installation choices). Shared with camera edits through `open`.
pub(crate) const IN_PLACE_OPTICS: [&str; 6] =
    ["lens", "focus_distance", "aperture_fstop", "aperture_blades", "aperture_rotation", "aperture_ratio"];

/// A camera given by a session render request: world placement (Y-up, metres,
/// looking along local -Z) and the `std/camera` inputs of a camera node's material,
/// with that program's names, units, validation and defaults.
#[derive(serde::Serialize, Clone, Debug, serde::Deserialize)]
pub struct View {
    #[serde(default)]
    pub translation: [f32; 3],
    /// An `[x,y,z,w]` quaternion or `{"euler":[x,y,z]}`, as on a node; identity when omitted.
    #[serde(default)]
    pub rotation: Option<Rotation>,
    /// Every other field is a `std/camera` input (`lens`, `projection`, `ortho_scale`, ...).
    #[serde(flatten)]
    pub inputs: Table<Input>,
    #[cfg(test)]
    #[serde(skip)]
    pub(super) materializations: Arc<std::sync::atomic::AtomicUsize>,
}

impl PartialEq for View {
    fn eq(&self, other: &Self) -> bool {
        self.translation == other.translation && self.rotation == other.rotation && self.inputs == other.inputs
    }
}

impl View {
    /// Refuse what no scene could render, before a request can stop another.
    pub fn validate(&self) -> Result<()> {
        ensure_usage!(self.translation.iter().all(|v| v.is_finite()), "view.translation must be finite");
        if let Some(rotation) = self.rotation {
            let q = rotation.quaternion();
            ensure_usage!(q.iter().all(|v| v.is_finite()) && q.iter().map(|v| v * v).sum::<f32>() > 0.,
                "view.rotation must be a finite, nonzero quaternion or Euler triple");
        }
        for (name, input) in &self.inputs {
            ensure_usage!(matches!(input, Input::Number(_) | Input::Vector(_) | Input::Bool(_) | Input::Token(_)),
                "view.{name}: std/camera inputs are numbers, vectors, booleans or enum tokens");
            let finite = match input {
                Input::Number(v) => v.is_finite(),
                Input::Vector(v) => v.iter().all(|v| v.is_finite()),
                _ => true,
            };
            ensure_usage!(finite, "view.{name} must be finite");
        }
        Ok(())
    }

    fn transform(&self) -> Transform {
        Transform { translation: self.translation, rotation: self.rotation.map(Rotation::quaternion), scale: [1.; 3] }
    }

    /// The scene drawn for this request: the open document plus the view camera, selected.
    pub(crate) fn apply(&self, mut scene: Arc<Scene>) -> Result<Arc<Scene>> {
        let node = Node::session_view(self.transform())?;
        let mut material: Material = serde_json::from_value(serde_json::json!({"program": "std/camera"}))?;
        material.inputs = self.inputs.clone();
        #[cfg(test)]
        self.materializations.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let edited = Arc::make_mut(&mut scene);
        edited.nodes.push(node);
        edited.materials.insert(Node::SESSION_VIEW_MATERIAL.into(), material);
        edited.render.camera = Some(Node::SESSION_VIEW_NAME.into());
        Ok(scene)
    }
}

impl InstalledScene {
    /// The installed view camera's node, when this installation draws a session view.
    pub(crate) fn view_node(&self) -> Option<usize> {
        self.session_view
    }

    /// The installed view's placement and inputs, to report an in-place move.
    pub(crate) fn view_state(&self) -> Option<(Transform, Table<Input>)> {
        let index = self.view_node()?;
        Some((self.nodes[index].node.transform.clone(), self.scene.materials.get(Node::SESSION_VIEW_MATERIAL)?.inputs.clone()))
    }

    /// Move the matched installed view camera. False when the move changes a
    /// choice the installation made for its views: the shot then installs.
    pub(super) fn set_view(&mut self, view: &View, index: usize, uploads: &crate::upload::Uploads) -> Result<bool> {
        let transform = view.transform();
        let previous = self.scene.materials.get(Node::SESSION_VIEW_MATERIAL).context("installed view camera has no material")?;
        let same_pose = self.nodes[index].node.transform == transform;
        let same_optics = previous.inputs == view.inputs;
        if same_pose && same_optics { return Ok(true); }
        // The conditions of a camera edit through open (`plan_values`).
        if !self.footage.is_empty() || self.compute.is_some() || self.scene.simulation.is_some()
            || !self.image_order.is_empty() || self.displacement.is_some() || self.probes.is_some() || self.fibre.is_some()
            || (!same_pose && !self.editable_camera_poses.get(index).copied().unwrap_or(false))
            || previous.inputs.keys().chain(view.inputs.keys())
                .any(|k| previous.inputs.get(k) != view.inputs.get(k) && !IN_PLACE_OPTICS.contains(&k.as_str())) {
            return Ok(false);
        }
        let id = self.camera_programs.iter().position(|camera| camera.node == index)
            .context("installed view camera has no program binding")?;
        let words = if same_optics { None } else {
            let values = view.inputs.iter().map(|(k, v)| Ok((k.clone(), serde_json::to_value(v)?)))
                .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
            Some(self.camera_programs[id].program.inputs.pack(&values, |name, _| anyhow::bail!("view.{name}: std/camera inputs are numeric"))
                .map_err(|error| error.context("view").context(FailureKind::Usage))?)
        };
        // Propose on the installed node and put it back if a proof fails.
        let node = &mut self.nodes[index];
        let state = node.camera.as_mut().expect("installed view camera state");
        let kept = (node.node.transform.clone(), node.world, state.words.clone());
        node.node.transform = transform.clone();
        node.world = transform.matrix();
        if let Some(words) = &words { state.words.clone_from(words); }
        let calibrated = (|| -> Result<()> {
            for &[w, h] in self.camera_views.get(Node::SESSION_VIEW_NAME).into_iter().flatten() {
                self.nodes[index].camera.as_ref().unwrap().calibration(w as f32 / h as f32)?;
            }
            Ok(())
        })();
        let proofs = match calibrated {
            Ok(()) => self.camera_view_proofs(&self.nodes),
            Err(error) => Err(error.context("view").context(FailureKind::Usage)),
        };
        let exterior = match proofs {
            Ok(Ok(exterior)) => exterior,
            refused => {
                let node = &mut self.nodes[index];
                (node.node.transform, node.world, node.camera.as_mut().unwrap().words) = kept;
                return refused.map(|_| false);
            }
        };
        self.transients.submit.lock().unwrap().invalidate_captures();
        if !same_pose { self.camera_obstructions = Default::default(); }
        if let Some(exterior) = exterior { self.camera_exterior = exterior; }
        if let Some(words) = words {
            let camera = &mut self.camera_programs[id];
            self.material_table.write_words(uploads, camera.offset, &words);
            camera.words = words;
            self.scene.materials.get_mut(Node::SESSION_VIEW_MATERIAL).unwrap().inputs.clone_from(&view.inputs);
        }
        self.scene.nodes.last_mut().expect("installed view root").transform = transform;
        Ok(true)
    }
}
