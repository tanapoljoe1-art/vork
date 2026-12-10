//! Read-back. Loading and sampling run on the CPU; only a question about a
//! buffer a GPU program writes opens a device, to run the simulation there.
mod asset;
pub(crate) mod evaluation;
mod fields;
mod gpu;
mod info;
mod material;
mod ray;
mod spatial;
mod worlds;

use anyhow::{Context, Result, bail, ensure};
use evaluation::{CpuScene, Pose};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};

struct Question {
    kind: String,
    name: String,
    read: Option<String>,
    times: Vec<vork_time::Clock>,
    many: bool,
    instance: Option<usize>,
    camera: Option<String>,
    range: Option<[usize; 2]>,
    window: Option<[f64; 2]>,
    file: Option<String>,
    ray: Option<ray::Ray>,
}
impl Question {
    /// One value per requested time, as the question asked: a list for a
    /// list of times, else the one value.
    fn shape(&self, mut per_time: Vec<Value>) -> Result<Value> {
        let expected = if self.many { self.times.len() } else { 1 };
        ensure!(per_time.len() == expected,
            "ask: internal answer error for {} {:?}: expected {expected} result(s), got {}",
            self.kind, self.name, per_time.len());
        Ok(if self.many { Value::Array(per_time) } else { per_time.pop().unwrap() })
    }
}
impl Question {
    fn parse(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .context("ask: each question must be an address object")?;
        ensure!(
            !object.contains_key("file") || object.contains_key("audio"),
            "not built yet: writing an answer to file"
        );
        let kinds = [
            "node", "field", "buffer", "image", "asset", "geometry", "grid", "text", "path", "audio",
            "pixel", "ray", "material", "clip", "view",
        ];
        let found: Vec<_> = kinds
            .into_iter()
            .filter(|kind| object.contains_key(*kind))
            .collect();
        ensure!(
            found.len() == 1,
            "ask: each question needs exactly one address; see vork help ask"
        );
        let kind = found[0];
        ensure!(
            matches!(kind, "node" | "field" | "buffer" | "image" | "asset" | "audio" | "text" | "path" | "material" | "ray" | "clip" | "view"),
            "not built yet: {kind} answers"
        );
        ensure!(
            kind != "node" || object[kind].as_str() != Some(""),
            "ask: give the node a name before asking for it"
        );
        // A ray is addressed by its geometry, not by a name.
        let ray = (kind == "ray").then(|| ray::Ray::parse(&object[kind])).transpose()?;
        if kind == "view" { ensure!(object[kind] == "camera", "ask: view must be camera"); }
        let name = if ray.is_some() {
            String::new()
        } else {
            object[kind]
                .as_str()
                .filter(|n| !n.is_empty())
                .context("ask: address names must be nonempty strings")?
                .to_owned()
        };
        let read = object
            .get("read")
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .context("ask: read must be a property name")
            })
            .transpose()?;
        match (kind, read.as_deref()) {
            ("clip", None) if name == "info" => {}
            ("node", Some("coverage" | "luminance")) => {
                bail!("not built yet: node {}", read.as_deref().unwrap())
            }
            ("node", Some("transform" | "bounds" | "screen" | "rig"))
            | ("material", Some("inputs"))
            | ("text", Some("size"))
            | ("path", Some("length"))
            | ("field" | "ray", None)
            | ("view", None | Some("target"))
            | ("buffer", None | Some("count"))
            | ("image" | "asset", Some("info"))
            | ("audio", None | Some("loudness" | "spectrum")) => {}
            ("node", Some("size")) => bail!("ask: use the text address key with read size for canvas text"),
            ("node", Some("length")) => bail!("ask: use the path address key with read length for a canvas path"),
            ("text" | "path", None) => bail!("not built yet: {kind} without read; see vork help ask"),
            ("image", None) => bail!("not built yet: image pixels"),
            _ => bail!("ask: {kind} has no requested property; see vork help ask"),
        }
        let mut allowed = vec![kind, "read"];
        if !matches!(kind, "asset" | "clip") {
            allowed.push("at");
        }
        let file = if kind == "audio" {
            allowed.push("file");
            object
                .get("file")
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .context("audio: file must be a path")
                })
                .transpose()?
        } else {
            None
        };
        let window = if kind == "audio" {
            allowed.push("window");
            let window: [f64; 2] = serde_json::from_value(
                object
                    .get("window")
                    .cloned()
                    .context("audio: supply window: [start,end) in scene seconds")?,
            )?;
            ensure!(
                window.iter().all(|v| v.is_finite()) && window[1] > window[0],
                "audio: window needs finite start < end"
            );
            Some(window)
        } else {
            None
        };
        if read.as_deref() == Some("rig") {
            ensure!(!object.contains_key("instance"), "ask: rig reads do not accept instance");
        } else if kind == "node" {
            allowed.push("instance");
        }
        if read.as_deref() == Some("screen") {
            allowed.push("camera");
        }
        if kind == "buffer" && read.is_none() {
            allowed.push("range");
        }
        for key in object.keys() {
            ensure!(
                allowed.contains(&key.as_str()),
                "ask: {key:?} is not valid for this address; see vork help ask"
            );
        }
        let many = object.get("at").is_some_and(Value::is_array);
        let times = match object.get("at") {
            Some(Value::Array(times)) => times
                .iter()
                .map(|v| serde_json::from_value(v.clone()))
                .collect::<Result<Vec<_>, _>>()?,
            Some(time) => vec![serde_json::from_value(time.clone())?],
            None => vec![vork_time::Clock::from(0.)],
        };
        ensure!(!times.is_empty(), "ask: at must contain a scene time");
        for time in &times {
            vork_time::Request::from(time).numeric()?;
        }
        let instance = object
            .get("instance")
            .map(|v| {
                v.as_u64()
                    .and_then(|i| usize::try_from(i).ok())
                    .context("ask: instance must be a nonnegative integer")
            })
            .transpose()?;
        let camera = object
            .get("camera")
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .context("ask: camera must name a node")
            })
            .transpose()?;
        let range = object
            .get("range")
            .map(|v| -> Result<_> {
                let a = v
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .context("ask: range must be [first, count]")?;
                let first = a[0]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .context("ask: range first must be a nonnegative integer")?;
                let count = a[1]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .context("ask: range count must be a nonnegative integer")?;
                first
                    .checked_add(count)
                    .context("ask: range exceeds the buffer index range")?;
                Ok([first, count])
            })
            .transpose()?;
        Ok(Self {
            kind: kind.into(),
            name,
            read,
            times,
            many,
            instance,
            camera,
            range,
            window,
            file,
            ray,
        })
    }
}

fn questions(value: &Value) -> Result<Vec<Question>> {
    value
        .as_array()
        .context("ask: questions must be a JSON list")?
        .iter()
        .map(Question::parse)
        .collect()
}

/// Answer a complete ordered batch; a refusal produces no partial answer list.
pub fn run(path: &Path, value: &Value, camera: Option<&str>) -> Result<Value> {
    // Questions are answered from the document and its files; only simulated
    // buffers open a device.
    run_file(path, value, camera).map_err(crate::failure::scene)
}
fn run_file(path: &Path, value: &Value, camera: Option<&str>) -> Result<Value> {
    let _warnings = crate::warnings::Collector::quiet().enter();
    let questions = questions(value)?;
    let base = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut scene = evaluation::load(path)?;
    crate::camera_program::apply_selection(&mut scene, base, camera)?;
    if questions.iter().all(|q| q.kind == "audio") {
        return audio_answers(&crate::audio::Mix::new(&scene, base)?, questions);
    }
    Reader::new(Arc::new(scene), base, Default::default(), None).batch(questions, None)
}

/// Session calls consume the last successfully opened document, never reread its JSON file.
pub fn scene(scene: vork_scene::Scene, base: &Path, value: &Value) -> Result<Value> {
    let _warnings = crate::warnings::Collector::quiet().enter();
    (|| {
        let questions = questions(value)?;
        if questions.iter().all(|q| q.kind == "audio") {
            return audio_answers(&crate::audio::Mix::new(&scene, base)?, questions);
        }
        Reader::new(Arc::new(scene), base, Default::default(), None).batch(questions, None)
    })().map_err(crate::failure::scene)
}

/// A session retains decoded CPU inputs and camera compilation until its next open.
pub(crate) struct Reader {
    kind: ReaderKind,
    base: std::path::PathBuf,
    scene: Arc<vork_scene::Scene>,
    resources: Option<Arc<vork_scene::Scene>>,
    opened: crate::footage::Opened,
}
enum ReaderKind {
    Picture(std::cell::RefCell<Option<Built>>),
    Canvas {
        audio: std::cell::OnceCell<crate::audio::Mix>,
        worlds: std::cell::OnceCell<worlds::Worlds>,
    },
}
/// The CPU inputs a reader answers from, with the resource view they were
/// decoded from. Each answer that reads more deferred terrain builds only that
/// terrain and adds it to them.
struct Built {
    cpu: CpuScene,
    resources: Option<Arc<vork_scene::Scene>>,
}
impl Built {
    /// Add built terrain to both scene views and decode only its columns.
    /// Nothing else the inputs hold reads terrain nothing draws.
    fn extend(&mut self, deferred: &crate::DeferredGeometry, base: &Path) -> Result<()> {
        deferred.apply(Arc::make_mut(&mut self.cpu.scene));
        if let Some(resources) = &mut self.resources {
            deferred.apply(Arc::make_mut(resources));
        }
        let decoded_from = self.resources.as_deref().unwrap_or(&self.cpu.scene);
        deferred.decode_into(decoded_from, &mut self.cpu.buffers, base)
    }
}
impl Reader {
    pub fn new(scene: Arc<vork_scene::Scene>, base: &Path, opened: crate::footage::Opened, resources: Option<Arc<vork_scene::Scene>>) -> Self {
        let kind = if scene.is_canvas() {
            ReaderKind::Canvas { audio: Default::default(), worlds: Default::default() }
        } else {
            ReaderKind::Picture(Default::default())
        };
        Self { kind, base: base.to_owned(), scene, resources, opened }
    }
    /// A simulated buffer reads back on `renderer`, or on a device opened for it.
    pub fn ask(&self, value: &Value, renderer: Option<&crate::Renderer>) -> Result<Value> {
        let _warnings = crate::warnings::Collector::quiet().enter();
        self.batch(questions(value)?, renderer)
    }
    fn batch(&self, questions: Vec<Question>, renderer: Option<&crate::Renderer>) -> Result<Value> {
        if !questions.iter().any(|q| matches!(q.kind.as_str(), "asset" | "material" | "clip")) {
            return self.scene_batch(questions, renderer);
        }
        let files = std::cell::OnceCell::new();
        let mut materials = Vec::new();
        let mut answers = vec![Value::Null; questions.len()];
        let mut ordinary = Vec::new();
        let mut slots = Vec::new();
        for (index, q) in questions.into_iter().enumerate() {
            match q.kind.as_str() {
                "clip" => {
                    let render = &self.scene.render;
                    let count = crate::shot::clip_frame_count(render)?;
                    answers[index] = json!({
                        "duration": render.duration, "fps": render.fps, "resolution": render.resolution,
                        "frame_count": count, "first_frame": 0, "last_frame": count - 1,
                        "frame_duration": format!("{}/{}", render.fps.denominator(), render.fps.numerator()),
                    });
                }
                "asset" => {
                    if files.get().is_none() {
                        let _ = files.set(asset::Files::new(
                            &self.base, &self.scene, self.resources.as_deref(), &self.opened.files,
                        )?);
                    }
                    answers[index] = files.get().unwrap().info(&q.name)?;
                }
                "material" => materials.push((index, q)),
                _ => {
                    slots.push(index);
                    ordinary.push(q);
                }
            }
        }
        material::read_batch(
            self.resources.as_deref().unwrap_or(&self.scene),
            &self.base,
            &self.opened,
            &materials,
            &mut answers,
        )?;
        let Value::Array(ordinary) = self.scene_batch(ordinary, renderer)? else {
            bail!("ask: internal answer error: expected a batch of scene answers");
        };
        ensure!(slots.len() == ordinary.len(), "ask: internal answer error: incomplete scene batch");
        for (index, answer) in slots.into_iter().zip(ordinary) {
            answers[index] = answer;
        }
        Ok(Value::Array(answers))
    }
    /// The deferred terrain an answer reads: the one a geometry field names;
    /// all of it for the whole scene, a whole geometry or buffer table, or a
    /// buffer the admitted tables do not hold (its owner is known only once
    /// built). Any other answer, including one about an admitted buffer or
    /// built geometry, builds none.
    fn deferred_reads(scene: &vork_scene::Scene, question: &Question, reads: &mut std::collections::BTreeSet<String>) {
        let deferred = &scene.deferred_geometry;
        let path = question.name.as_str();
        let all = match question.kind.as_str() {
            "field" if matches!(path, "" | "geometry" | "buffers") => true,
            "field" => {
                if let Some(path) = path.strip_prefix("geometry.") {
                    let names = scene.geometry.keys().chain(deferred.keys()).map(String::as_str);
                    reads.extend(fields::named(path, names).map(|(name, _)| name)
                        .filter(|name| deferred.contains_key(*name)).map(str::to_owned));
                }
                path.strip_prefix("buffers.")
                    .is_some_and(|path| fields::named(path, scene.buffers.keys().map(String::as_str)).is_none())
            }
            "buffer" => !scene.buffers.contains_key(path),
            _ => false,
        };
        if all {
            reads.extend(deferred.keys().cloned());
        }
    }

    /// CPU inputs that hold every terrain in `reads` and animated custom-material
    /// bindings for `questions`: the kept ones, decoded once per open, with only
    /// what this batch still lacks built onto them.
    fn cpu_scene<'a>(
        &self,
        kept: &'a std::cell::RefCell<Option<Built>>,
        reads: &std::collections::BTreeSet<String>,
        questions: &[Question],
    ) -> Result<std::cell::Ref<'a, CpuScene>> {
        {
            let mut slot = kept.borrow_mut();
            if slot.is_none() {
                let cpu = CpuScene::new(self.scene.clone(), &self.base, self.opened.clone(), self.resources.as_deref())?;
                *slot = Some(Built { cpu, resources: self.resources.clone() });
            }
            let built = slot.as_mut().unwrap();
            let missing = reads.iter().filter(|name| built.cpu.scene.deferred_geometry.contains_key(*name)).cloned().collect();
            if let Some(deferred) = crate::DeferredGeometry::build(&built.cpu.scene, Some(&missing), None)?
                && let Err(error) = built.extend(&deferred, &self.base) {
                // A partly extended view is never kept.
                *slot = None;
                return Err(error);
            }
            let mut all_materials = false;
            let mut needed_materials = std::collections::BTreeSet::new();
            for question in questions {
                match question.kind.as_str() {
                    "field" if matches!(question.name.as_str(), "" | "materials") => {
                        all_materials = true;
                        break;
                    }
                    "field" => {
                        if let Some(path) = question.name.strip_prefix("materials.")
                            && let Some((name, _)) = fields::named(
                                path,
                                built.cpu.scene.materials.keys().map(String::as_str),
                            )
                        {
                            needed_materials.insert(name.to_owned());
                        }
                    }
                    "view" if question.read.is_none() => {
                        for node in &built.cpu.nodes {
                            if let vork_scene::NodeKind::Camera { material: Some(name), .. } = &node.node.kind {
                                needed_materials.insert(name.clone());
                            }
                        }
                    }
                    "node" if question.read.as_deref() == Some("screen") => {
                        for node in &built.cpu.nodes {
                            if let vork_scene::NodeKind::Camera { material: Some(name), .. } = &node.node.kind {
                                needed_materials.insert(name.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
            if all_materials {
                built.cpu.bind_materials(None)?;
            } else if !needed_materials.is_empty() {
                built.cpu.bind_materials(Some(&needed_materials))?;
            }
        }
        Ok(std::cell::Ref::map(kept.borrow(), |built| &built.as_ref().unwrap().cpu))
    }

    fn scene_batch(&self, questions: Vec<Question>, renderer: Option<&crate::Renderer>) -> Result<Value> {
        if questions.is_empty() {
            return Ok(json!([]));
        }
        match &self.kind {
            ReaderKind::Picture(kept) => {
                gpu::admit(&self.scene, &questions)?;
                // A session installs from its published copies, as its renders do,
                // so a file edited after open does not change the answer.
                let installed = self.resources.as_deref().unwrap_or(&self.scene);
                let mut gpu = gpu::answers(installed, &self.base, &self.opened, &questions, renderer)?;
                // A batch the GPU answers whole reads nothing drawn: its CPU
                // scene (assets, animation) is not built.
                let mut all_gpu = true;
                for (index, q) in questions.iter().enumerate() {
                    if gpu::needed(installed, q) {
                        for at in 0..q.times.len() {
                            ensure!(gpu.contains_key(&(index, at)),
                                "ask: internal answer error for buffer {:?}: missing result at time index {at}", q.name);
                        }
                    } else {
                        all_gpu = false;
                    }
                }
                if all_gpu {
                    let answers = questions.iter().enumerate().map(|(index, q)|
                        q.shape((0..q.times.len()).filter_map(|at| gpu.remove(&(index, at))).collect()))
                        .collect::<Result<_>>()?;
                    return Ok(Value::Array(answers));
                }
                // Terrain nothing draws is built only for answers that read it.
                // Names are looked up in the kept scene, which holds what earlier answers built.
                let known = kept.borrow().as_ref().map_or_else(|| self.scene.clone(), |built| built.cpu.scene.clone());
                let mut reads = std::collections::BTreeSet::new();
                for question in &questions {
                    Self::deferred_reads(&known, question, &mut reads);
                }
                let cpu = self.cpu_scene(kept, &reads, &questions)?;
                answer(&*cpu, questions, gpu)
            }
            ReaderKind::Canvas { audio, worlds } => {
                ensure!(
                    !questions.iter().any(|q| q.ray.is_some()),
                    anyhow::anyhow!("ask: rays require a 3D scene")
                        .context(crate::failure::FailureKind::Requires3dScene)
                );
                if let Some(q) = questions
                    .iter()
                    .find(|q| !matches!(q.kind.as_str(), "audio" | "image" | "node" | "path" | "text"))
                {
                    return Err(anyhow::anyhow!("ask: {} is unavailable on a canvas", q.kind)
                        .context(crate::failure::FailureKind::Requires3dScene));
                }
                let scene = self.resources.as_ref().unwrap_or(&self.scene);
                let base = &self.base;
                let opened = &self.opened;
                if questions.iter().any(|q| q.kind == "audio") && audio.get().is_none() {
                    let _ = audio.set(crate::audio::Mix::new_in(scene, base, opened)?);
                }
                if questions.iter().all(|q| q.kind == "audio") {
                    return audio_answers(audio.get().unwrap(), questions);
                }
                // Canvas evaluation may settle an image while sampling a style or a movie.
                // Restore the session's installed resources even if a later question refuses.
                struct RestoreImages(crate::canvas_draw::Images);
                impl Drop for RestoreImages {
                    fn drop(&mut self) {
                        crate::canvas_draw::restore_images(self.0.take());
                    }
                }
                let _images = RestoreImages(moda_assets::engine_seam::installed());
                // Header and audio questions do not evaluate any painted frame.
                // Open the canvas only when a query actually needs its clock or layout.
                let evaluation = std::cell::OnceCell::new();
                let document = || -> Result<&crate::canvas::Document> {
                    if evaluation.get().is_none() {
                        let document = crate::canvas::Document::new_with_paints(scene, base, None, opened)?;
                        document.install_images()?;
                        let _ = evaluation.set(document);
                    }
                    Ok(evaluation.get().unwrap())
                };
                let mut answers = vec![Value::Null; questions.len()];
                let mut bounds = None;
                let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
                for (index, q) in questions.iter().enumerate() {
                    if q.kind == "audio" {
                        answers[index] = audio_answer(audio.get().unwrap(), q)?;
                        continue;
                    }
                    if q.kind == "node" && !document()?.has_node(&q.name) {
                        if worlds.get().is_none() {
                            let _ = worlds.set(worlds::Worlds::new(document()?, base, opened)?);
                        }
                        if let Some(owner) = worlds.get().unwrap().owner(&q.name)? {
                            groups.entry(owner).or_default().push((index, q));
                            continue;
                        }
                    }
                    ensure!(
                        q.read.as_deref() != Some("rig"),
                        anyhow::anyhow!("ask: rig reads require a 3D scene")
                            .context(crate::failure::FailureKind::Requires3dScene)
                    );
                    ensure!(
                        q.instance.is_none() && q.camera.is_none(),
                        anyhow::anyhow!("ask: canvas nodes have no instance or camera selector")
                            .context(crate::failure::FailureKind::Requires3dScene)
                    );
                    let mut values = Vec::with_capacity(q.times.len());
                    for time in &q.times {
                        let request = vork_time::Request::from(time);
                        values.push(if q.kind == "image" {
                            let image = scene.images.get(&q.name)
                                .with_context(|| format!("ask: unknown image {:?}", q.name))?;
                            info::image_info(image, base, opened, scene.render.fps, info::StillAxes::CanvasPaint, || {
                                document()?.measure_image_time(&q.name, image, &request)
                            })?
                        } else {
                            let document = document()?;
                            let bounds = bounds.get_or_insert_with(|| document.bounds_batch(questions.iter()
                                .filter(|q| q.kind == "node" && q.read.as_deref() != Some("transform"))
                                .map(|q| q.name.as_str())));
                            document.measure(
                                &q.name,
                                &q.kind,
                                q.read.as_deref().unwrap_or(""),
                                &request,
                                bounds,
                            )?
                        });
                    }
                    answers[index] = q.shape(values)?;
                }
                for (owner, group) in groups {
                    let worlds = worlds.get().unwrap();
                    let Value::Array(values) = answer_at(
                        worlds.cpu(owner)?,
                        group.iter().map(|(_, question)| *question),
                        Default::default(),
                        |request, screen| worlds.at(owner, document()?, request, screen),
                    )? else {
                        bail!("ask: internal answer error: expected a batch of world answers");
                    };
                    ensure!(group.len() == values.len(), "ask: internal answer error: incomplete world batch");
                    for ((index, _), value) in group.into_iter().zip(values) {
                        answers[index] = value;
                    }
                }
                Ok(Value::Array(answers))
            }
        }
    }
}

pub(crate) struct ScreenPlacement {
    pub matrix: glam::DMat4,
    pub size: [u32; 2],
    pub capture: [u32; 2],
}

fn answer(scene: &CpuScene, questions: Vec<Question>, gpu: std::collections::BTreeMap<(usize, usize), Value>) -> Result<Value> {
    answer_at(scene, questions.iter(), gpu, |request, _| Ok(Some((request.clone(), None))))
}

fn answer_at<'a>(
    scene: &CpuScene,
    questions: impl Iterator<Item = &'a Question> + Clone,
    mut gpu: std::collections::BTreeMap<(usize, usize), Value>,
    at: impl Fn(&vork_time::Request, bool) -> Result<Option<(vork_time::Request, Option<ScreenPlacement>)>>,
) -> Result<Value> {
    let audio = questions
        .clone()
        .any(|q| q.kind == "audio")
        .then(|| crate::audio::Mix::new_in(&scene.scene, &scene.base, &scene.opened))
        .transpose()?;
    // A transform and a rig read at the same time must share the same sampled pose.
    // Register the requested rows before the first question at each time is answered.
    let mut requested = Vec::<(_, crate::animation::ik::Misses)>::new();
    for q in questions.clone().filter(|q| q.read.as_deref() == Some("rig")) {
        let node = scene.node(&q.name)?;
        let count = scene.nodes[node].node.rig.len();
        for time in &q.times {
            if let Some((request, _)) = at(&vork_time::Request::from(time), false)? {
                let instant = request.exact()?;
                let index = requested.iter().position(|(time, _)| *time == instant).unwrap_or_else(|| {
                    requested.push((instant, Default::default()));
                    requested.len() - 1
                });
                requested[index].1.entry(node).or_insert_with(|| vec![None; count]);
            }
        }
    }
    let mut poses = Vec::<(_, Pose, Option<crate::animation::ik::Misses>)>::new();
    let mut result = Vec::new();
    for (index, question) in questions.enumerate() {
        if question.kind == "audio" {
            result.push(audio_answer(audio.as_ref().unwrap(), question)?);
            continue;
        }
        let mut per_time = Vec::with_capacity(question.times.len());
        for (time_index, time) in question.times.iter().enumerate() {
            if let Some(value) = gpu.remove(&(index, time_index)) {
                per_time.push(value);
                continue;
            }
            let read = question.read.as_deref();
            let Some((request, placement)) = at(&vork_time::Request::from(time), read == Some("screen"))
                .with_context(|| format!("ask: {} of node {:?}", read.unwrap_or("read"), question.name))? else {
                per_time.push(Value::Null);
                continue;
            };
            let instant = request.exact()?;
            let pose_index =
                if let Some(i) = poses.iter().position(|(t, _, _)| *t == instant) {
                    i
                } else {
                    let mut misses = requested.iter().position(|(time, _)| *time == instant)
                        .map(|i| requested.swap_remove(i).1);
                    let pose = scene.sample_with_rig_misses(&request, misses.as_mut())?;
                    poses.push((instant, pose, misses));
                    poses.len() - 1
                };
            let pose = &poses[pose_index].1;
            let value = match question.kind.as_str() {
                "node" => {
                    let node = scene.node(&question.name)?;
                    match question.read.as_deref().unwrap() {
                        "transform" => {
                            let placements = if question.instance.is_none() {
                                vec![(glam::Mat4::IDENTITY, 0.)]
                            } else {
                                scene.placements(node, pose, question.instance)?
                            };
                            let values=placements.into_iter().map(|(local,offset)| -> Result<Value> {
                                let shifted;
                                let pose=if offset==0. {pose} else {shifted=scene.sample_offset(&request,offset)?; &shifted};
                                let matrix=pose.worlds[node]*local;
                                ensure!(matrix.is_finite(),"ask: transform is not finite; correct the node or its animation");
                                Ok(json!(matrix.to_cols_array()))
                            }).collect::<Result<Vec<_>>>()?;
                            values.into_iter().next().unwrap_or(Value::Null)
                        }
                        "rig" => {
                            let misses = &poses[pose_index].2.as_ref().unwrap()[&node];
                            let rows = pose.nodes[node].node.rig.iter().zip(misses)
                                .map(|(record, miss)| json!({
                                    "name": record.name,
                                    "ik": record.ik,
                                    "weight": record.weight,
                                    "reached": miss.map(|distance| distance <= 0.001),
                                    "miss_distance": miss,
                                }))
                                .collect();
                            Value::Array(rows)
                        }
                        "bounds" => scene
                            .bounds(node, pose, &request, question.instance)?
                            .map_or(Value::Null, |(lo, hi)| {
                                json!([lo.to_array(), hi.to_array()])
                            }),
                        "screen" => screen(
                            &scene,
                            node,
                            pose,
                            &request,
                            question.instance,
                            question.camera.as_deref(),
                            placement.as_ref(),
                        )?,
                        _ => unreachable!(),
                    }
                }
                "buffer" => {
                    scene.buffer(&question.name, question.read.is_some(), question.range)?
                }
                "image" => scene.image_info(&question.name, pose, &request)?,
                "field" => fields::read(scene, pose, &request, &question.name)?,
                "view" => match question.read.as_deref() {
                    None => scene.camera_view(pose)?,
                    Some("target") => scene.camera_target(pose)?,
                    _ => unreachable!(),
                },
                "ray" => scene.ray(pose, &request, question.ray.as_ref().unwrap())?,
                other => bail!("not built yet: {other} answers"),
            };
            per_time.push(value);
        }
        result.push(question.shape(per_time)?);
    }
    Ok(json!(result))
}

fn screen(
    scene: &CpuScene,
    node: usize,
    pose: &Pose,
    request: &vork_time::Request,
    instance: Option<usize>,
    camera: Option<&str>,
    placement: Option<&ScreenPlacement>,
) -> Result<Value> {
    let Some(bounds) = scene.bounds(node, pose, request, instance)? else {
        return Ok(Value::Null);
    };
    let (view, projection, calibration) = scene.camera(pose, camera, request.numeric()?)?;
    let corners = spatial::corners(bounds).map(|p| view.transform_point3(p));
    let near = corners.iter().map(|p| -p.z).fold(f32::INFINITY, f32::min);
    let far = corners
        .iter()
        .map(|p| -p.z)
        .fold(f32::NEG_INFINITY, f32::max);
    if far < 0. {
        return Ok(Value::Null);
    }
    // Clip perspective bounds crossing either the camera or authored near plane.
    // Wholly forward boxes entirely outside the render clip range retain their
    // geometric extent; orthographic projection is linear and needs no clipping.
    let clip_start = calibration[1][0];
    let clip = (calibration[1][2] == 0.
        && (near <= 0. || (near <= clip_start && far >= clip_start)))
        .then_some(clip_start);
    let mut points = corners.to_vec();
    if let Some(depth) = clip {
        let plane = -depth;
        points.retain(|p| p.z <= plane);
        for i in 0..8 {
            for bit in [1, 2, 4] {
                let j = i ^ bit;
                if j <= i {
                    continue;
                }
                let a = corners[i];
                let b = corners[j];
                if (a.z < plane && b.z > plane) || (b.z < plane && a.z > plane) {
                    let mut intersection = a + (b - a) * ((plane - a.z) / (b.z - a.z));
                    intersection.z = plane;
                    points.push(intersection);
                }
            }
        }
        ensure!(
            !points.is_empty(),
            "ask: crossing bounds do not reach the camera near plane; decrease clip_start"
        );
    }
    let [width, height] = pose.render.resolution.map(|v| v as f64);
    let mut box_ = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut capture_box = box_;
    for point in points {
        let p = projection * point.extend(1.);
        let x = (f64::from(p.x) / f64::from(p.w) + 1.) * width * 0.5;
        let y = (1. - f64::from(p.y) / f64::from(p.w)) * height * 0.5;
        ensure!(
            x.is_finite() && y.is_finite(),
            "ask: screen projection is not finite; move the node clear of the camera plane"
        );
        // The standard camera's physical aperture lies inside this ellipse;
        // polygonal blades only reduce its extent. Project every possible lens
        // origin, including the zero-blur plane at the evaluated focus depth.
        let aperture = f64::from(calibration[2][0]);
        let defocus = if aperture > 0. {
            (1. / f64::from(-point.z) - 1. / f64::from(calibration[2][1])).abs() * aperture
        } else {
            0.
        };
        let ratio = f64::from(calibration[3][0]);
        let dx = defocus * f64::from(calibration[0][0]) * width * 0.5 / ratio.max(1.);
        let dy = defocus * f64::from(calibration[0][1]) * height * 0.5 * ratio.min(1.);
        let (x, y, dx, dy) = if let Some(placement) = placement {
            capture_box[0] = capture_box[0].min(x - dx);
            capture_box[1] = capture_box[1].min(y - dy);
            capture_box[2] = capture_box[2].max(x + dx);
            capture_box[3] = capture_box[3].max(y + dy);
            let matrix = placement.matrix;
            let center = matrix.transform_point3(glam::DVec3::new(x, y, 0.));
            let radius = matrix.x_axis.abs() * dx + matrix.y_axis.abs() * dy;
            (center.x, center.y, radius.x, radius.y)
        } else {
            (x, y, dx, dy)
        };
        box_[0] = box_[0].min(x - dx);
        box_[1] = box_[1].min(y - dy);
        box_[2] = box_[2].max(x + dx);
        box_[3] = box_[3].max(y + dy);
    }
    let [width, height] = placement.map_or([width, height], |p| p.size.map(f64::from));
    let mut screen = screen_box(box_, width, height)?;
    if let Some(placement) = placement {
        screen["inside"] = json!(capture_inside(placement, capture_box));
    }
    screen["depth"] = json!([near.max(clip.unwrap_or(0.)), far]);
    Ok(screen)
}

pub(crate) fn screen_box(mut box_: [f64; 4], width: f64, height: f64) -> Result<Value> {
    box_ = [
        box_[0].floor(),
        box_[1].floor(),
        box_[2].ceil(),
        box_[3].ceil(),
    ];
    ensure!(
        box_.iter()
            .all(|v| *v >= i64::MIN as f64 && *v < i64::MAX as f64),
        "ask: projected bounds exceed integer pixel coordinates; move the node farther from the camera"
    );
    let area = (box_[2] - box_[0]) * (box_[3] - box_[1]);
    let inside = if area > 0. {
        ((box_[2].min(width) - box_[0].max(0.)).max(0.)
            * (box_[3].min(height) - box_[1].max(0.)).max(0.)
            / area)
            .clamp(0., 1.)
    } else {
        0.
    };
    Ok(json!({"box":box_.map(|v| v as i64),"inside":inside}))
}

/// Clip the projected pixel footprint in the source image first. Otherwise
/// a rotated output box can overlap the capture even for a wholly missed object.
fn capture_inside(placement: &ScreenPlacement, bounds: [f64; 4]) -> f64 {
    use glam::DVec3;
    let [left, top, right, bottom] = [bounds[0].floor(), bounds[1].floor(), bounds[2].ceil(), bounds[3].ceil()];
    let [w, h] = placement.capture.map(f64::from);
    let [x0, y0, x1, y1] = [left.max(0.), top.max(0.), right.min(w), bottom.min(h)];
    if x0 >= x1 || y0 >= y1 {
        return 0.;
    }
    let matrix = placement.matrix;
    let determinant = matrix.x_axis.x * matrix.y_axis.y - matrix.x_axis.y * matrix.y_axis.x;
    let area = (right - left) * (bottom - top) * determinant.abs();
    if !(area > 0.) {
        return 0.;
    }
    let mut polygon = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|(x, y)| {
        matrix.transform_point3(DVec3::new(x, y, 0.)).truncate()
    }).to_vec();
    let [width, height] = placement.size.map(f64::from);
    let mut clipped = Vec::with_capacity(8);
    for (axis, edge, sign) in [(0, 0., 1.), (1, 0., 1.), (0, width, -1.), (1, height, -1.)] {
        let Some(&last) = polygon.last() else { return 0. };
        let mut previous = last;
        for &point in &polygon {
            let a = sign * (previous[axis] - edge);
            let b = sign * (point[axis] - edge);
            if (a < 0.) != (b < 0.) {
                let mut crossing = previous.lerp(point, a / (a - b));
                crossing[axis] = edge;
                clipped.push(crossing);
            }
            if b >= 0. {
                clipped.push(point);
            }
            previous = point;
        }
        std::mem::swap(&mut polygon, &mut clipped);
        clipped.clear();
    }
    let Some(&origin) = polygon.first() else { return 0. };
    let twice = polygon.windows(2).map(|edge| (edge[0] - origin).perp_dot(edge[1] - origin)).sum::<f64>();
    (twice.abs() * 0.5 / area).clamp(0., 1.)
}

fn audio_answer(mix: &crate::audio::Mix, question: &Question) -> Result<Value> {
    let mut per_time = Vec::with_capacity(question.times.len());
    for time in &question.times {
        let root = mix.node(&question.name)?;
        let [start, end] = question.window.unwrap();
        if question.read.as_deref() == Some("spectrum") {
            use vork_limits::MAX_SPECTRUM_SAMPLES;
            ensure!(
                (end - start) * vork_audio::SAMPLE_RATE as f64 <= MAX_SPECTRUM_SAMPLES as f64 + 1e-7,
                "audio: spectrum window must contain at most {MAX_SPECTRUM_SAMPLES} samples"
            );
        }
        let frames = mix.render(time.as_f64() + start, time.as_f64() + end, Some(root))?;
        let value = if question.read.is_none() {
            if let Some(file) = &question.file {
                ensure!(
                    question.times.len() == 1,
                    "audio: writing requires one time per file"
                );
                ensure!(
                    Path::new(file)
                        .extension()
                        .is_some_and(|x| x.eq_ignore_ascii_case("wav")),
                    "audio: samples write to a .wav file"
                );
                vork_audio::write_wav(Path::new(file), &frames)?;
                json!({"file": file})
            } else {
                json!({"sample_rate": vork_audio::SAMPLE_RATE, "channels": ["L", "R"], "samples": frames})
            }
        } else if question.read.as_deref() == Some("loudness") {
            let level = vork_audio::loudness(&frames);
            json!({"rms": level.rms, "peak": level.peak,
                "rms_dbfs": (level.rms > 0.).then(|| 20. * level.rms.log10()),
                "peak_dbfs": (level.peak > 0.).then(|| 20. * level.peak.log10())})
        } else {
            json!({"magnitudes": vork_audio::spectrum(&frames)?, "frequency_step": vork_audio::SAMPLE_RATE as f64 / frames.len() as f64})
        };
        if question.read.is_some() {
            if let Some(file) = &question.file {
                ensure!(
                    question.times.len() == 1,
                    "audio: writing requires one time per file"
                );
                std::fs::write(file, serde_json::to_vec(&value)?)?;
                per_time.push(json!({"file": file}));
            } else {
                per_time.push(value);
            }
        } else {
            per_time.push(value);
        }
    }
    question.shape(per_time)
}
fn audio_answers(mix: &crate::audio::Mix, questions: Vec<Question>) -> Result<Value> {
    Ok(Value::Array(
        questions
            .iter()
            .map(|q| audio_answer(mix, q))
            .collect::<Result<Vec<_>>>()?,
    ))
}


#[cfg(test)]
mod answer_shape_tests {
    use super::*;

    #[test]
    fn a_successful_answer_has_one_value_per_requested_time() -> Result<()> {
        let scalar = Question::parse(&json!({"buffer": "result", "at": 1}))?;
        let many = Question::parse(&json!({"buffer": "result", "at": [1, 2]}))?;
        for (question, counts) in [(&scalar, [0, 2]), (&many, [1, 3])] {
            for count in counts {
                let error = question.shape(vec![Value::Null; count]).unwrap_err();
                assert!(error.to_string().contains("ask: internal answer error for buffer \"result\""));
            }
        }
        assert_eq!(scalar.shape(vec![Value::Null])?, Value::Null);
        assert_eq!(many.shape(vec![json!(1), json!(2)])?, json!([1, 2]));
        Ok(())
    }
}
