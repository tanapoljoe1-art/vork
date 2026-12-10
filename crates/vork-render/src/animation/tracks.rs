//! Shared numeric curve sampling for authored v2 tracks and imported glTF clips.
use anyhow::{Context, Result, ensure};
use glam::Quat;
use std::collections::{HashMap, HashSet};
use vork_scene::v2;
mod bounds;
mod exact;
mod weights;
mod rig_controls;
mod clocks;
mod sound;
use clocks::ClockSpec;
pub(crate) use clocks::ClockNode;
pub(crate) use sound::{BindingPlan, Gain, GainTile, SoundClock, SoundPlan, SoundScratch};
use vork_time::exact::Germ;

/// A clock-valued track: its keys are exact seconds or rates, not IEEE numbers.
pub(super) fn is_clock_track(path: &[String]) -> bool {
    matches!(path, [root, _, field] if root == "images" && field == "time")
        || matches!(path, [.., time, speed] if time == "time" && speed == "speed")
}

fn hermite_basis<T>(u: T, one: T, two: T, three: T) -> [T; 4]
where T: Clone + std::ops::Add<Output=T> + std::ops::Sub<Output=T> + std::ops::Mul<Output=T> {
    let u2 = u.clone() * u.clone();
    let u3 = u2.clone() * u.clone();
    [two.clone()*u3.clone()-three.clone()*u2.clone()+one,
        u3.clone()-two.clone()*u2.clone()+u,
        three*u2.clone()-two*u3.clone(), u3-u2]
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Interpolation {
    Step,
    Linear,
    Cubic,
}
/// A run of a curve's keys (its times, or its values) in a store of `f32` that many curves share. It reads as
/// the slice it is. A curve made on its own has a store of its own; a compiled plan moves its tracks' keys into
/// one store, in flat track order ([`Plan::gather_keys`]), so sampling the tracks in order reads memory in order
/// wherever the allocator put each curve when it was made.
#[derive(Clone)]
pub(crate) struct Keys {
    store: std::sync::Arc<Vec<f32>>,
    start: usize,
    len: usize,
}
impl std::ops::Deref for Keys {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.store[self.start..self.start + self.len]
    }
}
impl From<Vec<f32>> for Keys {
    fn from(keys: Vec<f32>) -> Self {
        Self { len: keys.len(), start: 0, store: std::sync::Arc::new(keys) }
    }
}
/// Cubic samples use glTF's [incoming tangent, value, outgoing tangent] packing.
#[derive(Clone)]
pub(crate) struct Curve {
    pub times: Keys,
    pub values: Keys,
    pub width: usize,
    pub interpolation: Interpolation,
    pub rotation: bool,
    /// Rotation keyed as XYZ Euler angles: each angle interpolates on its own
    /// (so a spin past 180° is two keys) and converts to a quaternion per sample.
    /// `values` then holds three angles per key; samples are still quaternions.
    pub euler: bool,
}
impl Curve {
    pub fn duration(&self) -> f32 {
        *self.times.last().unwrap()
    }
    pub fn sample(&self, time: f32, out: &mut Vec<f32>) {
        out.resize(self.width, 0.);
        self.sample_interval::<false>(time, self.times.partition_point(|v| *v <= time), out);
    }
    /// COMPARE fuses change detection into ordinary component writes. Rotations compare only
    /// after normalization, through the caller's scratch sample instead.
    fn sample_interval<const COMPARE: bool>(&self, time: f32, upper: usize, out: &mut [f32]) -> bool {
        debug_assert!(!COMPARE || !self.rotation);
        let a = upper.saturating_sub(1);
        let b = upper.min(self.times.len() - 1);
        let dt = self.times[b] - self.times[a];
        let u = key_fraction(time, self.times[a], dt);
        let cubic = self.interpolation == Interpolation::Cubic;
        let stride = if self.euler { 3 } else { self.width };
        let value = |key: usize, part: usize, k: usize| {
            self.values[(key * if cubic { 3 } else { 1 } + part) * stride + k]
        };
        if self.euler {
            let angle = |k: usize| if cubic {
                let [h00,h10,h01,h11] = hermite_basis(u,1.,2.,3.);
                h00 * value(a, 1, k) + h10 * dt * value(a, 2, k)
                    + h01 * value(b, 1, k) + h11 * dt * value(b, 0, k)
            } else if self.interpolation == Interpolation::Step {
                value(a, 0, k)
            } else {
                linear_key(value(a, 0, k), value(b, 0, k), u)
            };
            let euler = v2::Rotation::Euler { euler: [angle(0), angle(1), angle(2)] };
            out.copy_from_slice(&euler.quaternion());
            return false;
        }
        debug_assert_eq!(out.len(), self.width);
        let mut changed = false;
        if self.rotation && self.interpolation == Interpolation::Linear {
            let q = |i| Quat::from_array(std::array::from_fn(|k| value(i, 0, k))).normalize();
            out.copy_from_slice(&q(a).slerp(q(b), u).normalize().to_array());
            return false;
        }
        for (k, out) in out.iter_mut().enumerate() {
            let next = if cubic {
                let [h00,h10,h01,h11] = hermite_basis(u,1.,2.,3.);
                h00 * value(a, 1, k)
                    + h10 * dt * value(a, 2, k)
                    + h01 * value(b, 1, k)
                    + h11 * dt * value(b, 0, k)
            } else if self.interpolation == Interpolation::Step {
                value(a, 0, k)
            } else {
                linear_key(value(a, 0, k), value(b, 0, k), u)
            };
            changed |= COMPARE && out.to_bits() != next.to_bits();
            *out = next;
        }
        if self.rotation {
            let q = Quat::from_array((&*out).try_into().unwrap());
            let q = if q.length_squared() > 0. {
                q
            } else {
                Quat::from_array(std::array::from_fn(|k| value(a, usize::from(cubic), k)))
            };
            out.copy_from_slice(&q.normalize().to_array());
        }
        changed
    }

    /// Compile explicit glTF CUBICSPLINE derivatives once.
    pub fn authored(
        track: &v2::Track,
        rotation: bool,
        times: Vec<f32>,
        values: impl AsRef<[serde_json::Value]>,
    ) -> Result<Self> {
        let values = values.as_ref();
        ensure!(!values.is_empty(), "track needs values");
        let euler = rotation && values[0].get("euler").is_some();
        let angles = |value: &serde_json::Value| -> Result<Vec<f32>> {
            let angles = value.get("euler").context("a rotation track's keys are all [x,y,z,w] or all {\"euler\": [x,y,z]}")?;
            let angles = components(angles)?;
            ensure!(angles.len() == 3, "euler rotation needs [x,y,z] radians");
            Ok(angles)
        };
        let components = |value:&serde_json::Value| -> Result<Vec<f32>> {
            if is_clock_track(&track.path) {
                let value=value.as_array().filter(|v|v.len()==1).map_or(value,|v|&v[0]);
                Ok(vec![serde_json::from_value::<vork_time::Clock>(value.clone())?.as_f32()])
            } else {components(value)}
        };
        let width = if euler { 3 } else { components(&values[0])?.len() };
        let mut flat = Vec::with_capacity(values.len() * width);
        for value in values {
            let value = if euler { angles(value)? } else { components(value)? };
            ensure!(value.len() == width, "track value shape mismatch");
            flat.extend(value);
        }
        if euler {
            let mut curve = Self::numeric(track, false, times, flat, 3)?;
            curve.rotation = true;
            curve.euler = true;
            curve.width = 4;
            return Ok(curve);
        }
        Self::numeric(track, rotation, times, flat, width)
    }
    fn numeric(
        track: &v2::Track,
        rotation: bool,
        times: Vec<f32>,
        values: Vec<f32>,
        width: usize,
    ) -> Result<Self> {
        let path = v2::display_path(&track.path);
        let clock=is_clock_track(&track.path);
        ensure!(
            width > 0
                && !times.is_empty()
                && values.len() == times.len() * width * if matches!(track.interpolation, v2::Interpolation::Cubic) { 3 } else { 1 }
                && (clock || (times.iter().all(|v|v.is_finite()) && (if matches!(track.interpolation,v2::Interpolation::Step) {times.windows(2).all(|v|v[0]<=v[1])}else{times.windows(2).all(|v|v[0]<v[1])}) && values.iter().all(|v|v.is_finite()))),
            "invalid numeric track {path}"
        );
        ensure!(
            !rotation
                || (width == 4
                    && values
                        .chunks_exact(width)
                        .enumerate()
                        .filter(|(i, _)| !matches!(track.interpolation, v2::Interpolation::Cubic) || i % 3 == 1)
                        .all(|(_, v)| Quat::from_slice(v).length_squared() > 0.)),
            "invalid quaternion track"
        );
        let interpolation = match track.interpolation {
            v2::Interpolation::Step => Interpolation::Step,
            v2::Interpolation::Linear => Interpolation::Linear,
            v2::Interpolation::Cubic => Interpolation::Cubic,
        };
        Ok(Self {
            times: times.into(),
            values: values.into(),
            width,
            interpolation,
            rotation,
            euler: false,
        })
    }
}

fn components(value: &serde_json::Value) -> Result<Vec<f32>> {
    let values = if let Some(array) = value.as_array() {
        array
            .iter()
            .map(|v| v.as_f64().context("numeric track component"))
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![value.as_f64().context("numeric track value")?]
    };
    ensure!(
        values.iter().all(|v| (*v as f32).is_finite()),
        "track values must be finite"
    );
    Ok(values.into_iter().map(|v| v as f32).collect())
}

fn key_fraction(time: f32, start: f32, duration: f32) -> f32 {
    if duration > 0. {
        ((time - start) / duration).clamp(0., 1.)
    } else {
        0.
    }
}

fn linear_key(a: f32, b: f32, u: f32) -> f32 {
    a * (1. - u) + b * u
}

fn blend_scalar(base: f32, sample: f32, weight: f32, additive: bool) -> f32 {
    if additive {
        base + weight * sample
    } else {
        base + weight * (sample - base)
    }
}

/// How an additive layer combines with the value below it (Blender NLA Combine).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Combine {
    /// Offsets add: translation, weights, scalars.
    Add,
    /// Scale multiplies: base × sample^weight.
    Multiply,
    /// Quaternions post-multiply: base × slerp(identity, sample, weight).
    Rotation,
}
/// The one local blend native, imported and retargeted writes share. Replace
/// moves toward the sample (Blender NLA Replace; scale interpolates through
/// zero); combine follows Blender NLA Combine for the value's kind: it adds a
/// translation, post-multiplies the shortest-arc weighted rotation delta, and
/// applies the weighted scale ratio, a negative multiplier's sign whole. Zero
/// weight keeps the input exactly.
pub(crate) fn blend(base: &mut [f32], sample: &[f32], weight: f32, additive: bool, kind: Combine) {
    if weight == 0. {
        return;
    }
    if kind == Combine::Rotation {
        let current = Quat::from_slice(base);
        let sampled = Quat::from_slice(sample).normalize();
        let result = if additive {
            current * Quat::IDENTITY.slerp(sampled, weight)
        } else {
            current.slerp(sampled, weight)
        };
        base.copy_from_slice(&result.normalize().to_array());
        return;
    }
    for (base, sample) in base.iter_mut().zip(sample) {
        *base = match (additive, kind) {
            (true, Combine::Multiply) => *base * sample.signum() * sample.abs().powf(weight),
            _ => blend_scalar(*base, *sample, weight, additive),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn file_buffer_times_are_checked_after_decode() -> Result<()> {
        let base = std::env::temp_dir().join(format!("vork-track-times-{}", std::process::id()));
        std::fs::create_dir_all(&base)?;
        let result = (|| -> Result<()> {
            {
                for (times, valid) in [
                    (vec![], false),
                    (vec![0., 1., 2.], false),
                    (vec![-1., 1.], false),
                    (vec![0., f32::NAN], false),
                    (vec![0., f32::INFINITY], false),
                    (vec![1., 0.], false),
                    (vec![0., 0.], false),
                    (vec![0., 1.], true),
                ] {
                    let bytes: Vec<_> = times.iter().flat_map(|t| t.to_le_bytes()).collect();
                    std::fs::write(base.join("times.bin"), bytes)?;
                    // Buffer-backed keys are numeric; names and switches are inline pairs.
                    let scene: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
                        "version":2,"nodes":[{"type":"camera","name":"cam","material":"optics"}],
                        "materials":{"optics":{"program":"std/camera"}},
                        "buffers":{"t":{"type":"f32","file":"times.bin"},"v":{"type":"f32","data":[0,1]}},
                        "animation":[{"tracks":[{"path":["materials","optics","inputs","lens"],"keys":{"times":"t","values":"v"},"interpolation":"STEP"}]}]
                    }))?;
                    scene.validate()?;
                    assert_eq!(
                        Plan::compile(&scene, &base).is_ok(),
                        valid,
                        "times={times:?}"
                    );
                }
            }
            Ok(())
        })();
        std::fs::remove_dir_all(base)?;
        result
    }

    #[test]
    fn local_blend_keeps_signed_scale_rules_and_zero_weight_keeps_the_input() {
        let blended = |base: [f32; 3], sample: [f32; 3], weight: f32, additive: bool| {
            let mut value = base;
            blend(&mut value, &sample, weight, additive, Combine::Multiply);
            value
        };
        // Replace interpolates signed scale through zero.
        assert_eq!(blended([1., 2., 1.], [-1., 2., 1.], 0.5, false), [0., 2., 1.]);
        // Combine applies a negative multiplier's sign whole at nonzero weight.
        let half = blended([1., 2., 1.], [-4., 1., 1.], 0.5, true);
        assert!((half[0] + 2.).abs() < 1e-6, "{half:?}");
        // Zero weight preserves the input, a negative multiplier included.
        for additive in [false, true] {
            assert_eq!(blended([1., 2., 3.], [-4., -1., 0.], 0., additive), [1., 2., 3.]);
            let mut q = Quat::from_rotation_x(0.3).to_array();
            let before = q;
            blend(&mut q, &Quat::from_rotation_y(2.).to_array(), 0., additive, Combine::Rotation);
            assert_eq!(q, before);
        }
    }

    #[test]
    fn cubic_derivatives_are_scaled_by_segment_duration() -> Result<()> {
        let track: v2::Track = vork_scene::v2::from_test_value(
            serde_json::json!({"path":["materials","optics","inputs","lens"],"keys":[[0,0,0,2],[2,2,0,0]],"interpolation":"CUBICSPLINE"}),
        )?;
        let v2::Values::Inline(values) = &track.values else { unreachable!() };
        let curve = Curve::authored(&track, false, vec![0., 2.], values)?;
        let mut value = vec![];
        curve.sample(1., &mut value);
        assert_eq!(value, [1.5]);
        curve.sample(-1., &mut value);
        assert_eq!(value, [0.]);
        curve.sample(3., &mut value);
        assert_eq!(value, [2.]);
        Ok(())
    }
    #[test]
    fn additive_layers_combine_like_nla_and_replacement_is_ordered() {
        let x = Quat::from_rotation_x(0.7);
        let y = Quat::from_rotation_y(0.4);
        let mut base = x.to_array();
        blend(&mut base, &y.to_array(), 0.5, true, Combine::Rotation);
        // The offset turns about the current local axes (post-multiply).
        assert!(
            Quat::from_array(base)
                .dot(x * Quat::IDENTITY.slerp(y, 0.5))
                .abs()
                > 0.99999
        );
        let mut base = [10.];
        blend(&mut base, &[20.], 0.5, false, Combine::Add);
        blend(&mut base, &[4.], 0.5, true, Combine::Add);
        assert_eq!(base, [17.]);
        let mut scale = [2.];
        blend(&mut scale, &[4.], 0.5, true, Combine::Multiply);
        assert_eq!(scale, [4.]);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Sample {
    Numeric(smallvec::SmallVec<[f32; 4]>),
    String(std::sync::Arc<str>),
    Bool(bool),
    Style(std::sync::Arc<super::style::StyleValue>),
}
impl Sample {
    /// Short numeric values stay beside their tag in sample order; wider inputs spill normally.
    pub(crate) fn numeric(values: Vec<f32>) -> Self {
        Self::Numeric(values.into())
    }
}

#[derive(Clone)]
pub(crate) enum Channel {
    Style(super::style::StyleTrack),
    /// The curve itself, in the track: its keys are in a store ([`Keys`]), so reaching them is no pointer chase
    /// through a curve allocated on its own.
    Numeric(Curve),
    Discrete {
        times: Vec<f32>,
        values: Vec<Sample>,
    },
}
#[derive(Clone, Copy)]
pub(crate) struct AssetTarget {
    pub asset: usize,
    pub node: usize,
    pub property: gltf::animation::Property,
    pub component: Option<usize>,
}
#[derive(Clone)]
pub(crate) struct PropertyTrack {
    /// The authored target; None for a glTF clip channel (asset targets only).
    pub target: Option<v2::TrackTarget>,
    channel: Channel,
    time_curve: Option<std::sync::Arc<exact::DeferredTimeCurve>>,
    camera_keys: Option<Vec<vork_time::exact::Rational>>,
    discrete_keys: Option<std::sync::Arc<exact::DiscreteKeys>>,
    weight_target: Option<usize>,
    asset_targets: Vec<AssetTarget>,
    asset_visibility: Option<(usize, usize)>,
    node_targets: Vec<NodeBinding>,
    material_targets: Option<Vec<usize>>,
}
/// How one track is read at one sample.
struct TrackRead<'a> {
    /// The key interval, when the track's keys are read exactly.
    upper: Option<usize>,
    /// The layer's exact local instant, for a channel that reads it.
    exact_local: Option<&'a Germ>,
}
impl CompiledLayer {
    /// A looping layer's numeric local time, wrapped into its tracks' key span.
    /// A scene-clock layer's numeric local time at scene time `scene`: its
    /// affine clock, then its loop. Playback reads scene layers here.
    pub(super) fn scene_local(&self, scene: f32) -> f32 {
        self.looped(self.source.offset + scene * self.source.speed)
    }
    fn looped(&self, local: f32) -> f32 {
        match self.span {
            Some((a, b)) if self.source.looping && b > a => a + (local - a).rem_euclid(b - a),
            _ => local,
        }
    }
}
#[derive(Clone)]
pub(crate) struct CompiledLayer {
    pub source: v2::Layer,
    pub tracks: Vec<PropertyTrack>,
    span: Option<(f32, f32)>,
    time_span: Option<std::sync::Arc<exact::TimeSpan>>,
    /// A node-owned layer: the owner's pre-order address (child indices from the root).
    owner: Option<Vec<usize>>,
    /// The owner's installed node index, bound by `mark_nodes`; sampled at its local time.
    pub owner_node: Option<usize>,
    /// Position in the owning node's authored animation list.
    owner_layer_ordinal: usize,
    /// Indices of the exact remap and the numeric reading used by ordinary channels.
    exact_domain: usize,
    numeric_domain: usize,
}
/// One immutable ordered layer plan. glTF import appends channels to these layers.
#[derive(Clone)]
pub(crate) struct MaterialBinding {
    pub slot: usize,
    pub parameter: usize,
    /// Reflected input storage; slot is an absolute word address when present.
    pub storage: Option<vork_slang::Type>,
    pub enum_tokens: Option<Vec<String>>,
    pub default: Sample,
    /// Instance time offset of this record copy: it is written at time + offset.
    pub offset: f32,
}

type MaterialBindingKey = (usize, usize, Option<vork_slang::Type>);

#[cfg(test)]
thread_local! {
    static MATERIAL_BINDING_KEY_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MATERIAL_OFFSET_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl MaterialBinding {
    fn key(&self) -> MaterialBindingKey {
        #[cfg(test)]
        MATERIAL_BINDING_KEY_READS.with(|reads| reads.set(reads.get() + 1));
        (self.slot, self.parameter, self.storage)
    }
}

#[derive(Clone)]
pub(crate) struct Samples {
    values: Vec<Sample>,
    weights: Vec<f32>,
    layer_weights: Vec<f32>,
    pub render: Option<v2::Render>,
    material_values: Vec<Sample>,
    /// Each distinct node domain's local instant at this sample; `None` is an absent node (A7 rule 1).
    pub clocks: Vec<Option<Germ>>,
    scene_time: std::sync::OnceLock<Germ>,
    exact_times: exact::ExactTimes,
    /// Per track, how long the value it was last sampled to stands ([`Held`]). It is read from the track's keys
    /// each time the track is sampled, and from nothing else.
    held: Vec<Held>,
    /// For a consumer that asked for it ([`Plan::samples_naming_changes`]): the tracks whose value or weight the
    /// last sampling call changed, as flat track indices, ascending: that call's account of what changed. Each
    /// sampling call starts it again. `None` for a consumer that reads every value it uses each time (the 3D
    /// renderer, the sound mix): nothing is compared to make an account nobody reads.
    changed: Option<Vec<u32>>,
    /// Scratch for a rotation when changes are named: compare its normalized result with the retained
    /// sample. Ordinary numeric components compare their final bits while writing in place.
    scratch: Vec<f32>,
}
impl Samples {
    /// The tracks whose value or weight the last sampling call changed (flat track indices, ascending). A track
    /// the call did not consume (weight zero before and after) is not among them: nothing reads its value.
    /// Only samples made by [`Plan::samples_naming_changes`] have this account.
    pub(crate) fn changed(&self) -> &[u32] {
        self.changed.as_deref().expect("these samples were not asked to name what changes")
    }
}
/// How long a track's sampled value stands, as its keys say at the time it was sampled. While it stands and the
/// track's weight is the same, the track is not sampled and is not reported as changed.
///
/// Only spans where the sampler's own arithmetic returns the same bits are held: before the first key, after
/// the last, and between the keys of a stepped track. Two equal keys joined by a line or a cubic are sampled:
/// `a * (1 - u) + a * u` is not `a` for every `u`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Held {
    /// Not sampled yet, or the value moves with time.
    No,
    /// It stands while the layer's local time is in `[from, until)`: the keys around the time it was sampled at.
    Span { from: f32, until: f32 },
    /// A track whose keys are compared exactly: it stands while the same number of keys are at or before the
    /// layer's exact local time.
    Key(usize),
}
impl Channel {
    /// Whether the channel's value is the same at every time that has `upper` keys at or before it.
    fn constant_at(&self, upper: usize) -> bool {
        match self {
            Channel::Numeric(curve) => curve.interpolation == Interpolation::Step || upper == 0 || upper >= curve.times.len(),
            Channel::Style(track) => track.step || upper == 0 || upper >= track.times.len(),
            Channel::Discrete { .. } => true,
        }
    }
    /// The channel's key times.
    fn times(&self) -> &[f32] {
        match self {
            Channel::Numeric(curve) => &curve.times[..],
            Channel::Style(track) => &track.times,
            Channel::Discrete { times, .. } => times,
        }
    }
}
#[derive(Clone, Default)]
struct AssetBindings {
    transforms: Vec<(usize, AssetTarget, bool)>,
    visibility: Vec<(usize, usize)>,
}
/// Ordered track addresses and bindings consumed by one offset node/asset set.
pub(crate) struct NodeTracks {
    layers: Vec<(usize, usize, Vec<usize>)>, // layer, first flat track, selected flat tracks
    resets: Vec<usize>,
    bindings: Vec<(usize, usize, usize, usize)>,
    gated: Vec<usize>,
}

type MaterialTrackIndex = std::collections::BTreeMap<(String, String), Vec<(usize, usize)>>;

#[derive(Clone, Default)]
pub(crate) struct Plan {
    pub layers: Vec<CompiledLayer>,
    reset_bindings: Vec<NodeBinding>,
    asset_bindings: Vec<AssetBindings>,
    material_bindings: Vec<MaterialBinding>,
    material_binding_indices: HashMap<MaterialBindingKey, usize>,
    material_tracks: std::sync::OnceLock<MaterialTrackIndex>,
    material_offsets: Vec<f32>,
    material_offset_bits: HashSet<u32>,
    cameras: std::collections::BTreeMap<String, usize>,
    camera_tracks: bool,
    camera_cuts_suppressed: bool,
    camera_weight_animation: bool,
    discrete_tracks: bool,
    /// Node clocks (A7), one per installed node, bound by `mark_nodes`.
    clocks: Vec<ClockSpec>,
    domains: clocks::NodeDomains,
    exact_domains: usize,
    numeric_domains: usize,
    clock_names: Vec<String>,
    /// Flat index of each layer's first track, for clock-consumed tracks.
    layer_starts: Vec<usize>,
    has_clocks: bool,
    /// Footage image -> the node whose clock selects its frames.
    footage_owner: std::collections::BTreeMap<String, usize>,
    /// Per flat track, the installed node it evaluates for; an absent node's tracks are not sampled.
    subjects: Vec<Option<usize>>,
    /// Compile-time tables keyed by pre-order node address, resolved in `mark_nodes`.
    image_samplers: std::collections::BTreeMap<String, Vec<Vec<usize>>>,
    images_with_time: std::collections::BTreeSet<String>,
    source_lengths: std::collections::BTreeMap<Vec<usize>, vork_time::exact::Rational>,
}
impl Plan {
    #[cfg(test)]
    pub fn compile(scene: &v2::Scene, base: &std::path::Path) -> Result<Self> {
        Self::compile_in(scene, base, None, &Default::default())
    }
    /// A picture may read an audio source's length to infer a shared node clock.
    pub(crate) fn export_clock_lengths(scene: &v2::Scene, base: &std::path::Path, opened: &crate::footage::Opened)
        -> Result<Vec<(Vec<usize>, String)>>
    {
        let (_, _, lengths) = clocks::scene_tables(scene, base, opened)?;
        Ok(lengths.into_iter().map(|(path, length)| (path, length.to_string())).collect())
    }

    /// Compile within a document open: inferred spans come from the sources that open read
    /// (`opened`), the same ones installation uses.
    pub(crate) fn compile_in(
        scene: &v2::Scene,
        base: &std::path::Path,
        workspace: Option<&vork_std::modelling::Named<crate::buffers::AttributeData>>,
        opened: &crate::footage::Opened,
    ) -> Result<Self> {
        use std::collections::HashMap;
        let names: HashMap<_, _> = scene
            .animation
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.name.as_ref().map(|n| (n.as_str(), i)))
            .collect();
        let targets = scene.track_targets()?;
        let mut layers = Vec::new();
        for (source, targets) in scene.animation.iter().zip(targets) {
            layers.push(Self::compile_layer(scene, base, workspace, &names, source, source.tracks.as_deref().unwrap_or(&[]), targets, None)?);
        }
        for owned in scene.node_owned_layers()? {
            let source = v2::Layer::from_node(owned.layer);
            let mut layer = Self::compile_layer(scene, base, workspace, &names, &source, owned.layer.tracks.as_deref().unwrap_or(&[]), owned.targets, Some(owned.path))?;
            layer.owner_layer_ordinal = owned.ordinal;
            layers.push(layer);
        }
        let (image_samplers, images_with_time, source_lengths) = clocks::scene_tables(scene, base, opened)?;
        Self::finish_compile(layers, image_samplers, images_with_time, source_lengths)
    }
    #[allow(clippy::too_many_arguments)]
    fn compile_layer(
        scene: &v2::Scene,
        base: &std::path::Path,
        workspace: Option<&vork_std::modelling::Named<crate::buffers::AttributeData>>,
        names: &std::collections::HashMap<&str, usize>,
        source: &v2::Layer,
        source_tracks: &[v2::Track],
        targets: Vec<v2::TrackTarget>,
        owner: Option<Vec<usize>>,
    ) -> Result<CompiledLayer> {
        {
            ensure!(
                source.weight.is_finite() && source.offset.is_finite() && source.speed.is_finite(),
                "layer weight, offset and speed must be finite"
            );
            let mut tracks = Vec::new();
            let mut span: Option<(f32, f32)> = source.source_span;
            let time_slice = targets.iter().zip(source_tracks).any(|(target,track)| matches!(target, v2::TrackTarget::ImageTime {..} | v2::TrackTarget::Render(v2::RenderProperty::Camera)) || target.is_speed()
                || target.style_interpolation().is_some_and(|kind| matches!(&track.values,v2::Values::Inline(values)
                    if !((matches!(kind,v2::StyleInterpolation::Number | v2::StyleInterpolation::FontWeight) && values.iter().all(|v|v.is_number()))
                    || (kind==v2::StyleInterpolation::Paint && values.first().is_some_and(|v|v.is_array()))))))
                || source_tracks.iter().any(|track| matches!(track.interpolation, v2::Interpolation::Step) || matches!(&track.values,v2::Values::Inline(values) if values.first().is_some_and(|v| v.is_boolean() || v.is_string())));
            let mut clock_endpoints=if time_slice {source.source_clock_span.clone()}else{Vec::new()};
            let mut include = |clock: &vork_time::Clock| {
                let time = clock.as_f32();
                span = Some(span.map_or((time,time), |(lo,hi)| (lo.min(time),hi.max(time))));
                if time_slice { clock_endpoints.push(clock.clone()); }
            };
            for clock in &source.partition_span.endpoints { include(clock); }
            for buffer in &source.partition_span.buffers {
                let (times,width) = numeric_buffer(scene,buffer,base,workspace)?;
                ensure!(width == 1, "time buffer must be scalar");
                for &time in times.first().into_iter().chain(times.last()) {
                    ensure!(time.is_finite(), "time buffer must contain finite times");
                    include(&vork_time::Clock::binary(time));
                }
            }
            for (track, target) in source_tracks.iter().zip(targets) {
                use v2::{NodeProperty, TrackTarget};
                let rotation = matches!(
                    target,
                    TrackTarget::Node {
                        property: NodeProperty::Rotation,
                        ..
                    } | TrackTarget::Imported {
                        property: NodeProperty::Rotation,
                        ..
                    } | TrackTarget::Text {
                        property: v2::UnitProperty::Rotation,
                        ..
                    }
                );
                let times = match &track.times {
                    v2::Times::Inline(times) => times.clone(),
                    v2::Times::Buffer(name) => {
                        let (times, width) = numeric_buffer(scene, name, base, workspace)?;
                        ensure!(width == 1, "time buffer must be scalar");
                        times
                    }
                };
                if matches!(target,TrackTarget::ImageTime {..}|TrackTarget::Render(v2::RenderProperty::Camera)) || target.is_speed() || matches!(track.interpolation,v2::Interpolation::Step) {
                    exact::times(track,&times)?;
                } else {
                ensure!(
                    !times.is_empty()
                        && times.iter().all(|t| t.is_finite() && *t >= 0.)
                        && times.windows(2).all(|w| w[0] < w[1]),
                    "track {}: times must be non-empty, finite, >= 0 and strictly increasing",
                    v2::display_path(&track.path)
                );
                }
                let weight_target = if let TrackTarget::LayerWeight { layer } = &target {
                    Some(
                        *names
                            .get(layer.as_str())
                            .context("unknown animation layer weight target")?,
                    )
                } else {
                    None
                };
                let channel = match &track.values {
                    v2::Values::Inline(values) if target.style_interpolation().is_some()
                        && !(matches!(target.style_interpolation(), Some(v2::StyleInterpolation::Number | v2::StyleInterpolation::FontWeight)) && values.iter().all(|v|v.is_number()))
                        && !(matches!(target.style_interpolation(), Some(v2::StyleInterpolation::Paint)) && values.first().is_some_and(|v|v.is_array())) => {
                        let kind=target.style_interpolation().unwrap();
                        if kind==v2::StyleInterpolation::Paint && !matches!(track.interpolation,v2::Interpolation::Step) {
                            for pair in values.windows(2) {if let (Some(a),Some(b))=(pair[0].as_str(),pair[1].as_str()) {
                                if a.contains("gradient(") && b.contains("gradient(") {crate::canvas_draw::interpolate_gradient(a,b,0.5,[0.,0.,100.,100.])?;}
                            }}
                        }

                        let values=values.iter().map(|v|super::style::StyleValue::parse(kind,v).map(std::sync::Arc::new)).collect::<Result<Vec<_>>>()?;
                        let step=matches!(track.interpolation,v2::Interpolation::Step);
                        let clocks=(!step && values.windows(2).any(|p|p[0].discrete_with(&p[1],kind))).then(||exact::raw_times(track,&times)).transpose()?;
                        Channel::Style(super::style::StyleTrack {times:times.clone(),kind,step,values,clocks})
                    }
                    v2::Values::Inline(values)
                        if !matches!(target,TrackTarget::ImageTime {..}) && values
                            .first()
                            .is_some_and(|v| v.is_string() || v.is_boolean()) =>
                    {
                        ensure!(
                            values.len() == times.len(),
                            "track {}: discrete values must match the time count",
                            v2::display_path(&track.path)
                        );
                        let strings = values[0].is_string();
                        let values = values
                            .iter()
                            .map(|v| {
                                if strings {
                                    let text = v.as_str().context("mixed track value types")?;
                                    Ok(Sample::String(text.into()))
                                } else {
                                    v.as_bool()
                                        .map(Sample::Bool)
                                        .context("mixed track value types")
                                }
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Channel::Discrete {
                            times: times.clone(),
                            values,
                        }
                    }
                    values => {
                        let curve = match values {
                            v2::Values::Inline(values) => {
                                Curve::authored(track, rotation, times.clone(), values)?
                            }
                            v2::Values::Buffer(name) => {
                                let (values, width) = numeric_buffer(scene, name, base, workspace)?;
                                Curve::numeric(track, rotation, times.clone(), values, width)?
                            }
                        };
                        Channel::Numeric(curve)
                    }
                };
                span = Some(span.map_or((times[0], *times.last().unwrap()), |(a, b)| {
                    (a.min(times[0]), b.max(*times.last().unwrap()))
                }));
                if time_slice {
                    let times=exact::raw_times(track,&times)?;
                    clock_endpoints.extend([times.first().unwrap().clone(),times.last().unwrap().clone()]);
                }
                let time_curve = if matches!(target, TrackTarget::ImageTime {..}) || target.is_speed() {
                    let Channel::Numeric(curve) = &channel else { anyhow::bail!("{} needs a numeric scalar track", track.path.join(".")) };
                    Some(std::sync::Arc::new(exact::DeferredTimeCurve::new(track,std::sync::Arc::new(curve.clone()))))
                } else { None };
                let discrete_keys = (!matches!(target, TrackTarget::ImageTime {..}|TrackTarget::Render(v2::RenderProperty::Camera)) && !target.is_speed() && match &channel {
                    Channel::Style(track) => track.step || track.clocks.is_some(),
                    Channel::Discrete {..} => true,
                    Channel::Numeric(curve) => curve.interpolation == Interpolation::Step,
                }).then(|| exact::raw_times(track,&times).map(exact::DiscreteKeys::new).map(std::sync::Arc::new)).transpose()?;
                tracks.push(PropertyTrack {
                    discrete_keys,
                    camera_keys: (target == TrackTarget::Render(v2::RenderProperty::Camera)).then(||exact::times(track,&times)).transpose()?,
                    target: Some(target),
                    channel,
                    time_curve,
                    weight_target,
                    asset_targets: vec![],
                    asset_visibility: None,
                    node_targets: vec![],
                    material_targets: None,
                });
            }
            Ok(CompiledLayer {
                source: v2::Layer {
                    partition_span: source.partition_span.clone(),
                    source_span: source.source_span,
                    source_clock_span: source.source_clock_span.clone(),
                    name: source.name.clone(),
                    tracks: None,
                    clip: source.clip.clone(),
                    weight: source.weight,
                    blend: source.blend.clone(),
                    offset: source.offset,
                    speed: source.speed,
                    looping: source.looping,
                },
                tracks,
                span,
                time_span: time_slice.then(||std::sync::Arc::new(exact::TimeSpan::new(clock_endpoints))),
                owner,
                owner_node: None,
                owner_layer_ordinal: 0,
                exact_domain: 0,
                numeric_domain: 0,
            })
        }
    }
    fn finish_compile(
        layers: Vec<CompiledLayer>,
        image_samplers: std::collections::BTreeMap<String, Vec<Vec<usize>>>,
        images_with_time: std::collections::BTreeSet<String>,
        source_lengths: std::collections::BTreeMap<Vec<usize>, vork_time::exact::Rational>,
    ) -> Result<Self> {
        let discrete_tracks=layers.iter().flat_map(|layer|&layer.tracks).any(|track|track.discrete_keys.is_some());
        let camera_tracks=layers.iter().flat_map(|layer|&layer.tracks).any(|track|track.camera_keys.is_some());
        let mut needed:std::collections::BTreeSet<_>=layers.iter().enumerate().filter(|(_,layer)|layer.tracks.iter().any(|t|t.camera_keys.is_some())).map(|(i,_)|i).collect();
        let mut camera_weight_animation=false;
        for (i,layer) in layers.iter().enumerate().rev() {
            for track in &layer.tracks {
                if track.weight_target.is_some_and(|target|needed.contains(&target)) {
                    needed.insert(i);
                    camera_weight_animation|=matches!(&track.channel,Channel::Numeric(curve) if curve.times.len()>1);
                }
            }
        }
        let mut layers = layers;
        Self::gather_keys(&mut layers);
        let mut plan = Self {
            layers,
            camera_tracks,
            camera_cuts_suppressed: false,
            discrete_tracks,
            camera_weight_animation,
            reset_bindings: vec![],
            asset_bindings: vec![],
            material_bindings: vec![],
            material_binding_indices: HashMap::new(),
            material_tracks: Default::default(),
            material_offsets: vec![],
            material_offset_bits: HashSet::new(),
            cameras: Default::default(),
            clocks: vec![],
            domains: Default::default(),
            exact_domains: 0,
            numeric_domains: 0,
            clock_names: vec![],
            layer_starts: vec![],
            has_clocks: false,
            footage_owner: Default::default(),
            subjects: vec![],
            image_samplers,
            images_with_time,
            source_lengths,
        };
        plan.bind_layer_domains();
        Ok(plan)
    }
    /// Move every numeric track's keys into one store, in flat track order (layer by layer, track by track: the
    /// order `sampled` yields and a frame samples in): each curve's times, then its values. The keys are the
    /// same numbers; what changes is that they sit side by side whatever the heap looked like when each curve
    /// was decoded. A track with a time curve (an image's time, a node's speed) is left as it is: it is read
    /// through that curve, exactly, never through this sampler, and the time curve holds the same keys, so
    /// gathering them would only keep a second copy.
    fn gather_keys(layers: &mut [CompiledLayer]) {
        fn curves(layers: &[CompiledLayer]) -> impl Iterator<Item = &Curve> {
            layers.iter().flat_map(|layer| &layer.tracks).filter_map(|track| match &track.channel {
                Channel::Numeric(curve) if track.time_curve.is_none() => Some(curve),
                _ => None,
            })
        }
        let mut store: Vec<f32> = Vec::with_capacity(curves(layers).map(|curve| curve.times.len() + curve.values.len()).sum());
        for curve in curves(layers) {
            store.extend_from_slice(&curve.times);
            store.extend_from_slice(&curve.values);
        }
        let store = std::sync::Arc::new(store);
        let mut start = 0;
        for track in layers.iter_mut().flat_map(|layer| &mut layer.tracks) {
            if track.time_curve.is_some() { continue; }
            let Channel::Numeric(curve) = &mut track.channel else { continue };
            for keys in [&mut curve.times, &mut curve.values] {
                *keys = Keys { store: store.clone(), start, len: keys.len() };
                start += keys.len();
            }
        }
    }
    fn refresh_layer_starts(&mut self) {
        let mut start = 0;
        self.layer_starts = self.layers.iter().map(|layer| { let s = start; start += layer.tracks.len(); s }).collect();
    }
    /// Clip declarations retain their global layer indices in the compiled plan.
    pub fn clips_for_asset<'a>(
        &'a self,
        root: &'a str,
    ) -> impl Iterator<Item = (usize, &'a v2::Clip)> + 'a {
        self.layers
            .iter()
            .enumerate()
            .filter_map(move |(index, layer)| {
                let clip = layer.source.clip.as_ref()?;
                (clip.target == root)
                    .then_some((index, clip))
            })
    }

    pub fn add_clip_curve(
        &mut self,
        layer: usize,
        curve: std::sync::Arc<Curve>,
        target: AssetTarget,
    ) {
        self.discrete_tracks |= curve.interpolation==Interpolation::Step;
        let span = (0., curve.duration());
        let layer = &mut self.layers[layer];
        layer.span = Some(
            layer
                .span
                .map_or(span, |(a, b)| (a.min(span.0), b.max(span.1))),
        );
        if layer.time_span.is_some() || curve.interpolation==Interpolation::Step {
            let mut endpoints=layer.time_span.as_ref().map(|span|span.endpoints.clone()).unwrap_or_default();
            let (a,b)=layer.span.unwrap();
            endpoints.extend([vork_time::Clock::binary(a),vork_time::Clock::binary(b)]);
            layer.time_span=Some(std::sync::Arc::new(exact::TimeSpan::new(endpoints)));
        }
        layer.tracks.push(PropertyTrack {
            discrete_keys: (curve.interpolation == Interpolation::Step).then(||std::sync::Arc::new(exact::DiscreteKeys::new(curve.times.iter().map(|&t|vork_time::Clock::binary(t)).collect()))),
            target: None,
            channel: Channel::Numeric((*curve).clone()),
            time_curve: None,
            camera_keys: None,
            weight_target: None,
            asset_targets: vec![target],
            asset_visibility: None,
            node_targets: vec![],
            material_targets: None,
        });
    }
    pub fn bind_asset(&mut self, doc: &gltf::Document, root: &str, asset: usize, fbx: bool) -> Result<bool> {
        use v2::{NodeProperty, TrackTarget};
        let mut identities = None;
        let mut any = false;
        for track in self.layers.iter_mut().flat_map(|l| &mut l.tracks) {
            let Some(TrackTarget::Imported {
                asset: name,
                node,
                property,
            }) = &track.target
            else {
                continue;
            };
            if name != root {
                continue;
            }
            let path = || format!("[\"nodes\",{name:?},\"nodes\",{node:?}]");
            let identities = match &identities {
                Some(ids) => ids,
                None => identities.insert(crate::import::identity::nodes(doc, fbx)?),
            };
            let index = identities.resolve(node).with_context(|| format!("track {}", path()))?;
            let imported = doc.nodes().nth(index).context("missing imported track node")?;
            if matches!(property, NodeProperty::Visibility(v2::Ray::All)) {
                ensure!(matches!(&track.channel, Channel::Discrete {values,..} if matches!(values[0], Sample::Bool(_))), "imported visible requires boolean values");
                track.asset_visibility = Some((asset, imported.index()));
                any = true;
                continue;
            }
            let (property, component, width) = match property {
                NodeProperty::Translation => (gltf::animation::Property::Translation, None, 3),
                NodeProperty::Rotation => (gltf::animation::Property::Rotation, None, 4),
                NodeProperty::Scale => (gltf::animation::Property::Scale, None, 3),
                NodeProperty::MorphWeight(name) => {
                    let mesh = imported.mesh().context("morph track target needs a mesh")?;
                    let count = mesh
                        .primitives()
                        .next()
                        .context("morph track needs primitives")?
                        .morph_targets()
                        .len();
                    let extras: serde_json::Value = mesh
                        .extras()
                        .as_ref()
                        .map(|v| serde_json::from_str(v.get()))
                        .transpose()?
                        .unwrap_or_default();
                    let component = if let Some(index) = name.strip_prefix('#') {
                        index.parse::<usize>().context("invalid morph index")?
                    } else {
                        extras["targetNames"]
                            .as_array()
                            .and_then(|names| names.iter().position(|v| v.as_str() == Some(name)))
                            .with_context(|| {
                                format!(
                                    "unknown morph {name}; available: {}",
                                    extras["targetNames"]
                                )
                            })?
                    };
                    ensure!(component < count, "morph index out of range");
                    (
                        gltf::animation::Property::MorphTargetWeights,
                        Some(component),
                        1,
                    )
                }
                _ => anyhow::bail!("track {}: unsupported imported-node property", path()),
            };
            if component.is_none() && super::fk::gltf_local(&imported).exact.is_some() {
                anyhow::bail!("{}", super::fk::exact_edit(node, &format!("track {}", path())));
            }
            ensure!(
                matches!(&track.channel,Channel::Numeric(curve) if curve.width==width),
                "track {}: imported-node track shape mismatch",
                path()
            );
            track.asset_targets.push(AssetTarget {
                asset,
                node: imported.index(),
                property,
                component,
            });
            any = true;
        }
        Ok(any)
    }
    /// Freeze imported targets after every clip has appended its channels. Flat
    /// sample addresses are final only here, since later clips can extend earlier layers.
    pub fn finish_asset_bindings(&mut self) -> Result<()> {
        for track in self.layers.iter().flat_map(|l| &l.tracks) {
            if let Some(v2::TrackTarget::Imported { asset, node, .. }) = &track.target {
                ensure!(
                    !track.asset_targets.is_empty() || track.asset_visibility.is_some(),
                    "unbound imported-node track [\"nodes\",{asset:?},\"nodes\",{node:?}]"
                );
            }
        }
        self.asset_bindings.clear();
        let mut index = 0;
        for layer in &self.layers {
            let additive = matches!(layer.source.blend, v2::Blend::Add);
            for track in &layer.tracks {
                for &target in &track.asset_targets {
                    self.asset_bindings.resize_with(self.asset_bindings.len().max(target.asset + 1), AssetBindings::default);
                    self.asset_bindings[target.asset].transforms.push((index, target, additive));
                }
                if let Some((asset, node)) = track.asset_visibility {
                    self.asset_bindings.resize_with(self.asset_bindings.len().max(asset + 1), AssetBindings::default);
                    self.asset_bindings[asset].visibility.push((index, node));
                }
                index += 1;
            }
        }
        self.refresh_layer_starts();
        self.bind_layer_domains();
        Ok(())
    }

    pub(super) fn validate_reverse_clips(&self) -> Result<()> {
        for (index, layer) in self.layers.iter().enumerate() {
            let Some(clip) = layer.source.clip.as_ref().filter(|_| {
                layer.source.speed < 0. && !layer.source.looping
            }) else { continue };
            let Some((owner_start, owner_end)) = self.clip_owner_bounds(layer.owner_node) else {
                continue;
            };
            let latest = layer.exact_local(&owner_start)?;
            let earliest = owner_end.as_ref().map(|end| layer.exact_local(end)).transpose()?;
            let mut multi_key = false;
            let mut moves = false;
            for track in &layer.tracks {
                let Channel::Numeric(curve) = &track.channel else { continue };
                if curve.times.len() < 2 { continue; }
                multi_key = true;
                moves |= if let Some(keys) = &track.discrete_keys {
                    let first = earliest.as_ref().map_or(0, |time| keys.upper(time).saturating_sub(1));
                    let last = keys.upper(&latest).saturating_sub(1);
                    // The sampled row changes only at a crossed key with a different value.
                    let mut rows = curve.values.chunks_exact(curve.width).skip(first);
                    let initial = rows.next().expect("STEP key has a sample");
                    rows.take(last.saturating_sub(first)).any(|row| row != initial)
                } else {
                    let end = vork_time::exact::ieee(curve.duration())?;
                    latest.value() > &vork_time::exact::ieee(curve.times[0])?
                        && earliest.as_ref().is_none_or(|time| time.value() < latest.value().min(&end))
                };
                if moves { break; }
            }
            ensure!(
                !multi_key || moves,
                "animation layer {index}, clip on {:?}: negative speed with offset {} holds a single pose over the owner clock's reachable times. Set offset so reverse playback crosses animated keys, or enable loop",
                clip.target, layer.source.offset
            );
        }
        Ok(())
    }
    /// Content identity includes decoded buffer-backed keys, not their file names.
    pub fn input_identity(&self) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        for layer in &self.layers {
            let relevant = |track: &&PropertyTrack| track.weight_target.is_some()
                || track.material_targets.as_ref().is_some_and(|targets| !targets.is_empty());
            if !layer.tracks.iter().any(|track| relevant(&track)) { continue; }
            for value in [layer.source.weight, layer.source.offset, layer.source.speed] { hash.update(&value.to_bits().to_le_bytes()); }
            hash.update(&[u8::from(layer.source.looping), u8::from(layer.source.blend == v2::Blend::Add)]);
            if layer.source.looping {
                if let Some((a,b)) = layer.span { hash.update(&a.to_bits().to_le_bytes()); hash.update(&b.to_bits().to_le_bytes()); }
            }
            for track in layer.tracks.iter().filter(relevant) {
                hash.update(track.target.as_ref().map(ToString::to_string).unwrap_or_default().as_bytes());
                match &track.channel {
                    Channel::Style(_) => unreachable!("style is not a material input"),
                    Channel::Numeric(curve) => {
                        hash.update(&[match curve.interpolation {Interpolation::Step=>0,Interpolation::Linear=>1,Interpolation::Cubic=>2}]);
                        hash.update(bytemuck::cast_slice(&curve.times[..]));
                        hash.update(bytemuck::cast_slice(&curve.values[..]));
                    },
                    Channel::Discrete { times, values } => {
                        hash.update(bytemuck::cast_slice(times));
                        hash.update(format!("{values:?}").as_bytes());
                    },
                }
            }
        }
        for binding in &self.material_bindings {
            hash.update(format!("{}:{:?}:{:?}", binding.slot, binding.storage, binding.default).as_bytes());
        }
        hash.finalize()
    }
    pub fn targets(&self) -> impl Iterator<Item = &v2::TrackTarget> {
        self.layers
            .iter()
            .flat_map(|l| l.tracks.iter().filter_map(|t| t.target.as_ref()))
    }
    /// A delivery camera takes precedence over cuts. Keep the compiled tracks
    /// and the exact shutter clock so other tracks sample their authored times.
    pub(crate) fn suppress_camera_cuts(&mut self) {
        self.camera_cuts_suppressed = true;
    }
    pub(crate) fn plays_camera_cuts(&self) -> bool {
        self.camera_tracks && !self.camera_cuts_suppressed
    }
    /// All names a camera cut can select, after decoding inline or buffered keys.
    pub fn camera_names(&self) -> impl Iterator<Item = &str> {
        self.layers.iter().filter(|_| self.plays_camera_cuts()).flat_map(|layer| &layer.tracks).filter_map(|track| {
            if matches!(track.target, Some(v2::TrackTarget::Render(v2::RenderProperty::Camera))) {
                if let Channel::Discrete { values, .. } = &track.channel { return Some(values); }
            }
            None
        }).flatten().filter_map(|value| match value {
            Sample::String(name) => Some(name.as_ref()), _ => None,
        })
    }
    /// Whether any track writes material records at frame time.
    pub fn has_material_bindings(&self) -> bool {
        !self.material_bindings.is_empty()
    }
    fn material_track_index<'a>(
        index: &'a std::sync::OnceLock<MaterialTrackIndex>,
        layers: &[CompiledLayer],
    ) -> &'a MaterialTrackIndex {
        index.get_or_init(|| {
            let mut tracks = MaterialTrackIndex::new();
            for (layer_index, layer) in layers.iter().enumerate() {
                for (track_index, track) in layer.tracks.iter().enumerate() {
                    if let Some(v2::TrackTarget::Material { material, input }) = &track.target {
                        tracks.entry((material.clone(), input.clone()))
                            .or_default().push((layer_index, track_index));
                    }
                }
            }
            tracks
        })
    }

    pub(crate) fn changed_material_inputs(&self, before: &Samples, after: &Samples) -> std::collections::BTreeSet<(String, String)> {
        Self::material_track_index(&self.material_tracks, &self.layers).iter()
            .filter(|(_, tracks)| tracks.iter().any(|&(layer, track)|
                self.layers[layer].tracks[track].material_targets.iter().flatten().any(|&binding|
                    before.material_values[binding] != after.material_values[binding])))
            .map(|(field, _)| field.clone()).collect()
    }

    /// The (material, input) pairs material tracks write.
    pub fn material_inputs(&self) -> Vec<(String, String)> {
        Self::material_track_index(&self.material_tracks, &self.layers).keys().cloned().collect()
    }

    /// Whether any track targets `(material, input)`.
    pub(crate) fn has_material_track(&self, material: &str, input: &str) -> bool {
        Self::material_track_index(&self.material_tracks, &self.layers)
            .contains_key(&(material.to_owned(), input.to_owned()))
    }

    /// Evaluate a material input from already-sampled `samples`, blending all matching tracks
    /// over `base` in layer order (matching `sample_track`).
    pub(crate) fn evaluate_material_input(
        &self,
        samples: &Samples,
        material: &str,
        input: &str,
        mut base: Sample,
    ) -> Sample {
        let index = Self::material_track_index(&self.material_tracks, &self.layers);
        if let Some(tracks) = index.get(&(material.to_owned(), input.to_owned())) {
            for &(layer, track) in tracks {
                let flat = self.layer_starts[layer] + track;
                let weight = samples.weights[flat];
                if weight != 0. {
                    let additive = matches!(self.layers[layer].source.blend, v2::Blend::Add);
                    blend_sample(&mut base, &samples.values[flat], weight, additive);
                }
            }
        }
        base
    }
    pub fn bind_material(
        &mut self,
        field: &(String, String),
        bindings: Vec<MaterialBinding>,
    ) -> Result<()> {
        let (material, input) = field;
        let mut targets = Vec::new();
        for binding in bindings {
            let target = *self.material_binding_indices.entry(binding.key()).or_insert_with(|| {
                let offset = binding.offset;
                if offset != 0. {
                    #[cfg(test)]
                    MATERIAL_OFFSET_LOOKUPS.with(|lookups| lookups.set(lookups.get() + 1));
                    // Nonzero offsets use the same bit keys as phased record copies.
                    if offset.is_nan() || self.material_offset_bits.insert(offset.to_bits()) {
                        self.material_offsets.push(offset);
                    }
                }
                let index = self.material_bindings.len();
                self.material_bindings.push(binding);
                index
            });
            targets.push(target);
        }
        let index = Self::material_track_index(&self.material_tracks, &self.layers);
        for &(layer, track) in index.get(field).into_iter().flatten() {
            let track = &mut self.layers[layer].tracks[track];
            for &target in &targets {
                let default = &self.material_bindings[target].default;
                ensure!(
                    match (&track.channel, default) {
                        (Channel::Numeric(curve), Sample::Numeric(v)) => curve.width == v.len(),
                        (Channel::Discrete { values, .. }, Sample::String(_)) =>
                            values.iter().all(|v| matches!(v, Sample::String(token) if self.material_bindings[target].enum_tokens.as_ref().is_some_and(|tokens| tokens.iter().any(|t| t == token.as_ref())))),
                        (Channel::Discrete { values, .. }, Sample::Bool(_)) =>
                            matches!(values[0], Sample::Bool(_)),
                        _ => false,
                    },
                    "material parameter type mismatch: [\"materials\",{material:?},\"inputs\",{input:?}]"
                );
            }
            track.material_targets.get_or_insert_with(Vec::new).extend(targets.iter().copied());
        }
        Ok(())
    }
    pub fn material_binding_count(&self) -> usize {
        self.material_bindings.len()
    }

    /// Record writes for one contiguous set of bindings in a shared plan.
    pub fn material_values_in<'a>(
        &'a self,
        samples: &'a Samples,
        bindings: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (&'a MaterialBinding, &'a Sample)> {
        self.material_bindings[bindings.clone()].iter().zip(&samples.material_values[bindings])
    }

    /// Record writes of the bindings at instance time `offset` (0: unshifted records).
    pub fn material_values<'a>(
        &'a self,
        samples: &'a Samples,
        offset: f32,
    ) -> impl Iterator<Item = (&'a MaterialBinding, &'a Sample)> {
        self.material_bindings
            .iter()
            .zip(&samples.material_values)
            .filter(move |(binding, _)| binding.offset == offset)
            .map(|(binding, value)| (binding, value))
    }
    /// Distinct nonzero instance time offsets with their own material record copies.
    pub fn material_offsets(&self) -> &[f32] {
        &self.material_offsets
    }
    /// Sample only the material tracks that write record copies at `offset`.
    pub fn sample_material_offset(&self, time: f32, offset: f32, samples: &mut Samples) {
        self.sample_into_where(time + offset, samples, |track| {
            track
                .material_targets
                .iter()
                .flatten()
                .any(|&t| self.material_bindings[t].offset == offset)
        });
    }
    pub fn samples(&self) -> Samples {
        Samples {
            values: self
                .layers
                .iter()
                .flat_map(|l| &l.tracks)
                .map(|track| match &track.channel {
                    Channel::Style(track) => Sample::Style(track.values[0].clone()),
                    Channel::Numeric(curve) => Sample::Numeric(smallvec::smallvec![0.; curve.width]),
                    Channel::Discrete { values, .. } => values[0].clone(),
                })
                .collect(),
            weights: vec![0.; self.layers.iter().map(|l| l.tracks.len()).sum()],
            layer_weights: self.layers.iter().map(|l| l.source.weight).collect(),
            render: None,
            material_values: self
                .material_bindings
                .iter()
                .map(|b| b.default.clone())
                .collect(),
            scene_time: Default::default(),
            exact_times: exact::ExactTimes::new(self),
            clocks: vec![None; self.domains.sample_count(self.has_clocks)],
            held: vec![Held::No; self.layers.iter().map(|l| l.tracks.len()).sum()],
            changed: None,
            scratch: Vec::new(),
        }
    }
    /// Samples that also name, after each sampling call, the tracks it changed ([`Samples::changed`]): for a
    /// consumer that works only on what changed (the 2D canvas). Holding a constant track is the same for every
    /// consumer; naming costs a comparison of each sampled value with the one it replaces.
    pub(crate) fn samples_naming_changes(&self) -> Samples {
        Samples { changed: Some(Vec::new()), ..self.samples() }
    }
    /// The caller just sampled this request. Reuse its exact root for footage and nested worlds.
    pub(crate) fn sampled_scene<'a>(&self, samples: &'a Samples, request: &vork_time::Request) -> Result<&'a Germ> {
        exact::get_or_try(&samples.scene_time, || request.exact())
    }
    pub fn has_discrete_tracks(&self)->bool {self.discrete_tracks}
    /// Every authored track's sampled value after `sample_into`, in layer then track order: its target,
    /// value, effective weight and whether its layer combines (additive). The 2D canvas applies these
    /// to its own nodes.
    pub(crate) fn sampled<'a>(&'a self, samples: &'a Samples) -> impl Iterator<Item = (&'a v2::TrackTarget, &'a Sample, f32, bool)> + 'a {
        self.layers.iter().flat_map(|layer| layer.tracks.iter().map(move |track| (layer, track))).enumerate()
            .filter_map(move |(index, (layer, track))| {
                let target = track.target.as_ref()?;
                Some((target, &samples.values[index], samples.weights[index], matches!(layer.source.blend, v2::Blend::Add)))
            })
    }
    /// The track at flat index `index` as [`Plan::sampled`] yields it; `None` for a track without an authored
    /// target. Flat indices are what [`Samples::changed`] names.
    pub(crate) fn sampled_at<'a>(&'a self, samples: &'a Samples, index: usize) -> Option<(&'a v2::TrackTarget, &'a Sample, f32, bool)> {
        let layer_index = self.layer_of(index);
        let layer = self.layers.get(layer_index)?;
        let track = layer.tracks.get(index.checked_sub(*self.layer_starts.get(layer_index)?)?)?;
        Some((track.target.as_ref()?, &samples.values[index], samples.weights[index], matches!(layer.source.blend, v2::Blend::Add)))
    }
    /// How many tracks the plan samples, authored or imported: one more than the largest flat index.
    pub(crate) fn track_count(&self) -> usize {
        self.layers.iter().map(|layer| layer.tracks.len()).sum()
    }
    /// Per sampled track, in [`Plan::sampled`] order: the one paint form every value it can take has (numeric
    /// channels are colours; a CSS paint track's keys must all be colours, or gradients of one form).
    pub(crate) fn sampled_paint_forms(&self) -> impl Iterator<Item = Option<crate::canvas_draw::PaintForm>> + '_ {
        self.layers.iter().flat_map(|layer| layer.tracks.iter()).filter(|track| track.target.is_some()).map(|track| match &track.channel {
            Channel::Numeric(_) => Some(crate::canvas_draw::PaintForm::Solid),
            Channel::Style(style) => {
                let mut forms = style.values.iter().map(|value| match value.as_ref() {
                    super::style::StyleValue::Paint(paint) => paint.form(),
                    _ => None,
                });
                let first = forms.next().flatten()?;
                forms.all(|form| form.as_ref() == Some(&first)).then_some(first)
            }
            _ => None,
        })
    }
    pub fn sample_into(&self, time: f32, samples: &mut Samples) {
        self.sample_into_where(time, samples, |_| true);
    }
    pub fn sample_request_into(&self, time:f32, request: &vork_time::Request, samples: &mut Samples) -> Result<()> {
        self.sample_where_request(time, Some(request), samples, |_| true)
    }
    fn sample_into_where(
        &self,
        time: f32,
        samples: &mut Samples,
        wanted: impl Fn(&PropertyTrack) -> bool,
    ) {
        self.sample_where_request(time, None, samples, wanted).expect("numeric sampling has no exact decisions");
    }
    fn sample_where_request(
        &self,
        time: f32,
        request: Option<&vork_time::Request>,
        samples: &mut Samples,
        wanted: impl Fn(&PropertyTrack) -> bool,
    ) -> Result<()> {
        self.sample_selected_request(time, request, samples, wanted, None)
    }

    fn sample_selected_request(
        &self,
        time: f32,
        request: Option<&vork_time::Request>,
        samples: &mut Samples,
        wanted: impl Fn(&PropertyTrack) -> bool,
        selected: Option<&NodeTracks>,
    ) -> Result<()> {
        for (value, binding) in samples
            .material_values
            .iter_mut()
            .zip(&self.material_bindings)
        {
            value.clone_from(&binding.default);
        }
        // The offset scratch is shared across different node/asset sets. A
        // consumer of an imported pose must never see an earlier set's weights.
        if selected.is_some() { samples.weights.fill(0.); }
        self.start_sample(samples, 0..self.layers.len());
        let scene = std::sync::OnceLock::new();
        let clocks = if self.has_clocks {
            let instant = exact::get_or_try(&scene, || match request {
                Some(request) => request.exact(),
                None => Ok(Germ::point(vork_time::exact::ieee(time)?)),
            })?;
            self.clocks(instant)?
        } else { Vec::new() };
        let times = exact::LayerTimes::new(self);
        let mut sample = |layer_index: usize, first: usize, indices: Option<&[usize]>| -> Result<()> {
            let layer = &self.layers[layer_index];
            let owner = layer.owner_node.and_then(|n| clocks[self.domains.by_node[n]].as_ref());
            let mut local = times.numeric(layer, time, owner)?;
            // Wrap the affine clock before rounding. Near a seam, rounding
            // scene time first can put several distinct substeps on the next lap.
            if let Some(vork_time::Request::Exact(instant)) = request {
                if let Some((start, end)) = layer.numeric_loop_span()? {
                    if let Some(parent) = owner.or_else(|| layer.owner_node.is_none().then_some(instant)) {
                        let affine = parent.scale(&vork_time::exact::ieee(layer.source.speed)?)
                            .add(&Germ::point(vork_time::exact::ieee(layer.source.offset)?));
                        local = Some(affine.euclidean_loop(&start, &end)?.numeric()?);
                    }
                }
            }
            let end = first + layer.tracks.len();
            let read = |_: &Samples, flat: usize, track: &PropertyTrack, (): ()| {
                let absent = self.subjects.get(flat).copied().flatten()
                    .is_some_and(|n| self.has_clocks && clocks[self.domains.by_node[n]].is_none());
                if absent || !(track.weight_target.is_some() || wanted(track)) { return Ok(None); }
                let exact_local = match (&track.discrete_keys, owner, request) {
                    (Some(_), Some(owner), _) => Some(times.remaps.read(layer, owner)?),
                    (Some(_), None, Some(request)) => {
                        let instant = exact::get_or_try(&scene, || request.exact())?;
                        Some(times.remaps.read(layer, instant)?)
                    }
                    _ => None,
                };
                let upper = track.discrete_keys.as_ref().zip(exact_local).map(|(keys, t)| keys.upper(t));
                Ok(Some(TrackRead { upper, exact_local }))
            };
            if let Some(indices) = indices {
                self.sample_layer(layer_index, first, local, indices.iter().map(|&flat| (flat, ())), read, samples)
            } else {
                self.sample_layer(layer_index, first, local, (first..end).map(|flat| (flat, ())), read, samples)
            }
        };
        if let Some(selected) = selected {
            for (layer, first, indices) in &selected.layers {
                sample(*layer, *first, Some(indices))?;
            }
        } else {
            let mut first = 0;
            for (i, layer) in self.layers.iter().enumerate() {
                sample(i, first, None)?;
                first += layer.tracks.len();
            }
        }
        if moda_engine::prof::on() {
            moda_engine::prof::add_work("animation.node_domains", 0, clocks.len() as u64);
            times.record_counts();
        }
        samples.clocks = clocks;
        samples.scene_time = scene;
        samples.exact_times = times.remaps;
        Ok(())
    }
    /// The start of one sample, for pictures and for sound: layer weights start at their authored values (weight
    /// tracks then key them), and the account of which tracks changed ([`Samples::changed`]) starts again.
    fn start_sample(&self, samples: &mut Samples, layers: impl IntoIterator<Item = usize>) {
        for layer in layers { samples.layer_weights[layer] = self.layers[layer].source.weight; }
        if let Some(changed) = &mut samples.changed { changed.clear(); }
    }
    /// One layer at one sample: what a layer does with its clock, its weight and its tracks,
    /// for pictures and for sound. `first` is the flat index of the layer's first track and
    /// `tracks` the flat indices to evaluate, in order, each with whatever `read` needs.
    /// `local` is the layer's numeric reading after its affine map and loop. An absent owner
    /// gives it no reading. `read` says how a track is read, or `None` when it is not evaluated
    /// (its node is absent, or the caller does not consume it).
    #[allow(clippy::too_many_arguments)]
    fn sample_layer<'a, T>(
        &self,
        layer_index: usize,
        first: usize,
        local: Option<f32>,
        tracks: impl IntoIterator<Item = (usize, T)>,
        mut read: impl FnMut(&Samples, usize, &PropertyTrack, T) -> Result<Option<TrackRead<'a>>>,
        samples: &mut Samples,
    ) -> Result<()> {
        let layer = &self.layers[layer_index];
        let weight = samples.layer_weights[layer_index];
        let additive = matches!(layer.source.blend, v2::Blend::Add);
        for (index, given) in tracks {
            let track = &layer.tracks[index - first];
            let read = match local {
                Some(_) if weight != 0. => read(&*samples, index, track, given)?,
                _ => None,
            };
            match (local, read) {
                (Some(local), Some(read)) => self.sample_track(index, track, local, read.upper, read.exact_local, weight, additive, samples)?,
                _ => {
                    // A track that is no longer consumed changed: its weight went to zero.
                    if samples.weights[index].to_bits() != 0f32.to_bits() {
                        if let Some(named) = &mut samples.changed { named.push(index as u32); }
                    }
                    samples.weights[index] = 0.;
                }
            }
        }
        Ok(())
    }
    /// One track at its layer's local time, with the weight its layer and its node's presence
    /// give it: the channel's value (inside key interval `upper` when its keys are read exactly),
    /// then the material inputs and the layer weight it keys. Pictures and sound both sample here.
    ///
    /// The track is sampled when its weight changed or the value it holds no longer stands ([`Held`]): a track
    /// past its last key, before its first, or between the keys of a step is left as it is and costs one
    /// comparison. It is named in [`Samples::changed`] when its weight changed or its new value differs from the
    /// one it held. What a sample sums afresh from every weighted track (material inputs, layer weights) is
    /// summed from each of them, with the value it holds.
    #[allow(clippy::too_many_arguments)]
    fn sample_track(
        &self,
        index: usize,
        track: &PropertyTrack,
        local: f32,
        upper: Option<usize>,
        exact_local: Option<&Germ>,
        weight: f32,
        additive: bool,
        samples: &mut Samples,
    ) -> Result<()> {
        let mut changed = samples.weights[index].to_bits() != weight.to_bits();
        samples.weights[index] = weight;
        if weight == 0. {
            if changed { if let Some(named) = &mut samples.changed { named.push(index as u32); } }
            return Ok(());
        }
        // An image's time and a clock's speed are read from their curves by the clocks, and a camera cut from
        // its exact keys: no value is written here for them.
        let keyed = match &track.channel {
            Channel::Numeric(_) => track.time_curve.is_none(),
            Channel::Discrete { .. } => track.camera_keys.is_none(),
            Channel::Style(_) => true,
        };
        if keyed {
            // The value stands when the weight does and the time is still where the keys said the value is
            // constant.
            let stands = !changed && match (samples.held[index], upper) {
                (Held::Key(held), Some(upper)) => held == upper,
                (Held::Span { from, until }, None) => from <= local && local < until,
                _ => false,
            };
            if !stands {
                let times = track.channel.times();
                let exact = upper.is_some();
                let upper = upper.unwrap_or_else(|| times.partition_point(|t| *t <= local));
                match &track.channel {
                    Channel::Style(style) => {
                        let value = style.sample(local, Some(upper), exact_local)?;
                        let Sample::Style(held) = &mut samples.values[index] else { unreachable!() };
                        if samples.changed.is_some() && !std::sync::Arc::ptr_eq(held, &value) && **held != *value { changed = true; }
                        *held = value;
                    }
                    Channel::Numeric(curve) => {
                        let Sample::Numeric(value) = &mut samples.values[index] else {
                            unreachable!()
                        };
                        changed |= samples.changed.is_some() && value.len() != curve.width;
                        value.resize(curve.width, 0.);
                        // Ordinary numeric components can compare their final bits as they are written.
                        // Rotations normalize after interpolation, so compare those final values in scratch.
                        if samples.changed.is_some() && !curve.rotation {
                            changed |= curve.sample_interval::<true>(local, upper, value);
                        } else if samples.changed.is_some() {
                            samples.scratch.resize(curve.width, 0.);
                            curve.sample_interval::<false>(local, upper, &mut samples.scratch);
                            if value.len() != samples.scratch.len() || value.iter().zip(&samples.scratch).any(|(a, b)| a.to_bits() != b.to_bits()) {
                                value.clear();
                                value.extend_from_slice(&samples.scratch);
                                changed = true;
                            }
                        } else {
                            // Nobody reads this consumer's account: the value is sampled where it is kept.
                            curve.sample_interval::<false>(local, upper, value);
                        }
                    }
                    Channel::Discrete { values, .. } => {
                        let value = &values[upper.saturating_sub(1)];
                        if samples.values[index] != *value {
                            samples.values[index] = value.clone();
                            changed = true;
                        }
                    }
                }
                samples.held[index] = if !track.channel.constant_at(upper) {
                    Held::No
                } else if exact {
                    Held::Key(upper)
                } else {
                    Held::Span {
                        from: upper.checked_sub(1).map_or(f32::NEG_INFINITY, |key| times[key]),
                        until: times.get(upper).copied().unwrap_or(f32::INFINITY),
                    }
                };
            }
        }
        for &target in track.material_targets.iter().flatten() {
            blend_sample(
                &mut samples.material_values[target],
                &samples.values[index],
                weight,
                additive,
            );
        }
        if let Some(target) = track.weight_target {
            if let Sample::Numeric(value) = &samples.values[index] {
                blend(
                    std::slice::from_mut(&mut samples.layer_weights[target]),
                    value,
                    weight,
                    additive,
                    Combine::Add,
                );
            }
        }
        if changed { if let Some(named) = &mut samples.changed { named.push(index as u32); } }
        Ok(())
    }
    pub fn apply_asset_visibility(&self, asset: usize, samples: &Samples, visibility: &mut [v2::Visibility]) {
        let Some(bindings) = self.asset_bindings.get(asset) else { return; };
        for &(index, node) in &bindings.visibility {
            if samples.weights[index] >= 0.5 {
                let Sample::Bool(value) = samples.values[index] else { unreachable!() };
                visibility[node].visible = value;
            }
        }
    }
    pub(super) fn apply_asset_layers(&self, asset: usize, samples: &Samples,
        mut apply: impl FnMut(usize, &[(AssetTarget, &Sample)], f32, bool)) {
        let Some(bindings) = self.asset_bindings.get(asset) else { return };
        let mut inputs = Vec::new();
        let mut remaining = bindings.transforms.as_slice();
        while let Some(&(first, _, additive)) = remaining.first() {
            let layer = self.layer_starts.partition_point(|&start| start <= first) - 1;
            let end = self.layer_starts.get(layer+1).copied().unwrap_or(usize::MAX);
            let count = remaining.partition_point(|entry| entry.0 < end);
            inputs.clear();
            let mut weight = 0.;
            for &(i,target,_) in &remaining[..count] {
                let w = samples.weights[i];
                if w == 0. {continue;}
                if !inputs.is_empty() && w != weight {
                    apply(layer,&inputs,weight,additive);
                    inputs.clear();
                }
                weight=w;
                inputs.push((target,&samples.values[i]));
            }
            if !inputs.is_empty() {apply(layer,&inputs,weight,additive);}
            remaining = &remaining[count..];
        }
    }
    pub fn apply_asset(
        &self,
        asset: usize,
        samples: &Samples,
        mut apply: impl FnMut(AssetTarget, &Sample, f32, bool),
    ) {
        let Some(bindings) = self.asset_bindings.get(asset) else { return; };
        for &(index, target, additive) in &bindings.transforms {
            let weight = samples.weights[index];
            if weight != 0. {
                apply(target, &samples.values[index], weight, additive);
            }
        }
    }
    pub fn apply_nodes(&self, samples: &Samples, values: &mut [Option<super::super::EvalNode>]) {
        self.apply_nodes_where(samples, values, |_| true);
    }
    pub(crate) fn node_tracks(&self, nodes: &[usize], assets: &[usize]) -> NodeTracks {
        let wanted = |node| nodes.binary_search(&node).is_ok();
        let mut first = 0;
        let mut bindings = Vec::new();
        let mut layers = Vec::with_capacity(self.layers.len());
        for (layer_id, layer) in self.layers.iter().enumerate() {
            let mut indices = Vec::new();
            for (track_id, track) in layer.tracks.iter().enumerate() {
                let flat = first + track_id;
                let before = bindings.len();
                for (binding_id, binding) in track.node_targets.iter().enumerate() {
                    if wanted(binding.node) {
                        bindings.push((layer_id, track_id, binding_id, flat));
                    }
                }
                if bindings.len() != before || track.weight_target.is_some()
                    || track.asset_visibility.is_some_and(|(asset, _)| assets.binary_search(&asset).is_ok())
                    || track.asset_targets.iter().any(|target| assets.binary_search(&target.asset).is_ok()) {
                    indices.push(flat);
                }
            }
            // An owned layer can report a clock error even with no selected tracks.
            if !indices.is_empty() || layer.owner_node.is_some() {
                layers.push((layer_id, first, indices));
            }
            first += layer.tracks.len();
        }
        let resets = self.reset_bindings.iter().enumerate()
            .filter_map(|(i, binding)| wanted(binding.node).then_some(i)).collect();
        let gated = nodes.iter().copied().filter(|&i| self.clocks.get(i).is_some_and(|clock| clock.gated)).collect();
        NodeTracks { layers, resets, bindings, gated }
    }

    pub(crate) fn apply_selected_nodes(&self, samples: &Samples, values: &mut [Option<super::super::EvalNode>], tracks: &NodeTracks) {
        for &index in &tracks.resets {
            let binding = &self.reset_bindings[index];
            reset_node(&mut values[binding.node].as_mut().unwrap().node, binding);
        }
        for &(layer_id, track_id, binding_id, flat) in &tracks.bindings {
            let weight = samples.weights[flat];
            if weight != 0. {
                let layer = &self.layers[layer_id];
                let binding = &layer.tracks[track_id].node_targets[binding_id];
                apply_node(&mut values[binding.node].as_mut().unwrap().node, &binding.property,
                    &samples.values[flat], weight, matches!(layer.source.blend, v2::Blend::Add));
            }
        }
        for &node in &tracks.gated {
            if self.absent(samples, node) {
                if let Some(value) = values[node].as_mut() { value.node.visibility.visible = false; }
            }
        }
    }

    fn apply_nodes_where(
        &self,
        samples: &Samples,
        values: &mut [Option<super::super::EvalNode>],
        wanted: impl Fn(usize) -> bool,
    ) {
        for binding in self
            .reset_bindings
            .iter()
            .filter(|binding| wanted(binding.node))
        {
            reset_node(&mut values[binding.node].as_mut().unwrap().node, binding);
        }
        let mut index = 0;
        for layer in &self.layers {
            let additive = matches!(layer.source.blend, v2::Blend::Add);
            for track in &layer.tracks {
                if samples.weights[index] != 0. {
                    for binding in track
                        .node_targets
                        .iter()
                        .filter(|binding| wanted(binding.node))
                    {
                        apply_node(
                            &mut values[binding.node].as_mut().unwrap().node,
                            &binding.property,
                            &samples.values[index],
                            samples.weights[index],
                            additive,
                        );
                    }
                }
                index += 1;
            }
        }
        // Rule 1: an absent node has no picture and lights nothing, its subtree included.
        for (node, spec) in self.clocks.iter().enumerate() {
            if spec.gated && wanted(node) && self.absent(samples, node) {
                if let Some(value) = values[node].as_mut() { value.node.visibility.visible = false; }
            }
        }
    }
    pub fn start_camera(&self, base: &v2::Render, time: impl Into<vork_time::Request>) -> Option<String> {
        let time=time.into();
        let mut samples = self.samples();
        self.sample_into(time.numeric().expect("validated initial time"), &mut samples);
        self.camera_selection(&samples,&time).expect("validated camera request")
            .map(str::to_owned).or_else(||base.camera.clone())
    }
    pub(crate) fn has_shutter_animation(&self)->bool {
        self.targets().any(|target|matches!(target,v2::TrackTarget::Render(v2::RenderProperty::MotionBlurShutter)))
    }
    pub(crate) fn sample_shutter(&self,time:f32,samples:&mut Samples,base:&v2::Render) {
        self.sample_into_where(time,samples,|track|matches!(track.target,Some(v2::TrackTarget::Render(v2::RenderProperty::MotionBlurShutter))));
        self.apply_render(samples,base);
    }
    pub fn apply_render(&self, samples: &mut Samples, base: &v2::Render) {
        let render = samples.render.get_or_insert_with(|| base.clone());
        render.clone_from(base);
        let mut index = 0;
        for layer in &self.layers {
            let additive = matches!(layer.source.blend, v2::Blend::Add);
            for track in &layer.tracks {
                let weight = samples.weights[index];
                let property = match &track.target {
                    Some(v2::TrackTarget::Render(property)) => Some(*property),
                    _ => None,
                };
                if let (Some(property), true) = (property, weight != 0.) {
                    use v2::RenderProperty as R;
                    match (property, &samples.values[index]) {
                        (R::Background, Sample::Numeric(value)) => {
                            if let v2::Background::Color(color) = &mut render.background {
                                blend(color, value, weight, additive, Combine::Add);
                            }
                        },
                        (R::MotionBlurShutter, Sample::Numeric(value)) => {
                            if let Some(m) = &mut render.motion_blur {
                                blend(std::slice::from_mut(&mut m.shutter), value, weight, additive, Combine::Add);
                            }
                        }
                        _ => {}
                    }
                }
                index += 1;
            }
        }
    }
}

#[cfg(test)]
mod held_tests {
    use super::*;

    #[test]
    fn export_buffer_replacement_keeps_animation_values() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("gain.bin");
        std::fs::write(&path, 0.25f32.to_le_bytes())?;
        let ordinary = v2::Scene::from_json(br#"{
            "version": 2, "nodes": [{"type": "camera", "name": "camera"}],
            "buffers": {"gain": {"type": "f32", "file": "gain.bin"}}
        }"#)?;
        let mut admitted = std::sync::Arc::new(ordinary.clone());
        crate::capture_export_inputs(&mut admitted, base, &Default::default(), &Default::default())?;

        let replacement = base.join("next.bin");
        std::fs::write(&replacement, 1.0f32.to_le_bytes())?;
        std::fs::rename(replacement, path)?;
        assert_eq!(numeric_buffer(&ordinary, "gain", base, None)?, (vec![1.0], 1));
        assert_eq!(numeric_buffer(&admitted, "gain", base, None)?, (vec![0.25], 1));
        Ok(())
    }

    /// Equal to the bit, for numeric samples.
    fn same_bits(a: &Sample, b: &Sample) -> bool {
        match (a, b) {
            (Sample::Numeric(a), Sample::Numeric(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            _ => a == b,
        }
    }
    /// Sampling with holds equals sampling everything, and the tracks it names are exactly those whose value or
    /// weight differs from the call before: before the first key, after the last and between step keys a track
    /// is not named; on a ramp it is.
    #[test]
    fn a_constant_track_is_not_named_and_the_values_equal_a_fresh_sampling() -> Result<()> {
        let scene = v2::Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera","name":"camera"}],
            "animation":[
                {"tracks":[
                    {"path":["nodes","camera","translation"],"keys":[[1,[0,0,0]],[2,[10,10,10]]]},
                    {"path":["nodes","camera","scale"],"keys":[[0,[1,1,1]],[1,[2,2,2]],[2,[3,3,3]]],"interpolation":"STEP"},
                    {"path":["animation","late","weight"],"keys":[[0,0],[3,0],[3.5,1]]}]},
                {"name":"late","weight":0,"tracks":[
                    {"path":["nodes","camera","translation"],"keys":[[0,[5,5,5]],[1,[5,5,5]]]}]}]}"#)?;
        let plan = Plan::compile(&scene, std::path::Path::new("."))?;
        let mut samples = plan.samples_naming_changes();
        // The same sampling for a consumer that asks for no account: the same holds, the same values.
        let mut unnamed = plan.samples();
        let mut named = Vec::new();
        for time in [0., 0.5, 0.75, 1., 1.5, 1.75, 2., 2.5, 3., 3.25, 3.5, 4., 1.5, 1.5] {
            let before = (samples.values.clone(), samples.weights.clone());
            plan.sample_into(time, &mut samples);
            plan.sample_into(time, &mut unnamed);
            // A sampling that holds nothing: the same plan from fresh samples.
            let mut fresh = plan.samples();
            plan.sample_into(time, &mut fresh);
            for index in 0..samples.values.len() {
                assert_eq!(samples.weights[index].to_bits(), fresh.weights[index].to_bits(), "weight of track {index} at {time}");
                assert_eq!(unnamed.weights[index].to_bits(), fresh.weights[index].to_bits(), "unnamed weight of track {index} at {time}");
                if samples.weights[index] != 0. {
                    assert!(same_bits(&samples.values[index], &fresh.values[index]), "track {index} at {time}");
                    assert!(same_bits(&unnamed.values[index], &fresh.values[index]), "unnamed track {index} at {time}");
                }
            }
            let differs: Vec<u32> = (0..samples.values.len())
                .filter(|&index| before.1[index].to_bits() != samples.weights[index].to_bits()
                    || (samples.weights[index] != 0. && !same_bits(&before.0[index], &samples.values[index])))
                .map(|index| index as u32).collect();
            assert_eq!(samples.changed(), differs, "at {time}");
            named.push(samples.changed().to_vec());
        }
        // The ramp is named while it ramps (1 to 2); the step when a key is crossed; the weight track on its ramp,
        // with the track it drives.
        assert_eq!(named[1], Vec::<u32>::new(), "nothing moves before the ramp's first key");
        assert_eq!(named[4], vec![0], "only the ramp moves at 1.5");
        assert_eq!(named[7], Vec::<u32>::new(), "everything stands after the last keys");
        assert_eq!(named[9], vec![2, 3], "the weight ramps and the layer it drives arrives");
        assert_eq!(named[13], Vec::<u32>::new(), "the same time again changes nothing");
        Ok(())
    }
}

pub(crate) fn numeric_buffer(
    scene: &v2::Scene,
    name: &str,
    base: &std::path::Path,
    workspace: Option<&vork_std::modelling::Named<crate::buffers::AttributeData>>,
) -> Result<(Vec<f32>, usize)> {
    let decoded;
    let data = if let Some(data) = workspace.and_then(|data| data.get(name)) {
        data
    } else {
        decoded = crate::buffers::AttributeData::decode_for_scene(scene, name, base)?;
        &decoded
    };
    let values = data
        .words
        .iter()
        .map(|v| match data.element_type {
            v2::BufferType::I32 | v2::BufferType::Ivec2 | v2::BufferType::Ivec3 | v2::BufferType::Ivec4 => (*v as i32) as f32,
            v2::BufferType::U32 | v2::BufferType::Uvec2 | v2::BufferType::Uvec3 | v2::BufferType::Uvec4 => *v as f32,
            _ => f32::from_bits(*v),
        })
        .collect();
    Ok((values, data.width))
}

/// Bind paths once; frame sampling touches only numeric values on installed nodes.
#[derive(Clone)]
struct NodeBinding {
    node: usize,
    property: v2::NodeProperty,
    base: Sample,
}
impl Plan {
    /// Replace values on an already bound translation channel. The clock, interpolation,
    /// target and blend order remain those of the installation.
    pub(crate) fn edit_translation(&mut self, layer_id: usize, old: &v2::Track, new: &v2::Track,
        node: usize, base: [f32; 3]) -> Result<bool> {
        let Some(layer) = self.layers.get_mut(layer_id) else { return Ok(false) };
        let (v2::Keys::Inline(a), v2::Keys::Inline(b)) = (&old.keys, &new.keys) else { return Ok(false) };
        if old.path != new.path || a.len() != b.len() || a.iter().zip(b).any(|(a,b)| a.first() != b.first())
            || std::mem::discriminant(&old.interpolation) != std::mem::discriminant(&new.interpolation) {
            return Ok(false);
        }
        let mut matches = layer.tracks.iter_mut().filter(|t| matches!(&t.node_targets[..],
            [binding] if binding.node == node && binding.property == v2::NodeProperty::Translation));
        let Some(track) = matches.next() else { return Ok(false) };
        if matches.next().is_some() { return Ok(false); }
        let Channel::Numeric(curve) = &mut track.channel else { return Ok(false) };
        let (v2::Times::Inline(times), v2::Values::Inline(old_values), v2::Values::Inline(new_values)) =
            (&old.times, &old.values, &new.values) else { return Ok(false) };
        let previous = Curve::authored(old, false, times.clone(), old_values)?;
        if curve.times[..] != previous.times[..] || curve.values[..] != previous.values[..]
            || curve.interpolation != previous.interpolation { return Ok(false); }
        let replacement = Curve::authored(new, false, times.clone(), new_values)?;
        if replacement.width != 3 { return Ok(false); }
        curve.values = replacement.values;
        let Some(reset) = self.reset_bindings.iter_mut().find(|b| b.node == node && b.property == v2::NodeProperty::Translation)
            else { return Ok(false) };
        reset.base = Sample::numeric(base.to_vec());
        Ok(true)
    }

    /// An upper bound on per-ray visibility across animation samples.
    pub fn possible_visibility_masks(&self, nodes: &[super::super::EvalNode]) -> Vec<u32> {
        let mut local: Vec<_> = nodes.iter().map(|node| node.node.visibility.clone()).collect();
        for layer in &self.layers {
            if matches!(layer.source.blend, v2::Blend::Add) {
                continue;
            }
            for track in &layer.tracks {
                let [binding] = track.node_targets.as_slice() else { continue };
                let v2::NodeProperty::Visibility(ray) = binding.property else { continue };
                if matches!(&track.channel, Channel::Discrete { values, .. }
                    if values.contains(&Sample::Bool(true)))
                {
                    *visibility_bool(&mut local[binding.node], ray) = true;
                }
            }
        }
        let mut inherited = Vec::with_capacity(nodes.len());
        // Install orders parents before their children.
        for (node, visibility) in nodes.iter().zip(local) {
            let mask = crate::lights::object_visibility_mask(&visibility);
            inherited.push(node.parent.map_or(mask, |parent| mask & inherited[parent]));
        }
        inherited
    }

    pub fn animated_radii(&self) -> std::collections::HashSet<usize> {
        let mut nodes = std::collections::HashSet::new();
        for track in self.layers.iter().flat_map(|layer| &layer.tracks) {
            for binding in &track.node_targets {
                if binding.property == v2::NodeProperty::Radius
                    && matches!(&track.channel, Channel::Numeric(curve) if curve.values.iter().any(|&v| v != 0.))
                {
                    // Cubic curves store tangents alongside their keyed values.
                    nodes.insert(binding.node);
                }
            }
        }
        nodes
    }
    /// Whether a track animates this node's own translation, rotation or scale.
    pub fn transforms_node(&self, node: usize) -> bool {
        self.reset_bindings.iter().any(|b| b.node == node
            && matches!(b.property, v2::NodeProperty::Translation | v2::NodeProperty::Rotation | v2::NodeProperty::Scale))
    }
    pub fn mark_nodes(&mut self, nodes: &mut [super::super::EvalNode], default_camera: usize) -> Result<()> {
        self.reset_bindings.clear();
        self.cameras = nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                matches!(n.node.kind, v2::NodeKind::Camera { .. }).then(|| (n.node.name.clone(), i))
            })
            .collect();
        let by_name: std::collections::HashMap<String, usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.node.name.is_empty())
            .map(|(i, n)| (n.node.name.clone(), i))
            .collect();
        self.bind_clocks(nodes)?;
        let mut flat = 0;
        for layer in &mut self.layers {
            for track in &mut layer.tracks {
                let flat_index = flat;
                flat += 1;
                if track.weight_target.is_some() {
                    continue;
                }
                if let Some(v2::TrackTarget::Node { node, property: property @ (v2::NodeProperty::Active | v2::NodeProperty::Speed) }) = &track.target {
                    // Read by the owning clock, never blended into the node's values.
                    let index = *by_name.get(node).with_context(|| format!("unknown track node {node}"))?;
                    match property {
                        v2::NodeProperty::Active => { self.clocks[index].active_track = Some(flat_index); self.clocks[index].gated = true; }
                        _ => self.clocks[index].speed_track = Some(flat_index),
                    }
                    self.has_clocks = true;
                    nodes[index].dynamic = true;
                    continue;
                }
                let path = || {
                    track
                        .target
                        .as_ref()
                        .map_or("glTF clip channel".into(), |t| format!("track {t}"))
                };
                let mut binding = match &track.target {
                    None | Some(v2::TrackTarget::Imported { .. }) => {
                        ensure!(!track.asset_targets.is_empty() || track.asset_visibility.is_some(), "unbound {}", path());
                        continue;
                    }
                    Some(v2::TrackTarget::Material { .. }) => {
                        ensure!(
                            track.material_targets.is_some(),
                            "material track requires program parameter binding: {}",
                            path()
                        );
                        continue;
                    }
                    Some(v2::TrackTarget::LayerWeight { .. } | v2::TrackTarget::ImageTime { .. }) => continue,
                    // Text tracks belong to a 2D canvas, which installs no 3D scene (canvas.rs applies them).
                    Some(v2::TrackTarget::Text { .. }) => anyhow::bail!("{}: a 2D text track in a 3D scene", path()),
                    Some(v2::TrackTarget::Render(property)) => {
                        use v2::RenderProperty as R;
                        if *property == R::Camera {
                            if let Channel::Discrete { values, .. } = &track.channel {
                                for value in values {
                                    ensure!(
                                        matches!(value,Sample::String(name) if self.cameras.contains_key(name.as_ref())),
                                        "camera track must reference installed cameras"
                                    );
                                }
                            }
                        }
                        continue;
                    }
                    Some(v2::TrackTarget::Node { node, property }) => NodeBinding {
                        node: *by_name
                            .get(node)
                            .with_context(|| format!("unknown track node {node}"))?,
                        property: property.clone(),
                        base: Sample::numeric(vec![]),
                    },
                };
                let node = &mut nodes[binding.node];
                if let Channel::Numeric(curve) = &track.channel {
                    let mut base = Vec::new();
                    ensure!(
                        node_numeric(&mut node.node, &binding.property, |value, _| base
                            .extend_from_slice(value))
                            && base.len() == curve.width,
                        "unsupported property or value shape: {}",
                        path()
                    );
                    binding.base = Sample::numeric(base);
                } else {
                    let v2::NodeProperty::Visibility(ray) = binding.property else {
                        anyhow::bail!("{} requires numeric values", path());
                    };
                    ensure!(
                        matches!(&track.channel,Channel::Discrete{values,..} if matches!(values[0],Sample::Bool(_))),
                        "{} requires boolean values",
                        path()
                    );
                    binding.base = Sample::Bool(*node_bool(&mut node.node, ray));
                }
                node.dynamic = true;
                if !self
                    .reset_bindings
                    .iter()
                    .any(|b| b.node == binding.node && b.property == binding.property)
                {
                    self.reset_bindings.push(binding.clone());
                }
                track.node_targets = vec![binding];
            }
        }
        for i in 0..nodes.len() {
            nodes[i].dynamic |= nodes[i].parent.is_some_and(|p| nodes[p].dynamic);
            // Existence is inherited: a gated ancestor gates the subtree.
            if nodes[i].parent.is_some_and(|p| self.clocks[p].gated) { self.clocks[i].gated = true; }
        }
        for i in 0..nodes.len() {
            if self.clocks[i].gated {
                let binding = NodeBinding { node: i, property: v2::NodeProperty::Visibility(v2::Ray::All), base: Sample::Bool(nodes[i].node.visibility.visible) };
                if !self.reset_bindings.iter().any(|b| b.node == i && b.property == binding.property) { self.reset_bindings.push(binding); }
            }
        }
        self.refresh_layer_starts();
        self.domains = self.node_domains();
        self.bind_layer_domains();
        self.subjects = self.layers.iter().flat_map(|layer| layer.tracks.iter().map(move |track| (layer, track)))
            .map(|(layer, track)| match &track.target {
                Some(v2::TrackTarget::Node { node, .. } | v2::TrackTarget::Imported { asset: node, .. }) => by_name.get(node).copied(),
                None => layer.source.clip.as_ref().and_then(|clip| by_name.get(&clip.target).copied()),
                Some(_) => None,
            })
            .collect();
        let _=default_camera;
        self.validate_reverse_clips()?;
        self.warn_inactive_rig_controls(nodes);
        Ok(())
    }
    /// The 2D canvas's binding (§8): its nodes' clocks, the parent- or scene-owned tracks that key a node's
    /// `active` or `time.speed`, and each track's subject, so a track on an absent node is not evaluated. The
    /// canvas applies the other tracks' values to its own nodes (`sampled`).
    pub(crate) fn mark_canvas_nodes<N: ClockNode>(&mut self, nodes: &mut [N]) -> Result<()> {
        self.bind_clocks(nodes)?;
        let by_name: std::collections::HashMap<&str, usize> = nodes.iter().enumerate()
            .filter(|(_, n)| !n.node().name.is_empty()).map(|(i, n)| (n.node().name.as_str(), i)).collect();
        let mut flat = 0;
        for layer in &mut self.layers {
            for track in &mut layer.tracks {
                let flat_index = flat;
                flat += 1;
                if let Some(v2::TrackTarget::Node { node, property: property @ (v2::NodeProperty::Active | v2::NodeProperty::Speed) }) = &track.target {
                    let index = *by_name.get(node.as_str()).with_context(|| format!("unknown track node {node}"))?;
                    match property {
                        v2::NodeProperty::Active => { self.clocks[index].active_track = Some(flat_index); self.clocks[index].gated = true; }
                        _ => self.clocks[index].speed_track = Some(flat_index),
                    }
                    self.has_clocks = true;
                }
            }
        }
        for i in 0..nodes.len() {
            if nodes[i].parent().is_some_and(|p| self.clocks[p].gated) { self.clocks[i].gated = true; }
        }
        self.refresh_layer_starts();
        self.domains = self.node_domains();
        self.bind_layer_domains();
        self.subjects = self.layers.iter().flat_map(|layer| layer.tracks.iter())
            .map(|track| match &track.target {
                Some(v2::TrackTarget::Node { node, .. } | v2::TrackTarget::Text { node, .. }) => by_name.get(node.as_str()).copied(),
                _ => None,
            })
            .collect();
        Ok(())
    }
    #[cfg(test)]
    pub fn camera_at(&self, time: f32, fallback: usize) -> usize {
        self.camera_at_request(&vork_time::Request::Numeric(time),fallback).expect("validated camera request")
    }
}

fn blend_sample(base: &mut Sample, value: &Sample, weight: f32, additive: bool) {
    match (base, value) {
        (Sample::Numeric(base), Sample::Numeric(value)) => {
            blend(base, value, weight, additive, Combine::Add)
        }
        (Sample::Bool(base), Sample::Bool(value)) if weight >= 0.5 && !additive => *base = *value,
        (Sample::String(base), Sample::String(value)) if weight >= 0.5 && !additive => {
            base.clone_from(value)
        }
        _ => {}
    }
}
fn reset_node(node: &mut v2::Node, binding: &NodeBinding) {
    match (&binding.base, &binding.property) {
        (Sample::Numeric(base), property) => {
            node_numeric(node, property, |value, _| value.copy_from_slice(base));
        }
        (Sample::Bool(base), v2::NodeProperty::Visibility(ray)) => {
            *node_bool(node, *ray) = *base;
        }
        _ => {}
    }
}
fn apply_node(
    node: &mut v2::Node,
    property: &v2::NodeProperty,
    sample: &Sample,
    weight: f32,
    additive: bool,
) {
    match (sample, property) {
        (Sample::Numeric(sample), property) => {
            node_numeric(node, property, |base, kind| {
                blend(base, sample, weight, additive, kind)
            });
        }
        (Sample::Bool(sample), v2::NodeProperty::Visibility(ray)) if weight >= 0.5 && !additive => {
            *node_bool(node, *ray) = *sample;
        }
        _ => {}
    }
}
fn node_bool(node: &mut v2::Node, ray: v2::Ray) -> &mut bool {
    visibility_bool(&mut node.visibility, ray)
}
fn visibility_bool(v: &mut v2::Visibility, ray: v2::Ray) -> &mut bool {
    match ray {
        v2::Ray::All => &mut v.visible,
        v2::Ray::Camera => &mut v.camera,
        v2::Ray::Shadow => &mut v.shadow,
        v2::Ray::Diffuse => &mut v.diffuse,
        v2::Ray::Glossy => &mut v.glossy,
        v2::Ray::Transmission => &mut v.transmission,
    }
}
/// Apply `apply` to the numeric value of `property`; false when the node has none.
fn node_numeric(
    node: &mut v2::Node,
    property: &v2::NodeProperty,
    mut apply: impl FnMut(&mut [f32], Combine),
) -> bool {
    use v2::{NodeKind as K, NodeProperty as P};
    macro_rules! scalar {
        ($v:expr) => {{
            apply(std::slice::from_mut($v), Combine::Add);
            true
        }};
    }
    match (&mut node.kind, property) {
        (_, P::RigWeight(name)) => match node.rig.iter_mut().find(|r| r.name.as_ref() == Some(name)) {
            Some(record) => scalar!(&mut record.weight),
            None => false,
        },
        (_, P::AudioGain) => match &mut node.audio {
            Some(audio) => scalar!(&mut audio.gain),
            None => false,
        },
        (_, P::Translation) => {
            apply(&mut node.transform.translation, Combine::Add);
            true
        }
        (K::Camera { .. }, P::Target) => {
            let Some(v2::AimTarget::Point(point)) = &mut node.target else { return false };
            apply(point, Combine::Add);
            true
        }
        (_, P::Rotation) => {
            apply(node.transform.rotation_mut(), Combine::Rotation);
            true
        }
        (_, P::Scale) => {
            apply(&mut node.transform.scale, Combine::Multiply);
            true
        }
        (K::Mesh { morph_weights, .. }, P::MorphWeight(name)) => {
            match morph_weights.get_mut(name) {
                Some(value) => scalar!(value),
                None => false,
            }
        }
        (
            K::Light {
                color,
                shape,
                image, material,
                ..
            },
            P::Color,
        ) => {
            apply(
                color.get_or_insert(shape.default_color(image.is_some() || material.is_some())),
                Combine::Add,
            );
            true
        }
        (
            K::Light {
                energy: Some(value),
                ..
            },
            P::Energy,
        ) => scalar!(value),
        (K::Light { temperature: Some(value), .. }, P::Temperature) => scalar!(value),
        (K::Light { angle, .. }, P::Angle) => scalar!(angle),
        (K::Light { radius, .. }, P::Radius) => scalar!(radius),
        (K::Light { spot_blend, .. }, P::SpotBlend) => scalar!(spot_blend),
        (K::Light { spot_size, .. }, P::SpotSize) => scalar!(spot_size),
        (K::Light { size: width, .. }, P::Width) => scalar!(width),
        (K::Light { size: width, size_y: height, .. }, P::Height) => {
            let height = height.get_or_insert(*width);
            scalar!(height)
        },
        _ => false,
    }
}

#[cfg(test)]
mod quaternion_tests {
    use super::*;
    #[test]
    fn antipodal_cubic_midpoint_retains_valid_direction() -> Result<()> {
        let track: v2::Track = vork_scene::v2::from_test_value(
            serde_json::json!({"path":["nodes","actor","rotation"],"keys":[[0,[0,0,0,1],[0,0,0,0],[0,0,0,0]],[1,[0,0,0,-1],[0,0,0,0],[0,0,0,0]]],"interpolation":"CUBICSPLINE"}),
        )?;
        let v2::Values::Inline(values) = &track.values else { unreachable!() };
        let curve = Curve::authored(&track, true, vec![0., 1.], values)?;
        let mut value = vec![];
        curve.sample(0.5, &mut value);
        assert_eq!(value, [0., 0., 0., 1.]);
        Ok(())
    }
}

#[cfg(test)]
mod camera_cut_tests {
    use super::*;
    use serde_json::{Value, json};

    fn placed_shot(children: Value, layers: Value) -> Value {
        json!({"version":2,"composition":{"space":"2d"},"nodes":[{
            "name":"shot","composition":{"space":"3d"},"children":children,"animation":layers
        }]})
    }
    fn cameras() -> Value {
        json!([{"type":"camera","name":"a"},{"type":"camera","name":"b"}])
    }
    fn cut(path: Value) -> Value {
        json!({"path":path,"keys":[[0,"a"],[1,"b"]]})
    }
    fn compare_shots(canvas: Value, standalone: Value, samples: &[(f32, &str)]) -> Result<()> {
        let read = |doc: Value| v2::Scene::from_json(&serde_json::to_vec(&doc)?);
        let world = read(standalone)?;
        let placed = read(canvas)?.world_part("shot", [64,32])?;
        for scene in [world, placed] {
            let plan = Plan::compile(&scene, std::path::Path::new("."))?;
            for &(time, camera) in samples {
                assert_eq!(plan.start_camera(&scene.render,time).as_deref(), Some(camera), "time {time}");
            }
        }
        Ok(())
    }
    #[test]
    fn placed_cut_weight() -> Result<()> {
        let mut canvas = placed_shot(cameras(), json!([]));
        canvas["nodes"][0]["composition"]["camera"] = "a".into();
        let mut layers = json!([
            {"tracks":[{"path":["animation","enable","weight"],"keys":[[0,1]]}]},
            {"name":"enable","weight":0,"tracks":[{"path":["animation","cut","weight"],"keys":[[0,0],[4,1]]}]},
            {"name":"cut","weight":0,"tracks":[cut(json!(["render","camera"]))]}]);
        let alone = json!({"version":2,"render":{"camera":"a"},"nodes":cameras(),"animation":layers});
        layers[2]["tracks"][0]["path"] = json!(["nodes","shot","composition","camera"]);
        canvas["animation"] = layers;
        compare_shots(canvas, alone, &[(1.9,"a"),(2.1,"b")])
    }
    #[test]
    fn placed_cut_loop() -> Result<()> {
        let buffers = json!({"t":{"type":"f32","data":[0,4]},"v":{"type":"vec3","data":[[0,0,0],[1,0,0]]}});
        let mut layers = json!([{"loop":true,"tracks":[cut(json!(["render","camera"])),
            {"path":["nodes","a","translation"],"keys":{"times":"t","values":"v"}}]}]);
        let alone = json!({"version":2,"nodes":cameras(),"animation":layers,"buffers":buffers});
        layers[0]["tracks"][0]["path"] = json!(["composition","camera"]);
        layers[0]["tracks"][1]["path"] = json!(["translation"]);
        let mut canvas = placed_shot(cameras(), layers);
        canvas["buffers"] = buffers;
        compare_shots(canvas, alone, &[(0.99,"a"),(1.01,"b"),(3.99,"b"),(4.01,"a")])
    }
    #[test]
    fn placed_cut_imported() -> Result<()> {
        let nodes = json!([{"type":"asset","name":"rig","file":"camera.gltf"}]);
        let mut layers = json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"rig/shot"]]}]}]);
        let alone = json!({"version":2,"nodes":nodes,"animation":layers});
        layers[0]["tracks"][0]["path"] = json!(["composition","camera"]);
        compare_shots(placed_shot(nodes,layers),alone,&[(0.,"rig/shot")])
    }
    #[test]
    fn placed_cut_invalid_clip() {
        let doc = placed_shot(json!([{"type":"camera","name":"a"}]),json!([{"clip":{"target":"missing","index":0}}]));
        let err = v2::Scene::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap_err();
        assert!(format!("{err:#}").contains("descendant asset node"));
    }
    #[test]
    fn placed_cut_conflicting_owners() {
        let mut doc = placed_shot(cameras(),json!([{"tracks":[cut(json!(["composition","camera"]))]}]));
        doc["animation"] = json!([{"tracks":[cut(json!(["nodes","shot","composition","camera"]))]}]);
        let err = v2::Scene::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap_err();
        assert!(format!("{err:#}").contains("a property has one owner"));
    }
    #[test]
    fn node_radius_blends_point_and_spot_emitters() {
        for shape in ["point", "spot"] {
            let mut node: v2::Node = vork_scene::v2::from_test_value(serde_json::json!({"type":"light","shape":shape,"radius":0.1})).unwrap();
            apply_node(&mut node, &v2::NodeProperty::Radius, &Sample::numeric(vec![0.3]), 0.5, false);
            let v2::NodeKind::Light { radius, .. } = node.kind else { unreachable!() };
            assert!((radius-0.2).abs()<1e-6);
        }
    }
    #[test]
    fn photon_visibility_uses_boolean_keys_and_inherited_masks() -> Result<()> {
        use serde_json::json;
        let scene: v2::Scene = vork_scene::v2::from_test_value(json!({
            "version":2,
            "nodes":[
                {"type":"light","shape":"sun","name":"dark","visible_transmission":false},
                {"type":"light","shape":"sun","name":"switch","visible_transmission":false},
                {"type":"light","shape":"sun","name":"child"},
                {"type":"light","shape":"sun","name":"base"}
            ],
            "animation":[{"tracks":[
                {"path":["nodes","dark","visible_transmission"],"keys":[[0,false],[1,false]]},
                {"path":["nodes","switch","visible_transmission"],"keys":[[0,false],[1,true]]},
                {"path":["nodes","base","visible_transmission"],"keys":[[0,false],[1,false]]}
            ]}]
        }))?;
        let mut nodes: Vec<_> = scene.nodes.iter().enumerate().map(|(id, node)| crate::EvalNode {
            camera: None, node: node.clone(), parent: (id == 2).then_some(0),
            world: glam::Mat4::IDENTITY, dynamic: false, embedded: None,
        }).collect();
        let mut plan = Plan::compile(&scene, std::path::Path::new("."))?;
        plan.mark_nodes(&mut nodes, 0)?;
        let transmission = crate::constants::RAY_TRANSMISSION;
        let masks = plan.possible_visibility_masks(&nodes);
        let can_transmit = |id: usize| masks[id] & transmission != 0;
        assert_eq!([can_transmit(0), can_transmit(1), can_transmit(2), can_transmit(3)],
            [false, true, false, true]);
        Ok(())
    }
    fn plan(animation: serde_json::Value) -> Result<Plan> {
        let input: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"render":{"duration":2,"camera":"a"},
            "nodes":[{"type":"camera","name":"a","material":{"program":"std/camera","inputs":{"projection":"persp"}}},{"type":"camera","name":"b","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],
            "animation":animation
        }))?;
        input.validate()?;
        let mut plan = Plan::compile(&input, std::path::Path::new("."))?;
        let mut nodes: Vec<_> = ["a", "b"]
            .into_iter()
            .map(|name| crate::EvalNode { camera: None,
                node: vork_scene::v2::from_test_value(serde_json::json!({"type":"camera","name":name}))
                    .unwrap(),
                parent: None,
                world: glam::Mat4::IDENTITY,
                dynamic: false,
                embedded: None,
            })
            .collect();
        plan.mark_nodes(&mut nodes, 0)?;
        Ok(plan)
    }
    #[test]
    fn retained_translation_updates_keys_and_weighted_base() -> Result<()> {
        use serde_json::json;
        let track = |end, x| json!({"path":["nodes","a","translation"],"keys":[[0,[1,0,0]],[end,[x,0,0]]]});
        let old = track(1, 3);
        let mut plan = plan(json!([{"weight":0.5,"tracks":[old]}]))?;
        let old: v2::Track = vork_scene::v2::from_test_value(old)?;
        let next = vork_scene::v2::from_test_value(track(1, 7))?;
        let retimed = vork_scene::v2::from_test_value(track(2, 7))?;
        assert!(!plan.edit_translation(0, &old, &retimed, 0, [2.,0.,0.])?);
        assert!(plan.edit_translation(0, &old, &next, 0, [2.,0.,0.])?);
        let mut samples = plan.samples();
        plan.sample_into(0.5, &mut samples);
        let mut nodes = vec![Some(crate::EvalNode { node: vork_scene::v2::from_test_value(json!({"type":"camera","name":"a"}))?,
            world: glam::Mat4::IDENTITY, camera: None, dynamic: true, embedded: None, parent: None })];
        plan.apply_nodes(&samples, &mut nodes);
        assert_eq!(nodes[0].as_ref().unwrap().node.transform.translation, [3., 0., 0.]);
        Ok(())
    }
    #[test]
    fn start_camera_uses_negative_offset_loop_and_ordered_layers() -> Result<()> {
        let plan = plan(serde_json::json!([
            {"tracks":[{"path":["render","camera"],"keys":[[0,"a"]]}]},
            {"offset":-0.25,"loop":true,"tracks":[{
                "path":["render","camera"],"keys":[[0,"a"],[0.5,"b"],[1,"a"]]
            }]}
        ]))?;
        assert_eq!(plan.start_camera(&v2::Render::default(), 0.).as_deref(), Some("b"));
        assert_eq!(plan.start_camera(&v2::Render::default(), 0.5).as_deref(), Some("a"));
        assert_eq!(plan.camera_at(0., 0), 1);
        Ok(())
    }
    #[test]
    fn start_camera_uses_buffer_backed_layer_weight() -> Result<()> {
        let scene: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"nodes":[{"type":"camera","name":"a"},{"type":"camera","name":"b"}],
            "buffers":{"times":{"type":"f32","data":[0,1]},"weights":{"type":"f32","data":[1,0]}},
            "animation":[
                {"tracks":[{"path":["animation","cut","weight"],"keys":{"times":"times","values":"weights"}}]},
                {"name":"cut","weight":0,"tracks":[{"path":["render","camera"],"keys":[[0,"b"]]}]}
            ]
        }))?;
        let plan = Plan::compile(&scene, std::path::Path::new("."))?;
        assert_eq!(plan.start_camera(&scene.render, 0.).as_deref(), Some("b"));
        Ok(())
    }
    #[test]
    fn numeric_clock_controls_accept_scalar_arrays_tiny_speed_and_cubics() -> Result<()> {
        for weight in [serde_json::json!(0.5), serde_json::json!([0.5])] {
            let plan = plan(serde_json::json!([
                {"tracks":[{"path":["animation","cut","weight"],"keys":[[0,weight]]}]},
                {"name":"cut","weight":0,"speed":1e-20,"tracks":[{"path":["render","camera"],"keys":[[0,"b"]]}]}
            ]))?;
            assert_eq!(plan.camera_at(0.1234567,0),1);
        }
        let scene: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"nodes":[{"type":"camera","name":"a"}],
            "images":{"clip":{"file":"missing%04d.png"}},
            "animation":[{"tracks":[{"path":["images","clip","time"],"keys":[[0,0],[1,1]],"interpolation":"CUBICSPLINE"}]}]
        }))?;
        scene.validate()?;
        let plan = Plan::compile(&scene,std::path::Path::new("."))?;
        let mut samples=plan.samples();
        let t=0.1234567;
        plan.sample_into(t,&mut samples);
        let request=vork_time::Request::Numeric(t).exact()?;
        let actual=plan.image_time_exact(&samples,&request,"clip",vork_time::Request::Numeric(0.).exact()?)?.numeric()?;
        assert!((actual-(3.*t*t-2.*t*t*t)).abs()<1e-7);
        Ok(())
    }
    #[test]
    fn camera_cut_shutter_interval_respects_offset_speed_and_loop() -> Result<()> {
        let plan = plan(
            serde_json::json!([{"offset":0.2,"speed":2,"loop":true,"tracks":[{
                "path":["render","camera"],"interpolation":"STEP","keys":[[0,"a"],[0.4,"b"],[1,"a"]]
            }]}]),
        )?;
        for nominal in [0.25_f32,0.75,1.75,100.75] {
            let point=vork_time::Request::Numeric(nominal).exact()?;
            for target in [nominal-0.2,nominal+0.2] {
                let clamped=plan.clamp_camera_request(&point,&vork_time::Request::Numeric(target).exact()?,0)?;
                assert_eq!(plan.camera_at_request(&vork_time::Request::Exact(clamped),0)?,1);
            }
        }
        Ok(())
    }
    #[test]
    fn rational_cut_initialization_and_one_sided_history_share_identity()->Result<()> {
        use vork_time::{Request,Time,exact::{Germ,decimal}};
        let plan=plan(serde_json::json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"a"],["1/24","b"]]}]}]))?;
        let cut=Request::Frame(1,Time::integer(24));
        assert_eq!(plan.start_camera(&v2::Render::default(),&cut).as_deref(),Some("b"));
        assert_eq!(plan.camera_at_request(&cut,0)?,1);
        let nominal=Germ::point(decimal("1/48")?);
        let clamped=plan.clamp_camera_request(&nominal,&Germ::point(decimal("1/12")?),0)?;
        assert_eq!(clamped,Germ::left(decimal("1/24")?));
        assert_eq!(Request::Exact(clamped).previous(Time::integer(48))?.exact()?,Germ::left(decimal("1/48")?));
        Ok(())
    }
    #[test]
    fn returning_to_a_camera_starts_a_distinct_owning_interval()->Result<()> {
        let plan=plan(serde_json::json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"a"],[0.4,"b"],[0.6,"a"]]}]}]))?;
        let current=vork_time::exact::Germ::point(vork_time::exact::decimal("3/4")?);
        let previous=vork_time::exact::Germ::point(vork_time::exact::decimal("1/4")?);
        assert_eq!(plan.camera_at_request(&vork_time::Request::Exact(current.clone()),0)?,plan.camera_at_request(&vork_time::Request::Exact(previous.clone()),0)?);
        assert_ne!(plan.clamp_camera_request(&current,&previous,0)?,previous);
        Ok(())
    }
    #[test]
    fn cubic_layer_weight_keeps_both_camera_threshold_crossings() -> Result<()> {
        let plan = plan(serde_json::json!([
            {"tracks":[{"path":["animation","cut","weight"],"keys":[[0,0,0,4],[1,0,-4,0]],"interpolation":"CUBICSPLINE"}]},
            {"name":"cut","weight":0,"tracks":[{"path":["render","camera"],"keys":[[0,"b"]],"interpolation":"STEP"}]}
        ]))?;
        for (nominal,target) in [(0.15_f32,0.14_f32),(0.85,0.86)] {
            let nominal=vork_time::Request::Numeric(nominal).exact()?;
            let target=vork_time::Request::Numeric(target).exact()?;
            let clamped=plan.clamp_camera_request(&nominal,&target,0)?;
            assert_ne!(clamped,target);
            assert_eq!(plan.camera_at_request(&vork_time::Request::Exact(clamped),0)?,1);
        }
        Ok(())
    }
    #[test]
    fn visible_defaults_to_step_and_rejects_continuous_or_additive_blends() -> Result<()> {
        plan(serde_json::json!([{"tracks":[{
            "path":["nodes","a","visible"],"keys":[[0,false],[1,true]]
        }]}]))?;
        for interpolation in ["LINEAR", "CUBICSPLINE"] {
            assert!(plan(serde_json::json!([{"tracks":[{
                "path":["nodes","a","visible"],"keys":[[0,false],[1,true]],"interpolation":interpolation
            }]}])).is_err());
        }
        assert!(plan(serde_json::json!([{"blend":"combine","tracks":[{
            "path":["nodes","a","visible"],"keys":[[0,false],[1,true]]
        }]}])).is_err());
        Ok(())
    }
    #[test]
    fn additive_boolean_tracks_fail_validation() {
        assert!(plan(serde_json::json!([{"blend":"combine","tracks":[{
            "path":["nodes","a","visible_camera"],"keys":[[0,true],[1,false]],"interpolation":"STEP"
        }]}])).is_err());
    }
}

/// Conservative component envelopes, including cubic Bezier control hulls and
/// ordered layer weights. Used only while installing projected curve detail.
impl Plan {
    pub(crate) fn node_envelope(
        &self,
        node: &str,
        property: &v2::NodeProperty,
        base: &[f32],
    ) -> Vec<[f32; 2]> {
        self.numeric_envelope(base, *property == v2::NodeProperty::Scale, |target| {
            matches!(target, v2::TrackTarget::Node { node: n, property: p } if n == node && p == property)
        })
    }

    pub(crate) fn material_scalar_envelope(&self, material: &str, input: &str, base: f32) -> [f32; 2] {
        self.numeric_envelope(&[base], false, |target| {
            matches!(target, v2::TrackTarget::Material { material: m, input: i } if m == material && i == input)
        })[0]
    }

    fn numeric_envelope(
        &self,
        base: &[f32],
        scale: bool,
        matches_target: impl Fn(&v2::TrackTarget) -> bool,
    ) -> Vec<[f32; 2]> {
        fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
            [a[0] + b[0], a[1] + b[1]]
        }
        fn mul(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
            let v = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]];
            [
                v.into_iter().fold(f32::INFINITY, f32::min),
                v.into_iter().fold(f32::NEG_INFINITY, f32::max),
            ]
        }
        fn combine(a: [f32; 2], b: [f32; 2], w: [f32; 2], additive: bool, scale: bool) -> [f32; 2] {
            if additive && scale {
                // A signed power; retain both signs if the sample crosses zero.
                let magnitude = [b[0].abs(), b[1].abs()];
                let low = if b[0] <= 0. && b[1] >= 0. {
                    0.
                } else {
                    magnitude[0].min(magnitude[1])
                };
                let high = magnitude[0].max(magnitude[1]);
                let powers = [
                    low.powf(w[0]),
                    low.powf(w[1]),
                    high.powf(w[0]),
                    high.powf(w[1]),
                ];
                let lo = powers.into_iter().fold(f32::INFINITY, f32::min);
                let hi = powers.into_iter().fold(f32::NEG_INFINITY, f32::max);
                let factor = if b[0] >= 0. {
                    [lo, hi]
                } else if b[1] <= 0. {
                    [-hi, -lo]
                } else {
                    [-hi, hi]
                };
                return mul(a, factor);
            }
            if additive {
                return add(a, mul(w, b));
            }
            if w == [1.; 2] {
                return b;
            }
            if w[0] >= 0. && w[1] <= 1. {
                return [a[0].min(b[0]), a[1].max(b[1])];
            }
            add(mul([1. - w[1], 1. - w[0]], a), mul(w, b))
        }
        fn hull(curve: &Curve) -> Vec<[f32; 2]> {
            // Euler storage holds three angles; sampled values are unit quaternions.
            if curve.euler {
                return vec![[-1., 1.]; 4];
            }
            let mut result = vec![[f32::INFINITY, f32::NEG_INFINITY]; curve.width];
            let cubic = curve.interpolation == Interpolation::Cubic;
            for key in 0..curve.times.len() {
                for (component, bound) in result.iter_mut().enumerate() {
                    let at = |key: usize, part: usize| {
                        curve.values
                            [(key * if cubic { 3 } else { 1 } + part) * curve.width + component]
                    };
                    let value = at(key, usize::from(cubic));
                    let mut include = |v: f32| {
                        bound[0] = bound[0].min(v);
                        bound[1] = bound[1].max(v);
                    };
                    include(value);
                    if cubic && key + 1 < curve.times.len() {
                        let dt = (curve.times[key + 1] - curve.times[key]) / 3.;
                        include(value + dt * at(key, 2));
                        include(at(key + 1, 1) - dt * at(key + 1, 0));
                    }
                }
            }
            result
        }
        let mut result: Vec<_> = base.iter().map(|v| [*v; 2]).collect();
        let mut weights: Vec<_> = self.layers.iter().map(|l| [l.source.weight; 2]).collect();
        for (index, layer) in self.layers.iter().enumerate() {
            let weight = weights[index];
            for track in &layer.tracks {
                let matches = track.target.as_ref().is_some_and(&matches_target);
                if track.weight_target.is_none() && !matches {
                    continue;
                }
                let Channel::Numeric(curve) = &track.channel else {
                    continue;
                };
                let bound = hull(curve);
                let additive = matches!(layer.source.blend, v2::Blend::Add);
                if let Some(target) = track.weight_target {
                    weights[target] = combine(weights[target], bound[0], weight, additive, false);
                }
                if matches {
                    for (out, bound) in result.iter_mut().zip(bound) {
                        *out = combine(
                            *out,
                            bound,
                            weight,
                            additive,
                            scale,
                        );
                    }
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod envelope_tests {
    use super::*;
    #[test]
    fn cubic_envelope_covers_interior_overshoot_and_layer_combination() -> Result<()> {
        let scene: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "nodes":[{"type":"camera","name":"camera"}],
            "animation":[{"tracks":[{"path":["nodes","camera","scale"],"keys":[[0,[35,35,35],[0,0,0],[50,50,50]],[2,[35,35,35],[-50,-50,-50],[0,0,0]]],"interpolation":"CUBICSPLINE"}]},{"weight":0.5,"blend":"combine","tracks":[{"path":["nodes","camera","scale"],"keys":[[0,[2,2,2]],[2,[4,4,4]]]}]}]
        }))?;
        let plan = Plan::compile(&scene, std::path::Path::new("."))?;
        let bounds = plan.node_envelope("camera", &v2::NodeProperty::Scale, &[50.;3])[0];
        assert!(bounds[1] > 50.);
        for step in 0..=100 {
            let time = step as f32 / 50.;
            let mut value = vec![];
            let Channel::Numeric(curve) = &plan.layers[0].tracks[0].channel else {
                unreachable!()
            };
            curve.sample(time, &mut value);
            let actual = value[0] * (2. + time).powf(0.5);
            assert!(actual >= bounds[0] && actual <= bounds[1]);
        }
        Ok(())
    }
}

/// Bake time-invariant material tracks before any stage installs resources. Keep
/// layer spans so removing a constant endpoint cannot change another track's loop.
pub(crate) fn fold_material_inputs(scene: &mut v2::Scene, base: &std::path::Path, opened: &crate::footage::Opened) -> Result<()> {
    if !scene.animation.iter().any(|l| l.tracks.iter().flatten().any(|t| t.path.first().is_some_and(|p| p == "materials"))) { return Ok(()); }
    let mut plan = Plan::compile_in(scene, base, None, opened)?;
    fold_material_inputs_in(scene, &mut plan)
}

/// Keep the compiled layer clocks and disable the tracks baked into input records.
pub(crate) fn fold_material_inputs_in(scene: &mut v2::Scene, plan: &mut Plan) -> Result<()> {
    let constant = |channel: &Channel| match channel {
        Channel::Style(track) => track.values.iter().all(|v|v==&track.values[0]),
        Channel::Numeric(curve) => {
            let cubic = curve.interpolation == Interpolation::Cubic;
            let stride = curve.width * if cubic {3} else {1};
            let first = &curve.values[if cubic {curve.width} else {0}..if cubic {curve.width * 2} else {curve.width}];
            curve.values.chunks_exact(stride).all(|key| {
                if cubic { &key[curve.width..curve.width * 2] == first && key[..curve.width].iter().chain(&key[curve.width * 2..]).all(|v| *v == 0.) }
                else { key == first }
            })
        },
        Channel::Discrete { values, .. } => values.iter().all(|v| v == &values[0]),
    };
    // A changing layer weight can make even a constant key time-varying.
    if plan.layers.iter().flat_map(|l| &l.tracks).any(|t| t.weight_target.is_some() && !constant(&t.channel)) { return Ok(()); }
    let mut fields = std::collections::BTreeMap::<(String, String), bool>::new();
    for track in plan.layers.iter().flat_map(|l| &l.tracks) {
        if let Some(v2::TrackTarget::Material {material, input}) = &track.target {
            *fields.entry((material.clone(), input.clone())).or_insert(true) &= constant(&track.channel);
        }
    }
    let fields: Vec<_> = fields.into_iter().filter_map(|(field, fixed)| fixed.then_some(field)).collect();
    for (slot, (name, input)) in fields.iter().enumerate() {
        let material = &scene.materials[name];
        let value = material.inputs.get(input);
        let native = material.implementation() == v2::MaterialImplementation::OpenPbr;
        let default = match value {
            Some(v2::Input::Number(v)) => vec![*v],
            Some(v2::Input::Vector(v)) => v.clone(),
            Some(v2::Input::Bool(_)) => continue,
            Some(v2::Input::Attribute(binding)) if native => match &binding.factor {
                Some(v2::Factor::Number(v)) => vec![*v],
                Some(v2::Factor::Vector(v)) => v.clone(),
                None => vec![1.; if matches!(v2::OpenPbrParam::find(input).unwrap().kind, v2::OpenPbrKind::Color3 | v2::OpenPbrKind::Vector3) {3} else {1}],
            },
            Some(_) => continue,
            None if native => {
                let p = v2::OpenPbrParam::find(input).unwrap();
                if p.kind == v2::OpenPbrKind::Vector3 {vec![0.;3]} else {p.default.to_vec()}
            },
            None => {
                let track = plan.layers.iter().flat_map(|l| &l.tracks).find(|t| matches!(&t.target, Some(v2::TrackTarget::Material {material, input: i}) if material == name && i == input)).unwrap();
                let Channel::Numeric(curve) = &track.channel else {continue};
                vec![0.; curve.width]
            }
        };
        plan.bind_material(&(name.clone(), input.clone()), vec![MaterialBinding {slot, parameter: 0, storage: None, enum_tokens: None, default: Sample::numeric(default), offset: 0.}])?;
    }
    let mut samples = plan.samples();
    plan.sample_material_offset(0., 0., &mut samples);
    let mut folded = std::collections::BTreeSet::new();
    for (binding, value) in plan.material_values(&samples, 0.) {
        let (name, input) = &fields[binding.slot];
        let Sample::Numeric(value) = value else {continue};
        let value = if value.len() == 1 {v2::Input::Number(value[0])} else {v2::Input::Vector(value.to_vec())};
        let material = scene.materials.get_mut(name).unwrap();
        let factor = match &value {
            v2::Input::Number(v) => v2::Factor::Number(*v),
            v2::Input::Vector(v) => v2::Factor::Vector(v.clone()),
            _ => unreachable!(),
        };
        match material.inputs.get_mut(input) {
            Some(v2::Input::Attribute(binding)) => binding.factor = Some(factor),
            _ => { material.inputs.insert(input.clone(), value); }
        }
        folded.insert((name.clone(), input.clone()));
    }
    // The temporary writes served only to fold these values. Keep the layers
    // and their endpoints for reads of the remaining tracks.
    if let Some(index) = plan.material_tracks.get_mut() {
        for (field, tracks) in index.iter() {
            for &(layer, track) in tracks {
                let track = &mut plan.layers[layer].tracks[track];
                track.material_targets = None;
                if folded.contains(field) {
                    track.target = None;
                }
            }
        }
        index.retain(|field, _| !folded.contains(field));
    }
    plan.material_bindings.clear();
    plan.material_binding_indices.clear();
    plan.material_offsets.clear();
    plan.material_offset_bits.clear();
    for (layer, compiled) in scene.animation.iter_mut().zip(&plan.layers) {
        layer.source_span = compiled.span;
        layer.source_clock_span = compiled.time_span.as_ref().map(|span|span.endpoints.clone()).unwrap_or_default();
        if let Some(tracks) = &mut layer.tracks {
            tracks.retain(|track| !matches!(track.path.as_slice(), [root, name, inputs, input] if root == "materials" && inputs == "inputs" && folded.contains(&(name.clone(), input.clone()))));
        }
    }
    let referenced: std::collections::BTreeSet<_> = scene.animation.iter().flat_map(|l| l.tracks.iter().flatten())
        .filter_map(|t| match t.path.as_slice() { [root, name, field] if root == "animation" && field == "weight" => Some(name.clone()), _ => None }).collect();
    scene.animation.retain(|layer| layer.clip.is_some() || layer.tracks.as_ref().is_some_and(|t| !t.is_empty()) || layer.name.as_ref().is_some_and(|name| referenced.contains(name)));
    Ok(())
}

#[cfg(test)]
mod material_binding_tests {
    use super::*;
    use serde_json::{Map, Value, json};

    #[test]
    fn phased_material_bindings_index_each_nonzero_offset_once_per_binding() -> Result<()> {
        const OFFSETS: usize = 256;
        let offsets: Vec<_> = (1..=OFFSETS).rev().map(|step| step as f32 / 256.).collect();
        let mut plan = Plan::default();
        MATERIAL_OFFSET_LOOKUPS.with(|lookups| lookups.set(0));

        for (parameter, input) in ["base_weight", "specular_weight"].into_iter().enumerate() {
            let bindings = [0., -0.].into_iter().chain(offsets.iter().copied())
                .enumerate()
                .map(|(slot, offset)| MaterialBinding {
                    slot,
                    parameter,
                    storage: None,
                    enum_tokens: None,
                    default: Sample::numeric(vec![0.]),
                    offset,
                })
                .collect();
            plan.bind_material(&("phased".to_owned(), input.to_owned()), bindings)?;
        }

        assert_eq!(plan.material_binding_count(), 2 * (OFFSETS + 2));
        assert_eq!(plan.material_offsets(), offsets);
        assert_eq!(MATERIAL_OFFSET_LOOKUPS.with(|lookups| lookups.get()), 2 * OFFSETS);
        Ok(())
    }

    #[test]
    fn material_read_batch_does_one_binding_lookup_per_target() -> Result<()> {
        const MATERIALS: usize = 256;
        let mut materials = Map::new();
        let mut tracks = Vec::new();
        let mut questions = Vec::new();
        for index in 0..MATERIALS {
            let name = format!("material_{index}");
            materials.insert(name.clone(), json!({}));
            let start = index as f64 / MATERIALS as f64;
            tracks.push(json!({
                "path": ["materials", name, "inputs", "base_weight"],
                "keys": [[0, start], [1, 1]]
            }));
            questions.push(json!({"material": name, "read": "inputs", "at": 0.5}));
        }
        let scene = v2::from_test_value(json!({
            "version": 2, "nodes": [], "materials": materials, "animation": [{"tracks": tracks}]
        }))?;
        MATERIAL_BINDING_KEY_READS.with(|reads| reads.set(0));
        let answers = crate::ask::scene(scene, std::path::Path::new("."), &Value::Array(questions))?;
        assert_eq!(answers.as_array().unwrap().len(), MATERIALS);
        for index in 0..MATERIALS {
            let actual = answers[index]["base_weight"].as_f64().unwrap();
            let expected = (1. + index as f64 / MATERIALS as f64) * 0.5;
            assert!(
                (actual - expected).abs() <= 1e-7,
                "material_{index}: expected {expected}, got {actual}"
            );
        }
        assert_eq!(MATERIAL_BINDING_KEY_READS.with(|reads| reads.get()), MATERIALS);
        Ok(())
    }
}

#[cfg(test)]
mod asset_index_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn asset_index_work_is_independent_of_unrelated_population() -> Result<()> {
        let mut plan = Plan::default();
        plan.layers.push(CompiledLayer { owner: None, owner_node: None, owner_layer_ordinal: 0, exact_domain: 0, numeric_domain: 0, source: serde_json::from_value(json!({"tracks":[]}))?, tracks: vec![], span: None, time_span: None });
        let curve = std::sync::Arc::new(Curve { times: vec![0.,1.].into(), values: vec![0.,0.,0.,1.,2.,3.].into(), width: 3,
            interpolation: Interpolation::Linear, rotation: false, euler: false });
        for asset in 0..1024 {
            plan.add_clip_curve(0, curve.clone(), AssetTarget { asset, node: 0, property: gltf::animation::Property::Translation, component: None });
        }
        plan.finish_asset_bindings()?;
        assert_eq!(plan.asset_bindings.len(),1024);
        assert!(plan.asset_bindings.iter().all(|bindings|bindings.transforms.len()==1));
        let mut samples=plan.samples();
        plan.sample_into(0.5,&mut samples);
        let mut visits=0;
        plan.apply_asset(17,&samples,|target,value,_,_| {
            visits+=1;
            assert_eq!(target.asset,17);
            assert_eq!(*value,Sample::numeric(vec![0.5,1.,1.5]));
        });
        assert_eq!(visits,1);
        Ok(())
    }

    #[test]
    fn indexed_assets_match_ordered_scan_across_slots_seeks_and_rebinding() -> Result<()> {
        let scene: v2::Scene = vork_scene::v2::from_test_value(json!({"version":2,
            "nodes":[{"type":"asset","name":"a","file":"a.gltf"},{"type":"asset","name":"b","file":"b.gltf"}],
            "animation":[
                {"tracks":[{"path":["animation","add","weight"],"keys":[[0,0],[2,1]]}]},
                {"name":"base","loop":true,"offset":-0.2,"tracks":[
                    {"path":["nodes","a","nodes","joint","translation"],"keys":[[0,[1,2,3]],[2,[3,4,5]]]},
                    {"path":["nodes","b","nodes","joint","scale"],"keys":[[0,[1,1,1]],[2,[2,3,4]]]},
                    {"path":["nodes","a","nodes","joint","visible"],"keys":[[0,false],[1,true]]}]},
                {"name":"add","blend":"combine","weight":0.75,"tracks":[
                    {"path":["nodes","a","nodes","joint","translation"],"keys":[[0,[0,0,0]],[2,[0,2,0]]]}]}
            ]}))?;
        let doc = gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},"nodes":[{"name":"joint"}]}"#)?;
        let mut plan = Plan::compile(&scene, std::path::Path::new("."))?;
        plan.bind_asset(&doc.document, "a", 0, false)?;
        plan.bind_asset(&doc.document, "b", 1, false)?;
        // Importing a later asset extends an earlier layer, shifting every
        // following layer's sample address before the index is finalized.
        plan.add_clip_curve(1, std::sync::Arc::new(Curve { times: vec![0.,2.].into(), values: vec![1.,1.,1.,2.,2.,2.].into(), width: 3,
            interpolation: Interpolation::Linear, rotation: false, euler: false }),
            AssetTarget { asset: 1, node: 0, property: gltf::animation::Property::Scale, component: None });
        plan.finish_asset_bindings()?;
        assert_eq!(plan.asset_bindings[0].transforms.len(), 2);
        assert_eq!(plan.asset_bindings[0].visibility.len(), 1);
        assert_eq!(plan.asset_bindings[1].transforms.len(), 2);
        let mut slots = [plan.samples(), plan.samples()];
        for (slot, time) in [(0,0.),(1,1.25),(0,0.5),(1,0.),(0,1.75),(1,0.5),(0,0.5)] {
            plan.sample_into(time, &mut slots[slot]);
            let samples = &slots[slot];
            for asset in 0..3 {
                let mut expected = Vec::new();
                let mut visibility = vec![v2::Visibility::default()];
                let mut index = 0;
                for layer in &plan.layers {
                    let additive = matches!(layer.source.blend,v2::Blend::Add);
                    for track in &layer.tracks {
                        for target in &track.asset_targets {
                            if target.asset == asset && samples.weights[index] != 0. {
                                expected.push((target.node,target.property,target.component,samples.values[index].clone(),samples.weights[index],additive));
                            }
                        }
                        if track.asset_visibility.is_some_and(|(a,_)| a == asset) && samples.weights[index] >= 0.5 {
                            let Sample::Bool(value) = samples.values[index] else {unreachable!()};
                            visibility[0].visible = value;
                        }
                        index += 1;
                    }
                }
                let mut actual = Vec::new();
                plan.apply_asset(asset,samples,|target,value,weight,additive| actual.push((target.node,target.property,target.component,value.clone(),weight,additive)));
                let mut actual_visibility = vec![v2::Visibility::default()];
                plan.apply_asset_visibility(asset,samples,&mut actual_visibility);
                assert_eq!(actual,expected,"asset {asset}, slot {slot}, time {time}");
                assert_eq!(actual_visibility[0].visible,visibility[0].visible);
            }
        }
        // Re-finishing after binding edits replaces the index rather than appending.
        plan.layers[1].tracks[0].asset_targets[0].asset = 1;
        plan.finish_asset_bindings()?;
        assert_eq!(plan.asset_bindings[0].transforms.len(),1);
        assert_eq!(plan.asset_bindings[1].transforms.len(),3);
        Ok(())
    }
}

#[cfg(test)]
mod key_store_tests {
    use super::*;
    #[test]
    fn component_writes_name_exactly_the_changed_bits_across_intervals() {
        for interpolation in [Interpolation::Step, Interpolation::Linear, Interpolation::Cubic] {
            for width in [1, 3, 8] {
                let parts = if interpolation == Interpolation::Cubic { 3 } else { 1 };
                let curve = Curve {
                    times: vec![0., 1., 2.].into(),
                    values: (0..3 * parts * width).map(|i| (i as f32 - 5.) / 7.).collect::<Vec<_>>().into(),
                    width, interpolation, rotation: false, euler: false,
                };
                let mut held = vec![0.; width];
                for time in [-1., 0., 0.25, 0.25, 1., 1.75, 2., 3., 0.25, -1.] {
                    let before = held.clone();
                    let mut expected = Vec::new();
                    curve.sample(time, &mut expected);
                    let upper = curve.times.partition_point(|t| *t <= time);
                    let changed = curve.sample_interval::<true>(time, upper, &mut held);
                    assert_eq!(held.iter().map(|f| f.to_bits()).collect::<Vec<_>>(), expected.iter().map(|f| f.to_bits()).collect::<Vec<_>>());
                    assert_eq!(changed, before.iter().zip(&expected).any(|(a, b)| a.to_bits() != b.to_bits()));
                }
            }
        }
    }

    /// A compiled plan's numeric keys sit in one store in flat track order, each curve's times then its values,
    /// and are the keys that were authored.
    #[test]
    fn a_compiled_plan_holds_its_numeric_keys_side_by_side_in_track_order() -> Result<()> {
        let scene: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"nodes":[{"type":"camera","name":"cam"},{"name":"a"},{"name":"b"}],
            "animation":[{"tracks":[
                {"path":["nodes","a","translation"],"keys":[[0,[0,0,0]],[1,[1,2,3]]]},
                {"path":["nodes","b","scale"],"keys":[[0,[1,1,1]],[2,[2,2,2]],[3,[4,4,4]]]}]}]
        }))?;
        let plan = Plan::compile(&scene, std::path::Path::new("."))?;
        let curves: Vec<&Curve> = plan.layers.iter().flat_map(|layer| &layer.tracks).filter_map(|track| match &track.channel {
            Channel::Numeric(curve) => Some(curve),
            _ => None,
        }).collect();
        assert_eq!(curves.len(), 2);
        assert_eq!(&curves[0].times[..], [0., 1.]);
        assert_eq!(&curves[0].values[..], [0., 0., 0., 1., 2., 3.]);
        assert_eq!(&curves[1].times[..], [0., 2., 3.]);
        assert_eq!(&curves[1].values[..], [1., 1., 1., 2., 2., 2., 4., 4., 4.]);
        assert!(curves.iter().all(|curve| std::sync::Arc::ptr_eq(&curve.times.store, &curves[0].times.store)
            && std::sync::Arc::ptr_eq(&curve.values.store, &curves[0].times.store)));
        assert_eq!([curves[0].times.start, curves[0].values.start, curves[1].times.start, curves[1].values.start], [0, 2, 8, 11]);
        // A curve reads its own run of the store.
        let mut out = Vec::new();
        curves[1].sample(2.5, &mut out);
        assert_eq!(out, [3., 3., 3.]);
        curves[0].sample(0.5, &mut out);
        assert_eq!(out, [0.5, 1., 1.5]);
        Ok(())
    }

    /// A track read through a time curve keeps the one copy of its keys that curve holds; the tracks around it
    /// are gathered as if it were not there.
    #[test]
    fn a_time_curve_track_keeps_one_copy_of_its_keys() -> Result<()> {
        let scene: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"nodes":[{"type":"camera","name":"cam"},{"name":"a","time":{}},{"name":"b"}],
            "animation":[{"tracks":[
                {"path":["nodes","b","translation"],"keys":[[0,[0,0,0]],[1,[1,2,3]]]},
                {"path":["nodes","a","time","speed"],"keys":[[0,1],[1,2]]},
                {"path":["nodes","b","scale"],"keys":[[0,[1,1,1]],[2,[2,2,2]]]}]}]
        }))?;
        let plan = Plan::compile(&scene, std::path::Path::new("."))?;
        let tracks = &plan.layers[0].tracks;
        let curve = |index: usize| match &tracks[index].channel {
            Channel::Numeric(curve) => curve,
            _ => panic!("track {index} is numeric"),
        };
        assert!(tracks[1].time_curve.is_some() && tracks[0].time_curve.is_none() && tracks[2].time_curve.is_none());
        // The speed track's keys are its own, shared with its time curve (two holders of each run: no third).
        assert!(!std::sync::Arc::ptr_eq(&curve(1).times.store, &curve(0).times.store));
        assert_eq!(std::sync::Arc::strong_count(&curve(1).times.store), 2);
        assert_eq!(std::sync::Arc::strong_count(&curve(1).values.store), 2);
        assert_eq!(&curve(1).values[..], [1., 2.]);
        // The other two are side by side.
        assert!(std::sync::Arc::ptr_eq(&curve(0).times.store, &curve(2).values.store));
        assert_eq!([curve(0).times.start, curve(0).values.start, curve(2).times.start, curve(2).values.start], [0, 2, 8, 10]);
        Ok(())
    }
}
