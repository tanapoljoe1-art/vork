//! The consumed image-time slice of the shared animation plan.
use super::*;
use std::sync::OnceLock;
use vork_time::exact::{Germ, Rational, ieee};
#[cfg(test)]
use vork_time::exact::decimal;

pub(super) struct DeferredTimeCurve {
    source: v2::Track,
    decoded: std::sync::Arc<Curve>,
    value: std::sync::OnceLock<std::result::Result<TimeCurve,String>>,
}
impl DeferredTimeCurve {
    pub(super) fn new(source:&v2::Track,decoded:std::sync::Arc<Curve>)->Self {
        Self {source:source.clone(),decoded,value:Default::default()}
    }
    pub(super) fn get(&self)->Result<&TimeCurve> {
        self.value.get_or_init(||TimeCurve::compile(&self.source,&self.decoded).map_err(|e|format!("{e:#}")))
            .as_ref().map_err(|error|anyhow::anyhow!("{error}"))
    }
    #[cfg(test)]
    pub(super) fn is_materialized(&self) -> bool {
        self.value.get().is_some()
    }
}
pub(super) struct TimeSpan {
    pub(super) endpoints:Vec<vork_time::Clock>,
    value:std::sync::OnceLock<(Rational,Rational)>,
}
impl TimeSpan {
    pub(super) fn new(endpoints:Vec<vork_time::Clock>)->Self {Self {endpoints,value:Default::default()}}
    fn get(&self)->&(Rational,Rational) {
        self.value.get_or_init(|| {
            let mut times=self.endpoints.iter().map(vork_time::Clock::exact);
            let first=times.next().expect("time slice has keys");
            times.fold((first.clone(),first),|(lo,hi),t|(lo.min(t.clone()),hi.max(t)))
        })
    }
}
pub(super) fn raw_times(track:&v2::Track,decoded:&[f32])->Result<Vec<vork_time::Clock>> {
    match &track.keys {
        v2::Keys::Inline(keys)=>keys.iter().map(|key|serde_json::from_value(key[0].clone()).map_err(Into::into)).collect(),
        v2::Keys::Buffers {..}=>Ok(decoded.iter().map(|&t|vork_time::Clock::binary(t)).collect()),
    }
}

#[derive(PartialEq, Eq, Hash)]
pub(super) struct TimeCurve {
    times: Vec<Rational>,
    values: Vec<Rational>,
    interpolation: Interpolation,
}

fn scalar(value: &serde_json::Value) -> Result<Rational> {
    let value = if let Some(array) = value.as_array() {
        ensure!(array.len() == 1, "time track must be scalar or width one");
        &array[0]
    } else { value };
    let clock: vork_time::Clock = serde_json::from_value(value.clone())
        .context("time track needs numeric seconds or a rational clock")?;
    Ok(clock.exact())
}

pub(super) fn times(track: &v2::Track, decoded: &[f32]) -> Result<Vec<Rational>> {
    let times=raw_times(track,decoded)?.iter().map(vork_time::Clock::exact).collect::<Vec<_>>();
    ensure!(!times.is_empty() && times.iter().all(|t|*t>=Rational::from_integer(0.into())) && times.windows(2).all(|p|p[0]<p[1]),"clock keys must be nonnegative and strictly increasing");
    Ok(times)
}

impl TimeCurve {
    pub(super) fn compile(track: &v2::Track, decoded: &Curve) -> Result<Self> {
        ensure!(decoded.width == 1, "time track must be scalar or width one");
        let times = times(track, &decoded.times)?;
        let values = match &track.values {
            v2::Values::Inline(values) => values.iter().map(scalar).collect::<Result<Vec<_>>>()?,
            v2::Values::Buffer(_) => decoded.values.iter().map(|&value| ieee(value)).collect::<Result<Vec<_>>>()?,
        };
        ensure!(times.windows(2).all(|p|p[0] < p[1]), "time track keys must increase");
        Ok(Self { times, values, interpolation: decoded.interpolation })
    }
    pub(super) fn key_tables(&self) -> (&[Rational], &[Rational]) { (&self.times, &self.values) }
    pub(super) fn is_cubic(&self) -> bool { self.interpolation == Interpolation::Cubic }
    pub(super) fn is_step(&self) -> bool { self.interpolation == Interpolation::Step }
    pub(super) fn sample(&self, time: &Germ) -> Germ {
        let upper = self.times.partition_point(|key| time.compare_point(key).is_ge());
        let a = upper.saturating_sub(1);
        let b = upper.min(self.times.len()-1);
        let cubic = self.interpolation == Interpolation::Cubic;
        let value = |key: usize, part: usize| Germ::point(self.values[key * if cubic {3} else {1} + part].clone());
        if a == b || self.interpolation == Interpolation::Step {
            return value(a, usize::from(cubic));
        }
        let dt = &self.times[b] - &self.times[a];
        let u = time.sub(&Germ::point(self.times[a].clone())).scale(&dt.recip());
        let constant = |n: i64| Germ::point(Rational::from_integer(n.into()));
        if cubic {
            let [h00,h10,h01,h11] = hermite_basis(u,constant(1),constant(2),constant(3));
            h00 * value(a,1) + h10.scale(&dt) * value(a,2)
                + h01 * value(b,1) + h11.scale(&dt) * value(b,0)
        } else {
            value(a,0) * (constant(1)-u.clone()) + value(b,0) * u
        }
    }
}

impl Plan {
    /// Weights have already been evaluated by the numeric plan. No numeric
    /// weight is decoded as a timestamp or evaluated a second time here.
    pub fn image_time_exact(&self, samples: &Samples, time: &Germ, name: &str, base: Germ) -> Result<Germ> {
        let mut result = base;
        let mut index = 0;
        let times = ExactTimes::new(self);
        for layer in &self.layers {
            for track in &layer.tracks {
                if matches!(&track.target, Some(v2::TrackTarget::ImageTime {image}) if image == name)
                    && samples.weights[index] != 0.
                {
                    let curve = track.time_curve.as_ref().context("image time curve is installed")?.get()?;
                    let value = curve.sample(samples.scene_layer_time(layer, time, &times)?);
                    let weight = ieee(samples.weights[index])?;
                    result = if matches!(layer.source.blend, v2::Blend::Add) {
                        result.add(&value.scale(&weight))
                    } else {
                        result.add(&value.sub(&result).scale(&weight))
                    };
                }
                index += 1;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(text: &str) -> Rational { decimal(text).unwrap() }
    fn plan(animation: serde_json::Value, buffers: serde_json::Value) -> Result<Plan> {
        let scene = v2::Scene::from_json(&serde_json::to_vec(&serde_json::json!({
            "version":2,"render":{"duration":3600,"fps":"30000/1001","background":[0,0,0]},
            "nodes":[{"type":"camera","material":{"program":"std/camera"}}],
            "images":{"plate":{"file":"plate.mp4"}}, "animation":animation,"buffers":buffers
        }))?)?;
        scene.validate()?;
        Plan::compile(&scene,std::path::Path::new("."))
    }
    fn evaluate(plan: &Plan, time: &Germ) -> Result<Germ> {
        let mut samples = plan.samples();
        plan.sample_into(time.numeric()?, &mut samples);
        plan.image_time_exact(&samples,time,"plate",time.clone())
    }
    #[test]
    fn exact_step_pulses_inside_one_float_time_set_the_layer_weight() -> Result<()> {
        // Two exact requests that both read numeric scene time 64.5 s. Layer
        // A keys B's weight and B keys the rig layer's; only between their
        // exact STEP keys is the rig layer on (audit 325 (4), audit 354 test 1).
        let pulse = serde_json::json!([[0, 0], [0.5000001, 1], [0.5000002, 0], [1, 0]]);
        let rig = serde_json::json!({"name": "rig", "weight": 0, "tracks": [{"path": ["nodes", "arm", "translation"], "keys": [[0, [1, 0, 0]]]}]});
        let inside = ieee(64.5)? + Rational::new(5.into(), (1i64 << 25).into());
        for (animation, on_inside) in [
            // Chained pulses: both drivers must be on.
            (serde_json::json!([
                {"offset": -64, "tracks": [{"path": ["animation", "B", "weight"], "keys": pulse.clone(), "interpolation": "STEP"}]},
                {"name": "B", "weight": 0, "offset": -64, "tracks": [{"path": ["animation", "rig", "weight"], "keys": pulse, "interpolation": "STEP"}]},
                rig.clone(),
            ]), 1.),
            // Overlapping single switches: A turns B on at local 0.5000001 s
            // and B turns the rig layer off at 0.5000002 s.
            (serde_json::json!([
                {"offset": -64, "tracks": [{"path": ["animation", "B", "weight"], "keys": [[0, 0], [0.5000001, 1]], "interpolation": "STEP"}]},
                {"name": "B", "weight": 0, "offset": -64, "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 1], [0.5000002, 0]], "interpolation": "STEP"}]},
                rig,
            ]), 1.),
        ] {
            let scene: v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
                "version": 2, "nodes": [{"type": "node", "name": "arm"}], "animation": animation.clone(),
            }))?;
            let mut plan = Plan::compile(&scene, std::path::Path::new("."))?;
            plan.layers[2].tracks[0].node_targets.push(NodeBinding {
                node: 0, property: v2::NodeProperty::Translation, base: Sample::numeric(vec![0.; 3]),
            });
            let events = plan.collider_events(&[0].into(), &Default::default(), &Default::default(),
                &ieee(64.5)?, &ieee(65.)?)?;
            assert_eq!(events.iter().filter(|(time, jump)| **jump && *time < &ieee(65.).unwrap()).count(), 2);
            let mut samples = plan.samples();
            for (time, on) in [(inside.clone(), on_inside), (ieee(64.5)?, 0.)] {
                let time = Germ::point(time);
                let numeric = time.numeric()?;
                plan.sample_where_request(numeric, Some(&vork_time::Request::Exact(time)), &mut samples, |_| true)?;
                assert_eq!(numeric, 64.5);
                assert_eq!(samples.layer_weights[2], on, "{animation}");
            }
        }
        Ok(())
    }
    #[test]
    fn linked_hour_identity_has_no_frame_selection_errors() -> Result<()> {
        for (interpolation,keys) in [
            ("LINEAR", serde_json::json!([[0,0],[3600,3600]])),
            ("CUBICSPLINE",serde_json::json!([[0,0,1,1],[3600,3600,1,1]])),
        ] {
            let plan = plan(serde_json::json!([{"tracks":[{"path":["images","plate","time"],"keys":keys,"interpolation":interpolation}]}]),serde_json::json!({}))?;
            let fps = q("30000/1001");
            for n in 0..107893_i64 {
                let time = Germ::point(Rational::from_integer(n.into()) / &fps);
                let result = evaluate(&plan,&time)?;
                assert_eq!(result,time,"{interpolation} frame {n}");
                assert_eq!(result.scale(&fps).floor_clamped(0,107892)?,n);
            }
        }
        Ok(())
    }
    #[test]
    fn exact_clock_keys_can_share_numeric_lowering_and_media_clamps_large_values()->Result<()> {
        let exact_plan=plan(serde_json::json!([{"tracks":[{"path":["images","plate","time"],"keys":[["1/1",0],["100000000000000000001/100000000000000000000",1]],"interpolation":"STEP"}]}]),serde_json::json!({}))?;
        let boundary=q("100000000000000000001/100000000000000000000");
        assert_eq!(evaluate(&exact_plan,&Germ::point(boundary.clone()))?.floor_clamped(0,1)?,1);
        assert_eq!(evaluate(&exact_plan,&Germ::left(boundary))?.floor_clamped(0,1)?,0);
        let large=format!("1{}/1","0".repeat(400));
        let exact_plan=plan(serde_json::json!([{"tracks":[{"path":["images","plate","time"],"keys":[[0,large]]}]}]),serde_json::json!({}))?;
        assert_eq!(evaluate(&exact_plan,&Germ::point(q("0")))?.floor_clamped(0,99)?,99);
        Ok(())
    }
    #[test]
    fn linked_buffer_clocks_and_numeric_width_one_weights() -> Result<()> {
        let plan = plan(serde_json::json!([
            {"tracks":[{"path":["animation","retime","weight"],"keys":[[0,[0.5]],[1,[0.5]]]}]},
            {"name":"retime","tracks":[{"path":["images","plate","time"],"keys":{"times":"t","values":"v"}}]}
        ]),serde_json::json!({"t":{"type":"f32","data":[0,1]},"v":{"type":"f32","data":[0.1,0.1]}}))?;
        let time = Germ::point(q("1/2"));
        let expected = time.add(&Germ::point(ieee(0.1)?).sub(&time).scale(&ieee(0.5)?));
        assert_eq!(evaluate(&plan,&time)?,expected);
        Ok(())
    }
    #[test]
    fn linked_reverse_composition_preserves_left_limit() -> Result<()> {
        let plan = plan(serde_json::json!([{"tracks":[{
            "path":["images","plate","time"],"keys":[[0,1],[1,0]]
        }]}]),serde_json::json!({}))?;
        let left = Germ::left(q("1/2"));
        let right = evaluate(&plan,&left)?;
        assert_eq!(right,Germ::right(q("1/2")));
        assert_eq!(evaluate(&plan,&right)?,left);
        Ok(())
    }
    #[test]
    fn linked_extremum_and_ordered_blend_cancellation() -> Result<()> {
        let maximum = plan(serde_json::json!([{"tracks":[{
            "path":["images","plate","time"],"interpolation":"CUBICSPLINE",
            "keys":[[0,0,0,2],[1,0,-2,0]]
        }]}]),serde_json::json!({}))?;
        let left = Germ::left(q("1/2"));
        let value = evaluate(&maximum,&left)?;
        assert_eq!(value.value(),&q("1/2"));
        assert!(value.compare_point(&q("1/2")).is_lt());
        assert_eq!(value.scale(&q("24")).floor_clamped(0,24)?,11);
        let cancellation = plan(serde_json::json!([
            {"tracks":[{"path":["images","plate","time"],"keys":[[0,-0.5],[1,0.5]]}]},
            {"blend":"combine","tracks":[{"path":["images","plate","time"],"interpolation":"CUBICSPLINE","keys":[[0,0.75,-2,-2],[1,-0.25,0,0]]}]}
        ]),serde_json::json!({}))?;
        let value = evaluate(&cancellation,&left)?;
        assert_eq!(value.value(),&q("0"));
        assert!(value.compare_point(&q("0")).is_gt());
        Ok(())
    }
    #[test]
    fn tiny_numeric_controls_are_not_clock_denominator_errors() -> Result<()> {
        for weight in [serde_json::json!(1e-20),serde_json::json!([1e-20])] {
            let plan = plan(serde_json::json!([
                {"tracks":[{"path":["animation","retime","weight"],"keys":[[0,weight]]}]},
                {"name":"retime","weight":0,"speed":1e-20,"tracks":[{"path":["images","plate","time"],"keys":[[0,0],[1,1]]}]}
            ]),serde_json::json!({}))?;
            let time = Germ::point(q("1"));
            let control = ieee(1e-20)?;
            let expected = time.add(&time.scale(&control).sub(&time).scale(&control));
            assert_eq!(evaluate(&plan,&time)?,expected);
        }
        Ok(())
    }
}

/// A remap is materialized on first exact use. Identity reads borrow the input germ.
#[derive(Clone, Default)]
pub(super) struct ExactTimes {
    count: usize,
    slots: OnceLock<Vec<OnceLock<Germ>>>,
}

pub(super) fn get_or_try<T>(cell: &OnceLock<T>, make: impl FnOnce() -> Result<T>) -> Result<&T> {
    if cell.get().is_none() {
        let _ = cell.set(make()?);
    }
    Ok(cell.get().unwrap())
}

impl ExactTimes {
    pub(super) fn new(plan: &Plan) -> Self { Self { count: plan.exact_domains, slots: OnceLock::new() } }

    pub(super) fn read<'a>(&'a self, layer: &CompiledLayer, parent: &'a Germ) -> Result<&'a Germ> {
        if layer.source.speed == 1. && layer.source.offset == 0.
            && (!layer.source.looping || layer.time_span.is_none()) {
            return Ok(parent);
        }
        let slots = self.slots.get_or_init(|| vec![OnceLock::new(); self.count]);
        get_or_try(&slots[layer.exact_domain], || layer.exact_local(parent))
    }
}

/// Camera and image selection take an explicit scene germ. It may differ from the
/// numeric sample (e.g. two sides of a cut). Reuse only readings of this exact input.
impl Samples {
    fn scene_layer_time<'a>(&'a self, layer: &CompiledLayer, scene: &'a Germ, other: &'a ExactTimes) -> Result<&'a Germ> {
        let times = if layer.owner_node.is_none() && self.scene_time.get() == Some(scene) {
            &self.exact_times
        } else { other };
        times.read(layer, scene)
    }
}

pub(super) struct LayerTimes {
    pub(super) remaps: ExactTimes,
    projection: Vec<std::cell::Cell<Option<f32>>>,
    numeric: Vec<std::cell::Cell<Option<f32>>>,
}

impl LayerTimes {
    pub(super) fn new(plan: &Plan) -> Self {
        Self { remaps: ExactTimes::new(plan), projection: vec![Default::default(); plan.exact_domains],
            numeric: vec![Default::default(); plan.numeric_domains] }
    }

    pub(super) fn record_counts(&self) {
        let count = |name, n: usize| moda_engine::prof::add_work(name, 0, n as u64);
        count("animation.layer_remaps", self.remaps.slots.get().map_or(0, |s| s.iter().filter(|t| t.get().is_some()).count()));
        count("animation.numeric_projections", self.projection.iter().filter(|t| t.get().is_some()).count());
        count("animation.numeric_domains", self.numeric.iter().filter(|t| t.get().is_some()).count());
    }

    pub(super) fn numeric(&self, layer: &CompiledLayer, scene: f32, owner: Option<&Germ>) -> Result<Option<f32>> {
        let slot = &self.numeric[layer.numeric_domain];
        if let Some(t) = slot.get() { return Ok(Some(t)); }
        let t = if layer.owner_node.is_some() {
            let Some(owner) = owner else { return Ok(None) };
            let projection = &self.projection[layer.exact_domain];
            let t = if let Some(t) = projection.get() { t } else {
                let t = self.remaps.read(layer, owner)?.numeric()?;
                projection.set(Some(t));
                t
            };
            layer.looped(t)
        } else { layer.scene_local(scene) };
        slot.set(Some(t));
        Ok(Some(t))
    }
}

impl Plan {
    pub(super) fn bind_layer_domains(&mut self) {
        use std::collections::HashMap;
        // A singleton looping operation can keep its span deferred. Compare exact bounds
        // only when two loops on the same affine clock could actually share a result.
        let affine = |layer: &CompiledLayer| (layer.owner_node.map_or(0, |n| self.domains.by_node[n]),
            layer.source.speed.to_bits(), layer.source.offset.to_bits());
        let mut loops = HashMap::new();
        for layer in &self.layers {
            if layer.source.looping && layer.time_span.is_some() {
                *loops.entry(affine(layer)).or_insert(0usize) += 1;
            }
        }
        let mut exact = HashMap::new();
        let mut numeric = HashMap::new();
        let ids: Vec<_> = self.layers.iter().map(|layer| {
            let base = affine(layer);
            let unique_loop = layer.source.looping && layer.time_span.is_some() && loops[&base] == 1;
            let span = if unique_loop { None } else { layer.loop_span() };
            let next = exact.len();
            let id = *exact.entry((base, unique_loop, span)).or_insert(next);
            let wrap = layer.span.filter(|(a,b)| layer.source.looping && b > a)
                .map(|(a,b)| (a.to_bits(), b.to_bits()));
            let next = numeric.len();
            let number = *numeric.entry((id, layer.owner_node.is_some(), wrap)).or_insert(next);
            (id, number)
        }).collect();
        self.exact_domains = exact.len();
        self.numeric_domains = numeric.len();
        for (layer, (exact, numeric)) in self.layers.iter_mut().zip(ids) {
            layer.exact_domain = exact;
            layer.numeric_domain = numeric;
        }
    }
}

impl CompiledLayer {
    pub(super) fn numeric_loop_span(&self) -> Result<Option<(Rational, Rational)>> {
        match self.span {
            Some((a, b)) if self.source.looping && b > a => Ok(Some((ieee(a)?, ieee(b)?))),
            _ => Ok(None),
        }
    }

    /// The exact span a looping layer's clock wraps over.
    pub(super) fn loop_span(&self)->Option<&(Rational,Rational)> {
        if !self.source.looping {return None}
        self.time_span.as_ref().map(|span|span.get()).filter(|span|span.1>span.0)
    }
    pub(super) fn exact_local(&self,time:&Germ)->Result<Germ> {
        let mut local=time.scale(&ieee(self.source.speed)?).add(&Germ::point(ieee(self.source.offset)?));
        if let Some((start,end))=self.loop_span() {local=local.euclidean_loop(start,end)?;}
        Ok(local)
    }
}
impl Plan {
    pub fn has_camera_tracks(&self)->bool {self.camera_tracks}
    pub fn camera_at_request(&self,time:&vork_time::Request,fallback:usize)->Result<usize> {
        if !self.plays_camera_cuts() {return Ok(fallback)}
        let mut samples=self.samples();
        let numeric=match time {vork_time::Request::Exact(t)=>t.numeric_side()?,_=>time.numeric()?};
        self.sample_where_request(numeric,Some(time),&mut samples,|track|track.camera_keys.is_some())?;
        self.camera_for_request(&samples,time,fallback)
    }
    pub fn camera_for_request(&self,samples:&Samples,time:&vork_time::Request,fallback:usize)->Result<usize> {
        self.camera_selection(samples,time)?.map(|name|self.cameras.get(name).copied().context("camera track must refer to installed camera")).unwrap_or(Ok(fallback))
    }
    pub(super) fn camera_selection<'a>(&'a self,samples:&Samples,time:&vork_time::Request)->Result<Option<&'a str>> {
        if !self.plays_camera_cuts() { return Ok(None); }
        let mut result=None;
        let mut index=0;
        let request = OnceLock::new();
        let times = ExactTimes::new(self);
        for layer in &self.layers {
            for track in &layer.tracks {
                if let Some(keys)=&track.camera_keys {
                    if samples.weights[index]>=0.5 && !matches!(layer.source.blend,v2::Blend::Add) {
                        let local = samples.scene_layer_time(layer, get_or_try(&request, || time.exact())?, &times)?;
                        let key=keys.partition_point(|key|local.compare_point(key).is_ge()).saturating_sub(1);
                        let Channel::Discrete {values,..}=&track.channel else {unreachable!()};
                        let Sample::String(name)=&values[key] else {unreachable!()};
                        result=Some(name.as_ref());
                    }
                }
                index+=1;
            }
        }
        Ok(result)
    }
}

// One affine key's occurrences in traversal order. No cycle list is built.
struct CameraEvent { next:Option<Rational>, period:Option<Rational> }
impl CameraEvent {
    fn new(anchor:Rational,period:Option<Rational>,lo:&Rational,hi:&Rational,forward:bool)->Self {
        let next=if let Some(period)=&period {
            let count=if forward {((lo-&anchor)/period).ceil()}else{((hi-&anchor)/period).floor()};
            anchor+count*period
        }else{anchor};
        Self {next:(&next>=lo && &next<=hi).then_some(next),period}
    }
    fn nearest(events:&[Self],forward:bool)->Option<Rational> {
        events.iter().filter_map(|event|event.next.as_ref())
            .min_by(|a,b|if forward {a.cmp(b)}else{b.cmp(a)}).cloned()
    }
    fn advance(&mut self,lo:&Rational,hi:&Rational,forward:bool) {
        self.next=self.next.take().and_then(|next|self.period.as_ref().map(|period|if forward {next+period}else{next-period}))
            .filter(|next|next>=lo && next<=hi);
    }
}

impl CompiledLayer {
    fn camera_events(&self, track:&PropertyTrack, lo:&Rational, hi:&Rational, forward:bool)->Result<Vec<CameraEvent>> {
        let speed=ieee(self.source.speed)?;
        if speed==Rational::from_integer(0.into()) {return Ok(Vec::new())}
        let offset=ieee(self.source.offset)?;
        let times=if let Some(keys)=&track.camera_keys {keys.as_slice()}
            else {track.discrete_keys.as_ref().unwrap().exact_keys()};
        let equal=|a:usize,b:usize|match &track.channel {
            Channel::Style(track)=>track.values[a]==track.values[b],
            Channel::Discrete {values,..}=>values[a]==values[b],
            Channel::Numeric(curve)=>curve.values[a]==curve.values[b],
        };
        let span=self.time_span.as_ref().map(|span|span.get()).filter(|(a,b)|self.source.looping && b>a);
        let mut keys=Vec::new();
        for i in 1..times.len() {
            if !equal(i-1,i) && span.is_none_or(|(start,end)|&times[i]>start && &times[i]<end) {
                keys.push(times[i].clone());
            }
        }
        if let Some((start,end))=span {
            let first=times.partition_point(|key|key<=start).saturating_sub(1);
            let last=times.partition_point(|key|key<end).saturating_sub(1);
            if !equal(first,last) {keys.push(start.clone());}
        }
        let period=span.map(|(start,end)|(end-start)/&speed)
            .map(|p|if p<Rational::from_integer(0.into()) {-p}else{p});
        Ok(keys.into_iter().map(|key|CameraEvent::new((key-&offset)/&speed,period.clone(),lo,hi,forward)).collect())
    }
}
impl Plan {
    /// Pose keys crossed by a named mesh or one of its transform ancestors.
    /// The same affine layer clock and exact STEP times drive pose sampling.
    pub(crate) fn collider_events(&self, nodes: &std::collections::BTreeSet<usize>, embedded: &std::collections::BTreeSet<(usize,usize)>,
        materials: &std::collections::BTreeMap<String, std::collections::BTreeSet<String>>, lo: &Rational, hi: &Rational) -> Result<std::collections::BTreeMap<Rational, bool>> {
        let mut events = std::collections::BTreeMap::new();
        let active = self.active_collider_layers(
            Germ::point(lo.clone()).numeric()?.next_down(),
            Germ::point(hi.clone()).numeric()?.next_up(),
        );
        let drives_pose = |track: &PropertyTrack| {
            track.node_targets.iter().any(|binding| nodes.contains(&binding.node)
                    && matches!(binding.property, v2::NodeProperty::Translation | v2::NodeProperty::Rotation
                        | v2::NodeProperty::Scale | v2::NodeProperty::Target | v2::NodeProperty::RigWeight(_) | v2::NodeProperty::MorphWeight(_)))
                    || track.asset_targets.iter().any(|target|embedded.contains(&(target.asset,target.node)))
                    || matches!(&track.target, Some(v2::TrackTarget::Material { material, input })
                        if materials.get(material).is_some_and(|fields| fields.contains(input)))
        };
        // Weight tracks can drive other weight tracks. Their targets follow
        // them in evaluation order, so one reverse pass finds all ancestors.
        let mut needed = std::collections::BTreeSet::new();
        for (id, layer) in self.layers.iter().enumerate().rev() {
            if layer.tracks.iter().any(|t| drives_pose(t) ||
                t.weight_target.is_some_and(|target| needed.contains(&target))) {
                needed.insert(id);
            }
        }
        for (layer, active) in self.layers.iter().zip(active) {
            if !active { continue; }
            let speed = ieee(layer.source.speed)?;
            if speed == Rational::from_integer(0.into()) { continue; }
            let offset = ieee(layer.source.offset)?;
            let numeric_span = layer.numeric_loop_span()?;
            let span = layer.loop_span().or(numeric_span.as_ref());
            let period = span.map(|(a,b)| (b-a)/&speed)
                .map(|p| if p < Rational::from_integer(0.into()) { -p } else { p });
            let a = lo * &speed + &offset;
            let b = hi * &speed + &offset;
            let (first,last) = if a <= b { (a,b) } else { (b,a) };
            let windows = if let Some((start,end)) = span {
                if &last - &first >= end - start {
                    vec![(start.clone(),end.clone())]
                } else {
                    let left = Germ::point(first).euclidean_loop(start,end)?.value().clone();
                    let right = Germ::point(last).euclidean_loop(start,end)?.value().clone();
                    if left <= right { vec![(left,right)] }
                    else { vec![(start.clone(),right),(left,end.clone())] }
                }
            } else { vec![(first,last)] };
            for track in &layer.tracks {
                if !drives_pose(track) && !track.weight_target.is_some_and(|id| needed.contains(&id)) { continue; }
                let mut record = |key:Rational, discontinuous:bool| -> Result<()> {
                    if span.is_some_and(|(a,b)| &key < a || &key >= b) { return Ok(()); }
                    let jump = discontinuous || span.is_some_and(|(a,_)| a == &key);
                    let mut occurrence = CameraEvent::new((key-&offset)/&speed,period.clone(),lo,hi,true);
                    while let Some(time) = occurrence.next.as_ref() {
                        if time > lo {
                            *events.entry(time.clone()).or_default() |= jump;
                            anyhow::ensure!(events.len() <= 4096, "collider crosses more than 4096 pose keys in one tick");
                        }
                        occurrence.advance(lo,hi,true);
                    }
                    Ok(())
                };
                // Another track can own the first key in this layer. Its seam
                // still changes the clock of every collider-driving track.
                if let Some((start, _)) = span {
                    record(start.clone(), true)?;
                }
                let Channel::Numeric(curve) = &track.channel else {
                    if let Some(keys) = &track.discrete_keys {
                        let keys = keys.exact_keys();
                        for (lo, hi) in &windows {
                            for key in &keys[keys.partition_point(|k| k < lo)..keys.partition_point(|k| k <= hi)] {
                                record(key.clone(), true)?;
                            }
                        }
                    }
                    continue;
                };
                let discrete = track.discrete_keys.as_ref();
                // Keep the bracketing segments for extrema and angular subdivisions.
                // STEP keys retain their exact authored times even when f32 keys coincide.
                for (first,last) in &windows {
                    let (start,end) = if let Some(keys) = discrete {
                        let times = keys.exact_keys();
                        (times.partition_point(|t| t < first), times.partition_point(|t| t <= last))
                    } else {
                        let low = Germ::point(first.clone()).numeric()?.next_down();
                        let high = Germ::point(last.clone()).numeric()?.next_up();
                        (curve.times.partition_point(|&t| t < low), curve.times.partition_point(|&t| t <= high))
                    };
                    let range = start.saturating_sub(1)..end.saturating_add(1).min(curve.times.len());
                    for index in range.clone() {
                        let time = curve.times[index];
                        let key = match discrete {
                            Some(keys) => keys.exact_keys()[index].clone(),
                            None => ieee(time)?,
                        };
                        record(key, discrete.is_some() && index != 0)?;
                    }
                    // A cubic can leave and return between identical authored keys.
                    // Split at each component extremum before bounding its motion.
                    if curve.interpolation == Interpolation::Cubic {
                        let width = if curve.euler {3} else {curve.width};
                        for (local,interval) in curve.times[range.clone()].windows(2).enumerate() {
                            let index = range.start + local;
                            let dt = f64::from(interval[1])-f64::from(interval[0]);
                            for k in 0..width {
                                let component = |key,part| f64::from(curve.values[(3*key+part)*width+k]);
                                let a = component(index,1);
                                let b = component(index+1,1);
                                let m = dt*component(index,2);
                                let n = dt*component(index+1,0);
                                let c = 3.*(b-a)-2.*m-n;
                                let d = 2.*(a-b)+m+n;
                                let slope = 2.*c;
                                let disc = slope*slope-12.*d*m;
                                if disc<0. {continue;}
                                let q = -0.5*(slope+disc.sqrt().copysign(slope));
                                for u in [if d==0. {-m/slope} else {q/(3.*d)}, m/q] {
                                    if u>0. && u<1. {
                                        record(ieee((f64::from(interval[0])+u*dt) as f32)?,false)?;
                                    }
                                }
                            }
                        }
                    }
                    // Bound the angular arc before testing its spatial support.
                    // Euler keys can encode many full turns with equal endpoints
                    // in world space. Cubic derivative controls are the three
                    // edges of its equivalent Bezier polygon, scaled by three.
                    if curve.euler && curve.interpolation != Interpolation::Step {
                        let cubic = curve.interpolation == Interpolation::Cubic;
                        for (local,interval) in curve.times[range.clone()].windows(2).enumerate() {
                            let index = range.start + local;
                            let dt = f64::from(interval[1])-f64::from(interval[0]);
                            use num_traits::ToPrimitive;
                            let start = ieee(interval[0])?;
                            let end = ieee(interval[1])?;
                            let left = first.max(&start).clone();
                            let right = last.min(&end).clone();
                            if right <= left { continue; }
                            let width = &right - &left;
                            let span = end - &start;
                            let unit = |v: &Rational| ((v - &start) / &span).to_f64().context("Euler key fraction");
                            let (u,v) = (unit(&left)?,unit(&right)?);
                            let mut angle = 0.;
                            for k in 0..3 {
                                let value = |key:usize,part:usize| f64::from(curve.values[
                                    (key*(if cubic {3} else {1})+part)*3+k]);
                                let delta = value(index+1,usize::from(cubic))-value(index,usize::from(cubic));
                                angle += if cubic {
                                    let outgoing = dt*value(index,2);
                                    let incoming = dt*value(index+1,0);
                                    // The derivative is quadratic. Its three Bernstein
                                    // controls on [u,v] bound every derivative there.
                                    let middle = 3.*delta-outgoing-incoming;
                                    let control = |a:f64,b:f64| (1.-b)*((1.-a)*outgoing+a*middle)
                                        + b*((1.-a)*middle+a*incoming);
                                    control(u,u).abs().max(control(u,v).abs()).max(control(v,v).abs())
                                } else {delta.abs()};
                            }
                            let fraction = &width / &span;
                            let divisions = (angle * fraction.to_f64().context("Euler interval width")?
                                / std::f64::consts::FRAC_PI_2).ceil();
                            anyhow::ensure!(divisions<=4096.,"collider angular path exceeds 4096 quarter turns in one tick");
                            for part in 1..divisions as u32 {
                                record(&left + &width * Rational::new(part.into(), (divisions as u32).into()), false)?;
                            }
                        }
                    }

                }
            }
        }
        Ok(events)
    }

    /// Clamp to the connected camera ownership interval containing nominal.
    /// STEP controls and camera keys are lazy affine event streams. Numeric
    /// activation runs partition each STEP interval before camera events are
    /// considered, so inactive or overwritten tracks do no repeated-loop work.
    pub fn clamp_camera_request(&self,nominal:&Germ,target:&Germ,fallback:usize)->Result<Germ> {
        if target==nominal || !self.plays_camera_cuts() {return Ok(target.clone())}
        let forward=target.compare(nominal).is_ge();
        let (lo,hi)=if forward {(nominal.value(),target.value())}else{(target.value(),nominal.value())};
        let low=Germ::point(lo.clone()).numeric()?.max(0.).next_down().max(0.);
        let high=Germ::point(hi.clone()).numeric()?.next_up().min(f32::MAX);
        let activity=self.camera_event_activity(low,high);
        let camera=|request:Germ|self.camera_at_request(&vork_time::Request::Exact(request),fallback);
        let owner=camera(nominal.clone())?;
        let dominant=self.layers.iter().enumerate().rfind(|(i,l)|activity[*i]==Some(true)
            && !matches!(l.source.blend,v2::Blend::Add) && l.tracks.iter().any(|t|t.camera_keys.is_some())).map(|(i,_)|i);
        let mut needed:std::collections::BTreeSet<_>=self.layers.iter().enumerate()
            .filter(|(i,layer)|activity[*i].is_none() && dominant.is_none_or(|last|*i>=last)
                && !matches!(layer.source.blend,v2::Blend::Add) && layer.tracks.iter().any(|t|t.camera_keys.is_some()))
            .map(|(i,_)|i).collect();
        let fixed_activity=needed.is_empty();
        for (i,layer) in self.layers.iter().enumerate().rev() {
            if layer.tracks.iter().any(|track|track.weight_target.is_some_and(|target|needed.contains(&target))) {needed.insert(i);}
        }
        let invariant=(dominant.is_some() || fallback==owner) && self.layers.iter().enumerate()
            .filter(|(i,layer)|activity[*i]!=Some(false) && dominant.is_none_or(|last|*i>=last) && !matches!(layer.source.blend,v2::Blend::Add))
            .filter_map(|(_,layer)|layer.tracks.iter().rev().find(|track|track.camera_keys.is_some()).map(|track|(layer,track)))
            .all(|(layer,track)| {
                let Channel::Discrete {values,..}=&track.channel else {unreachable!()};
                let times=track.camera_keys.as_ref().unwrap();
                let values=if let Some((start,end))=layer.time_span.as_ref().map(|span|span.get()).filter(|(a,b)|layer.source.looping && b>a) {
                    let first=times.partition_point(|key|key<=start).saturating_sub(1);
                    let last=times.partition_point(|key|key<end).saturating_sub(1);
                    &values[first..=last]
                }else{values.as_slice()};
                values.iter().all(|value|matches!(value,Sample::String(name) if self.cameras.get(name.as_ref())==Some(&owner)))
            });
        if invariant {return Ok(target.clone())}
        let check=|boundary:&Rational|->Result<Option<Germ>> {
            let point=Germ::point(boundary.clone());
            if (forward && point.compare(nominal).is_lt()) || (!forward && point.compare(nominal).is_gt()) {return Ok(None)}
            let incoming=if forward {Germ::left(boundary.clone())}else{Germ::right(boundary.clone())};
            let outgoing=if forward {Germ::right(boundary.clone())}else{Germ::left(boundary.clone())};
            Ok(if point.compare(nominal)==std::cmp::Ordering::Equal {
                (camera(outgoing)?!=owner).then(||nominal.clone())
            }else if camera(point.clone())?!=owner {Some(incoming)}
            else if camera(outgoing)?!=owner {Some(point)}else{None})
        };
        let mut controls=Vec::new();
        if !fixed_activity {
            for layer in &self.layers {
                for track in &layer.tracks {
                    if track.discrete_keys.is_some() && track.weight_target.is_some_and(|target|needed.contains(&target)) {controls.extend(layer.camera_events(track,lo,hi,forward)?);}
                }
            }
        }
        let mut cursor=nominal.value().clone();
        loop {
            let next=CameraEvent::nearest(&controls,forward);
            let end=next.as_ref().unwrap_or(if forward {hi}else{lo});
            let (a,b)=if forward {(&cursor,end)}else{(end,&cursor)};
            let mut boundaries=vec![cursor.clone(),end.clone()];
            if self.camera_weight_animation && !fixed_activity && a<b {
                let request=vork_time::Request::Exact(Germ::point((a+b)/Rational::from_integer(2.into())));
                let low=Germ::point(a.clone()).numeric()?.max(0.).next_down().max(0.);
                let high=Germ::point(b.clone()).numeric()?.next_up().min(f32::MAX);
                boundaries.extend(self.camera_weight_boundaries(low,high,Some(&request))?.into_iter()
                    .filter(|boundary|boundary>a && boundary<b));
            }
            boundaries.sort();boundaries.dedup();if !forward {boundaries.reverse();}
            if let Some(clamped)=check(&cursor)? {return Ok(clamped)}
            for span in boundaries.windows(2) {
                let (a,b)=if forward {(&span[0],&span[1])}else{(&span[1],&span[0])};
                let request=vork_time::Request::Exact(Germ::point((a+b)/Rational::from_integer(2.into())));
                let mut samples=self.samples();
                self.sample_where_request(request.numeric()?,Some(&request),&mut samples,|_|false)?;
                // Last active replace track owns the whole open activation run.
                let active=self.layers.iter().enumerate().rev().find_map(|(i,layer)| {
                    (samples.layer_weights[i]>=0.5 && !matches!(layer.source.blend,v2::Blend::Add))
                        .then(||layer.tracks.iter().rev().find(|t|t.camera_keys.is_some()).map(|track|(layer,track))).flatten()
                });
                if let Some((layer,track))=active {
                    let mut events=layer.camera_events(track,a,b,forward)?;
                    while let Some(event)=CameraEvent::nearest(&events,forward) {
                        if let Some(clamped)=check(&event)? {return Ok(clamped)}
                        for stream in &mut events {if stream.next.as_ref()==Some(&event) {stream.advance(a,b,forward);}}
                    }
                }
                if let Some(clamped)=check(&span[1])? {return Ok(clamped)}
            }
            let Some(next)=next else {break};
            for event in &mut controls {if event.next.as_ref()==Some(&next) {event.advance(lo,hi,forward);}}
            cursor=next;
        }
        Ok(target.clone())
    }
}

/// Only discrete consumers request rational keys; continuous numeric tracks
/// neither decode nor evaluate an exact curve.
pub(super) struct DiscreteKeys {
    source: Vec<vork_time::Clock>,
    keys: std::sync::OnceLock<Vec<Rational>>,
}
impl DiscreteKeys {
    pub(super) fn new(source:Vec<vork_time::Clock>)->Self {Self {source,keys:Default::default()}}
    pub(super) fn exact_keys(&self)->&[Rational] {self.keys.get_or_init(||self.source.iter().map(vork_time::Clock::exact).collect())}
    pub(super) fn upper(&self,time:&Germ)->usize {
        self.exact_keys().partition_point(|key|time.compare_point(key).is_ge())
    }
    /// The key at which `upper` next changes for a clock now at `time`: the first key above it
    /// when the clock rises, the last key at or below it when it falls.
    pub(super) fn next(&self,time:&Germ,rising:bool)->Option<&Rational> {
        let upper=self.upper(time);
        if rising {self.exact_keys().get(upper)} else {upper.checked_sub(1).map(|key|&self.exact_keys()[key])}
    }
}

impl Plan {
    /// Add clock readings and discrete choices to the numeric scene-time key.
    pub fn append_pose_key(&self, request: &vork_time::Request, time: f32, out: &mut Vec<u8>) -> Result<()> {
        if self.has_clocks() { self.append_clock_key(&request.exact()?, time, out)?; }
        if !self.discrete_tracks {return Ok(());}
        let exact = OnceLock::new();
        let times = ExactTimes::new(self);
        for layer in &self.layers {
            if layer.owner_node.is_some() {continue;}
            for track in &layer.tracks {
                if let Some(keys)=&track.discrete_keys {
                    let local = times.read(layer, get_or_try(&exact, || request.exact())?)?;
                    out.extend_from_slice(&(keys.upper(local) as u64).to_le_bytes());
                    if let Channel::Style(style)=&track.channel {
                        if let Some(clocks)=&style.clocks {
                            for pair in clocks.windows(2) {
                                let midpoint=(pair[0].exact()+pair[1].exact())/Rational::from_integer(2.into());
                                out.push(u8::from(local.compare_point(&midpoint).is_ge()));
                            }
                        }
                    }

                }
            }
        }
        Ok(())
    }
}

impl Plan {
    fn offset_request(&self,request:&vork_time::Request,offset:f32)->Result<Option<vork_time::Request>> {
        // Node clocks read the exact request even when every track is continuous.
        Ok(if offset != 0. && (self.discrete_tracks || self.has_clocks()) {
            Some(vork_time::Request::Exact(request.exact()?.add(&Germ::point(ieee(offset)?))))
        }else{None})
    }
    pub(crate) fn node_present_at_offset(
        &self,
        request: &vork_time::Request,
        node: usize,
        offset: f32,
    ) -> Result<bool> {
        if !self.has_clocks() {
            return Ok(true);
        }
        let shifted = self.offset_request(request, offset)?;
        Ok(self.node_instant(shifted.as_ref().unwrap_or(request), node)?.is_some())
    }

    pub fn append_pose_offset_key(&self, request: &vork_time::Request, time: f32, offset: f32, out: &mut Vec<u8>) -> Result<()> {
        let shifted = self.offset_request(request, offset)?;
        self.append_pose_key(shifted.as_ref().unwrap_or(request), time + offset, out)
    }
    pub fn sample_material_request(&self,request:&vork_time::Request,time:f32,offset:f32,samples:&mut Samples)->Result<()> {
        let shifted=self.offset_request(request,offset)?;
        self.sample_where_request(time+offset,Some(shifted.as_ref().unwrap_or(request)),samples,|track| {
            track.material_targets.iter().flatten().any(|&t|self.material_bindings[t].offset==offset)
        })
    }
    /// Sample all tracks at `request` shifted by `offset` seconds.
    pub(crate) fn sample_all_at_offset(&self, request: &vork_time::Request, offset: f32, samples: &mut Samples) -> Result<()> {
        let time = request.numeric()?;
        let shifted = self.offset_request(request, offset)?;
        self.sample_where_request(time + offset, Some(shifted.as_ref().unwrap_or(request)), samples, |_| true)
    }
    pub(crate) fn sample_selected_nodes_request(&self, request: &vork_time::Request, time: f32, offset: f32,
        samples: &mut Samples, tracks: &NodeTracks) -> Result<()> {
        let shifted = self.offset_request(request, offset)?;
        self.sample_selected_request(time + offset, Some(shifted.as_ref().unwrap_or(request)), samples, |_| true, Some(tracks))
    }
    pub fn sample_nodes_request(&self,request:&vork_time::Request,time:f32,offset:f32,samples:&mut Samples,nodes:&[usize],assets:&[usize])->Result<()> {
        let shifted=self.offset_request(request,offset)?;
        self.sample_where_request(time+offset,Some(shifted.as_ref().unwrap_or(request)),samples,|track| {
            track.node_targets.iter().any(|binding|nodes.binary_search(&binding.node).is_ok())
                || track.asset_visibility.is_some_and(|(asset,_)|assets.binary_search(&asset).is_ok())
                || track.asset_targets.iter().any(|target|assets.binary_search(&target.asset).is_ok())
        })
    }
}

#[cfg(test)]
mod discrete_tests {
    use super::*;
    fn plan(layer:serde_json::Value)->Result<Plan> {
        let scene:v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"render":{"background":[0,0,0]},"nodes":[{"type":"camera","name":"cam"}],
            "programs":{"choices":{"source":"struct Inputs {float mode;};"}},
            "materials":{"m":{"program":"choices","inputs":{"mode":"old"}}},
            "animation":[layer]
        }))?;
        Plan::compile(&scene,std::path::Path::new("."))
    }
    fn tracks()->serde_json::Value {serde_json::json!([
        {"path":["nodes","cam","visible"],"keys":[[0,true],[0.5,false]]},
        {"path":["materials","m","inputs","mode"],"keys":[[0,"old"],[0.5,"new"]]},
        {"path":["render","background"],"interpolation":"STEP","keys":[[0,[1,0,0]],[0.5,[0,0,1]]]},
        {"path":["nodes","cam","translation"],"keys":[[0,[0,0,0]],[1,[2,0,0]]]}
    ])}
    #[test]
    fn baked_collider_events_follow_the_local_tick_across_a_reverse_wrap() -> Result<()> {
        let keys: Vec<_> = (0..1024).map(|i| serde_json::json!([i,[i,0,0]])).collect();
        let mut plan = plan(serde_json::json!({
            "loop":true, "speed":-1,
            "tracks":[{"path":["nodes","cam","translation"], "keys":keys}]
        }))?;
        plan.layers[0].tracks[0].node_targets.push(NodeBinding {
            node: 0, property: v2::NodeProperty::Translation, base: Sample::numeric(vec![0.; 3]),
        });
        let nodes = std::collections::BTreeSet::from([0]);
        let events = plan.collider_events(&nodes, &Default::default(), &Default::default(), &ieee(-1.5)?, &ieee(1.5)?)?;
        let times: Vec<_> = events.keys().cloned().collect();
        assert_eq!(times, [ieee(-1.)?, ieee(0.)?, ieee(1.)?]);
        assert_eq!(events.get(&ieee(0.)?), Some(&true));
        Ok(())
    }

    #[test]
    fn numeric_wall_repeats_interior_keys_and_seams_owned_by_another_track() -> Result<()> {
        let mut plan = plan(serde_json::json!({"loop":true,"tracks":[
            {"path":["nodes","cam","translation"],"keys":[[0.25,[0,0,0]],[0.75,[1,0,0]]]},
            {"path":["render","background"],"keys":[[0,[0,0,0]],[1,[1,1,1]]]}
        ]}))?;
        plan.layers[0].tracks[0].node_targets.push(NodeBinding {
            node: 0, property: v2::NodeProperty::Translation, base: Sample::numeric(vec![0.; 3]),
        });
        let events = plan.collider_events(&[0].into(), &Default::default(), &Default::default(), &ieee(1.)?, &ieee(2.)?)?;
        assert_eq!(events, [(ieee(1.25)?, false), (ieee(1.75)?, false), (ieee(2.)?, true)].into());
        Ok(())
    }

    #[test]
    fn slow_euler_collider_events_only_partition_the_requested_tick() -> Result<()> {
        for speed in [-1, 1] {
            let mut plan = plan(serde_json::json!({"speed":speed,"offset":1800,"tracks":[
                {"path":["nodes","cam","rotation"],"keys":[[0,{"euler":[0,0,0]}],
                    [3600,{"euler":[0,0,22619.5]}]]}
            ]}))?;
            plan.layers[0].tracks[0].node_targets.push(NodeBinding {
                node: 0, property: v2::NodeProperty::Rotation, base: Sample::numeric(vec![0.,0.,0.,1.]),
            });
            let events = plan.collider_events(&[0].into(), &Default::default(), &Default::default(),
                &ieee(0.)?, &ieee(1./60.)?)?;
            assert!(events.is_empty());
        }
        Ok(())
    }

    #[test]
    fn inactive_loop_has_no_collider_events() -> Result<()> {
        let mut plan = plan(serde_json::json!({
            "weight":0,"loop":true,"speed":16384,
            "tracks":[{"path":["nodes","cam","translation"],
                       "keys":[[0,[0,0,0]],[1,[1,0,0]]]}]
        }))?;
        plan.layers[0].tracks[0].node_targets.push(NodeBinding {
            node: 0, property: v2::NodeProperty::Translation, base: Sample::numeric(vec![0.; 3]),
        });
        let nodes = std::collections::BTreeSet::from([0]);
        let events = plan.collider_events(&nodes, &Default::default(), &Default::default(), &ieee(0.)?, &ieee(1.)?)?;
        assert!(events.is_empty());
        plan.layers[0].source.weight = 1.;
        let short = plan.collider_events(&nodes, &Default::default(), &Default::default(), &ieee(0.)?, &ieee(1./8192.)?)?;
        assert!(!short.is_empty(), "the active layer must contribute loop boundaries");
        Ok(())
    }

    #[test]
    fn one_sided_discrete_keys_leave_continuous_evaluation_at_endpoint()->Result<()> {
        let plan=plan(serde_json::json!({"tracks":tracks()}))?;
        let mut samples=plan.samples();
        let mut identities=Vec::new();
        for (time,old) in [(Germ::left(decimal("1/2")?),true),(Germ::point(decimal("1/2")?),false),(Germ::right(decimal("1/2")?),false)] {
            let request=vork_time::Request::Exact(time);
            plan.sample_request_into(request.numeric()?,&request,&mut samples)?;
            assert_eq!(samples.values[0],Sample::Bool(old));
            assert_eq!(samples.values[1],Sample::String(if old {"old"}else{"new"}.into()));
            assert_eq!(samples.values[2],Sample::numeric(if old {vec![1.,0.,0.]}else{vec![0.,0.,1.]}));
            assert_eq!(samples.values[3],Sample::numeric(vec![1.,0.,0.]));
            let mut identity=Vec::new();plan.append_pose_key(&request,request.numeric()?,&mut identity)?;identities.push(identity);
        }
        assert_ne!(identities[0],identities[1]);assert_eq!(identities[1],identities[2]);
        Ok(())
    }
    #[test]
    fn discrete_reverse_loop_constant_and_offset_own_the_incoming_side()->Result<()> {
        let half=decimal("1/2")?;
        for (layer,time,old) in [
            (serde_json::json!({"speed":-1,"offset":1,"tracks":tracks()}),Germ::left(half.clone()),false),
            (serde_json::json!({"loop":true,"tracks":tracks()}),Germ::left(decimal("1")?),false),
            (serde_json::json!({"loop":true,"tracks":tracks()}),Germ::point(decimal("1")?),true),
            (serde_json::json!({"speed":0,"offset":0.5,"tracks":tracks()}),Germ::left(half.clone()),false),
        ] {
            let plan=plan(layer)?;let request=vork_time::Request::Exact(time);let mut samples=plan.samples();
            plan.sample_request_into(request.numeric()?,&request,&mut samples)?;
            assert_eq!(samples.values[0],Sample::Bool(old));
        }
        let plan=plan(serde_json::json!({"tracks":tracks()}))?;
        let request=vork_time::Request::Exact(Germ::left(decimal("1/4")?));
        let shifted=plan.offset_request(&request,0.25)?.unwrap();
        let mut samples=plan.samples();plan.sample_request_into(0.5,&shifted,&mut samples)?;
        assert_eq!(samples.values[0],Sample::Bool(true));
        assert_eq!(shifted.previous(vork_time::Time::integer(24))?.exact()?,Germ::left(decimal("11/24")?));
        Ok(())
    }
    #[test]
    fn distinct_discrete_keys_can_share_numeric_time()->Result<()> {
        let end="500000000000000000001/1000000000000000000000";
        let plan=plan(serde_json::json!({"tracks":[
            {"path":["nodes","cam","visible"],"keys":[["1/2",true],[end,false]]},
            {"path":["render","background"],"interpolation":"STEP","keys":[["1/2",[1,0,0]],[end,[0,0,1]]]}
        ]}))?;
        let mut samples=plan.samples();
        for (time,old) in [(Germ::left(decimal(end)?),true),(Germ::point(decimal(end)?),false)] {
            let request=vork_time::Request::Exact(time);
            assert_eq!(request.numeric()?,0.5);
            plan.sample_request_into(0.5,&request,&mut samples)?;
            assert_eq!(samples.values[0],Sample::Bool(old));
            assert_eq!(samples.values[1],Sample::numeric(if old {vec![1.,0.,0.]}else{vec![0.,0.,1.]}));
        }
        Ok(())
    }
    #[test]
    fn huge_camera_loops_skip_invariant_inactive_and_overwritten_ownership()->Result<()> {
        let camera=|keys:serde_json::Value|serde_json::json!({"path":["render","camera"],"keys":keys});
        for animation in [
            serde_json::json!([{"loop":true,"speed":1e12,"tracks":[camera(serde_json::json!([[0,"b"],[1,"b"]]))]}]),
            // The different key at the excluded loop end is never selected.
            serde_json::json!([{"loop":true,"speed":1e12,"tracks":[camera(serde_json::json!([[0,"b"],[1,"a"]]))]}]),
            serde_json::json!([{"loop":true,"speed":1e12,"weight":0,"tracks":[camera(serde_json::json!([[0,"a"],[0.5,"b"],[1,"a"]]))]}]),
            serde_json::json!([
                {"loop":true,"speed":1e12,"tracks":[camera(serde_json::json!([[0,"a"],[0.5,"b"],[1,"a"]]))]},
                {"tracks":[camera(serde_json::json!([[0,"b"]]))]}
            ]),
            // Repeated activation cannot expose the excluded loop-end key.
            serde_json::json!([
                {"loop":true,"speed":1e12,"tracks":[{"path":["animation","cut","weight"],"interpolation":"STEP","keys":[[0,0],[0.5,1],[1,0]]}]},
                {"name":"cut","loop":true,"speed":1e12,"tracks":[camera(serde_json::json!([[0,"a"],[1,"b"]]))]}
            ]),
            // Camera activation changes, but both possible owners select a.
            serde_json::json!([
                {"loop":true,"speed":1e12,"tracks":[{"path":["animation","cut","weight"],"interpolation":"STEP","keys":[[0,0],[0.5,1],[1,0]]}]},
                {"name":"cut","tracks":[camera(serde_json::json!([[0,"a"]]))]}
            ]),
        ] {
            let scene:v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
                "version":2,"render":{"camera":"a"},"nodes":[{"type":"camera","name":"a"},{"type":"camera","name":"b"}],"animation":animation
            }))?;
            let mut plan=Plan::compile(&scene,std::path::Path::new("."))?;
            plan.cameras=[("a".into(),0),("b".into(),1)].into_iter().collect();
            let a=Germ::point(decimal("0")?);let b=Germ::point(decimal("1/24")?);
            assert_eq!(plan.clamp_camera_request(&a,&b,0)?,b);
            assert_eq!(plan.clamp_camera_request(&b,&a,0)?,a);
        }
        Ok(())
    }
    #[test]
    fn fast_camera_keys_are_skipped_until_animated_activation()->Result<()> {
        let scene:v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"render":{"camera":"a"},"nodes":[{"type":"camera","name":"a"},{"type":"camera","name":"b"}],
            "animation":[
                {"tracks":[{"path":["animation","cut","weight"],"keys":[[0,0],[1,1]]}]},
                {"name":"cut","loop":true,"speed":1e12,"tracks":[{"path":["render","camera"],"keys":[[0,"a"],[0.5,"b"],[1,"a"]]}]}
            ]
        }))?;
        let mut plan=Plan::compile(&scene,std::path::Path::new("."))?;
        plan.cameras=[("a".into(),0),("b".into(),1)].into_iter().collect();
        let cut=plan.clamp_camera_request(&Germ::point(decimal("0")?),&Germ::point(decimal("1")?),0)?;
        assert!(cut.compare_point(&decimal("0.49")?).is_gt());
        assert!(cut.compare_point(&decimal("0.51")?).is_lt());
        Ok(())
    }

    #[test]
    fn huge_camera_loops_stop_at_the_nearest_exact_cut()->Result<()> {
        for speed in [1e12f32,-1e12f32] {
            let scene:v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
                "version":2,"render":{"camera":"a"},"nodes":[{"type":"camera","name":"a"},{"type":"camera","name":"b"}],
                "animation":[{"loop":true,"speed":speed,"tracks":[{"path":["render","camera"],"keys":[[0,"a"],[0.5,"b"],[1,"a"]]}]}]
            }))?;
            let mut plan=Plan::compile(&scene,std::path::Path::new("."))?;
            plan.cameras=[("a".into(),0),("b".into(),1)].into_iter().collect();
            let speed=ieee(speed.abs())?;
            let quarter=decimal("1/4")?/&speed;let half=decimal("1/2")?/&speed;
            let start=Germ::point(quarter);
            let far=Germ::point(decimal("1/24")?);
            // Reverse affine time selects b on the incoming side of the same cut.
            let expected=if plan.layers[0].source.speed>0. {Germ::left(half)}else{Germ::point(half)};
            assert_eq!(plan.clamp_camera_request(&start,&far,0)?,expected);
            let reverse_start=Germ::point(decimal("3/4")?/&speed);
            let expected=if plan.layers[0].source.speed>0. {Germ::point(decimal("1/2")?/&speed)}else{Germ::right(decimal("1/2")?/&speed)};
            assert_eq!(plan.clamp_camera_request(&reverse_start,&Germ::point(decimal("0")?),0)?,expected);
        }
        Ok(())
    }

    #[test]
    fn collapsed_numeric_step_loop_still_changes_exact_camera_ownership()->Result<()> {
        let scene:v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"render":{"camera":"a"},"nodes":[{"type":"camera","name":"a"},{"type":"camera","name":"b"}],
            "animation":[
                {"loop":true,"tracks":[{"path":["animation","cut","weight"],"interpolation":"STEP","keys":[["1/2",0],["1000000001/2000000000",1],["500000001/1000000000",0]]}]},
                {"name":"cut","weight":0,"tracks":[{"path":["render","camera"],"keys":[[0,"b"]]}]}
            ]
        }))?;
        let mut plan=Plan::compile(&scene,std::path::Path::new("."))?;
        plan.cameras=[("a".into(),0),("b".into(),1)].into_iter().collect();
        assert_eq!(plan.layers[0].span,Some((0.5,0.5)));
        assert_eq!(plan.clamp_camera_request(&Germ::point(decimal("0")?),&Germ::point(decimal("1/24")?),0)?,
            Germ::left(decimal("1/2000000000")?));
        Ok(())
    }

    #[test]
    fn step_weight_ownership_partitions_numeric_camera_crossings()->Result<()> {
        let end="500000001/1000000000";
        let scene:v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"render":{"camera":"a"},"nodes":[{"type":"camera","name":"a"},{"type":"camera","name":"b"}],
            "animation":[
                {"tracks":[{"path":["animation","driver","weight"],"interpolation":"STEP","keys":[[0,1],[end,0]]}]},
                {"name":"driver","weight":0,"tracks":[{"path":["animation","cut","weight"],"keys":[[0,0],[1,1]]}]},
                {"name":"cut","weight":0,"tracks":[{"path":["render","camera"],"keys":[[0,"b"]]}]}
            ]
        }))?;
        let mut plan=Plan::compile(&scene,std::path::Path::new("."))?;
        plan.cameras=[("a".into(),0),("b".into(),1)].into_iter().collect();
        let before=Germ::point(decimal("0.49")?);let after=Germ::point(decimal("0.51")?);
        let midpoint=(ieee(0.5f32.next_down())?+ieee(0.5)?)/Rational::from_integer(2.into());
        assert_eq!(plan.clamp_camera_request(&before,&after,0)?,Germ::left(midpoint));
        assert_eq!(plan.camera_at_request(&vork_time::Request::Exact(Germ::point(decimal("1/2")?)),0)?,1);
        assert_eq!(plan.camera_at_request(&vork_time::Request::Exact(Germ::left(decimal(end)?)),0)?,1);
        assert_eq!(plan.camera_at_request(&vork_time::Request::Exact(Germ::point(decimal(end)?)),0)?,0);
        Ok(())
    }

}

impl Plan {
    pub(super) fn weight_step_keys(&self,request:&vork_time::Request)->Result<Vec<Option<usize>>> {
        let mut keys=Vec::new();
        let exact = OnceLock::new();
        let times = ExactTimes::new(self);
        for layer in &self.layers {
            for track in &layer.tracks {
                keys.push(if let Some(keys)=track.discrete_keys.as_ref().filter(|_|track.weight_target.is_some()) {
                    let local = times.read(layer, get_or_try(&exact, || request.exact())?)?;
                    Some(keys.upper(local).saturating_sub(1))
                }else{None});
            }
        }
        Ok(keys)
    }
}
