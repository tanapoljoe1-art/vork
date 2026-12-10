//! Shared simulation builder option contracts.
//!
//! These Rust structs are the single source of truth for CLI/admission validation,
//! JSON Schema generation, TypeScript/Python SDK contracts, and `libraries/sim/HELP.txt`.
use crate::v2::Rotation;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Grid names published by `sim/smoke`.
pub const GRID_NAMES: &[&str] = &["density", "temperature", "fuel", "velocity", "flame"];

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmokeDomain {
    pub center: [f32; 3],
    pub size: [f32; 3],
    pub voxel_size: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmokeProgram {
    pub program: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VolumeSourceShape {
    Sphere,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VolumeSourceRegion {
    Volume,
    Surface,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScalarVolumeField {
    Density,
    Temperature,
    Fuel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VelocityVolumeField {
    Velocity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImmediateVolumeOp {
    Add,
    Maximum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlendVolumeOp {
    BlendToTarget,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScalarVolumeSource {
    pub shape: VolumeSourceShape,
    pub center: [f32; 3],
    pub radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<VolumeSourceRegion>,
    pub field: ScalarVolumeField,
    pub operation: ImmediateVolumeOp,
    pub value: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScalarBlendVolumeSource {
    pub shape: VolumeSourceShape,
    pub center: [f32; 3],
    pub radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<VolumeSourceRegion>,
    pub field: ScalarVolumeField,
    pub operation: BlendVolumeOp,
    pub value: f32,
    pub blend_rate: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VelocityVolumeSource {
    pub shape: VolumeSourceShape,
    pub center: [f32; 3],
    pub radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<VolumeSourceRegion>,
    pub field: VelocityVolumeField,
    pub operation: ImmediateVolumeOp,
    pub value: [f32; 3],
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VelocityBlendVolumeSource {
    pub shape: VolumeSourceShape,
    pub center: [f32; 3],
    pub radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<VolumeSourceRegion>,
    pub field: VelocityVolumeField,
    pub operation: BlendVolumeOp,
    pub value: [f32; 3],
    pub blend_rate: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum VolumeSource {
    Scalar(ScalarVolumeSource),
    ScalarBlend(ScalarBlendVolumeSource),
    Velocity(VelocityVolumeSource),
    VelocityBlend(VelocityBlendVolumeSource),
    Program(SmokeProgram),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FaceCondition {
    Open,
    Closed,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmokeBoundary {
    pub x_min: FaceCondition,
    pub x_max: FaceCondition,
    pub y_min: FaceCondition,
    pub y_max: FaceCondition,
    pub z_min: FaceCondition,
    pub z_max: FaceCondition,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum SmokeBoundaryInput {
    Uniform(FaceCondition),
    Faces(SmokeBoundary),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SmokeThresholdField {
    Density,
    Temperature,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "Turbulence")]
pub struct SmokeTurbulence {
    pub swirl_size: f32,
    pub amplitude: f32,
    pub threshold_field: SmokeThresholdField,
    pub threshold: f32,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmokeShaping {
    pub turbulence: Option<SmokeTurbulence>,
    pub disturbance: Option<f32>,
    pub shredding: Option<f32>,
    pub sharpening: Option<f32>,
    pub vorticity: Option<f32>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmokeLook {
    pub extinction: Option<f32>,
    pub emission: Option<[f32; 3]>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmokeOptions {
    pub name: String,
    pub domain: Option<SmokeDomain>,
    pub dt: Option<vork_time::Clock>,
    pub seed: Option<u32>,
    pub sources: Option<Vec<VolumeSource>>,
    pub shaping: Option<SmokeShaping>,
    pub look: Option<SmokeLook>,
    pub buoyancy: Option<f32>,
    pub cooling_rate: Option<f32>,
    pub dissipation: Option<f32>,
    pub viscosity: Option<f32>,
    pub burn_rate: Option<f32>,
    pub soot_yield: Option<f32>,
    pub expansion: Option<f32>,
    pub boundary: Option<SmokeBoundaryInput>,
    pub collider: Option<Vec<String>>,
    pub modifier: Option<SmokeProgram>,
    pub force: Option<SmokeProgram>,
}

impl SmokeOptions {
    pub const FIELDS: &[&str] = &[
        "name",
        "domain",
        "dt",
        "seed",
        "sources",
        "shaping",
        "look",
        "buoyancy",
        "cooling_rate",
        "dissipation",
        "viscosity",
        "burn_rate",
        "soot_yield",
        "expansion",
        "boundary",
        "collider",
        "modifier",
        "force",
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidBoxTag {
    Box,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidBox {
    #[serde(rename = "type")]
    pub kind: RigidBoxTag,
    pub size: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidSphereTag {
    Sphere,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidSphere {
    #[serde(rename = "type")]
    pub kind: RigidSphereTag,
    pub radius: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidCylinderTag {
    Cylinder,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidCylinder {
    #[serde(rename = "type")]
    pub kind: RigidCylinderTag,
    pub radius: f64,
    pub height: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidCapsuleTag {
    Capsule,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidCapsule {
    #[serde(rename = "type")]
    pub kind: RigidCapsuleTag,
    pub radius: f64,
    pub height: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidConvexHullTag {
    ConvexHull,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidConvexHull {
    #[serde(rename = "type")]
    pub kind: RigidConvexHullTag,
    pub vertices: Vec<[f64; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidTriangleMeshTag {
    TriangleMesh,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidTriangleMesh {
    #[serde(rename = "type")]
    pub kind: RigidTriangleMeshTag,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum RigidChildShape {
    Box(RigidBox),
    Sphere(RigidSphere),
    Cylinder(RigidCylinder),
    Capsule(RigidCapsule),
    ConvexHull(RigidConvexHull),
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidCompoundChild {
    pub shape: RigidChildShape,
    pub translation: Option<[f64; 3]>,
    pub rotation: Option<Rotation>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidCompoundTag {
    Compound,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidCompound {
    #[serde(rename = "type")]
    pub kind: RigidCompoundTag,
    pub children: Vec<RigidCompoundChild>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidConvexDecompositionTag {
    ConvexDecomposition,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidConvexDecomposition {
    #[serde(rename = "type")]
    pub kind: RigidConvexDecompositionTag,
    pub max_hulls: Option<u32>,
    pub concavity: Option<f64>,
    pub resolution: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum RigidShape {
    Box(RigidBox),
    Sphere(RigidSphere),
    Cylinder(RigidCylinder),
    Capsule(RigidCapsule),
    ConvexHull(RigidConvexHull),
    Compound(RigidCompound),
    ConvexDecomposition(RigidConvexDecomposition),
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidBody {
    pub name: Option<String>,
    pub geometry: String,
    pub shape: RigidShape,
    pub materials: Option<Vec<String>>,
    pub translation: Option<[f64; 3]>,
    pub rotation: Option<Rotation>,
    pub velocity: Option<[f64; 3]>,
    pub angular_velocity: Option<[f64; 3]>,
    pub asleep: Option<bool>,
    pub mass: Option<f64>,
    pub friction: Option<f64>,
    pub bounciness: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidPrimitiveCollider {
    pub node: String,
    pub shape: RigidShape,
    pub mass: Option<f64>,
    pub friction: Option<f64>,
    pub bounciness: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidMeshCollider {
    pub node: String,
    pub shape: RigidTriangleMesh,
    pub friction: Option<f64>,
    pub bounciness: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum RigidCollider {
    Primitive(RigidPrimitiveCollider),
    Mesh(RigidMeshCollider),
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidForce {
    pub program: String,
    #[serde(default)]
    pub inputs: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidFrame {
    pub translation: Option<[f64; 3]>,
    pub rotation: Option<Rotation>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ColliderNode {
    pub node: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum RigidJointEndpoint {
    Body(String),
    Collider(ColliderNode),
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidAxisLimits {
    pub x: Option<[f64; 2]>,
    pub y: Option<[f64; 2]>,
    pub z: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidSpringAxis {
    pub stiffness: f64,
    pub damping: Option<f64>,
    pub target: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidAxisSprings {
    pub x: Option<RigidSpringAxis>,
    pub y: Option<RigidSpringAxis>,
    pub z: Option<RigidSpringAxis>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidJointKind {
    Revolute,
    Prismatic,
    Spherical,
    Fixed,
    Glue,
    Distance,
    Piston,
    Generic,
    GenericSpring,
    Motor,
    ConeTwist,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidJoint {
    #[serde(rename = "type")]
    pub kind: RigidJointKind,
    pub a: String,
    pub b: RigidJointEndpoint,
    pub frame_a: Option<RigidFrame>,
    pub frame_b: Option<RigidFrame>,
    pub limits: Option<[f64; 2]>,
    pub linear_limits: Option<RigidAxisLimits>,
    pub angular_limits: Option<RigidAxisLimits>,
    pub linear_spring: Option<RigidAxisSprings>,
    pub angular_spring: Option<RigidAxisSprings>,
    pub linear_velocity: Option<f64>,
    pub angular_velocity: Option<f64>,
    pub max_force: Option<f64>,
    pub max_torque: Option<f64>,
    pub swing_limits: Option<[f64; 2]>,
    pub twist_limits: Option<[f64; 2]>,
    pub disable_collisions: Option<bool>,
    pub area: Option<f64>,
    pub strength: Option<f64>,
    pub break_force: Option<f64>,
    pub break_torque: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidOptions {
    pub name: String,
    pub body: Vec<RigidBody>,
    pub collider: Option<Vec<RigidCollider>>,
    pub joint: Option<Vec<RigidJoint>>,
    pub dt: Option<vork_time::Clock>,
    pub seed: Option<u32>,
    pub gravity: Option<[f64; 3]>,
    pub force: Option<RigidForce>,
    pub sleep: Option<bool>,
}

impl RigidOptions {
    pub const FIELDS: &[&str] = &[
        "name", "body", "collider", "joint", "dt", "seed", "gravity", "force", "sleep",
    ];
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PieceGroup {
    pub geometry: String,
    pub node: String,
    pub id: Vec<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidResources {
    pub nodes: Vec<String>,
    pub programs: Vec<String>,
    pub materials: Vec<String>,
    pub buffers: Vec<String>,
    pub pieces: Vec<PieceGroup>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigidResult {
    pub added: RigidResources,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SoftOptions {
    pub name: String,
    pub body: String,
    pub collider: Option<String>,
    pub pins: Option<Vec<u32>>,
    pub dt: Option<vork_time::Clock>,
    pub iterations: Option<u32>,
    pub density: Option<f64>,
    pub stretch_modulus: Option<f64>,
    pub bending_rigidity: Option<f64>,
    pub damping: Option<f64>,
    pub collision_margin: Option<f64>,
    pub friction: Option<f64>,
    pub self_collision: Option<bool>,
    pub gravity: Option<[f32; 3]>,
}

impl SoftOptions {
    pub const FIELDS: &[&str] = &[
        "name",
        "body",
        "collider",
        "pins",
        "dt",
        "iterations",
        "density",
        "stretch_modulus",
        "bending_rigidity",
        "damping",
        "collision_margin",
        "friction",
        "self_collision",
        "gravity",
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParticlePointTag {
    Point,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParticlePoint {
    #[serde(rename = "type")]
    pub kind: ParticlePointTag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParticleMeshKind {
    Vertices,
    Surface,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParticleMesh {
    #[serde(rename = "type")]
    pub kind: ParticleMeshKind,
    pub node: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum ParticleEmitter {
    Point(ParticlePoint),
    Mesh(ParticleMesh),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParticleColliderResponse {
    Bounce,
    Stick,
    Die,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParticleCollider {
    pub object: u32,
    #[schemars(with = "ParticleColliderResponse")]
    pub response: String,
    pub restitution: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParticleShape {
    Sphere,
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParticleOptions {
    pub name: String,
    pub rate: u32,
    pub lifetime: f32,
    pub emitter: Option<ParticleEmitter>,
    #[serde(default)]
    pub velocity: [f32; 3],
    pub gravity: Option<[f32; 3]>,
    #[serde(default)]
    pub drag: f32,
    pub size: Option<f32>,
    pub source: Option<RigidForce>,
    pub force: Option<RigidForce>,
    pub collider: Option<ParticleCollider>,
    pub geometry: Option<String>,
    #[schemars(with = "Option<ParticleShape>")]
    pub shape: Option<String>,
    pub dt: Option<vork_time::Clock>,
}

impl ParticleOptions {
    pub const FIELDS: &[&str] = &[
        "name", "rate", "lifetime", "emitter", "velocity", "gravity", "drag", "size", "source",
        "force", "collider", "geometry", "shape", "dt",
    ];
}
