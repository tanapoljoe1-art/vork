//! Owned interface to the serial, double-precision Manifold kernel.
//! The caller validates embedded solid geometry before importing a mesh.
mod embedded;
mod native;
pub use embedded::plan_packed_contact;
mod polygon;
mod topology;
pub use polygon::triangulate;
use std::ffi::{c_int, c_void};

type Handle = *mut c_void;
extern "C" {
    fn manifold_alloc_manifold() -> Handle;
    fn manifold_alloc_meshgl64() -> Handle;
    fn manifold_alloc_manifold_vec() -> Handle;
    fn manifold_meshgl64(
        mem: Handle,
        properties: *const f64,
        vertices: usize,
        channels: usize,
        indices: *const u64,
        triangles: usize,
    ) -> Handle;
    fn manifold_manifold_empty_vec(mem: Handle) -> Handle;
    fn manifold_manifold_vec_push_back(vector: Handle, solid: Handle);
    fn manifold_batch_boolean(mem: Handle, vector: Handle, operation: c_int) -> Handle;
    fn vork_manifold_tag_faces(mesh: Handle) -> u32;
    fn manifold_get_meshgl64(mem: Handle, solid: Handle) -> Handle;
    fn manifold_meshgl64_num_vert(mesh: Handle) -> usize;
    fn manifold_meshgl64_num_tri(mesh: Handle) -> usize;
    fn manifold_meshgl64_vert_properties_length(mesh: Handle) -> usize;
    fn manifold_meshgl64_tri_length(mesh: Handle) -> usize;
    fn manifold_meshgl64_face_id_length(mesh: Handle) -> usize;
    fn manifold_meshgl64_run_index_length(mesh: Handle) -> usize;
    fn manifold_meshgl64_run_original_id_length(mesh: Handle) -> usize;
    fn manifold_meshgl64_vert_properties(dst: Handle, mesh: Handle) -> *mut f64;
    fn manifold_meshgl64_tri_verts(dst: Handle, mesh: Handle) -> *mut u64;
    fn manifold_meshgl64_face_id(dst: Handle, mesh: Handle) -> *mut u64;
    fn manifold_meshgl64_run_original_id(dst: Handle, mesh: Handle) -> *mut u32;
    fn manifold_meshgl64_run_index(dst: Handle, mesh: Handle) -> *mut u64;
    fn manifold_meshgl64_backside(mesh: Handle, run: usize) -> c_int;
    fn manifold_status(solid: Handle) -> c_int;
    fn manifold_delete_meshgl64(mesh: Handle);
    fn manifold_delete_manifold(solid: Handle);
    fn manifold_delete_manifold_vec(vector: Handle);
    fn manifold_volume(solid: Handle) -> f64;
}

/// Source relation for each output triangle. A backside patch has reversed winding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceFace {
    pub original: u32,
    pub triangle: u64,
    pub backside: bool,
}

/// What makes a mesh inadmissible as a solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defect {
    /// Non-finite coordinates or out-of-range indices.
    Coordinates,
    /// A triangle with zero area.
    Degenerate,
    /// An edge without exactly one oppositely oriented partner.
    Open,
    /// Two face fans meeting at one vertex.
    Pinched,
    /// Triangles that cross or touch away from their shared topology.
    Crossing,
    /// A shell wound against its nesting.
    Winding,
    /// Boolean operands that touch along an edge or at a point without
    /// overlapping there, so the result's boundary would meet itself.
    Contact,
    /// The kernel refused the mesh or its size.
    Kernel,
}

/// A refusal of a mesh as a solid: the defect, what and where it is, the
/// remedy for an authored mesh, the triangles at it (indices into the checked
/// list) and, for a kernel result, their source faces.
#[derive(Clone, Debug)]
pub struct Invalid {
    pub defect: Defect,
    pub what: String,
    pub remedy: &'static str,
    pub triangles: Vec<usize>,
    pub sources: Vec<SourceFace>,
}

impl Invalid {
    pub fn new(defect: Defect, what: String, remedy: &'static str, triangles: Vec<usize>) -> Self {
        Self {
            defect,
            what,
            remedy,
            triangles,
            sources: vec![],
        }
    }
    fn from_validation(error: anyhow::Error) -> Self {
        error
            .downcast::<Self>()
            .unwrap_or_else(|other| Self::kernel(other.to_string()))
    }

    fn kernel(what: impl Into<String>) -> Self {
        Self::new(Defect::Kernel, what.into(), "", vec![])
    }
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.what)?;
        if !self.remedy.is_empty() {
            write!(f, "; {}", self.remedy)?;
        }
        Ok(())
    }
}

impl std::error::Error for Invalid {}

/// A point as metres in a refusal.
fn place(p: [f64; 3]) -> String {
    format!("({:.6}, {:.6}, {:.6})", p[0], p[1], p[2])
}

fn centroid(points: &[[f64; 3]], triangle: [u64; 3]) -> String {
    let p = triangle.map(|i| points[i as usize]);
    place(std::array::from_fn(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.))
}

pub struct Boundary {
    pub points: Vec<[f64; 3]>,
    pub triangles: Vec<[u64; 3]>,
    pub sources: Vec<SourceFace>,
}

fn buffer<T: Default + Clone>(count: usize) -> Result<Vec<T>, String> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|e| e.to_string())?;
    values.resize(count, T::default());
    Ok(values)
}

pub struct Solid(Handle, Option<u32>);
struct Mesh(Handle);
struct Solids(Handle);

impl Drop for Solid {
    fn drop(&mut self) {
        unsafe { manifold_delete_manifold(self.0) }
    }
}
impl Drop for Mesh {
    fn drop(&mut self) {
        unsafe { manifold_delete_meshgl64(self.0) }
    }
}
impl Drop for Solids {
    fn drop(&mut self) {
        unsafe { manifold_delete_manifold_vec(self.0) }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
pub enum Operation {
    Union = 0,
    Difference = 1,
    Intersection = 2,
}

#[cfg(test)]
thread_local! {
    static VALIDATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CROSSING_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn validate(
    points: &[[f64; 3]],
    triangles: &[[u64; 3]],
    budget: &vork_limits::host::Budget,
) -> anyhow::Result<()> {
    #[cfg(test)]
    VALIDATIONS.with(|count| count.set(count.get() + 1));
    if !points.iter().flatten().all(|v| v.is_finite()) {
        return Err(Invalid::new(
            Defect::Coordinates,
            "the mesh has non-finite vertex coordinates".into(),
            "replace them with finite values",
            vec![],
        )
        .into());
    }
    if triangles
        .iter()
        .flatten()
        .any(|&index| index >= points.len() as u64)
    {
        return Err(Invalid::new(
            Defect::Coordinates,
            "a triangle index is outside the position buffer".into(),
            "index only existing vertices",
            vec![],
        )
        .into());
    }
    topology::check(points, triangles, budget)?;
    embedded::check(points, triangles, budget)?;
    Ok(())
}

impl Solid {
    fn checked(self) -> Result<Self, String> {
        let status = unsafe { manifold_status(self.0) };
        if status == 0 {
            Ok(self)
        } else {
            Err(format!("Manifold rejected mesh (status {status})"))
        }
    }

    pub fn import(points: &[[f64; 3]], triangles: &[[u64; 3]]) -> Result<Self, Invalid> {
        Self::import_in(
            points,
            triangles,
            &vork_limits::host::Budget::new(usize::MAX),
        )
        .map(|(solid, _)| solid)
        .map_err(Invalid::from_validation)
    }

    pub fn import_in<'a>(
        points: &[[f64; 3]],
        triangles: &[[u64; 3]],
        room: &'a vork_limits::host::Budget,
    ) -> anyhow::Result<(Self, vork_limits::host::Reservation<'a>)> {
        if points.len() > i32::MAX as usize || triangles.len() > i32::MAX as usize / 3 {
            return Err(Invalid::kernel("mesh exceeds Manifold's index limit").into());
        }
        validate(points, triangles, room)?;
        use std::ffi::c_void;
        extern "C" {
            fn vork_import_in(
                owner: *mut c_void, acquire: extern "C" fn(*mut c_void, usize) -> bool,
                release: extern "C" fn(*mut c_void, usize), positions: *const [f64; 3],
                points: usize, indices: *const [u64; 3], faces: usize,
                solid: *mut Handle, source: *mut u32,
            ) -> i32;
        }
        let mut workspace = native::Workspace::new(room, "native solid import")?;
        let mut handle = std::ptr::null_mut();
        let mut source = 0;
        let status = unsafe {
            vork_import_in(workspace.context(), native::acquire, native::release,
                points.as_ptr(), points.len(), triangles.as_ptr(), triangles.len(), &mut handle, &mut source)
        };
        if let Some(error) = workspace.error { return Err(error.into()); }
        anyhow::ensure!(status != 1, "native solid allocation failed after admission");
        anyhow::ensure!(status == 0, "native solid import failed");
        let solid = Solid(handle, Some(source)).checked().map_err(Invalid::kernel)?;
        Ok((solid, workspace.charge))
    }

    pub fn combine(inputs: &[Self], operation: Operation) -> Result<Self, String> {
        let refs: Vec<&Self> = inputs.iter().collect();
        Self::combine_refs(&refs, operation)
    }

    pub fn combine_refs(inputs: &[&Self], operation: Operation) -> Result<Self, String> {
        if inputs.len() < 2 {
            return Err("a boolean needs at least two operands".into());
        }
        unsafe {
            let vector = Solids(manifold_manifold_empty_vec(manifold_alloc_manifold_vec()));
            for input in inputs {
                manifold_manifold_vec_push_back(vector.0, input.0);
            }
            Solid(
                manifold_batch_boolean(manifold_alloc_manifold(), vector.0, operation as c_int),
                None,
            )
            .checked()
        }
    }

    pub fn source_id(&self) -> Option<u32> {
        self.1
    }

    /// The solid's boundary at the kernel's coordinates, with the source
    /// triangle of each triangle; `pack` stores it.
    ///
    /// Coincident operand boundaries are resolved by symbolic perturbation,
    /// so operands that only touch can leave a shell that encloses nothing:
    /// two coincident sheets where an intersection's operands share a face,
    /// or a sliver collapsed onto a shared edge or point. Such a shell has
    /// exactly zero signed volume, which no shell of a solid has; it is not
    /// part of the regularized result and is dropped here.
    pub fn exact(&self) -> Result<Boundary, Invalid> {
        self.exact_in(&vork_limits::host::Budget::new(usize::MAX))
    }

    /// Regularize the boundary using the caller's host workspace.
    pub fn exact_in(&self, room: &vork_limits::host::Budget) -> Result<Boundary, Invalid> {
        let mut exact = unsafe { read(self.0, None).map_err(Invalid::kernel)? };
        let enclosing = embedded::enclosing(&exact.points, &exact.triangles, room)
            .map_err(Invalid::from_validation)?;
        if enclosing.iter().any(|&kept| !kept) {
            let mut kept = enclosing.iter();
            exact.triangles.retain(|_| *kept.next().unwrap());
            let mut kept = enclosing.iter();
            exact.sources.retain(|_| *kept.next().unwrap());
        }
        Ok(exact)
    }

    pub fn volume(&self) -> f64 {
        unsafe { manifold_volume(self.0) }
    }
}

/// A boundary at the f32 precision vork stores, validated.
///
/// Each triangle has one source face; a boundary whose source list is
/// another length is refused before anything else, as is one with an index
/// outside its points or a coordinate beyond f32's range.
///
/// The kernel works in f64 and keeps features of any size. Where operands'
/// f32 coordinates disagree by less than one f32 step (two cylinders on one
/// axis, a cut through an existing edge, curved surfaces crossing at a
/// shallow angle, several coplanar edges nearly meeting at one point) the
/// result has edges and triangle heights shorter than that step. Rounding
/// collapses them or folds the thin triangles over their neighbours. An
/// ordinary result packs as it is and is validated once. Otherwise every
/// shell (faces joined by shared vertices) whose rounding is invalid, by
/// itself or against another shell, is simplified in one batch, where its
/// lengths are still true, at the resolution f32 has
/// at that shell's extent (`vork_pack`): every shorter edge or triangle
/// height is collapsed or swapped away, which moves a point by about that
/// spacing at most, and each surviving triangle keeps its source. Other
/// shells keep their rounded triangles, so a small solid near the origin
/// is not simplified at the spacing of a distant one. The result is
/// validated whole. Simplification moves points by up to a step, so if a
/// shell not yet simplified now crosses one that was, every such shell is
/// simplified in a further batch.
///
/// A defect that remains is the result's own if the exact boundary has it
/// too: operands that touch along an edge or at a point, where the boundary
/// would meet itself ([`Defect::Contact`]). Otherwise the result has a
/// feature finer than f32 precision that simplification cannot remove, such
/// as two separate sheets closer than one step.
pub fn pack(exact: Boundary) -> Result<Boundary, Invalid> {
    pack_in(exact, &vork_limits::host::Budget::new(usize::MAX))
}

/// Pack and validate using the caller's host workspace.
pub fn pack_in(exact: Boundary, room: &vork_limits::host::Budget) -> Result<Boundary, Invalid> {
    if exact.sources.len() != exact.triangles.len() {
        return Err(Invalid::new(
            Defect::Coordinates,
            format!(
                "{} triangles with {} source faces",
                exact.triangles.len(),
                exact.sources.len()
            ),
            "give every triangle exactly one source face",
            vec![],
        ));
    }
    let points = rounded(&exact.points);
    let refusal = match validate(&points, &exact.triangles, room) {
        Ok(()) => return Ok(Boundary { points, ..exact }),
        Err(refusal) => Invalid::from_validation(refusal),
    };
    // Simplification requires valid coordinates, indices and workspace.
    if matches!(refusal.defect, Defect::Coordinates | Defect::Kernel) {
        return Err(refusal);
    }
    // Shells by first face; a shell's root is its first face.
    let root = embedded::shells(exact.points.len(), &exact.triangles, room)
        .map_err(Invalid::from_validation)?;
    let mut shell = Vec::with_capacity(root.len());
    let mut members: Vec<Vec<usize>> = vec![];
    for (face, &r) in root.iter().enumerate() {
        let k = if r == face {
            members.push(vec![]);
            members.len() - 1
        } else {
            shell[r]
        };
        members[k].push(face);
        shell.push(k);
    }
    drop(root);
    // Each shell rounded, and whether it has been simplified.
    let mut parts: Vec<(Boundary, bool)> = members
        .iter()
        .map(|faces| {
            let mut part = extract(&exact, faces);
            part.points = rounded(&part.points);
            (part, false)
        })
        .collect();
    // The shells to simplify: those rounding breaks by themselves (topology
    // is a shell's own), any the refusal names, and every shell in a
    // crossing among the rest, all crossings found in one pass, so that k
    // separate contacts cost one rebuild rather than k.
    let mut implicated: Vec<bool> = parts
        .iter()
        .map(|(part, _)| {
            if refusal.triangles.is_empty() {
                return Ok(true);
            }
            match topology::check(&part.points, &part.triangles, room)
                .map_err(Invalid::from_validation)
            {
                Ok(()) => Ok(false),
                Err(error) if error.defect == Defect::Kernel => Err(error),
                Err(_) => Ok(true),
            }
        })
        .collect::<Result<_, _>>()?;
    for &t in &refusal.triangles {
        implicated[shell[t]] = true;
    }
    {
        // Dropped before the rebuild: on a large result `rest` is nearly
        // the whole boundary.
        let (rest, part) = concat(&parts, |k| !implicated[k]);
        crossing_parts(&rest, &part, room, &mut implicated)?;
    }
    loop {
        for k in (0..parts.len()).filter(|&k| implicated[k]) {
            let mut simplified =
                unsafe { simplify(&extract(&exact, &members[k])) }.map_err(Invalid::kernel)?;
            simplified.points = rounded(&simplified.points);
            parts[k] = (simplified, true);
        }
        let (whole, part) = concat(&parts, |_| true);
        let Err(refusal) = validate(&whole.points, &whole.triangles, room) else {
            return Ok(whole);
        };
        let mut refusal = Invalid::from_validation(refusal);
        if refusal.defect == Defect::Kernel {
            return Err(refusal);
        }
        implicated.fill(false);
        // A simplified shell does not change again, so a defect only on
        // simplified shells is final; otherwise simplification moves points
        // by up to a step, which can make a shell not yet simplified touch
        // one that was.
        let fixed = |t: &usize| parts[part[*t]].1;
        if refusal.triangles.is_empty() || !refusal.triangles.iter().all(fixed) {
            if refusal.defect == Defect::Crossing {
                crossing_parts(&whole, &part, room, &mut implicated)?;
            }
            for &t in &refusal.triangles {
                implicated[part[t]] = true;
            }
            for (flag, (_, simplified)) in implicated.iter_mut().zip(&parts) {
                *flag &= !simplified;
            }
        }
        if !implicated.contains(&true) {
            refusal.sources = refusal.triangles.iter().map(|&t| whole.sources[t]).collect();
            return Err(remaining(&exact, refusal, room));
        }
    }
}

/// Flag the part of each triangle of `whole` in a crossing.
fn crossing_parts(
    whole: &Boundary,
    part: &[usize],
    room: &vork_limits::host::Budget,
    flags: &mut [bool],
) -> Result<(), Invalid> {
    #[cfg(test)]
    CROSSING_SCANS.with(|count| count.set(count.get() + 1));
    embedded::crossings(&whole.points, &whole.triangles, room, |i, j| {
        flags[part[i]] = true;
        flags[part[j]] = true;
    })
    .map_err(Invalid::from_validation)
}

/// A defect left after simplification: the result's own contact if the
/// exact boundary crosses or pinches too, otherwise a feature finer than
/// f32.
fn remaining(exact: &Boundary, mut refusal: Invalid, room: &vork_limits::host::Budget) -> Invalid {
    match validate(&exact.points, &exact.triangles, room).map_err(Invalid::from_validation) {
        Err(error) if error.defect == Defect::Kernel => error,
        Err(contact) if matches!(contact.defect, Defect::Crossing | Defect::Pinched) => Invalid {
            defect: Defect::Contact,
            sources: contact.triangles.iter().map(|&t| exact.sources[t]).collect(),
            ..contact
        },
        _ => {
            refusal.what = format!("at packed f32 precision: {}", refusal.what);
            refusal
        }
    }
}

fn rounded(points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    points.iter().map(|p| p.map(|x| (x as f32) as f64)).collect()
}

/// The given faces of a boundary with only the points they use.
fn extract(boundary: &Boundary, faces: &[usize]) -> Boundary {
    let mut index = std::collections::HashMap::new();
    let mut points = vec![];
    let triangles = faces
        .iter()
        .map(|&f| {
            boundary.triangles[f].map(|v| {
                *index.entry(v).or_insert_with(|| {
                    points.push(boundary.points[v as usize]);
                    points.len() as u64 - 1
                })
            })
        })
        .collect();
    Boundary {
        points,
        triangles,
        sources: faces.iter().map(|&f| boundary.sources[f]).collect(),
    }
}

/// The kept parts as one boundary, and the part of each of its triangles.
fn concat(parts: &[(Boundary, bool)], keep: impl Fn(usize) -> bool) -> (Boundary, Vec<usize>) {
    let mut whole = Boundary {
        points: vec![],
        triangles: vec![],
        sources: vec![],
    };
    let mut part = vec![];
    for (k, (p, _)) in parts.iter().enumerate().filter(|&(k, _)| keep(k)) {
        let offset = whole.points.len() as u64;
        whole.points.extend(&p.points);
        whole.triangles.extend(p.triangles.iter().map(|t| t.map(|v| v + offset)));
        whole.sources.extend(&p.sources);
        part.extend(std::iter::repeat_n(k, p.triangles.len()));
    }
    (whole, part)
}

/// Simplify a boundary at the resolution of f32 coordinates at its extent;
/// each output triangle keeps the source of the triangle it came from.
unsafe fn simplify(exact: &Boundary) -> Result<Boundary, String> {
    extern "C" {
        fn vork_pack(mesh: Handle, solid: *mut Handle) -> i32;
    }
    unsafe {
        let mesh = Mesh(manifold_meshgl64(
            manifold_alloc_meshgl64(),
            exact.points.as_ptr().cast(),
            exact.points.len(),
            3,
            exact.triangles.as_ptr().cast(),
            exact.triangles.len(),
        ));
        vork_manifold_tag_faces(mesh.0);
        let mut handle = std::ptr::null_mut();
        match vork_pack(mesh.0, &mut handle) {
            0 => {}
            1 => return Err("native packing allocation failed".into()),
            _ => return Err("native packing failed".into()),
        }
        let solid = Solid(handle, None).checked()?;
        read(solid.0, Some(&exact.sources))
    }
}

/// Read a solid's mesh. With `relabel`, the solid was imported from an
/// earlier boundary with one face per triangle, and each face ID indexes the
/// source of that triangle.
unsafe fn read(solid: Handle, relabel: Option<&[SourceFace]>) -> Result<Boundary, String> {
    unsafe {
        let mesh = Mesh(manifold_get_meshgl64(manifold_alloc_meshgl64(), solid));
        let m = mesh.0;
        let nv = manifold_meshgl64_num_vert(m);
        let nt = manifold_meshgl64_num_tri(m);
        let nr = manifold_meshgl64_run_original_id_length(m);
        if nt == 0 && nv == 0 {
            return Ok(Boundary {
                points: vec![],
                triangles: vec![],
                sources: vec![],
            });
        }
        if nv.checked_mul(3) != Some(manifold_meshgl64_vert_properties_length(m))
            || nt.checked_mul(3) != Some(manifold_meshgl64_tri_length(m))
            || nt != manifold_meshgl64_face_id_length(m)
            || nr.checked_add(1) != Some(manifold_meshgl64_run_index_length(m))
        {
            return Err("Manifold returned inconsistent boundary channel lengths".into());
        }
        let mut points = buffer::<[f64; 3]>(nv)?;
        let mut triangles = buffer::<[u64; 3]>(nt)?;
        let mut faces = buffer::<u64>(nt)?;
        let mut originals = buffer::<u32>(nr)?;
        let mut offsets = buffer::<u64>(nr + 1)?;
        manifold_meshgl64_vert_properties(points.as_mut_ptr().cast(), m);
        manifold_meshgl64_tri_verts(triangles.as_mut_ptr().cast(), m);
        manifold_meshgl64_face_id(faces.as_mut_ptr().cast(), m);
        manifold_meshgl64_run_original_id(originals.as_mut_ptr().cast(), m);
        manifold_meshgl64_run_index(offsets.as_mut_ptr().cast(), m);
        if offsets[0] != 0
            || offsets[nr] != (nt * 3) as u64
            || !offsets.is_sorted()
            || offsets.iter().any(|i| i % 3 != 0)
        {
            return Err("Manifold returned invalid source face ranges".into());
        }
        let mut sources = Vec::new();
        sources.try_reserve_exact(nt).map_err(|e| e.to_string())?;
        for (i, span) in offsets.windows(2).enumerate() {
            let backside = manifold_meshgl64_backside(m, i) != 0;
            for &triangle in &faces[span[0] as usize / 3..span[1] as usize / 3] {
                sources.push(match relabel {
                    None => SourceFace {
                        original: originals[i],
                        triangle,
                        backside,
                    },
                    Some(earlier) => *earlier
                        .get(triangle as usize)
                        .ok_or("Manifold returned an unknown repacked face")?,
                });
            }
        }
        Ok(Boundary {
            points,
            triangles,
            sources,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn open_and_degenerate_facets_refuse_before_kernel_import() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        for (triangle, message) in [
            ([0, 1, 2], "close the boundary"),
            ([0, 1, 1], "zero or unrepresentable area"),
        ] {
            let error = Solid::import(&points, &[triangle]).err().unwrap();
            assert!(error.to_string().contains(message), "{error}");
        }
    }
    #[test]
    fn cavity_retains_the_cutters_four_source_faces_with_reversed_orientation() {
        let faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let outer =
            Solid::import(&[[0.; 3], [4., 0., 0.], [0., 4., 0.], [0., 0., 4.]], &faces).unwrap();
        let inner = Solid::import(
            &[[0.5; 3], [1., 0.5, 0.5], [0.5, 1., 0.5], [0.5, 0.5, 1.]],
            &faces,
        )
        .unwrap();
        let cut = Solid::combine(&[outer, inner], Operation::Difference).unwrap();
        let boundary = pack(cut.exact().unwrap()).unwrap();
        topology::check(
            &boundary.points,
            &boundary.triangles,
            &vork_limits::host::Budget::new(usize::MAX),
        )
        .unwrap();
        let cavity: std::collections::BTreeSet<_> = boundary
            .sources
            .iter()
            .filter(|face| face.backside)
            .map(|face| face.triangle)
            .collect();
        assert_eq!(cavity, [0, 1, 2, 3].into_iter().collect());
        assert!((cut.volume() - (64. - 0.125) / 6.).abs() < 1e-12);
    }

    #[test]
    fn a_source_face_per_triangle_or_refused() {
        let tetra = Boundary {
            points: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            sources: vec![],
        };
        let refusal = pack(tetra).err().expect("four triangles, no sources");
        assert_eq!(refusal.defect, Defect::Coordinates);
        assert!(refusal.to_string().contains("4 triangles with 0 source faces"), "{refusal}");
    }

    #[test]
    fn an_index_outside_the_points_is_refused_not_repaired() {
        let source = |triangle| SourceFace {
            original: 0,
            triangle,
            backside: false,
        };
        // The index wraps to 0 if narrowed to 32 bits.
        let tetra = Boundary {
            points: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            triangles: vec![[1 << 32, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            sources: (0..4).map(source).collect(),
        };
        let refusal = pack(tetra).err().expect("an index past the points");
        assert_eq!(refusal.defect, Defect::Coordinates);
        assert!(refusal.to_string().contains("outside the position buffer"), "{refusal}");
    }

    fn cuboid(lo: [f64; 3], hi: [f64; 3]) -> Solid {
        let p: [[f64; 3]; 8] = std::array::from_fn(|i| {
            std::array::from_fn(|k| if i & (1 << k) == 0 { lo[k] } else { hi[k] })
        });
        let mut tris = vec![];
        for axis in 0..3 {
            let u = 1 << ((axis + 1) % 3);
            let v = 1 << ((axis + 2) % 3);
            for top in [false, true] {
                let o = if top { 1 << axis } else { 0 };
                let (a, b) = if top { (u, v) } else { (v, u) };
                tris.extend([[o, o + a, o + a + b], [o, o + a + b, o + b]]);
            }
        }
        Solid::import(&p, &tris).unwrap()
    }

    /// A 1 cm tetrahedron at the origin.
    fn speck() -> Solid {
        Solid::import(
            &[[0.; 3], [0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 0.01]],
            &[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        )
        .unwrap()
    }

    /// The far end of a solid reaching x = 2^20, where one f32 step is
    /// 0.125 m: a second box offset 1 cm along x leaves edges that rounding
    /// collapses.
    const FAR: f64 = (1u64 << 20) as f64;
    fn offset_box() -> Solid {
        cuboid([FAR + 0.01, 1., 1.], [FAR + 4.01, 5., 5.])
    }

    /// Pack a solid whose far end needs repair; the number and signed
    /// volume of its triangles within 1 m of the origin, whose corners
    /// must be the speck's, rounded.
    fn speck_after_packing(solid: &Solid) -> (usize, f64) {
        let exact = solid.exact().unwrap();
        let rounded: Vec<_> = exact.points.iter().map(|p| p.map(|x| x as f32 as f64)).collect();
        let room = vork_limits::host::Budget::new(usize::MAX);
        assert!(validate(&rounded, &exact.triangles, &room).is_err(), "the far end needs repair");
        let packed = pack(exact).unwrap();
        let near: Vec<_> = packed
            .triangles
            .iter()
            .map(|t| t.map(|v| packed.points[v as usize]))
            .filter(|t| t.iter().flatten().all(|x| x.abs() < 1.))
            .collect();
        let volume = near
            .iter()
            .map(|[a, b, c]| {
                a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum::<f64>()
            / 6.;
        assert!(near.iter().flatten().flatten().all(|&x| x == 0. || x == 0.01f32 as f64));
        (near.len(), volume)
    }

    /// A shell is simplified at the resolution f32 has at its own extent,
    /// and only if its rounding is invalid: a small separate solid beside a
    /// distant repaired one keeps its rounded triangles, and so does a
    /// small cavity in a solid reaching the far end.
    #[test]
    fn a_small_shell_is_not_simplified_at_a_distant_ones_spacing() {
        let far = cuboid([FAR, 0., 0.], [FAR + 4., 4., 4.]);
        let union = Solid::combine(&[far, offset_box(), speck()], Operation::Union).unwrap();
        let (faces, volume) = speck_after_packing(&union);
        assert_eq!(faces, 4);
        assert!((volume - 1e-6 / 6.).abs() < 1e-12, "{volume}");

        let long = cuboid([-1., -1., -1.], [FAR + 4., 4., 4.]);
        let reach = Solid::combine(&[long, offset_box()], Operation::Union).unwrap();
        let hollow = Solid::combine(&[reach, speck()], Operation::Difference).unwrap();
        let (faces, volume) = speck_after_packing(&hollow);
        assert_eq!(faces, 4);
        assert!((volume + 1e-6 / 6.).abs() < 1e-12, "{volume}");
    }

    /// `k` separate pairs. One is a box whose +x face is fanned from a point
    /// 1.1e-7 (under one f32 step at x = 1) outside its corner (1, 0, z + 1);
    /// the other a box 1.25e-7 beyond that face. Each shell rounds validly by
    /// itself, but rounding puts the point on the facing box, so each pair
    /// touches. Simplifying the first collapses the point into its corner,
    /// which clears the contact.
    fn touching_pairs(k: usize) -> Boundary {
        let mut b = Boundary { points: vec![], triangles: vec![], sources: vec![] };
        let mut add = |points: &[[f64; 3]], tris: &[[u64; 3]], original: u32| {
            let o = b.points.len() as u64;
            b.points.extend(points);
            for (i, t) in tris.iter().enumerate() {
                b.triangles.push(t.map(|v| v + o));
                b.sources.push(SourceFace { original, triangle: i as u64, backside: false });
            }
        };
        for i in 0..k {
            let z = 4. * i as f64;
            let corner = |lo: [f64; 3], hi: [f64; 3]| -> [[f64; 3]; 8] {
                std::array::from_fn(|c| std::array::from_fn(|a| if c & (1 << a) == 0 { lo[a] } else { hi[a] }))
            };
            // Box [0,1]x[0,1]x[z,z+1], its +x face (corners 1, 3, 7, 5)
            // fanned from point 8.
            let mut p = corner([0., 0., z], [1., 1., z + 1.]).to_vec();
            p.push([1. + 1.1e-7, 3e-8, z + 1. - 3e-8]);
            let tris = [
                [0, 4, 6], [0, 6, 2], // -x
                [0, 1, 5], [0, 5, 4], // -y
                [2, 6, 7], [2, 7, 3], // +y
                [0, 2, 3], [0, 3, 1], // -z
                [4, 5, 7], [4, 7, 6], // +z
                [1, 3, 8], [3, 7, 8], [7, 5, 8], [5, 1, 8], // +x fan
            ];
            add(&p, &tris, 0);
            let q = corner([1. + 1.25e-7, -1., z - 1.], [2., 2., z + 2.]);
            let tris = [
                [0, 4, 6], [0, 6, 2], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [1, 3, 7], [1, 7, 5],
            ];
            add(&q, &tris, 1);
        }
        b
    }

    /// Shells that touch only after rounding are found in one pass: eight
    /// such pairs cost one rebuild, not eight.
    #[test]
    fn touching_shells_are_repaired_in_one_rebuild() {
        let room = vork_limits::host::Budget::new(usize::MAX);
        let exact = touching_pairs(8);
        validate(&exact.points, &exact.triangles, &room).unwrap();
        let one = touching_pairs(1);
        for faces in [0..14, 14..26] {
            let shell = extract(&one, &faces.collect::<Vec<_>>());
            validate(&rounded(&shell.points), &shell.triangles, &room).unwrap();
        }
        let refusal = validate(&rounded(&one.points), &one.triangles, &room).unwrap_err();
        assert_eq!(refusal.downcast::<Invalid>().unwrap().defect, Defect::Crossing);
        VALIDATIONS.with(|count| count.set(0));
        let packed = pack(exact).unwrap();
        assert_eq!(VALIDATIONS.with(|count| count.get()), 2);
        assert_eq!(packed.triangles.len(), 8 * (12 + 12));
    }

    /// A crossing between shells already simplified is final: two
    /// separate boxes 1e-8 apart (under one f32 step at x = 1) coincide
    /// after rounding, and simplification leaves a box as it is. Beside
    /// eight touching pairs repaired in the same batch, the refusal comes
    /// from the reported pair without a second scan for crossings.
    #[test]
    fn a_crossing_between_simplified_shells_is_refused_at_once() {
        let mut exact = touching_pairs(8);
        let tris: [[u64; 3]; 12] = [
            [0, 4, 6], [0, 6, 2], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
            [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [1, 3, 7], [1, 7, 5],
        ];
        for (original, lo, hi) in [(2, 0., 1.), (3, 1. + 1e-8, 2.)] {
            let o = exact.points.len() as u64;
            exact.points.extend((0..8).map(|c: usize| {
                std::array::from_fn(|a| {
                    let (l, h) = if a == 0 { (lo, hi) } else { (-10., -9.) };
                    if c & (1 << a) == 0 { l } else { h }
                })
            }));
            for (i, t) in tris.iter().enumerate() {
                exact.triangles.push(t.map(|v| v + o));
                exact.sources.push(SourceFace { original, triangle: i as u64, backside: false });
            }
        }
        let room = vork_limits::host::Budget::new(usize::MAX);
        validate(&exact.points, &exact.triangles, &room).unwrap();
        VALIDATIONS.with(|count| count.set(0));
        CROSSING_SCANS.with(|count| count.set(0));
        let Err(refusal) = pack(exact) else { panic!("the boxes coincide at f32") };
        assert_eq!(refusal.defect, Defect::Crossing);
        assert!(refusal.what.starts_with("at packed f32 precision"), "{}", refusal.what);
        assert!(refusal.sources.iter().all(|s| s.original >= 2), "{:?}", refusal.sources);
        // Rounded, rebuilt, and the exact boundary to name the defect.
        assert_eq!(VALIDATIONS.with(|count| count.get()), 3);
        assert_eq!(CROSSING_SCANS.with(|count| count.get()), 1);
    }

    #[test]
    fn oriented_tetrahedron_and_disjoint_union() {
        let tetra = |x| {
            Solid::import(
                &[[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.], [x, 0., 1.]],
                &[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            )
            .unwrap()
        };
        let union = Solid::combine(&[tetra(0.), tetra(2.)], Operation::Union).unwrap();
        // A result valid at packed precision is validated once.
        VALIDATIONS.with(|count| count.set(0));
        let boundary = pack(union.exact().unwrap()).unwrap();
        assert_eq!(VALIDATIONS.with(|count| count.get()), 1);
        assert_eq!(boundary.triangles.len(), 8);
        assert_eq!(boundary.sources.len(), 8);
        let sources: std::collections::BTreeSet<_> = boundary
            .sources
            .iter()
            .map(|s| (s.original, s.triangle))
            .collect();
        assert_eq!(sources.len(), 8);
        assert!(boundary
            .sources
            .iter()
            .all(|s| s.triangle < 4 && !s.backside));
        let empty = Solid::combine(&[tetra(0.), tetra(2.)], Operation::Intersection).unwrap();
        assert!(pack(empty.exact().unwrap()).unwrap().triangles.is_empty());
        assert!((union.volume() - 1. / 3.).abs() < 1e-12);
    }
}
