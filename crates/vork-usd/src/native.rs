//! The library owns all USD handles. Every query copies into a Rust allocation.
use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::{
    ffi::{CStr, CString, c_char, c_void},
    path::Path,
    ptr::{self, NonNull},
    sync::OnceLock,
};

type Resolve = unsafe extern "C" fn(*mut c_void, *const c_char, StrOut, usize) -> usize;
type Handle = *mut c_void;
type StrOut = *mut c_char;
type PrimText = unsafe extern "C" fn(Handle, usize, StrOut, usize) -> usize;
type ItemText = unsafe extern "C" fn(Handle, usize, usize, StrOut, usize) -> usize;
type FieldText = unsafe extern "C" fn(Handle, usize, *const c_char, StrOut, usize) -> usize;
type FieldItem = unsafe extern "C" fn(Handle, usize, *const c_char, usize, StrOut, usize) -> usize;
type Array<T> = unsafe extern "C" fn(Handle, usize, *const c_char, *mut T, usize) -> usize;

/// Composition budget the reader checks from the instance graph before it keeps
/// any instance proxy: prims, and the summed bytes of their paths.
#[repr(C)]
struct Budget {
    prims: u64,
    path_bytes: u64,
}

/// One million composed prims: about 0.5 KB each in the reader and a few KB each
/// once lowered, so an admitted stage stays within a few GB of host memory.
const MAX_COMPOSED_PRIMS: u64 = 1_000_000;
const MAX_COMPOSED_PATH_BYTES: u64 = 256 << 20;

#[repr(C)]
#[derive(Default, Copy, Clone)]
pub struct Units {
    pub meters: f64,
    pub kilograms: f64,
    pub rate: f64,
    pub z_up: i32,
}

macro_rules! api {
    ($($field:ident : $ty:ty),+ $(,)?) => {
        struct Api { _library: Library, $( $field: $ty ),+ }
        impl Api {
            fn load(path: &Path) -> Result<Self> {
                // Symbols below have the C signatures in native/usd/reader.h.
                unsafe {
                    #[cfg(windows)]
                    let loaded = {
                        use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS};
                        WinLibrary::load_with_flags(path, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS).map(Library::from)
                    };
                    #[cfg(not(windows))]
                    let loaded = Library::new(path);
                    let library = loaded
                        .with_context(|| format!("USD reader missing or unloadable at {}. Run vork setup --usd.",path.display()))?;
                    let version = library.get::<unsafe extern "C" fn() -> u32>(b"vork_usd_abi")?();
                    ensure!(version == 8, "USD reader ABI {version} is incompatible. Run vork setup --usd.");
                    Ok(Self { $($field: *library.get(concat!("vork_usd_",stringify!($field)).as_bytes())?),+,
                        _library: library })
                }
            }
        }
    }
}
api! {
    localize_layer: unsafe extern "C" fn(*const c_char,Resolve,*mut c_void,StrOut,usize)->i32,
    open: unsafe extern "C" fn(*const c_char, *const Budget, StrOut, usize) -> Handle,
    close: unsafe extern "C" fn(Handle),
    prim_count: unsafe extern "C" fn(Handle) -> usize,
    units: unsafe extern "C" fn(Handle,*mut Units) -> i32,
    primary_count: unsafe extern "C" fn(Handle) -> usize,
    start_time: unsafe extern "C" fn(Handle) -> f64,
    set_time: unsafe extern "C" fn(Handle,f64),
    time_samples: Array<f64>,
    local_transform: unsafe extern "C" fn(Handle,usize,*mut f64,*mut i32) -> i32,
    prototype_path: PrimText,
    placements: unsafe extern "C" fn(Handle,usize,*mut Placement,usize) -> usize,
    world_transform: unsafe extern "C" fn(Handle,usize,*mut f64) -> i32,
    authored: unsafe extern "C" fn(Handle,usize,*const c_char) -> i32,
    number: unsafe extern "C" fn(Handle,usize,*const c_char,*mut f64) -> i32,
    prim_path: PrimText, prim_type: PrimText, purpose: PrimText, used_layer: PrimText,
    field_type: FieldText, token_item:FieldItem, quat:Array<f32>, schema: ItemText, property: ItemText, token: FieldText, material: FieldText,
    interpolation: FieldText, asset_path: FieldText, asset_anchor: FieldText, target: FieldItem, connection: FieldItem,
    packaged_asset_path: FieldText,
    packaged_asset_bytes: unsafe extern "C" fn(*const c_char, *mut u8, usize) -> usize,
    float_array: Array<f32>, float2_array: Array<f32>, float3_array: Array<f32>, vec3: Array<f32>,
    numeric_components: Array<f64>,
    int_array: Array<i32>, int3_array: Array<i32>, int4_array: Array<i32>,
    skinning: unsafe extern "C" fn(Handle,usize,*mut Skinning) -> i32,
    skinning_skeleton: PrimText, skinning_sub_shape_name: ItemText,
    skinning_joints: unsafe extern "C" fn(Handle,usize,*mut i32,usize) -> usize,
    skinning_influences: unsafe extern "C" fn(Handle,usize,usize,*mut Influence,usize) -> usize,
    skinning_sub_shapes: unsafe extern "C" fn(Handle,usize,*mut SubShape,usize) -> usize,
    skinning_offsets: unsafe extern "C" fn(Handle,usize,usize,i32,*mut f32,usize) -> usize,
    skinning_point_indices: unsafe extern "C" fn(Handle,usize,usize,*mut i32,usize) -> usize,
    skinning_weights: unsafe extern "C" fn(Handle,usize,i32,*mut f32,usize) -> usize,
    skeleton_parents: unsafe extern "C" fn(Handle,usize,*mut i32,usize) -> usize,
    skeleton_transforms: unsafe extern "C" fn(Handle,usize,i32,*mut f64,usize) -> usize,
    skeleton_times: unsafe extern "C" fn(Handle,usize,i32,*mut f64,usize) -> usize,
}

pub fn validate_reader(path: &Path) -> Result<()> {
    Api::load(path).map(drop)
}

pub struct Stage {
    api: &'static Api,
    handle: NonNull<c_void>,
}
impl Drop for Stage {
    fn drop(&mut self) {
        unsafe {
            (self.api.close)(self.handle.as_ptr());
        }
    }
}

fn string(f: impl Fn(StrOut, usize) -> usize) -> Option<String> {
    let length = f(ptr::null_mut(), 0);
    if length == 0 {
        return None;
    }
    let mut storage = vec![0u8; length];
    if f(storage.as_mut_ptr().cast(), length) != length {
        return None;
    }
    CStr::from_bytes_with_nul(&storage)
        .ok()?
        .to_str()
        .ok()
        .map(str::to_owned)
}
macro_rules! text_methods {
    ($($name:ident ( $($param:ident : $ty:ty),* ) => ($($arg:expr),*) );+ $(;)?) => {
        $(pub fn $name(&self, $($param : $ty),*) -> Option<String> {
            string(|out,n| unsafe { (self.api.$name)(self.handle.as_ptr(),$($arg,)*out,n) })
        })+
    }
}
#[repr(C)]
#[derive(Default, Clone)]
pub struct Placement {
    pub matrix: [f64; 16],
    pub id: i64,
    pub prototype: i32,
    pub visible: i32,
}

/// A prim's UsdSkel binding as OpenUSD resolves it.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Skinning {
    pub geom_bind: [f64; 16],
    /// Influences per point; zero for a prim with blend shapes only.
    pub influences: i32,
    /// Size of the prim's joint index space.
    pub joints: i32,
    pub sub_shapes: i32,
    /// 0 linear blend, 1 dual quaternion, -1 another method.
    pub method: i32,
    pub varying: i32,
}

/// Why OpenUSD leaves a prim with skinning properties undeformed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unbound {
    OutsideSkelRoot,
    NoSkeleton,
    InvalidSkeleton,
    InvalidInfluences,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Influence {
    pub joint: i32,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubShapeKind {
    /// The shape at zero weight: no offsets.
    Null,
    Primary,
    Inbetween,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct SubShape {
    pub shape: u32,
    kind: i32,
    /// The target weight at which this sub-shape applies in full.
    pub weight: f32,
}

impl SubShape {
    pub fn kind(&self) -> SubShapeKind {
        match self.kind {
            1 => SubShapeKind::Primary,
            2 => SubShapeKind::Inbetween,
            _ => SubShapeKind::Null,
        }
    }
}

/// UsdSkel queries answer every failure with `usize::MAX`, and the importer
/// names an absent skel array where it uses it. A buffer that cannot be
/// reserved or copied is named the same way rather than failing the stage.
fn skel_array<T: Default + Clone>(query: impl Fn(*mut T, usize) -> usize) -> Option<Vec<T>> {
    read_array(query).ok().flatten()
}

fn read_array<T: Default + Clone>(query: impl Fn(*mut T, usize) -> usize) -> Result<Option<Vec<T>>> {
    let count = query(ptr::null_mut(), 0);
    if count == usize::MAX {
        return Ok(None);
    }
    ensure!(count != usize::MAX - 1, "native USD array query failed");
    let mut values = Vec::new();
    values.try_reserve_exact(count).context("reserve USD array buffer")?;
    values.resize(count, T::default());
    if count != 0 {
        ensure!(query(values.as_mut_ptr(), count) == count, "could not copy USD array of {count} elements");
    }
    Ok(Some(values))
}

#[cfg(test)]
mod tests {
    use super::read_array;

    #[test]
    fn array_read_distinguishes_missing_empty_and_failed() {
        assert_eq!(read_array::<f32>(|_, _| usize::MAX).unwrap(), None);
        assert_eq!(
            read_array::<i32>(|out, _| {
                assert!(out.is_null());
                0
            }).unwrap(),
            Some(vec![])
        );
        let native = read_array::<f32>(|_, _| usize::MAX - 1).unwrap_err();
        assert!(native.to_string().contains("native USD array query failed"));
        let reserve = read_array::<i32>(|out, _| {
            assert!(out.is_null());
            isize::MAX as usize
        }).unwrap_err();
        assert!(reserve.to_string().contains("reserve USD array buffer"));
        let copy = read_array::<i32>(|out, _| if out.is_null() { 2 } else { 1 }).unwrap_err();
        assert!(copy.to_string().contains("could not copy USD array of 2 elements"));
    }
}

macro_rules! arrays {
    ($($name:ident: $ty:ty),+) => {
        // Array failures can be cached with prototype data. Attach the
        // composed prim path where the failure is reported.
        $(pub fn $name(&self, i:usize, field:&CStr) -> Result<Option<Vec<$ty>>> {
            read_array(|out,n| unsafe { (self.api.$name)(self.handle.as_ptr(),i,field.as_ptr(),out,n) })
                .with_context(|| format!("read USD field {}", field.to_string_lossy()))
        })+
    }
}
impl Stage {
    fn api() -> Result<&'static Api> {
        static API: OnceLock<Api> = OnceLock::new();
        if API.get().is_none() {
            let path = super::library_path()?;
            // Import never downloads; installing the reader is setup's job.
            ensure!(
                path.is_file(),
                "USD reader is not installed for vork {} (expected {}). Install it with `vork setup --usd`.",
                env!("CARGO_PKG_VERSION"),
                path.display()
            );
            let _ = API.set(Api::load(&path)?);
        }
        Ok(API.get().unwrap())
    }
    pub fn open(path: &Path) -> Result<Self> {
        let api = Self::api()?;
        let filename = CString::new(path.to_str().context("USD filename must be UTF-8")?)?;
        let budget = Budget {
            prims: MAX_COMPOSED_PRIMS,
            path_bytes: MAX_COMPOSED_PATH_BYTES,
        };
        let mut error = [0u8; 512];
        let handle = unsafe {
            (api.open)(
                filename.as_ptr(),
                &budget,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        let Some(handle) = NonNull::new(handle) else {
            // The reader names the limit and the remedy; decode lossily so a cut
            // message still reports why.
            let reason = CStr::from_bytes_until_nul(&error)
                .map(|text| text.to_string_lossy())
                .unwrap_or_default();
            ensure!(
                reason.is_empty(),
                "the USD stage is too large to import: {reason}."
            );
            anyhow::bail!("OpenUSD could not compose {}", path.display());
        };
        Ok(Self { api, handle })
    }
    pub fn len(&self) -> usize {
        unsafe { (self.api.prim_count)(self.handle.as_ptr()) }
    }
    pub fn units(&self) -> Result<Units> {
        let mut units = Units::default();
        ensure!(
            unsafe { (self.api.units)(self.handle.as_ptr(), &mut units) } != 0,
            "missing USD stage metrics"
        );
        ensure!(
            [units.meters, units.kilograms]
                .into_iter()
                .all(|v| v.is_finite() && v > 0.),
            "invalid USD stage metrics"
        );
        ensure!(
            units.rate.is_finite() && units.rate > 0.,
            "effective USD timeCodesPerSecond must be finite and greater than zero (got {})",
            units.rate
        );
        Ok(units)
    }
    pub fn primary_count(&self) -> usize {
        unsafe { (self.api.primary_count)(self.handle.as_ptr()) }
    }
    pub fn start_time(&self) -> f64 {
        unsafe { (self.api.start_time)(self.handle.as_ptr()) }
    }
    pub fn set_time(&self, time: f64) {
        unsafe { (self.api.set_time)(self.handle.as_ptr(), time) }
    }
    pub fn time_samples(&self, i: usize, field: Option<&CStr>) -> Result<Vec<f64>> {
        let field = field.map_or(ptr::null(), CStr::as_ptr);
        read_array(|out, n| unsafe {
            (self.api.time_samples)(self.handle.as_ptr(), i, field, out, n)
        })
        .and_then(|values| values.context("native USD time sample query failed"))
        .context("read composed USD time samples")
    }
    pub fn local(&self, i: usize) -> Result<(glam::DMat4, bool)> {
        let mut values = [0.; 16];
        let mut reset = 0;
        ensure!(
            unsafe {
                (self.api.local_transform)(self.handle.as_ptr(), i, values.as_mut_ptr(), &mut reset)
            } != 0,
            "invalid local USD transform"
        );
        Ok((glam::DMat4::from_cols_array(&values), reset != 0))
    }
    pub fn placement_count(&self, i: usize) -> Result<usize> {
        let count = unsafe { (self.api.placements)(self.handle.as_ptr(), i, ptr::null_mut(), 0) };
        ensure!(count != usize::MAX, "read USD point instance indices");
        Ok(count)
    }
    pub fn placements(&self, i: usize) -> Result<Vec<Placement>> {
        read_array(|out, n| unsafe { (self.api.placements)(self.handle.as_ptr(), i, out, n) })
            .and_then(|values| values.context("native USD placement query failed"))
            .context("evaluate USD point instances")
    }
    pub fn world(&self, i: usize) -> Result<glam::DMat4> {
        let mut values = [0.; 16];
        ensure!(
            unsafe { (self.api.world_transform)(self.handle.as_ptr(), i, values.as_mut_ptr()) }
                != 0,
            "invalid USD transform"
        );
        Ok(glam::DMat4::from_cols_array(&values))
    }
    pub fn authored(&self, i: usize, key: &CStr) -> bool {
        unsafe { (self.api.authored)(self.handle.as_ptr(), i, key.as_ptr()) != 0 }
    }
    pub fn number(&self, i: usize, key: &CStr) -> Option<f64> {
        let mut v = 0.;
        (unsafe { (self.api.number)(self.handle.as_ptr(), i, key.as_ptr(), &mut v) } != 0)
            .then_some(v)
    }
    text_methods! {
        prim_path(i:usize)=>(i); prototype_path(i:usize)=>(i); prim_type(i:usize)=>(i); purpose(i:usize)=>(i);
        used_layer(i:usize)=>(i); schema(i:usize,j:usize)=>(i,j); property(i:usize,j:usize)=>(i,j);
        field_type(i:usize,k:&CStr)=>(i,k.as_ptr()); token_item(i:usize,k:&CStr,j:usize)=>(i,k.as_ptr(),j);
        token(i:usize,k:&CStr)=>(i,k.as_ptr()); material(i:usize,k:&CStr)=>(i,k.as_ptr());
        interpolation(i:usize,k:&CStr)=>(i,k.as_ptr()); asset_path(i:usize,k:&CStr)=>(i,k.as_ptr()); asset_anchor(i:usize,k:&CStr)=>(i,k.as_ptr());
        packaged_asset_path(i:usize,k:&CStr)=>(i,k.as_ptr());
        target(i:usize,k:&CStr,j:usize)=>(i,k.as_ptr(),j); connection(i:usize,k:&CStr,j:usize)=>(i,k.as_ptr(),j)
    }
    /// The prim's skinning binding: `Ok(None)` without skinning properties.
    pub fn skinning(&self, i: usize) -> Result<Option<Skinning>, Unbound> {
        let mut skinning = Skinning::default();
        match unsafe { (self.api.skinning)(self.handle.as_ptr(), i, &mut skinning) } {
            1 => Ok(Some(skinning)),
            -1 => Err(Unbound::OutsideSkelRoot),
            -2 => Err(Unbound::NoSkeleton),
            -3 => Err(Unbound::InvalidSkeleton),
            -4 => Err(Unbound::InvalidInfluences),
            _ => Ok(None),
        }
    }
    pub fn skinning_skeleton(&self, i: usize) -> Option<String> {
        string(|out, n| unsafe { (self.api.skinning_skeleton)(self.handle.as_ptr(), i, out, n) })
    }
    pub fn skinning_sub_shape_name(&self, i: usize, sub_shape: usize) -> Option<String> {
        string(|out, n| unsafe {
            (self.api.skinning_sub_shape_name)(self.handle.as_ptr(), i, sub_shape, out, n)
        })
    }
    /// The skeleton joint of each of the prim's joint indices.
    pub fn skinning_joints(&self, i: usize) -> Option<Vec<i32>> {
        skel_array(|out, n| unsafe { (self.api.skinning_joints)(self.handle.as_ptr(), i, out, n) })
    }
    pub fn skinning_influences(&self, i: usize, points: usize) -> Option<Vec<Influence>> {
        skel_array(|out, n| unsafe {
            (self.api.skinning_influences)(self.handle.as_ptr(), i, points, out, n)
        })
    }
    pub fn skinning_sub_shapes(&self, i: usize) -> Result<Vec<SubShape>> {
        read_array(|out, n| unsafe { (self.api.skinning_sub_shapes)(self.handle.as_ptr(), i, out, n) })?
            .context("native USD sub-shape query failed")
    }
    /// Point (`normals` false) or normal offsets of one sub-shape, as triples.
    pub fn skinning_offsets(&self, i: usize, sub_shape: usize, normals: bool) -> Option<Vec<f32>> {
        skel_array(|out, n| unsafe {
            (self.api.skinning_offsets)(self.handle.as_ptr(), i, sub_shape, i32::from(normals), out, n)
        })
    }
    pub fn skinning_point_indices(&self, i: usize, shape: usize) -> Option<Vec<i32>> {
        skel_array(|out, n| unsafe {
            (self.api.skinning_point_indices)(self.handle.as_ptr(), i, shape, out, n)
        })
    }
    /// Animated weights per blend shape, or per sub-shape (`sub_shapes`).
    pub fn skinning_weights(&self, i: usize, sub_shapes: bool) -> Option<Vec<f32>> {
        skel_array(|out, n| unsafe {
            (self.api.skinning_weights)(self.handle.as_ptr(), i, i32::from(sub_shapes), out, n)
        })
    }
    pub fn skeleton_parents(&self, i: usize) -> Option<Vec<i32>> {
        skel_array(|out, n| unsafe { (self.api.skeleton_parents)(self.handle.as_ptr(), i, out, n) })
    }
    /// Bind transforms in skeleton space, or (`local`) joint-local transforms
    /// at the evaluation time.
    pub fn skeleton_transforms(&self, i: usize, local: bool) -> Option<Vec<glam::DMat4>> {
        let values = skel_array(|out, n| unsafe {
            (self.api.skeleton_transforms)(self.handle.as_ptr(), i, i32::from(local), out, n)
        })?;
        (values.len() % 16 == 0).then(|| {
            values
                .chunks_exact(16)
                .map(|m| glam::DMat4::from_cols_slice(m))
                .collect()
        })
    }
    /// Time samples of joint transforms, or (`weights`) of blend shape weights.
    /// A skeleton without animation returns an empty array.
    pub fn skeleton_times(&self, i: usize, weights: bool) -> Result<Vec<f64>> {
        read_array(|out, n| unsafe {
            (self.api.skeleton_times)(self.handle.as_ptr(), i, i32::from(weights), out, n)
        })?
        .context("native USD skeleton time query failed")
    }

    pub fn read_packaged_asset(&self, path: &str) -> Result<Vec<u8>> {
        let path = CString::new(path)?;
        read_array(|out, n| unsafe { (self.api.packaged_asset_bytes)(path.as_ptr(), out, n) })?
            .context("could not open USD package member")
    }

    arrays! {numeric_components:f64,quat:f32,float_array:f32,float2_array:f32,float3_array:f32,vec3:f32,int_array:i32,int3_array:i32,int4_array:i32}
}

pub fn localize(
    path: &Path,
    source: &Path,
    mut resolve: impl FnMut(&str) -> Result<String>,
) -> Result<()> {
    type Callback<'a> = &'a mut dyn FnMut(&str) -> Result<String>;
    struct Context<'a> {
        resolve: Callback<'a>,
        error: Option<anyhow::Error>,
    }
    unsafe extern "C" fn callback(
        raw: *mut c_void,
        key: *const c_char,
        out: StrOut,
        capacity: usize,
    ) -> usize {
        let context = unsafe { &mut *raw.cast::<Context<'_>>() };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<usize> {
            let name = unsafe { CStr::from_ptr(key) }.to_str()?;
            let mapped = CString::new((context.resolve)(name)?)?;
            let bytes = mapped.as_bytes_with_nul();
            if !out.is_null() && capacity >= bytes.len() {
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast(), bytes.len());
                }
            }
            Ok(bytes.len())
        }));
        match result {
            Ok(Ok(n)) => n,
            other => {
                context.error = Some(match other {
                    Ok(Err(e)) => e,
                    _ => anyhow::anyhow!("USD layer resolver failed"),
                });
                0
            }
        }
    }
    let mut context = Context {
        resolve: &mut resolve,
        error: None,
    };
    let copy = path.to_str().context("USD file path must be UTF-8")?;
    let filename = CString::new(copy)?;
    let mut diagnostic = [0u8; 1024];
    let result = unsafe {
        (Stage::api()?.localize_layer)(
            filename.as_ptr(),
            callback,
            (&mut context as *mut Context<'_>).cast(),
            diagnostic.as_mut_ptr().cast(),
            diagnostic.len(),
        )
    };
    if let Some(error) = context.error {
        return Err(error);
    }
    if result == 0 {
        if let Ok(reason) = CStr::from_bytes_until_nul(&diagnostic) && !reason.is_empty() {
            let reason = reason.to_string_lossy().replace(copy, &source.to_string_lossy());
            #[cfg(windows)]
            let reason = reason.replace(&copy.replace('\\', "/"), &source.to_string_lossy());
            anyhow::bail!("OpenUSD refused the layer: {reason}");
        }
        anyhow::bail!("OpenUSD could not localize the layer");
    }
    Ok(())
}
