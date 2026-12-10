# Checked Slang imports

An authored material passes through dependency discovery, effect analysis and
wrapper compilation. The checked route introduced in #2921 reuses Slang's
already type-checked imports across material roots inside one compiler worker.
It keeps the pinned compiler and its ordinary compile request available for
every pass that needs it. Serializing imports was tested separately and lost
source locations in the pinned compiler, including locations in no-codegen
diagnostics.

## Selection and lifetime

`CheckedImport` in `filesystem.rs` describes the Rust opt-in. Token identity
opts in when root normalization is enabled and the supplied source has neither
`__FILE` nor `__BASE_FILE`. Stage discovery and reflection (`CheckedImport::Probe`,
mode `@probe`) opts in under the same supplied-only receipt and default
precision rules and shares the retained `identity` session so parsed
`vork.slang` / `std.*` / `blender.*` modules stay warm across `prepare_program`
and `reflect_program` without running `-dump-ast` or WGSL codegen. Optimized
(`-O2`) paint and composite wrapper compiles also opt into `CheckedImport::Wrapper`,
keying the retained `wrapper` session on its command-line options. If `vork_inputs`
contains a scalar integer or non-vector/matrix/struct/array field (potential
`enum` input), `@probe` declines and falls back to the ordinary request so AST
enum reflection recovers exact `InputEnum` metadata. The effects probe and the
final wrapper use separate retained sessions because their renderer ABI modules
differ. Idle companion workers are returned to a bounded process-wide pool on
thread exit so consecutive scoped thread pools reuse warmed sessions.

The staged path engine sends a native material module name for single-material
code capture (`path_material.slang`, `CheckedImport::Native`) and an engine mode
for the path ray-generation request. Single-material `path_material.slang` units
(entry `path_material`) reuse the retained `native` session across distinct
material modules in a scene, and per-material raster evaluation units rooted at
`camera_program_eval_unit.slang` (entry `camera_program_eval`) and
`hit_program_eval_unit.slang` (entry `hit_program_eval`) use dedicated
`cameraEval` and `hitEval` session slots so shared engine/library imports stay
parsed across distinct `program_<tag>` modules while tracking loaded dynamic
module names to reset on any reuse. Requests rooted at `path_raygen.slang` fall
back because their basename differs from the checked roots.

`checked_import_rules` in `checked_imports.hpp` names the worker-side rules.
The first input's basename must be `program.slang`. A checked codegen request
must provide an output and dependency destination and uses `vork_entry`.
Token identity requires the dependency destination and discards the AST and
no-codegen flags, since the checked session only loads the module for this
pass. The checked route consumes the request-level entry, stage and notes flags
and translates workspace include paths. Other options reach the Slang session
parser. The virtual root and unique module names are private. Source that
mentions those private spellings, imports that reach outside the virtual root,
and unresolved entry points or compiler diagnostics cause fallback to the
ordinary request. Rust also reruns codegen through the ordinary request when
the proof's receipt fails coverage against the expected identity.

A retained session checks its recorded file reads, canonical names and type
probes, including failed searches, before reuse. Changed observations or
options create a new session. Session freshness checks use a non-recording peek
so unrelated modules loaded by prior roots in the same session do not leak into
a later root's observations or fail `verify_proof`. Slang retains loaded
modules until session destruction, so the 129th root starts a fresh checked
session. A checked attempt that declines clears that session and hands the
original command to the ordinary worker. This fallback also applies to the
first root after a rollover.

## Parity contract

For supported requests, the two paths must agree on shader bytes and dependency
paths. Production checked codegen uses WGSL. The parity fixtures also exercise
SPIR-V and Metal in the worker. The Metal fixture uses the renderer's
`-line-directive-mode none` setting because default Metal source line
directives can carry the worker's synthetic root filename.
Warnings and errors are produced by the ordinary request, with their original
files, line and column numbers, source excerpts and candidate notes. Compare
file bytes, canonical identities and failed search probes at the filesystem
boundary, and compare the resulting dependency receipts. Checked codegen loads the generated root
from bytes and omits its file-type and canonical-name probes. Token identity
performs both probes, and dependency receipts already exclude the generated
workspace. The virtual path and module spellings must never leak to authored
diagnostics or dependency identity. Windows drive paths and mixed separators must resolve to the same
files and receipts through both paths.

The CPU-only parity tests run against the pinned compiler. Their worker
protocol reports whether a request used a fresh checked session, reused one,
or completed through the ordinary request. This keeps success cases from
passing solely through fallback.

## Removal

The rebuild's per-material compilation may eliminate the repeated front-end
work. Measure the full material compile sequence before deleting this route.
When the replacement preserves the code, diagnostic and receipt contracts,
remove the checked Rust opt-in, worker selection and retained sessions
together. Keep the ordinary worker and its filesystem receipt machinery for
the remaining compiler requests, and carry the parity fixtures over to the
replacement boundary.
