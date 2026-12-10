# moda-color provenance

Ported from Moda's `moda-color` crate (the deterministic colour tables moda-engine's adjustments use).



`src/` is copied unchanged.

Changes:

- `Cargo.toml`: `edition = "2021"` written out; no `rust-version`; `license.workspace = true`; `publish = false`.
- `src/css.rs`: added the shared forgiving CSS color parser used by `moda-text` and `moda-scene`.
