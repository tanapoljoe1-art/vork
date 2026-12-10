# JSON standard library

Unstable, internal Rust crate; everything in it is free to change.

`vork std FUNCTION 'JSON'` writes one JSON value to stdout; `-` reads the argument from stdin.
The CLI and scene loader depend on this crate. Geometry definitions use
`{"std":"SHAPE",...options}` inline or in the geometry table; the loader reuses the
CLI evaluator. This crate does not depend on the scene or renderer crates.

All `std/*` geometry builders (`box`, `sphere`, `cylinder`, `cone`, `torus`, `capsule`,
`rounded_box`, `grid`, `revolve`, `text`, `extrude`, `sweep`) are implemented natively in Rust
in this crate. `node packages/ts/generate-std.mjs` generates the builder help signatures from
`packages/ts/src/lib/*.ts`. `npm run check:generated --prefix packages/ts` checks generated
artifact freshness; `cargo test -p vork-std` also checks all committed generated artifacts. It
requires Node, `npm ci --prefix packages/ts`, Python 3 and `cargo fetch --locked` for
all-platform licence sources.

`text` uses Moda's text engine (`crates/moda-text`) to lay out the supplied TrueType/OpenType
font's text and obtain glyph outlines, which it tessellates with MIT/Apache-2.0 Lyon. It emits
ordinary buffer/geometry fragments, with counters, kerning, multiline alignment,
extrusion and rounded bevels.
The Node SDK builders (`box`, `sphere`, `text`, `extrude`, `sweep`, etc.) call the installed
`vork std` loader; set `VORK_BIN` to select the executable. No additional font runtime is needed.


The Python package in `packages/python` uses `vork std` through a thin wrapper;
its input TypedDicts are generated from the Rust-emitted JSON Schema by
`packages/python/generate.py`, invoked by the existing schema generation checks.
