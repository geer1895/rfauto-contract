# Offline WebAssembly Health-Check Demo (`rfauto-contract v2.0.0`)

- Zero external CDN URLs, zero Pyodide, works offline via `file://` or static HTTP.
- GitHub Pages is NOT enabled by default (local offline preview only).
- Artifacts: `rfcontract_core.wasm` (646 bytes), `index.html` (10063 bytes).
- Rebuild deterministically: `python scripts/build_offline_wasm_demo.py`
- Verify artifacts & size budget (< 3 MB): `python scripts/build_offline_wasm_demo.py --check`
- Run Node.js numerical parity test: `node --test tests/js/test_offline_wasm_demo.mjs`
