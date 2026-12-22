# Zero-CDN Offline Browser Demo (`.s2p` Inspector)

> **Status: Staged locally; GitHub Pages NOT enabled.**
> 本演示页面目前仅在本地仓库预置（`docs/web-demo/index.html`），尚未启用 GitHub Pages。

## What It Does
Open `index.html` directly in any modern browser — no server, no Python install, and **zero external network/CDN requests**:

- Drag & drop (or pick) any Touchstone 1.0 `.s2p` file (`RI`, `MA`, `DB`; `Hz`, `kHz`, `MHz`, `GHz`), or click **Load Demo** to inspect a built-in 3.5 GHz bandpass filter.
- Parses everything strictly in browser memory (files never leave your machine).
- Computes exact 2×2 SVD passivity (`max σ_max`), reciprocity (`max |S21 - S12|`), max `S11`, and min/max `S21`.
- Renders interactive SVG Bode magnitude (`S11` / `S21`) and Smith chart (`S11` with `VSWR = 2` circle) with live hover readout.
- Supports **Bench Dark / Lab Paper** themes and **ZH / EN** bilingual switching.
