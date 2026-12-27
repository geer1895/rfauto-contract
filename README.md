<p align="center">
  <strong><a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></strong>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-light.svg" />
    <img alt="RFAuto Ecosystem Architecture" src="assets/rfauto-ecosystem-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-contract (<code>rf-contract</code>)</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-059669?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-S--Param%20Checker-059669?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-059669?style=flat-square" />
  <img alt="Zero-Solver · Zero-LLM" src="https://img.shields.io/badge/Zero--Solver-Zero--LLM-475569?style=flat-square" />
  <img alt="Status: Maintenance v1.6.0" src="https://img.shields.io/badge/Status-Maintenance%20(v1.6.0)-059669?style=flat-square" />
</p>

<p align="center">
  <strong>Technical Guide:</strong> <a href="docs/TECHNICAL_OVERVIEW.md">Illustrated Technical Guide (EN)</a> · <a href="docs/TECHNICAL_OVERVIEW_zh.md">图文技术指南 (中文)</a> · <a href="AGENTS.md">AGENTS.md</a> · <a href="llms.txt">llms.txt</a>
</p>

> **Project Status — Bug-Fix Maintenance (`v1.6.0`):** Core checking features are finished and tested: 40/40 SymPy-and-code cross-checked physical bounds, read-only `.sNp`/`.ts`/`.cti`/`.mdf` checks, multi-port mixed-mode and NDF loop stability, phased-array `array-scan`, raw `.xnp`/Load-Pull `large-signal` checks, IEEE 370/TRL/12-term metrology, and pre-fab `cam-signoff`. No further major features are planned; future updates will cover bug fixes and file-format compatibility. Start with the [Technical Guide (EN)](docs/TECHNICAL_OVERVIEW.md) ([中文指南](docs/TECHNICAL_OVERVIEW_zh.md)), [FIDELITY.md](docs/FIDELITY.md), [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md), or [TUTORIAL.md](docs/TUTORIAL.md).

## What Is This in 30 Seconds?

Think of **`rfauto-contract`** as **an automated health checkup for RF/microwave files** (Touchstone `.sNp` / `.ts` exports from HFSS, ADS, CST, `rfauto-helm`, or a lab VNA):

- **Before you simulate**: checks whether your target spec is physically reachable — so you don't spend hours chasing impossible numbers.
- **After you simulate or measure**: checks your `.sNp` file (read-only, never modifying it) for hidden physics or sampling bugs, tests every band against your YAML limits, and summarizes pass rates across process corners.
- **When two tools disagree**: separates a harmless port delay offset from a genuine simulation mismatch.

> **No suite lock-in.** `rfauto-contract` is part of the **RFAuto** open-source family, yet **100% standalone**: zero dependency on `rfauto`, any EM solver, or any LLM SDK. Install just this package and run it right away.

---

### Where `rfauto-contract` Fits in the RFAuto Family

| Repository | Role | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| `rfauto` | Orchestration | Connects AI agents, optimization loops, and solver schedules | Optional host |
| `rfauto-kb` (`design-kb`) | Offline Library | Turns messy past RF project folders into a searchable local library | Yes (`MCP / JSON`) |
| **`rfauto-contract`** (`rf-contract`) | **Checking & Bounds** | **👉 This Repo** — Checks physics limits, `.sNp` health, specs, and CAM files | **Yes (zero solver, zero LLM)** |
| `rfauto-helm` | EM Compute | Fast open-source frequency-domain EM sweep engine | Yes (zero LLM) |

- Need **S-parameter checks, CI gates, and physics limit screening** → install `rfauto-contract` *(this repo)*.
- Need **automated design loops and solver orchestration** → install `rfauto`.
- Need **an offline searchable library of past RF work** → install `rfauto-kb`.
- Need **open-source EM sweep acceleration** → install `rfauto-helm`.

> **Using an AI coding agent?** Point it to [`AGENTS.md`](AGENTS.md) (and [`llms.txt`](llms.txt)) for exact CLI commands, exit codes, Python recipes, and safety rules. Full skill instructions live at [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md), with an optional **19-tool** MCP server (18 read-only + 1 fixture-writing `rf_inject_fault`).

---

## Core Capabilities

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/contract-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/contract-architecture-light.svg" />
    <img alt="rfauto-contract overall architecture" src="assets/contract-architecture-light.svg" width="100%" />
  </picture>
</p>

- **Read-Only S-Parameter Checks**: fast loading of `.sNp` / `.ts` 2.1 / `.cti` / `.mdf`, passivity (including narrow spikes *between* sampled frequencies), reciprocity, causality, noise axioms, sampling density, port de-embedding, IEEE 370 fixtures / `trl-kit` / `vna-12term`, and `LCB95`/`Cpk` corner yield.
- **Active, Array, Large-Signal & Pre-Fab Signoff**: 2P and `2K` mixed-mode stability, multi-stage internal loop stability (`ndf-stability`), phased-array scan blindness (`array-scan`), raw `.xnp`/Load-Pull checks (`large-signal`), and Gerber / `IPC-D-356A` netlist / CAD-vs-CAM checks (`cam-signoff`).
- **40 Pre-Simulation Physical Bounds**: `30` core RF + `10` system limits (`6` reading `.sNp` + `34` analytical), all verified with SymPy and cross-checked against live Python code. Missing assumptions return `OUT_OF_SCOPE` honestly.
- **Practical System Calculators**: cascaded link `budget`, `feasibility` check, `spurious` interval mixer planner, `pdn` target impedance check, and simplified analytical `si-pi` eye/COM/ERL estimates.
- **Deep dive**: read the plain-language [Technical Guide](docs/TECHNICAL_OVERVIEW.md) (or [FIDELITY.md](docs/FIDELITY.md) and [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md)).

---

## Install (GitHub-Only, No PyPI)

`rfauto-contract` is **distributed only via GitHub** (source checkouts and GitHub Release `.whl` / `.tar.gz` + `SHA256SUMS.txt`) — **never uploaded to PyPI**.

```bash
# Option A: Install directly from a downloaded GitHub Release wheel (offline-ready)
pip install rfauto_contract-1.6.0-py3-none-any.whl

# Option B: Unzip a GitHub source archive (ZIP/tar.gz) and install
pip install .   # or with MCP tools: pip install ".[mcp]"

# Option C: Editable install from a git clone (add [mcp] or [dev] as needed)
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e ".[mcp]"   # or: pip install -e .  /  pip install -e ".[dev]"

# Option D: Pinned install from a GitHub tag (handy for CI)
pip install "rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.6.0"
```

When installed alongside `rfauto`, `rfauto-kb`, or `rfauto-helm`, zero cross-repo imports are needed — tools share standard `.rfpack.zip` and JSON files and register optional `entry_points`.

---

## 60-Second Quickstart

Requires Python 3.11+. No EM simulator, commercial license, or API key required. Works right out of a wheel install even without a local `datasets/` folder (the Web Workbench includes 3 built-in analytical demo networks).

```bash
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e .

# 1. Instant health check on a real transistor measurement (.s2p with noise data)
rfauto-contract diagnose datasets/real_world/BFU520_05V0_010mA_NF_SP.s2p \
  --origin vna_measurement \
  --html rf_reports/bfu520_xray.html

# 2. Launch the offline bilingual Web Workbench (dark & light themes)
rfauto-contract web --host 127.0.0.1 --port 8765

# 3. Generate a starter YAML spec from an .s2p file and run it
rfauto-contract inspect datasets/real_world/data_ring_slot.s2p --init -o rf_reports/ring_slot.yaml
rfauto-contract check rf_reports/ring_slot.yaml --format cli,json,markdown --out-dir rf_reports/

# 4. Pre-simulation physics check & list all 40 rules / 29 metrics
rfauto-contract bounds benchmarks/suite_v1/L1_01_rc_matching.yaml
rfauto-contract rules

# 5. Compare two solver exports (separates port delay offset from real mismatch)
rfauto-contract diff \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p \
  --markdown

# 6. Run the built-in self-test (6 known pass/fail physics controls)
rfauto-contract self-test

# 7. Phased-array scan blindness, NDF loop stability, large-signal & pre-fab checks
rfauto-contract array-scan <array.sNp> --positions <pos.json> --theta-max-deg 60 --json
rfauto-contract ndf-stability <ndf.json> --json
rfauto-contract large-signal <data.xnp|.lp|.csv|.json> [--small-signal-s2p ref.s2p] [--rth R --tj-max T] --json
rfauto-contract cam-signoff <cam_manifest.json> [--ipc356 test.d356] [--cad-snp cad.s2p --cam-snp cam.s2p] --json
```

> **Folder naming tip**: Reports and caches default to `rf_reports/` and `.rfauto_contract_cache/`. Avoid naming folders `contract/` so shell cleanups like `rm -rf contract` never wipe your reports.

### Python API

```python
from rfauto_contract.dsl import Contract

report = (
    Contract("W-Band Ring Slot Check")
    .passive(2)
    .verify("datasets/real_world/data_ring_slot.s2p")
)
print(report.overall_status.value, report.exit_code)
```

---

## Local Web Workbench (Offline & Bilingual)

Built in plain HTML/CSS/Canvas JS (zero external CDN calls, strict offline CSP headers) with **Bench Dark** and **Lab Paper** themes, instant `ZH` / `EN` switching, and a 6-step interactive guide.

<p align="center">
  <img alt="Bench Dark Inspect View with Smith Chart stability/noise circles and live probe" src="assets/workbench-inspect-dark.png" width="100%" />
</p>
<p align="center"><sub><b>① Inspect (Bench Dark)</b> — Real NXP BFU520 measurement with Smith Chart stability/noise circles, live impedance probe, memory trace, N×N S-matrix grid, and L-match synthesis.</sub></p>

<p align="center">
  <img alt="Lab Paper Bounds Studio with live Doherty back-off efficiency curve" src="assets/workbench-bounds-light.png" width="100%" />
</p>
<p align="center"><sub><b>② Bounds (Lab Paper)</b> — Sliders update 27 live trade-off curves (shown: Doherty back-off efficiency vs. ideal Class-B) plus cascaded Gain/NF/IIP3 budgeting.</sub></p>

<p align="center">
  <img alt="Bench Dark Compare View identifying port reference-plane delay offset" src="assets/workbench-compare-dark.png" width="100%" />
</p>
<p align="center"><sub><b>③ Compare (Bench Dark)</b> — Automatically isolates a <code>P2: -4.00 ps</code> port reference-plane delay offset instead of falsely flagging solver divergence.</sub></p>

---

## Practical Design Choices

- **Check assumptions first**: missing preconditions return `OUT_OF_SCOPE` rather than false `FAIL`s or false `PASS`es.
- **Strictly read-only**: source `.sNp` files are never altered or quietly smoothed over.
- **CI-ready outputs**: fixed exit codes (`0` pass/`WARN`/`OUT_OF_SCOPE`, `1` spec/yield fail, `2` hard physics law breach, `3` format/IO error), `pytest --rf-contract`, GitHub Action ([`action.yml`](.github/actions/rfauto-contract-gate/action.yml)), and SARIF/JUnit/Markdown/JSON/HTML reports.
- **Drop-in `rfauto` plugin (zero coupling)**: automatically registers `rfauto.hooks`, `rfauto.exporters`, and `rfauto.candidate_gates` when co-installed, with zero `import rfauto` inside `src/rfauto_contract/`.

<details>
<summary><b>Expand technical details &amp; corpus summary (`v1.6.0`)</b></summary>

- **File loading**: pure-NumPy fast Touchstone 1.0/2.0 loader (`io/touchstone_fast.py`) plus unified `.cti` / `.mdf` / TS 2.1 dispatch (`io/touchstone.py`).
- **Bounds & metrics**: 40 SymPy-and-code cross-checked rules (`30` core RF + `10` system; `6` reading `.sNp` + `34` analytical), 27 live trade-off curves, and 29 metrics (including wrap-free group delay and phase linearity).
- **Checks & metrology**: Hamiltonian pencil inter-grid passivity, Pospieszalski/Bosma noise axioms, vectorized Triverio-FDR and truncation-safe Bode-Blaschke causality, de-delayed AAA undersampling, batched all-port TDR, read-only `filter-audit` (T-10 gated Cameron `N+2`), `fixture` (2P/4P `2x-thru`, `1x-reflect`, `4n`, `deembed`), `vna-12term`, and `trl-kit`.
- **2,581-file Touchstone corpus** (`datasets/`): `241` real open-source files (`scikit-rf`, `kit370`, `SQualCheck`; BSD-3-Clause / MIT; all parsed with `0` causality false positives) + `2,340` deterministic synthetic controls (Apache-2.0). Full attribution in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- **Corner statistics**: PVT yield, exact one-sided 95% Clopper-Pearson lower bound (`LCB95`), and `Cpk`.
- **Optional MCP Server**: `pip install -e ".[mcp]"` exposes 19 tools (18 read-only + 1 fixture-writing `rf_inject_fault`) and 2 catalog resources.

</details>

---

## Documentation Links

- **For AI Coding Agents**: [`AGENTS.md`](AGENTS.md) · [`llms.txt`](llms.txt) · [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md)
- **Technical Guide**: [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md) (English) · [`docs/TECHNICAL_OVERVIEW_zh.md`](docs/TECHNICAL_OVERVIEW_zh.md) (简体中文)
- **Tutorials**: [`docs/TUTORIAL.md`](docs/TUTORIAL.md) (English) · [`docs/TUTORIAL_zh.md`](docs/TUTORIAL_zh.md) (简体中文)
- **Physics & Math**: [`docs/FIDELITY.md`](docs/FIDELITY.md) · [`docs/MATHEMATICAL_SPEC.md`](docs/MATHEMATICAL_SPEC.md)
- **Project Docs**: [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) · [`LICENSE`](LICENSE)

---

## Citation

```bibtex
@software{rfauto_contract,
  title   = {rfauto-contract: Standalone RF/Microwave Physical Contract Verifier and Theoretical Bounds Oracle},
  author  = {rfauto contributors},
  year    = {2026},
  version = {1.6.0},
  url     = {https://github.com/geer1895/rfauto-contract},
  license = {Apache-2.0}
}
```

---

## Release Notes

Release Notes: `v1.6.0` (Operation True Gold Round 2) fixes 9 P0/P1 physics and math bugs, eliminates all 100 baseline pytest warnings, removes ~2,800+ lines of dead code/duplicates/synthetic shells, and hardens MCP honesty. Physics fixes include Boyd-Balakrishnan Hamiltonian block `h21 = gamma^2 * C^H Q^-1 C`, Stage-1 delay-stripped & anti-aliased causality Vector Fitting (94 RuntimeWarnings eliminated), causal-shift UI-spaced ERL / symbol-by-symbol DFE / CTLE noise-bandwidth scaling / DC inductor MNA stamping in `si-pi`, final real-symmetric `(M, delta_loss)` reconstruction & immittance-pole damping in `filter-audit`, removed `scale_match: true` `HARD_VIOLATION` bypass & SVD singular values / 2x etch fix / soldermask loss / bulk `eps_r` stub resonance in `cam-signoff`, 4-index Keysight MDIF `.xnp` & Maury `.lp`/Focus `.lpd` support in `large-signal`, band-limited 1x-reflect SE guard / 4N `differential_pairs` / polar TRL / reverse 12-term checks in `fixture-forensics`, NDF Q1 phase-margin quadrant & tapered phased-array edge-element fixes, half-IF spurious interval & upconversion mode, PDN shunt consistency, symmetric ILAC-G8 guard bands & `±180°` phase wrapping, and native `[Noise Data]` fallback in `from_skrf_network` (eliminating 4 `skrf` RuntimeWarnings). De-bloat slims `services/feasibility.py` (removing the synthetic 4D polytope and inline HTML shell), cleans `services/budget.py` (moving renderers to `reporters/budget_report.py`), deletes `services/verification.py`, removes ghost `z3-solver` extra / duplicate `serve` alias / dead `viz.js` helpers / 23 dead i18n keys, and refactors `services/pareto.py` onto `bounds/analytical_bounds.py` (fixing `chu_harrington` and `power_handling_breakdown` drift). MCP honesty marks `rf_inject_fault` as the sole fixture-writing tool, enables `.subckt` in `rf_audit_si_pi_channel`, enriches `rf_audit_sparam`, and adds `--strict` exit codes on `diagnose`. Current version: `v1.6.0`.
