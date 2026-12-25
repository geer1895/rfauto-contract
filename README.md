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
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Verification%20Plane-059669?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-059669?style=flat-square" />
  <img alt="Zero-Solver · Zero-LLM" src="https://img.shields.io/badge/Zero--Solver-Zero--LLM-475569?style=flat-square" />
</p>

## What Is This in 30 Seconds?

Think of **`rfauto-contract`** as **`pytest` plus a physical health checkup for RF/microwave files** (Touchstone `.sNp` / `.ts` exports from HFSS, ADS, CST, `rfauto-helm`, or a lab VNA):

- **Before you simulate**: checks whether your target spec is even physically possible — so you don't burn hours chasing impossible numbers.
- **After you simulate or measure**: inspects your `.sNp` file (read-only, never altering it) for hidden physics or sampling errors, checks every frequency band against your YAML limits, and summarizes pass rates across process corners.
- **When two tools disagree**: tells you whether the difference is just a harmless port delay shift or a real simulation mismatch.

> **No suite lock-in.** `rfauto-contract` belongs to the **RFAuto** open-source family, but it is **100% standalone**: zero dependency on `rfauto`, any EM solver, or any LLM SDK. Install just this package and use it right away.

---

### Where `rfauto-contract` Fits in the RFAuto Family

| Repository | Layer | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| `rfauto` | Orchestration | Runs AI agents, optimization loops, and solver schedules | Optional host |
| `rfauto-kb` (`design-kb`) | Memory | Stores reusable past RF designs and priors offline | Yes (`MCP / JSON`) |
| **`rfauto-contract`** (`rf-contract`) | **Verification** | **👉 This Repo** — Checks physics limits, `.sNp` health, and spec rules | **Yes (zero solver, zero LLM)** |
| `rfauto-helm` | Compute | Fast open-source frequency-domain EM sweep engine | Yes (zero LLM) |

- Need **S-parameter checks, CI gates, and physics limit screening** → install `rfauto-contract` *(this repo)*.
- Need **end-to-end automated design loops** → install `rfauto`.
- Need **offline RF project memory** → install `rfauto-kb`.
- Need **open-source EM sweep acceleration** → install `rfauto-helm`.

> 🤖 **Using an AI coding agent?** Hand this repository straight to Claude Code, Codex CLI, Cursor, Gemini CLI, or Antigravity and point it to [`AGENTS.md`](AGENTS.md) (plus [`llms.txt`](llms.txt)) — a short rapid-start handbook with exact CLI commands, exit codes, Python recipes, and safety rules. Deep progressive skill docs live at [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md) (with an optional **17-tool** read-only MCP server).

---

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/contract-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/contract-architecture-light.svg" />
    <img alt="rfauto-contract verification architecture" src="assets/contract-architecture-light.svg" width="100%" />
  </picture>
</p>

- **Core S-Parameter Referee**: Pydantic v2 validation (`extra="forbid"`, explicit SI units), zero-`skrf` fast Touchstone loader (+ `.cti`/`.mdf`/TS 2.1 dispatch), power-wave passivity SVD, `#314 measured_mask` reciprocity, Triverio-FDR causality, de-delayed AAA undersampling, IEEE 370 `fixture` forensics, `LCB95`/`Cpk` corner yield, and port-plane delay arbitration.
- **Pre-flight 40 RF-Bounds**: SymPy-verified 3-tier physical limits (`30 core_rf + 10 rf_system`; **6 `.sNp` data-driven + 34 analytical pre-flight**) that honestly return `OUT_OF_SCOPE` whenever required preconditions are absent.
- **Advanced System / Channel Calculators**: cascaded RF link `budget` (`examples/link_budget_demo.yaml`, `schema --kind budget`), `feasibility` Chebyshev polytope (4 coupled bounds), `spurious` interval planner, `pdn` target-impedance signoff, and `si-pi` simplified analytical eye/COM/ERL approximation.
- **Deep dive**: read the illustrated [Technical Overview](docs/TECHNICAL_OVERVIEW.md) (or [FIDELITY.md](docs/FIDELITY.md) and [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md)).

---

## Standalone vs Family Install (GitHub-Only, No PyPI)

`rfauto-contract` is **distributed exclusively via GitHub** (source checkout and GitHub Release `.whl` / `.tar.gz` + `SHA256SUMS.txt`) — **never uploaded to PyPI**.

```bash
# Standalone editable install (core verifier + optional MCP / dev extras)
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e ".[mcp]"   # or: pip install -e .  /  pip install -e ".[dev]"

# Direct pinned install from GitHub tag (e.g. CI or family integration)
pip install "rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.3.0"
```

When installed alongside `rfauto`, `rfauto-kb`, or `rfauto-helm`, zero cross-repo Python imports are required — packages interoperate via neutral `v1.0` files (`.rfpack.zip`, `contract_mask.json`, `corner_manifest.json`, `spec_targets.json`) and optional `entry_points`.

---

## 60-Second Quickstart

Requires Python 3.11+. No EM simulator, commercial license, or API key is needed. Works out of the box even from a wheel install with no `datasets/` folder (the Web Workbench includes 3 built-in analytical demo networks when no local corpus is present).

```bash
# Clone and install from source (add [mcp] or [dev] as needed)
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e .

# 1. Instant health check on a real transistor file (.s2p with noise data)
rfauto-contract diagnose datasets/real_world/BFU520_05V0_010mA_NF_SP.s2p \
  --origin vna_measurement \
  --html rf_reports/bfu520_xray.html

# 2. Launch the offline bilingual Web Workbench (dark & light themes)
rfauto-contract web --host 127.0.0.1 --port 8765

# 3. Generate a starter contract YAML in 5 seconds and run it
rfauto-contract inspect datasets/real_world/data_ring_slot.s2p --init -o rf_reports/ring_slot.yaml
rfauto-contract check rf_reports/ring_slot.yaml --format cli,json,markdown --out-dir rf_reports/

# 4. Pre-flight physics limit check & list all 40 rules / 29 metrics
rfauto-contract bounds benchmarks/suite_v1/L1_01_rc_matching.yaml
rfauto-contract rules

# 5. Compare two solver exports (separates port delay shift from real mismatch)
rfauto-contract diff \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p \
  --markdown

# 6. Verify the checker itself (6 known pass/fail physics controls)
rfauto-contract self-test
```

> **Folder naming tip**: Reports and caches default to `rf_reports/` and `.rfauto_contract_cache/` — avoid naming folders `contract/` because common shell cleanups like `rm -rf contract` can delete them.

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

## Visual Web Workbench (`v1.3.0`, Offline & Bilingual)

Pure HTML/CSS/Canvas JS (zero external CDN requests, strict offline CSP headers) with two themes (**Bench Dark** / **Lab Paper**), instant `ZH` / `EN` switching, and a 6-step interactive guide.

<p align="center">
  <img alt="Bench Dark Inspect View with Smith Chart stability/noise circles and live crosshair probe" src="assets/workbench-inspect-dark.png" width="100%" />
</p>
<p align="center"><sub><b>① Inspect (Bench Dark)</b> — Real NXP BFU520 measurement with Smith Chart stability/noise circles, live impedance probe, memory trace, N×N S-matrix grid, and L-match synthesis.</sub></p>

<p align="center">
  <img alt="Lab Paper Bounds Studio with live Doherty back-off efficiency Pareto curve" src="assets/workbench-bounds-light.png" width="100%" />
</p>
<p align="center"><sub><b>② Bounds (Lab Paper)</b> — Sliders drive 27 live trade-off curves (shown: Doherty back-off efficiency vs. ideal Class-B) plus cascaded Gain/NF/IIP3 budgeting.</sub></p>

<p align="center">
  <img alt="Bench Dark Compare View identifying port reference-plane delay offset" src="assets/workbench-compare-dark.png" width="100%" />
</p>
<p align="center"><sub><b>③ Compare (Bench Dark)</b> — Arbitration isolates a <code>P2: -4.00 ps</code> reference-plane delay offset (<code>PORT_REFERENCE_OFFSET_OR_FLIP</code>) instead of falsely flagging solver divergence.</sub></p>

---

## Key Capabilities & Technical Details

- **Honest "check assumptions first" verdicts**: Missing preconditions return `OUT_OF_SCOPE` rather than false `FAIL`s.
- **Read-only checks**: Source `.sNp` files are never modified or silently smoothed over.
- **Built for automation & CI**: Standardized exit codes (`0` pass/`WARN`/`OUT_OF_SCOPE`, `1` spec/yield fail, `2` Tier-1 physics axiom fail, `3` schema/IO error), `pytest --rf-contract`, GitHub Action ([`action.yml`](.github/actions/rfauto-contract-gate/action.yml)), and SARIF/JUnit/Markdown/JSON/HTML exports.
- **Drop-in `rfauto` plugin (zero coupling)**: When installed alongside `rfauto`, registers `rfauto.hooks`, `rfauto.exporters`, and `rfauto.candidate_gates` automatically — with zero `import rfauto` in `src/rfauto_contract/`.

<details>
<summary><b>Expand deep technical & math specifications (`v1.3.0`)</b></summary>

- **Pure-NumPy fast Touchstone 1.0/2.0 loader** (`io/touchstone_fast.py`) + **unified `.cti` / `.mdf` / TS 2.1 dispatch** (`io/touchstone.py`).
- **40 SymPy-verified `RF-Bounds` rules** (`30 core_rf` + `10 rf_system`; **6 `.sNp` data-driven + 34 analytical pre-flight**), **27 live Pareto curves**, and **29 declarative plugin metrics** (including wrapping-free `group_delay_aaa_ns` and `phase_linearity_deg`).
- **Inter-grid passivity, noise PSD, filter T-10 forensics & vectorized arbitration**: power-wave passivity/reciprocity + **Boyd-Balakrishnan Hamiltonian pencil** inter-grid check, **Pospieszalski/Rothe-Dahlke PSD + Bosma passive-noise consistency**, vectorized **Triverio FDR + Bode-Blaschke excess-phase**, de-delayed **AAA** undersampling (no clipping), batched all-port TDR, read-only **`filter-audit`** (T-10 gated Cameron `N+2`), **`fixture`** (2P/4P `2x-thru`, `1x-reflect`, `4n`, `deembed`), **`vna-12term`**, and **`trl-kit`**.
- **2,581-file tiered Touchstone corpus** (`datasets/`): **241** real open-source files (`scikit-rf`, `kit370`, `SQualCheck`; BSD-3-Clause / MIT; `241/241` parsed, **`0` causality false-positive `FAIL`s**) + **2,340** deterministic synthetic controls (`datasets/build_physics_corpus.py`, Apache-2.0). Full attribution in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- **Corner statistics**: PVT yield rate, exact one-sided **95% Clopper-Pearson lower confidence bound (`LCB95`)**, and `Cpk`.
- **Optional MCP Server**: `pip install -e ".[mcp]"` (from a clone) exposes **17 read-only tools** (including `rf_audit_fixture`, `rf_inject_fault`, `rf_analyze_stability`, `rf_verify_batch`, `rf_audit_filter`) + 2 catalog resources.

</details>

---

## Documentation & Ecosystem Links

- **AI Agent Quick-Start**: [`AGENTS.md`](AGENTS.md) · [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md)
- **Tutorials**: [`docs/TUTORIAL.md`](docs/TUTORIAL.md) (English) · [`docs/TUTORIAL_zh.md`](docs/TUTORIAL_zh.md) (简体中文)
- **Physics & Math**: [`docs/FIDELITY.md`](docs/FIDELITY.md) (B1–B40 tiers, preconditions & blind spots) · [`docs/MATHEMATICAL_SPEC.md`](docs/MATHEMATICAL_SPEC.md)
- **Family Standards**: [`docs/DOCS_SPEC.md`](docs/DOCS_SPEC.md) · [`docs/RFAUTO_FAMILY_UI_SYSTEM.md`](docs/RFAUTO_FAMILY_UI_SYSTEM.md) · [`docs/readme_headers/`](docs/readme_headers/)
- **Governance**: [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) · [`LICENSE`](LICENSE)
- **Ecosystem Notes**: RF-AI tutorial series and core RF terminology notes, plus **Open RF Benchmark** *(Roadmap — not yet published)*.

---

## Citation

```bibtex
@software{rfauto_contract,
  title   = {rfauto-contract: Standalone RF/Microwave Physical Contract Verifier and Theoretical Bounds Oracle},
  author  = {rfauto contributors},
  year    = {2026},
  version = {1.3.0},
  url     = {https://github.com/geer1895/rfauto-contract},
  license = {Apache-2.0}
}
```

---

## Release Notes

Release Notes: This `v1.3.0` release adds the inter-grid Boyd-Balakrishnan Hamiltonian pencil passivity check (+ 9th fault `intergrid_non_passive`, removing `|r_fine| > 1.2` clipping), Pospieszalski/Rothe-Dahlke PSD and Bosma passive-noise consistency axioms, 2K-port differential/mixed-mode active stability (`mu_DD`/`mu_CC`/cross-mode/Nyquist), wrapping-free AAA group delay & phase-linearity metrics (`27 -> 29` metrics) plus Bode-Blaschke excess-phase causality diagnostics, read-only T-10 gated filter forensics (`filter-audit` CLI + 17th MCP `rf_audit_filter` with zero Gauss-Newton optimization), `vna-12term` / 4P differential `2x-thru` / `trl-kit` CLIs, full backward-compatible `.rfpack.zip` thermodynamic/SOA/energy-balance inspection (`hb_receipt`, `load_pull_receipt`, `poynting_audit`, `layout_ports`, enhanced `farfield`), and `.s16p` vectorization (vectorized Triverio FDR, batched `irfft` TDR, `np.fromstring`, cached `MetricRegistry`, single renorm per check), keeping 40/40 SymPy audits, zero CDN, and zero PyPI distribution. Current version: `v1.3.0`.
