# `rfauto-contract` Technical Overview (`v1.3.0`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-light.svg" />
    <img alt="rfauto-contract verification architecture" src="../assets/contract-architecture-light.svg" width="100%" />
  </picture>
</p>

This guide explains **how `rfauto-contract` (`v1.3.0`) verifies RF/microwave designs, Touchstone `.sNp` / CITIfile `.cti` / MDIF `.mdf` files, and neutral `.rfpack.zip` bundles without running any EM solver or LLM**. For the full B1–B40 SymPy proof matrix and honest blind spots, see [`FIDELITY.md`](FIDELITY.md); for exact formulas, see [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md).

---

## 1. Strict Input Parsing & Zero-`skrf` Fast Path

- **Contract validation**: YAML specifications are validated strictly by **Pydantic v2** (`extra="forbid"`) with explicit SI unit parsing (`Hz/kHz/MHz/GHz`, `dB`, `ns/ps`, `Ohm`, `mm/um/mil`) and optional SHA-256 tamper-locking (`rfauto-contract lock`).
- **Unified network loader (`io/touchstone.py`)**: loads Touchstone 1.0/2.0 `.sNp` / `.ts` via a zero-`skrf` NumPy fast path (`io/touchstone_fast.py`), **and transparently dispatches `.cti` (CITIfile), `.mdf` (MDIF), and Touchstone 2.1 `[Mixed-Mode Order]`** files to pure-NumPy parsers (`io/citifile.py`, `io/mdif.py`, `io/touchstone21.py`).

## 2. Pre-Flight Physics Bounds (40 Rules, 40/40 SymPy-Proven, 3 Tiers)

Before spending hours running an EM simulation, `rfauto-contract bounds` evaluates **40 SymPy-verified theoretical limits** (`30 core_rf` + `10 rf_system`, B1–B40) plus **27 live Pareto trade-off curves** and **29 declarative plugin metrics**:

- **Data-driven vs. analytical split**: **6 rules consume `.sNp` network data directly** (`B3 nevanlinna_pick`, `B5 active_two_port`, `B8 foster_reactance`, `B11 mimo_tarc_ecc`, `B13 noise_circles_match`, `B14 stability_circles`), while **34 rules are analytical pre-flight calculators** operating on explicit physical parameters.
- **Tier 1 (Axioms)**: energy conservation / passivity, reciprocity preconditions, Foster reactance positive slope (B8), lossless 3-port impossibility (B1) → `HARD_VIOLATION` (**exit `2`**).
- **Tier 2 (Conditional bounds)**: Bode-Fano matching, Nevanlinna-Pick discrete load feasibility, Chu-Harrington antenna limits, Friis cascaded noise lower bounds, active two-port stability (`K`, `μ`, `MAG/MSG`, Mason `U`), dispersion/waveguide cutoffs, Doherty/PA thermal, and system dynamic range bounds.
- **Tier 3 (Reference warnings)**: Cohn finite-$Q_u$ narrowband filter insertion-loss guide and engineering margin advisories.

Crucially, **missing physical preconditions never become fake passes or fake failures**: missing assumptions honestly return **`OUT_OF_SCOPE`**.

## 3. Post-Solve Forensics, Fixture Audit, SI/PI, PDN & Arbitration

- **Physical forensics (`diagnose`)**: vectorized closed-form 2×2 `sigma_max` passivity fast path, **inter-grid Boyd-Balakrishnan Hamiltonian pencil passivity check**, power-wave renormalized N-port checks, Pospieszalski/Rothe-Dahlke PSD + Bosma passive-noise consistency, reciprocity with **`#314` `measured_mask`** discipline, vectorized **Triverio filtering dispersion relation (FDR)** + Bode-Blaschke excess-phase diagnostics, **de-delayed AAA** undersampling detection (no `|r_fine| > 1.2` clipping), and batched all-port `causal_deconv_tdr`.
- **Filter forensics (`filter-audit` / `rf_audit_filter`)**: read-only AAA pole/zero extraction, Cohn (1959) unloaded `Q_u` estimate, and T-10 conditioning-gated Cameron (2003) `N+2` transversal coupling matrix (strict `OUT_OF_SCOPE` abstention when passband `RL < 8 dB` or conditioning/fit fails; zero Gauss-Newton optimization).
- **IEEE Std 370 fixture forensics (`fixture` / `vna-12term` / `trl-kit` / `rf_audit_fixture`)**: read-only `2x-thru` (2P SE & 4P diff), `1x-reflect`, `4n`, `deembed`, `trl-kit`, and 12-term error-box auditing distinguishing fixture asymmetry or over-/under-de-embedding from DUT defects.
- **Dual-solver & consensus arbitration (`diff`)**: IEEE Std 1597.1 FSV (`ADM`/`FDM`/`GDM`), $K \ge 3$ consensus arbitration, and port reference-plane offset isolation (`suggested_deembed_delay_ps`).
- **System budget & feasibility polytope**: `budget` cascades mixed `.sNp`/`.rfpack.zip` stages with IEEE `NoiseData`, analytic margin elasticity, and inline SVG Tornado chart; `feasibility` solves max inscribed Chebyshev balls with `scipy.optimize.linprog` across 4 coupled canonical bounds (`bode_fano_canonical`, `chu_harrington`, `cohn_filter_loss`, `friis_noise`).
- **SI/PI & PDN signoff**: read-only transient eye-diagram & **simplified analytical COM/ERL approximations** (not a full standards-certified COM/ERL simulator) for `.s2p`/`.s4p`/`.subckt` with optional multi-aggressor FEXT/NEXT crosstalk (`checks/si_pi_channel.py`); **PDN** target-impedance & anti-resonance signoff directly from real 1/2-port Touchstone networks (`checks/pdn_signoff.py`).
- **Uncertainty & corners**: GUM (JCGM 100/101/102) complex MC, EURAMET cg-12 VNA budget, OTA chamber budget, `Cpk`, and exact one-sided 95% Clopper-Pearson `LCB95`.

## 4. Neutral `.rfpack.zip` Bundles, 17-Tool MCP & Offline Loop Bench (`v1.3.0`)

- **Exit codes**: `0` pass / `WARN` / `OUT_OF_SCOPE`, `1` spec/yield fail or Tier-2 conditional breach, **`2` Tier-1 hard axiom violation or tamper-lock mismatch**, `3` schema/I/O error.
- **Neutral `.rfpack.zip` verification**: `ContractRunner.run_rfpack()` and `rfpack-inspect` keep `manifest.schema_version = "1.0"`, validate SHA-256 digests and all v1/v2/extended solver payloads (`mesh_quality`, `farfield`, `thermal_drift`, `calibration_profile`, `poynting_audit`, `hb_receipt`, `load_pull_receipt`, `layout_ports`, `accuracy_certificate`, `kb_provenance`, etc.) with thermodynamic PAE/energy-balance/SOA checks, and render standalone zero-CDN HTML reports via `SingleFileHtmlReporter`.
- **17-tool read-only MCP & Loop Bench Web Workbench**: optional lazy-imported `FastMCP` server exposing **17 atomic read-only tools + 2 catalog resources** (GitHub-only `@v1.3.0`, zero PyPI); zero-CDN bilingual **`Bench Dark` / `Lab Paper`** Web Workbench meeting **WCAG 2.1 AA** contrast, skip-link, `:focus-visible`, and ARIA roles, plus the composite GitHub Action [`action.yml`](../action.yml) (see [`GITHUB_ACTION.md`](GITHUB_ACTION.md)).
- **Read-only guarantees**: never modifies source `.sNp` / `.cti` / `.mdf` / `.subckt` / `.rfpack.zip` files and **never performs silent passivity enforcement**.
