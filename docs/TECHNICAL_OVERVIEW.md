# `rfauto-contract` Technical Overview

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-light.svg" />
    <img alt="rfauto-contract verification architecture" src="../assets/contract-architecture-light.svg" width="100%" />
  </picture>
</p>

This guide explains **how `rfauto-contract` verifies RF/microwave designs and Touchstone `.sNp` files without running any EM solver or LLM**. For complete rule tables and precondition assumptions (B1–B40), see [`FIDELITY.md`](FIDELITY.md); for exact formulas, see [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md).

---

## 1. Strict Input Parsing & Zero-`skrf` Fast Path

- **Contract validation**: YAML specifications are validated strictly by **Pydantic v2** (`extra="forbid"`) with explicit SI unit parsing (`Hz/kHz/MHz/GHz`, `dB`, `ns/ps`, `Ohm`, `mm/um/mil`) and optional SHA-256 tamper-locking (`rfauto-contract lock`).
- **Fast Touchstone loader (`io/touchstone_fast.py`)**: loads standard Touchstone 1.0/2.0 `.sNp` / `.ts` files directly into immutable NumPy `NetworkData` tensors—zero eager `scikit-rf` import on the hot path (falling back gracefully for rare `Y`/`Z`/`H`/`G`, mixed-mode order, or complex reference impedance formats).

## 2. Pre-Flight Physics Bounds (40 Rules, 3 Tiers)

Before spending hours running an EM simulation, `rfauto-contract bounds` evaluates **40 SymPy-verified theoretical limits** (`30 core_rf` + `10 rf_system`) organized into three honest tiers:

- **Tier 1 (Axioms)**: energy conservation / passivity, reciprocity preconditions, lossless 3-port impossibility → `HARD_VIOLATION` (**exit `2`**).
- **Tier 2 (Conditional bounds)**: Bode-Fano matching, Nevanlinna-Pick discrete load feasibility, Chu-Harrington / Thal electrically small antenna limits, Friis cascaded noise lower bounds, active two-port stability (`K`, `μ`, `MAG/MSG`, Mason `U`).
- **Tier 3 (Reference warnings)**: Cohn finite-$Q_u$ narrowband filter insertion-loss guide and engineering margin advisories.

Crucially, **missing physical preconditions never become fake passes or fake failures**: if a rule requires `ground_plane_mode` or `passive_lti_matching` and the spec omits it, the rule honestly reports **`OUT_OF_SCOPE`**.

## 3. Post-Solve Forensics, Corners & Cross-Solver Arbitration

- **Physical forensics (`diagnose`)**: checks power-wave renormalized singular values ($\sigma_{\max} \le 1$ for passivity), reciprocity with **`#314` `measured_mask`** discipline (partial-excitation columns stay `OUT_OF_SCOPE` rather than false `FAIL`), thread-safe **Triverio filtering dispersion relation (FDR)** + causal rational residual causality checks, and **de-delayed AAA** undersampling detection.
- **Process corners**: computes yield, `Cpk`, and exact one-sided **95% Clopper-Pearson lower confidence bounds (`LCB95`)**.
- **Dual-solver arbitration (`diff`)**: distinguishes benign port reference-plane offsets (`PORT_REFERENCE_OFFSET_OR_FLIP`, returning `suggested_deembed_delay_ps`) from real mesh or physics mismatches.

## 4. Neutral Bundles, Signed Reports, SI/PI & CI Integration (`v1.2.0`)

- **Exit codes**: `0` pass / `WARN` / `OUT_OF_SCOPE`, `1` spec/yield fail or Tier-2 conditional breach, `2` Tier-1 hard axiom violation or lock mismatch, `3` schema/I/O error.
- **Offline outputs**: CLI Rich tables, JSON, Markdown PR diff, JUnit XML, SARIF, **dual-signed zero-CDN `.rfproof` HTML reports** (embedding Touchstone SHA-256 + optional `rfauto-helm` `AccuracyCertificate`), and neutral **`.rfpack.zip` v1/v2** bundle inspection (covering `thermal_drift`, `gradients`, `corner_manifest`, `contract_mask`, `farfield`, `budget_context`, `calibration_profile`, `causal_receipt`, `mesh_quality`, `geometry_spec`, `solver_hints`).
- **System-level link budget, elasticity & CI action**: `rfauto-contract budget` evaluates mixed `.sNp`/`.rfpack.zip` cascaded Gain/NF/IIP3/IP1dB/SFDR/MDS/EVM/ADC headroom with IEEE `NoiseData`, margin elasticity (`dNF_sys/dNF_k`, `dIIP3_sys/dIIP3_k`, `dIIP3_sys/dG_k`), inline zero-CDN SVG Tornado chart, bottleneck attribution, validated per-stage contract emission, and a root composite GitHub Action (`action.yml`, see [`GITHUB_ACTION.md`](GITHUB_ACTION.md)).
- **Certified feasibility polytope, advanced arbitration & uncertainty**: joint conservative half-spaces across all 40 SymPy bounds with `scipy.optimize.linprog` max inscribed Chebyshev ball, 2D polygon slices (`fbw_vs_rl`, `fbw_vs_il`, `ka_vs_fbw`), `spec_targets.json` overlay, and zero-FP back-check (`services/feasibility.py`); closed-form vectorized 2×2 `sigma_max` passivity fast path (`checks/forensics.py`); IEEE Std 1597.1 FSV & $K \ge 3$ consensus arbitration (`checks/arbitration.py`); IEEE Std 370 2x-Thru fixture forensics (`checks/fixture_forensics.py`); GUM (JCGM 100:2008) uncertainty propagation & ILAC-G8 `GUARD_BAND_WARN` (`checks/uncertainty.py`); adjoint-guided WCC (`CORNER_COVERAGE_GAP`) + Importance Sampling / Subset Simulation / Split Conformal yield bounds (`checks/corners.py`); and adaptive `contract_mask.json` / `solver_hints.json` feedback exporters (`io/rfpack.py`).
- **SI/PI transient eye signoff & artifact-resistant non-DC TDR**: `rfauto-contract si-pi` (`checks/si_pi_channel.py`) performs read-only 2-port single-ended, 4-port differential (`SDD21`/`SDD11`/`SCD21`), and safe AST/MNA `rfauto-helm` passive SPICE `.subckt` (`LAPLACE` / `Foster RLGC`) eye-diagram signoff; `checks/time_domain.py` adds `causal_deconv_tdr` (Blackman-Harris `-92 dB` sidelobes) reducing false non-DC precursors while keeping genuine acausal precursors caught.
- **10-tool read-only MCP & Loop Bench v4.0**: optional lazy-imported `FastMCP` server exposing 10 atomic tools + 2 catalog resources (`integrations/mcp_server.py`, GitHub-only `@v1.2.0`), plus the zero-CDN bilingual `Bench Dark` / `Lab Paper` (WCAG AA-AAA) Loop Bench v4.0 Web Workbench with interactive feasibility polytope slices and `.rfpack.zip v2` payload inspector.
- **Read-only guarantees**: never modifies source `.sNp` / `.subckt` / `.rfpack.zip` files and **never performs silent passivity enforcement** to mask flawed simulations or measurements.
