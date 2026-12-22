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

## 4. Neutral Bundles, Signed Reports & CI Integration

- **Exit codes**: `0` pass / `WARN` / `OUT_OF_SCOPE`, `1` spec/yield fail or Tier-2 conditional breach, `2` Tier-1 hard axiom violation or lock mismatch, `3` schema/I/O error.
- **Offline outputs**: CLI Rich tables, JSON, Markdown PR diff, JUnit XML, SARIF, **dual-signed zero-CDN `.rfproof` HTML reports** (embedding Touchstone SHA-256 + optional `rfauto-helm` `AccuracyCertificate`), and neutral **`.rfpack.zip` v1.0** bundle inspection.
- **System-level link budget & CI action (`v0.7.0`)**: `rfauto-contract budget` evaluates cascaded Gain/NF/IIP3/IP1dB/SFDR/MDS/EVM/ADC headroom directly from SymPy-verified bounds with honest `OUT_OF_SCOPE` abstention on missing active-stage parameters, bottleneck attribution, coherent voltage-sum IIP3 warning bounds, validated per-stage contract emission, and a root composite GitHub Action (`action.yml`, see [`GITHUB_ACTION.md`](GITHUB_ACTION.md)).
- **Read-only guarantees**: never modifies source `.sNp` files and **never performs silent passivity enforcement** to mask flawed simulations or measurements.
