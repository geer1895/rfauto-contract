# `rfauto-contract` Technical Overview (`v3.0.0rc1`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-light.svg" />
    <img alt="rfauto-contract verification architecture" src="../assets/contract-architecture-light.svg" width="100%" />
  </picture>
</p>

This guide explains **how `rfauto-contract` (`v3.0.0rc1`) verifies RF/microwave designs, Touchstone `.sNp` files, and neutral `.rfpack.zip v3` bundles without running any EM solver or LLM**. For the full B1–B62 SymPy proof matrix and honest blind spots, see [`FIDELITY.md`](FIDELITY.md); for exact formulas, see [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md).

---

## 1. Strict Input Parsing & Zero-`skrf` Fast Path

- **Contract validation**: YAML specifications are validated strictly by **Pydantic v2** (`extra="forbid"`) with explicit SI unit parsing (`Hz/kHz/MHz/GHz`, `dB`, `ns/ps`, `Ohm`, `mm/um/mil`) and optional SHA-256 tamper-locking (`rfauto-contract lock`).
- **Fast Touchstone loader (`io/touchstone_fast.py`)**: loads standard Touchstone 1.0/2.0 `.sNp` / `.ts` files directly into immutable NumPy `NetworkData` tensors—zero eager `scikit-rf` import on the hot path (falling back gracefully for rare `Y`/`Z`/`H`/`G`, mixed-mode order, or complex reference impedance formats).

## 2. Pre-Flight Physics Bounds (62 Rules, 62/62 SymPy-Proven, 3 Tiers)

Before spending hours running an EM simulation, `rfauto-contract bounds` evaluates **62 SymPy-verified theoretical limits** (`52 core_rf` + `10 rf_system`, B1–B62) plus **27 live Pareto trade-off curves** and **26 declarative plugin metrics**:

- **Tier 1 (Axioms)**: energy conservation / passivity, reciprocity preconditions, Foster reactance positive slope (B8), lossless 3-port impossibility (B1), Caves quantum noise floor (B61) → `HARD_VIOLATION` (**exit `2`**).
- **Tier 2 (Conditional bounds)**: Bode-Fano matching, Nevanlinna-Pick discrete load feasibility, Chu-Harrington / Thal antenna limits, Friis cascaded noise lower bounds, active two-port stability (`K`, `μ`, `MAG/MSG`, Mason `U`), phased-array/MIMO (B41–B46), PA/ISAC (B47–B52), EMC/ESD (B53–B57), and cryogenic quantum readout (B58–B62).
- **Tier 3 (Reference warnings)**: Cohn finite-$Q_u$ narrowband filter insertion-loss guide and engineering margin advisories.

Crucially, **missing physical preconditions never become fake passes or fake failures**: missing assumptions honestly return **`OUT_OF_SCOPE`**.

## 3. Post-Solve Forensics, SI/PI, PDN, Multiphysics & Arbitration

- **Physical forensics (`diagnose`)**: vectorized closed-form 2×2 `sigma_max` passivity fast path, power-wave renormalized N-port checks, reciprocity with **`#314` `measured_mask`** discipline, thread-safe **Triverio filtering dispersion relation (FDR)** + causal rational residual causality checks, **de-delayed AAA** undersampling detection, and artifact-resistant `causal_deconv_tdr`.
- **Dual-solver & consensus arbitration (`diff`)**: IEEE Std 1597.1 FSV (`ADM`/`FDM`/`GDM`), $K \ge 3$ consensus arbitration, port reference-plane offset isolation (`suggested_deembed_delay_ps`), and IEEE Std 370 2x-Thru fixture forensics.
- **System budget & feasibility polytope**: `budget` cascades mixed `.sNp`/`.rfpack.zip` stages with IEEE `NoiseData`, analytic margin elasticity, and inline SVG Tornado chart; `feasibility` solves max inscribed Chebyshev balls with `scipy.optimize.linprog` across all 62 SymPy bounds with zero-FP back-check and optional `[smt]` Z3 formal UNSAT-core proofs (`formal_proof.json`).
- **SI/PI, PDN, X-Param & Quantum signoff**: IEEE 802.3ck/dj 112G/224G PAM4 **COM + ERL + IBIS-AMI** with joint CTLE/Tx-FFE/Rx-DFE optimization and multi-aggressor FEXT/NEXT crosstalk (`checks/si_pi_channel.py`); **PDN** target impedance & 3D Q3D IR-Drop (`checks/pdn_signoff.py`); nonlinear `.xnp`/`.lp` energy conservation (`checks/xparam_forensics.py`); thermo-elastic Ruze & multipactor/Paschen breakdown (`checks/multiphysics_signoff.py`); and cryogenic EPR/Foster sum rules (`checks/quantum_signoff.py`).
- **Uncertainty & corners**: GUM (JCGM 100/101/102) complex MC, ILAC-G8 `GUARD_BAND_WARN`, adjoint-guided WCC (`CORNER_COVERAGE_GAP`), `Cpk`, and exact one-sided 95% Clopper-Pearson `LCB95`.

## 4. `.rfpack.zip v3` 10 Super-Loops, Pre-Tapeout Gate, 12-Tool MCP & Loop Bench v5.x (`v3.0.0rc1`)

- **Exit codes**: `0` pass / `WARN` / `OUT_OF_SCOPE`, `1` spec/yield fail or Tier-2 conditional breach, **`2` Tier-1 hard axiom violation / tamper-lock mismatch / silent clamping / red-team rejection**, `3` schema/I/O error.
- **10 Super-Loops & Anti-Forgery Defense**: `ContractRunner.run_rfpack()` deterministically enforces all 10 §15.1 `.rfpack.zip v3` keys (`formal_proof`, `si_pi_com`, `pdn_signoff`, `xparam_nonlinear`, `quantum_epr`, `multiphysics_stress`, `multipactor_margin`, `hil_measurement`, `merkle_lineage`, `tapeout_certificate`) — including single-bundle Merkle root recomputation & self-loop rejection, spoofed `si_pi_com` aggressor/non-finite checks, `hil_measurement` passivity guards, and contradictory `formal_proof` rejection.
- **8-Pillar Pre-Tapeout Signoff Gate (`tapeout-signoff`)**: `checks/tapeout_gate.py` aggregates all 8 engineering pillars and issues tamper-evident `tapeout_certificate.json` (deep-scanning nested `pillars` to block forged approvals) rendered inside zero-CDN dual-signed **`.rfproof` HTML reports**.
- **12-tool read-only MCP & Loop Bench v5.x**: optional lazy-imported `FastMCP` server exposing **12 atomic read-only tools + 2 catalog resources** (GitHub-only `@v3.0.0rc1`, zero PyPI); zero-CDN bilingual **`Bench Dark` / `Lab Paper`** Web Workbench meeting **WCAG 2.1 AA** (`>= 5.60:1` Dark / `>= 4.86:1` Light text contrast, skip-link, `:focus-visible`, ARIA roles) plus a `< 3 MB` offline WASM demo and full-stack zero-PyPI CI templates (GitHub Actions, GitLab CI, Jenkins, Bazel `MODULE.bazel` `3.0.0-rc.1`; see [`GITHUB_ACTION.md`](GITHUB_ACTION.md)).
- **Read-only guarantees**: never modifies source `.sNp` / `.subckt` / `.ami` / `.xnp` / `.lp` / `.rfpack.zip` files and **never performs silent passivity enforcement**.
