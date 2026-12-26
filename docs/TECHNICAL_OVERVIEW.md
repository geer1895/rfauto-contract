# `rfauto-contract`: Zero-Solver RF Physical Bounds, Read-Only S-Parameter Forensics, and CAD-to-CAM Signoff

**Version:** `1.4.0` · **License:** Apache-2.0 · **Stack:** Python 3.11+ (`NumPy` / `SciPy` / `Pydantic v2` / optional `FastMCP` & `SymPy`) · **Companion:** [简体中文版](TECHNICAL_OVERVIEW_zh.md)

## Abstract

`rfauto-contract` serves as a read-only, zero-solver, zero-LLM physical verification plane for RF/microwave engineering. Rather than generating electromagnetic fields, it prevents wasted simulation budgets before launch using 40 SymPy-verified physical bounds (all 40 cross-checked against live Python code), audits Touchstone (`.sNp`, `.ts` 2.1), CITIfile (`.cti`), and MDIF (`.mdf`) networks without mutating source files, evaluates phased-array active scan reflection (`array-scan`), Platzker/Nyquist NDF internal loop stability (`ndf-stability`), and raw X-parameter/Load-Pull large-signal physics (`large-signal`), arbitrates multi-solver disagreements via IEEE Std 1597.1 FSV, and signs off board-level manufacturing packages (`IPC-D-356A` LVS, geometry XOR/Hausdorff, backdrill stubs, and CAD-vs-CAM `.sNp` drift). Built around strict exit codes (`0/1/2/3`) and honest abstention (`OUT_OF_SCOPE` whenever theorem preconditions are absent), `rfauto-contract` pairs `19` read-only MCP tools with a zero-CDN bilingual workbench. This monograph summarizes the final feature-complete `v1.4.0` architecture, verified metrics, and empirical lessons including falsified paths.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-light.svg" />
    <img alt="rfauto-contract physical contract verification architecture" src="../assets/contract-architecture-light.svg" width="100%" />
  </picture>
</p>
<p align="center"><em>Fig. 1. Verification architecture of <code>rfauto-contract</code> (v1.4.0): strict Pydantic schema &amp; pre-flight physical bounds, zero-<code>skrf</code> fast network ingestion, read-only forensic analyzers, and deterministic exit-code/<code>.rfpack.zip</code> reporting.</em></p>

---

## 1. Problem Statement & Motivation

Automated RF workflows and AI coding agents fail quietly in four predictable ways:

1. **Chasing physically impossible specs**: Submitting optimization targets that violate energy conservation, lossless reciprocal 3-port impossibility, Bode-Fano matching bandwidth, or Chu-Harrington antenna Q limits wastes hours of EM compute.
2. **Trusting corrupted `.sNp` files**: Unconverged meshes, inter-grid passivity bumps, improper VNA de-embedding, or bad noise-figure renormalization can pass visual inspection yet blow up transient circuit simulators.
3. **Silent tampering & false confidence**: Post-hoc "passivity enforcement" hides simulation bugs instead of surfacing them; reporting `PASS` when a theorem precondition is missing creates dangerous false assurance.
4. **Post-layout fabrication drift**: Unit-scale errors (`25.4x`), mirror chirality flips (`det = -1`), cross-layer shorts, or backdrill stubs break real hardware even when the original CAD simulation passed.

---

## 2. System Architecture & Core Methods

All checks follow a strict read-only contract (Fig. 2). YAML contracts are validated via Pydantic v2 (`extra="forbid"`), explicit SI unit parsing, and optional SHA-256 tamper locks (`rfauto-contract lock`).

```mermaid
flowchart LR
  SPEC["YAML Spec / Budget / CAM Manifest"] --> PRE["Pre-Flight: 40 SymPy Bounds & Chebyshev Feasibility"]
  NET["Read-Only .sNp / TS 2.1 / .cti / .mdf / .d356"] --> LOAD["Zero-skrf Fast Loader + 50 Ohm Renorm (Keeps NoiseData)"]
  LOAD --> FOR["Passivity SVD + Hamiltonian Pencil + Noise + FDR/Bode-Blaschke"]
  FOR --> ADV["T-10 Filter Audit + IEEE 370 / TRL / 12-Term + 2K Mixed-Mode"]
  ADV --> ARB["cam-signoff + Clause 5.2 FSV Diff + .rfpack.zip SHA-256"]
  PRE --> EXIT["Deterministic Exit: 0 PASS/OOS | 1 FAIL | 2 HARD_VIOLATION | 3 IO"]
  ARB --> EXIT
```
<p align="center"><em>Fig. 2. Read-only verification pipeline from pre-flight theoretical bounds and fast multi-format ingestion through physical forensics, metrology/CAM signoff, and deterministic exit codes.</em></p>

### 2.1 Pre-Flight Physical Bounds (40/40 SymPy + Live Numerical Cross-Checks)
- **Three-tier verdict model**: Tier-1 axioms (passivity, reciprocity, Foster positive reactance slope, lossless 3-port impossibility) trigger `HARD_VIOLATION` (`exit_code = 2`); Tier-2 conditional bounds (Bode-Fano, Nevanlinna-Pick, Chu-Harrington, Friis, stability circles, waveguide/microstrip cutoffs, PA thermal/Doherty) return `FAIL` (`1`) or `OUT_OF_SCOPE` (`0`) when assumptions are missing; Tier-3 Cohn narrowband cues return `WARN` (`0`).
- **Data-driven vs analytical split**: `6` bounds directly consume `.sNp` matrices (`B3`, `B5`, `B8`, `B11`, `B13`, `B14`); `34` operate as analytical pre-flight calculators backed by `27` live Pareto tradeoff curves and `scipy.optimize.linprog` Chebyshev feasibility balls (`feasibility`).
- **Bidirectional proof audit (`bounds/sympy_audit.py`)**: All `40/40` bounds carry both symbolic SymPy verification and live numerical cross-checks against the exact production Python functions (catching subtle constant and branch drift such as `4.343` vs `10/ln(10)` or Bessel derivative roots for coaxial TE11).

### 2.2 S-Parameter Forensics, Causality, Noise & Mixed-Mode Stability
- **Inter-grid Hamiltonian passivity & 9-fault injector**: Alongside vectorized pointwise `sigma_max` SVD, a Hamiltonian pencil eigenvalue check detects passivity crossings hiding *between* discrete frequency samples. A deterministic `9`-fault physics injector (`inject-fault`, incl. `intergrid_non_passive`) generates ground-truth stress tests.
- **Noise & mixed-mode integrity**: Pospieszalski/Rothe-Dahlke PSD and Bosma passive-noise axioms validate `[Noise Data]`. Port renormalization (`core/renorm.py`) preserves and Möbius-transforms `Gamma_opt` instead of dropping noise tables. Mixed-mode stability (`K`, `B1`, `mu1`, `mu2`, `mu_DD`, `mu_CC`, `MAG`/`MSG`, Mason `U`) generalizes cleanly to 2K-port networks (`4/8/12+` ports).
- **Causality & filter forensics**: Vectorized Triverio-FDR and Bode-Blaschke excess-phase checks diagnose non-causal advances while honestly abstaining on steep band-truncated causal filters. `filter-audit` extracts AAA poles/zeros and Cohn `Q_u`, gating Cameron `N+2` transversal synthesis (with `M_SS`/`M_LL` and Froissart pruning) strictly under the T-10 rule (`RL >= 8 dB`, conditioning/RMSE gates, zero Gauss-Newton optimization).

### 2.3 Active Array, Internal Loop, Large-Signal & Manufacturing Signoff
- **Phased-array active scan (`array-scan`, optional B11)**: Computes per-element active reflection coefficient `Gamma_m(theta, phi)`, scan-angle TARC, scan-blindness crossings, and TR-module reverse-power hazards (`|Gamma_m| > 1`).
- **Internal multi-stage loop stability (`ndf-stability`)**: Evaluates Platzker/Nyquist Normalized Determinant Functions (`NDF`) from single-loop return ratios, multi-stage arrays, or loop matrices using branch-cut-free adjacent phase deltas `arg(NDF[i+1]*conj(NDF[i]))`, exact Cauchy winding, undersampling `OUT_OF_SCOPE` abstention, and single-loop gain/phase margins (`GM`/`PM`).
- **Raw X-parameter & Load-Pull forensics (`large-signal`)**: Audits read-only `.xnp`, `.lp`, `.csv`, `.tsv`, and `.json` datasets for non-finite values, passive `|Gamma_L| <= 1`, thermodynamic energy conservation (`Pout <= Pin + Pdc + tol`), negative dissipation, `PAE <= 100.1%`, `PAE <= DrainEff`, reported-vs-physical PAE consistency, low-drive `X^(S)` vs `.s2p` correspondence, conjugate `|X^(T)|/|X^(S)|` leakage, and thermal junction SOA.
- **Fixture & VNA metrology**: Read-only IEEE Std 370 (`2x-thru` 2P/4P, `1x-reflect`, `4n`), 3-standard `trl-kit` singularity audits, and `vna-12term` error-box checks separate fixture artifacts from DUT defects.
- **CAM & IPC-D-356A signoff (`cam-signoff`)**: Validates geometric XOR/Hausdorff, unit-scale/mirror chirality (`det = -1` -> `exit_code = 2`), standard 80-column `IPC-D-356A` open/short LVS (including blank-pin `VIA` records and `N/C` isolation), backdrill stub resonances, etch/roughness impedance corners, stitching-via pitch, and CAD-vs-CAM `.sNp` FSV arbitration.
- **System helpers & neutral interchange**: Cascaded RF link `budget`, interval-arithmetic mixer `spurious` planning, PDN target-impedance signoff, simplified analytical SI/PI eye/COM/ERL checks, and `.rfpack.zip` (`manifest.schema_version = "1.0"`) SHA-256 thermodynamic/provenance validation (supporting nested `hb_receipt`/`load_pull_receipt`/`poynting_audit`/`farfield`).

### 2.4 Exit-Code & Agent Remediation Matrix

| Exit Code | Verdict Semantics | Typical Trigger | Recommended Action |
| :--- | :--- | :--- | :--- |
| **`0`** | `PASS` / `WARN` / `OUT_OF_SCOPE` | Bounds & masks satisfied, or theorem precondition absent | Inspect per-rule `status`; never treat `OUT_OF_SCOPE` as a proven pass |
| **`1`** | `FAIL` | Spec mask miss, yield miss, or Tier-2 conditional bound violation | Read `root_causes`, `worst_freq_hz`, signed `margin`, and `remediation_hint` |
| **`2`** | `HARD_VIOLATION` | Tier-1 axiom breach, tamper-lock mismatch, mirror flip, or scale error | Halt optimization immediately; fix the physical model or CAM defect |
| **`3`** | Schema / I/O / Parse Error | Invalid YAML, missing explicit units, unknown key, or bad SPICE syntax | Fix the input file format before re-running verification |

---

## 3. Quantitative Validation & Benchmarks

| Verification Metric | Verified Result | Notes |
| :--- | :--- | :--- |
| Pre-flight physical bounds (`sympy_audit.py`) | **`40/40`** symbolic & **`40/40`** live impl | `30 core_rf + 10 rf_system` (`6` `.sNp` + `34` analytical) |
| Built-in referee self-test (`self-test`) | **`6/6 PASS`** | Positive/negative physics controls, zero external solver |
| Touchstone regression corpus | **`2,581`** tiered files | Fast zero-`skrf` loader (`touchstone_fast.py`) |
| Physics fault injector (`inject-fault`) | **`9/9`** faults detected by `diagnose` | Includes `intergrid_non_passive` & `mixed_mode_ref_mismatch` |
| Vectorized `.s16p` diagnosis latency | **`0.0438 s`** (`8.19x` speedup) | Batched SVD, TDR & 2K-port mixed-mode stability |
| Real-world `.s2p`/`.s4p` causality hygiene | **`252/252`** parsed, `0` warnings | Upstream `passivity_enforce()` warning silenced cleanly |
| Test suite, types & lint | **`400/400 pytest`**, `mypy 0/130`, `ruff 0` | Plus `19` read-only MCP tools & `29` plugin metrics |
| Active vs passive blame accuracy | `ACTIVE_DEVICE_GAIN_EXPECTED` vs `PASSIVITY_UNCONVERGED_MESH` | Never mislabels unconverged 2-port passive meshes as active |

---

## 4. Empirical Lessons: What Worked & Negative Results

### 4.1 What Worked
1. **Honest abstention (`OUT_OF_SCOPE`) over guesswork**: Requiring explicit assumptions (ground plane mode, passive LTI matching, passband RL) prevents spurious `PASS`/`FAIL` verdicts on real hardware sweeps.
2. **Bidirectional SymPy-to-code auditing**: Upgrading `live_impl_checked_count` from `2/40` to `40/40` immediately exposed six subtle formula discrepancies (`B7`, `B13`, `B15`, `B21`, `B30`, `B39`) that pure symbolic doc proofs alone had missed.
3. **Read-only fault injection as regression oracle**: Having a deterministic `9`-fault generator proved crucial for verifying that diagnostics catch subtle inter-grid non-passivity and noise/mixed-mode defects.
4. **Vectorized batch paths**: Replacing per-frequency Python loops with batched NumPy/SciPy routines accelerated `.s16p` verification by `8.19x` with identical results.

### 4.2 Negative Results & Falsified Paths

| Falsified / Retired Approach | Observed Failure Mode | Adopted Replacement |
| :--- | :--- | :--- |
| Pointwise-only passivity SVD | Missed narrow inter-grid passivity violations between discrete frequency samples | Hamiltonian pencil imaginary-axis eigenvalue sweep + 9th fault test |
| Unconditional Bode-Blaschke phase flagging | Falsely flagged causal 5-pole Butterworth LPFs (+20 ps line) as non-causal phase advances | Steep-rolloff / DC-gap truncation guard -> honest abstention |
| Nonlinear Gauss-Newton `N+2` filter fitting (`T-10`) | Hallucinated non-unique coupling matrices on mismatched (`RL < 8 dB`) or noisy filters | Analytic transversal synthesis gated by RL, condition number & RMSE |
| Silently dropping `NoiseData` / flat out-of-band noise clamping | Lost noise tables on `Z0` renorm and invented bogus `nf_50ohm_db` when `Z0 != 50` | Full `NoiseData` propagation + Möbius `Gamma_opt` transform + finite/domain checks |
| Silent passivity enforcement & 2-port-only mixed mode | Masked bad EM meshes; mis-handled 4/8/12-port differential networks | Strict read-only `exit_code == 2` + generalized 2K-port mixed-mode checks |
| Silently ignoring unsupported SPICE controlled sources | Returned misleading S-parameters for malformed `.subckt` files | Strict continuation handling + fail-closed `exit_code == 3` on invalid syntax |

---

## 5. Feature-Complete Maturity, Exit-Code Contract & Deep-Spec Pointers

- **Status — Feature-Complete (`v1.4.0`, Maintenance Mode)**: The 40 analytical/data-driven bounds plus universal post-hoc physical forensics cover day-to-day passive, active, phased-array, packaging, large-signal, and CAD-to-CAM verification without becoming a solver or an unbounded formula encyclopedia. No further major feature additions are planned; future releases are limited to bug fixes and instrument dialect compatibility.
- **Deterministic exit codes**: `0` (`PASS` / `WARN` / `OUT_OF_SCOPE` — inspect per-rule `status`), `1` (`FAIL` spec/yield/Tier-2), `2` (`HARD_VIOLATION` Tier-1 / tamper-lock / mirror/scale CAM failure), `3` (schema/I/O/parse error).
- **Honest scope limits**: SI/PI `COM`/`ERL` is a simplified analytical approximation rather than a full IEEE 802.3 certification simulator; source files (`.sNp`, `.cti`, `.mdf`, `.xnp`, `.lp`, `.d356`, `.rfpack.zip`) are never modified; zero LLM runtime dependency and zero reverse `import rfauto`.
- **Deep references**: [`FIDELITY.md`](FIDELITY.md) (B1–B40 assumptions & blind spots) · [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md) · [`TUTORIAL.md`](TUTORIAL.md) · [`GITHUB_ACTION.md`](GITHUB_ACTION.md) · [`DOCS_SPEC.md`](DOCS_SPEC.md).
