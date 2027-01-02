# `rfauto-contract` Technical Guide: Pre-Simulation Physical Bounds, S-Parameter Checks, and PCB Signoff

**Version:** `1.10.0` · **License:** Apache-2.0 · **Stack:** Python 3.11+ (`NumPy`, `SciPy`, `Pydantic v2`; optional `FastMCP` & `SymPy`) · **简体中文:** [TECHNICAL_OVERVIEW_zh.md](TECHNICAL_OVERVIEW_zh.md)

## What This Tool Solves

`rfauto-contract` is a read-only, zero-solver, zero-LLM checker for RF and microwave engineering files. It does not run electromagnetic simulations; instead, it catches expensive mistakes at the three points where workflows usually go wrong:

1. **Before simulation**: screens target specs against 41 physical bounds (`31 core_rf + 10 rf_system`; strict unknown-key rejection `ERROR/rc=3`).
2. **After simulation or VNA measurement**: inspects Touchstone (`.sNp` / `.ts` 2.1), CITIfile (`.cti`), and MDIF (`.mdf`) files without modifying a single byte. Beyond passivity, reciprocity, causality, and noise checks, it handles phased-array scan blindness (`array-scan`), multi-stage internal loop stability (`ndf-stability`), and raw X-parameter or Load-Pull data (`large-signal`).
3. **When comparing two tools or preparing for fabrication**: compares two S-parameter exports using IEEE Std 1597.1 FSV (separating harmless port delay offsets from real disagreements), and audits `IPC-D-356A` netlists, Gerber geometry drift, backdrill stubs, and CAD-vs-CAM mismatches.

Every run returns one of four fixed exit codes (`0 / 1 / 2 / 3`), honestly reports `OUT_OF_SCOPE` whenever a rule's assumptions are missing instead of guessing `PASS`, and includes 25 MCP tools (24 read-only + 1 fixture-writing `rf_inject_fault`) plus an offline bilingual web interface.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-light.svg" />
    <img alt="rfauto-contract overall architecture" src="../assets/contract-architecture-light.svg" width="100%" />
  </picture>
</p>
<p align="center"><em>Fig. 1. Overall layout of <code>rfauto-contract</code> (v1.10.0): strict YAML inputs and pre-flight bounds on the left, fast read-only network loaders and physical checks in the middle, and deterministic exit codes, HTML reports, and <code>.rfpack.zip</code> outputs on the right.</em></p>

---

## 1. Why Build a Dedicated Checker?

Whether you tune designs manually or let an AI agent drive an optimizer, RF projects fail in four familiar ways:

1. **Chasing impossible specs**: asking a solver for simultaneous three-port matching in a lossless reciprocal network, or exceeding Bode-Fano bandwidth or Chu-Harrington antenna limits, burns hours of compute for nothing.
2. **Hidden bugs inside `.sNp` files**: unconverged meshes, non-passive spikes sitting *between* sampled frequencies, wrong de-embedding delays, or broken noise-figure impedance transforms can look fine on a plot yet blow up circuit simulations.
3. **Quietly "fixing" bad data**: post-hoc passivity enforcement hides modeling mistakes rather than reporting them. Returning `PASS` when an assumption was never specified creates dangerous false confidence.
4. **Fabrication export mistakes**: a `25.4x` unit mismatch, a mirrored board (`det = -1`), cross-layer shorts, or an untrimmed backdrill stub can ruin hardware even when the original simulation passed.

---

## 2. How the Workflow Fits Together

Every check stays strictly read-only. YAML spec files are validated with Pydantic v2 (unknown keys and missing units fail right away), and an optional SHA-256 lock (`rfauto-contract lock`) catches accidental edits to targets.

```mermaid
flowchart LR
  subgraph S1["1. Before Simulation"]
    A["YAML Spec / Link Budget"] --> B["41 Physical Bounds<br/>Returns OUT_OF_SCOPE if assumptions are missing"]
  end
  subgraph S2["2. After Simulation or Lab Sweep"]
    C[".sNp / .ts / .cti / .mdf"] --> D["Fast Loader + 50 Ohm Renorm<br/>(Keeps and transforms NoiseData)"]
    D --> E["Passivity, Inter-Grid Spikes,<br/>Causality, Noise & 2K Stability"]
    D --> F["Filter Audit, VNA Fixtures<br/>& Calibration Error Checks"]
  end
  subgraph S3["3. Compare & Pre-Fab Signoff"]
    G["Two .sNp Files / X-Params / Load-Pull<br/>CAM Manifest / IPC-D-356A Netlist"] --> H["Separate Port Delay vs Real Mismatch<br/>Check Scale, Mirror, Opens/Shorts & SOA"]
  end
  B --> R["Exit Code 0 / 1 / 2 / 3<br/>JSON / Markdown / Offline HTML Report"]
  E --> R
  F --> R
  H --> R
```
<p align="center"><em>Fig. 2. Typical usage across three stages: screen unrealistic specs before simulating, check S-parameter health afterward, and verify consistency when comparing solvers or preparing Gerber/CAM packages.</em></p>

---

## 3. What It Checks (with Real UI Screenshots)

### 3.1 Pre-Simulation Physical Bounds (41/41 Built-In Rules with Strict Key Allowlist)

Rules are split into three tiers so hard physics and rough design guidance never get blurred together:

- **Hard laws (Tier-1)**: passivity, reciprocity, positive Foster reactance slope, and lossless reciprocal 3-port impossibility. Breaches return `HARD_VIOLATION` (`exit_code = 2`).
- **Conditional theoretical bounds (Tier-2)**: Bode-Fano, Nevanlinna-Pick, Chu-Harrington, Friis cascaded noise, stability circles, waveguide/microstrip cutoffs, and PA thermal/Doherty efficiency. Breaches return `FAIL` (`1`); missing preconditions honestly return `OUT_OF_SCOPE` (`exit_code = 1` when required evidence is missing or all bounds abstain).
- **Design cues (Tier-3)**: narrowband rules of thumb such as Cohn's approximation return `WARN` (`0`) within validity (`FBW <= 15%`, `FBW * Q_u > 1.0`, `order <= 64`) and `OUT_OF_SCOPE` (`COHN_LOW_QU_OUT_OF_SCOPE`) outside it.

Six bounds consume `.sNp` data directly (`B3`, `B5`, `B8`, `B11`, `B13`, `B14`); the other 35 run analytically before any solver starts (incl. `B41` `multiport_power_feasibility`), backed by 27 interactive trade-off curves and an independent per-rule 4-axis feasibility evaluation (`feasibility`).

<p align="center">
  <img alt="Lab Paper Bounds Studio showing live Doherty back-off efficiency curve" src="../assets/workbench-bounds-light.png" width="100%" />
</p>
<p align="center"><em>Fig. 3. Bounds calculator view (Lab Paper light theme): sliders update 27 live trade-off curves (shown: Doherty back-off efficiency vs. ideal Class-B) alongside cascaded link budgeting.</em></p>

### 3.2 S-Parameter Health, Noise, Causality, and Multi-Port Stability

- **Passivity between frequency points**: alongside vectorized pointwise `sigma_max` SVD, a Hamiltonian pencil imaginary-axis scan catches narrow passivity violations hiding *between* discrete sweep points. A deterministic 9-fault injector (`inject-fault`) stress-tests every detector.
- **Noise data that survives renormalization**: `[Noise Data]` is checked against Pospieszalski / Rothe-Dahlke and Bosma conditions. When renormalizing ports to 50 Ω, `core/renorm.py` preserves and Möbius-transforms `Gamma_opt` instead of silently dropping the noise table.
- **Multi-port stability**: `K`, `B1`, `mu1`, `mu2`, `mu_DD`, `mu_CC`, `MAG/MSG`, and Mason `U` work cleanly across `2K`-port networks (`4 / 8 / 12+` ports).
- **Causality and filter coupling checks**: vectorized Triverio-FDR and Bode-Blaschke checks flag non-causal advances while honestly abstaining on sharply truncated causal filters. `filter-audit` extracts poles, zeros, and `Q_u`, and only outputs a Cameron `N+2` coupling matrix (with optional bounded deterministic TRF local polish over passive closed-LHP poles) when passband return loss (`RL >= 8 dB`), conditioning, and residual error (`RMSE <= 0.05`) clear the gates.

<p align="center">
  <img alt="Bench Dark Inspect View with Smith Chart stability and noise circles" src="../assets/workbench-inspect-dark.png" width="100%" />
</p>
<p align="center"><em>Fig. 4. Single-file inspection view (Bench Dark theme): real NXP BFU520 <code>.s2p</code> measurement showing Smith Chart stability and noise circles, live impedance readout, S-matrix grid, and quick L-match synthesis.</em></p>

### 3.3 Comparing Two Solver Exports (Port Delay vs Real Divergence)

When HFSS and ADS (or simulation and VNA data) disagree, the cause is often a small reference-plane offset rather than a wrong model. `diff` estimates per-port delay shifts first and scores the remainder with IEEE Std 1597.1 FSV so you know whether to align ports or actually debug the model. It also supports opt-in `--symmetric`, `--fail-on-disagreement`, `--port-map`, `--auto-align-ports`, and `--arbitrate` alongside Touchstone `! Port[k]` / `!Data is not renormalized` metadata and `topology_class` RF synonyms.

<p align="center">
  <img alt="Bench Dark Compare View isolating a port reference-plane delay offset" src="../assets/workbench-compare-dark.png" width="100%" />
</p>
<p align="center"><em>Fig. 5. Dual-file comparison view: automatically separates a <code>P2: -4.00 ps</code> reference-plane delay offset so it is not misreported as a solver disagreement.</em></p>

### 3.4 Active Loops, Phased Arrays, Large-Signal Data, and CAM Signoff

- **Phased-array scan checks (`array-scan`)**: computes per-element active reflection `Gamma_m(theta, phi)`, scan-angle TARC, scan-blindness crossings, and reverse-power hazard points (`|Gamma_m| > 1`).
- **Multi-stage internal loop stability (`ndf-stability`)**: evaluates Platzker/Nyquist Normalized Determinant Functions (`NDF`) for single-loop, multi-stage, and loop-matrix inputs using branch-cut-free adjacent phase deltas and exact Cauchy winding, abstaining with `OUT_OF_SCOPE` when sampling is too coarse.
- **Raw X-parameter & Load-Pull checks (`large-signal`)**: reads `.xnp`, `.lp`, `.csv`, `.tsv`, and `.json` files to check non-finite entries, passive load circles (`|Gamma_L| <= 1`), energy conservation (`Pout <= Pin + Pdc + tol`), `PAE <= 100.1%`, `PAE <= DrainEff`, reported-vs-physical PAE consistency, small-signal agreement with `.s2p`, and junction-temperature SOA.
- **VNA fixtures & calibration (`fixture`, `trl-kit`, `vna-12term`)**: checks `2x-thru` (2P/4P), `1x-reflect`, `4n` fixtures, TRL kit singularities, and 12-term error boxes to separate fixture issues from the DUT itself.
- **Pre-fabrication checks (`cam-signoff`)**: accepts standalone `--cam-equiv-json` receipts without a manifest and audits geometric XOR/Hausdorff drift, unit scaling and mirror flips (`det = -1` -> `exit_code = 2`), standard 80-column `IPC-D-356A` open/short netlist LVS (`lvs.expected_nets` must enumerate all connected named nets incl. `GND`), backdrill stub resonances, etch/roughness impedance shifts, stitching-via pitch, and CAD-vs-CAM `.sNp` differences.
- **Zero-trust error-bar certification (`--accuracy-cert`)**: consumes neutral `zero_trust_error_bars_v1` JSON (or embedded `.rfpack.zip` `accuracy_certificate.json`) and evaluates exact nonlinear `|S| +/- dS` envelopes into 4 states (`CERTIFIED_PASS`, `AMBIGUOUS_WITHIN_ERROR_BAR`, `CERTIFIED_FAIL`, `UNESTIMATED_ERROR_BAR`), blocking signoff (`exit_code >= 1`, `signoff_eligible = false`) unless `CERTIFIED_PASS`.
- **System helpers & exchange bundles**: cascaded RF link `budget`, interval mixer `spurious` planning, PDN target-impedance checks, simplified analytical SI/PI eye/COM/ERL estimates, and SHA-256 verification for `.rfpack.zip` (`v1.0`) bundles.

---

## 4. Reading the Exit Codes

Whether you run checks by hand, inside CI, or through an AI coding agent, exit codes tell you exactly what to do next:

```mermaid
flowchart TD
  RUN["Run rfauto-contract"] --> Q3{"Malformed file or<br/>invalid YAML syntax?"}
  Q3 -- "Yes" --> E3["Exit 3<br/>Fix syntax, units, or key names and rerun"]
  Q3 -- "No" --> Q2{"Hard physics law broken,<br/>lock changed, or mirror/scale error?"}
  Q2 -- "Yes" --> E2["Exit 2 (Hard Error)<br/>Stop optimizing; fix model, mesh, or export"]
  Q2 -- "No" --> Q1{"Spec/yield missed, or<br/>conditional bound exceeded?"}
  Q1 -- "Yes" --> E1["Exit 1 (Fail)<br/>Read root_causes and margin to adjust design"]
  Q1 -- "No" --> QO{"Missing evidence /<br/>all-bounds OUT_OF_SCOPE?"}
  QO -- "Yes" --> EO["Exit 1 (OUT_OF_SCOPE)<br/>Supply missing evidence or preconditions"]
  QO -- "No" --> E0["Exit 0<br/>PASS or active-expected WARN"]
```
<p align="center"><em>Fig. 6. Exit-code decision flow. Missing required evidence, incomplete core forensics, and all-bounds <code>OUT_OF_SCOPE</code> return <code>exit_code = 1</code> — abstention is never treated as a proven pass.</em></p>

| Exit Code | Meaning | Typical Trigger | What to Do Next |
| :--- | :--- | :--- | :--- |
| **`0`** | Pass / Active-Expected Warn | Targets met, or auto-detected active amplifier expected `WARN` | Check per-rule `status` |
| **`1`** | Fail / Incomplete Evidence | Mask miss, yield miss, passive/Tier-2 fail, or `OUT_OF_SCOPE` | Review `root_causes`, `worst_freq_hz`, signed `margin`, or supply missing evidence |
| **`2`** | Hard Violation | Corrupt data, hard axiom breach, lock mismatch, mirror/scale bug | Stop optimizing immediately and fix the model or export |
| **`3`** | Input / Format Error | Bad YAML, missing units, unknown bound key (`41/41`), bad SPICE syntax | Correct the input file and run the check again |

---

## 5. Verified Numbers at a Glance

| Check | Measured Result | Notes |
| :--- | :--- | :--- |
| Physical bounds (`bounds/registry.py`) | **`41/41`** built-in (`41/41` strict allowlist) | `31` core RF + `10` system (`6` `.sNp` + `35` analytical); `40/40` SymPy-audited |
| Built-in self-test (`self-test`) | **`6/6 PASS`** | Known good/bad physics controls, zero external solver |
| Touchstone regression corpus | **`2,581`** tiered files | Fast pure-NumPy loader (`touchstone_fast.py`) |
| Fault injector detection (`inject-fault`) | **`9/9`** detected | Includes inter-grid passivity & mixed-mode mismatch |
| 16-port `.s16p` check time | **`0.0438 s`** (`8.19x` faster) | Batched SVD, TDR, and 2K-port stability |
| Real-world `.s2p/.s4p` hygiene corpus | **`252/252`** parsed, `0` warnings | Silenced misleading upstream enforcement warning |
| Tests, types & lint | **`710 passed, 0 failed, 0 skipped`**, `mypy 0/119`, `ruff 0` | Plus `25` MCP tools (`24` read-only + `rf_inject_fault`) & `29` plugin metrics |
| Active vs passive attribution | Cleanly separated | Never labels unconverged passive meshes as active gain |

---

## 6. What Worked, Pitfalls, and Falsified Approaches

### 6.1 What Worked Well
1. **Honest abstention (`OUT_OF_SCOPE`) over guessing**: requiring explicit assumptions (ground plane mode, passive linear matching, passband RL) removed most false alarms on real lab data.
2. **Checking SymPy formulas against live Python**: taking live code cross-checks from `2/40` to `40/40` immediately caught six subtle constant and branch discrepancies (`B7`, `B13`, `B15`, `B21`, `B30`, `B39`) that paper derivations alone missed.
3. **Fault injection as a safety net**: keeping 9 reproducible defect generators made it easy to prove diagnostics still catch subtle inter-grid and mixed-mode bugs after every refactor.
4. **Vectorizing batch paths**: replacing per-frequency Python loops with batched NumPy/SciPy routines sped up `.s16p` checks by `8.19x` with identical numerical output.

### 6.2 Negative Results & Falsified Approaches

| Approach We Tried / Dropped | What Actually Went Wrong | Replacement We Shipped |
| :--- | :--- | :--- |
| Pointwise-only passivity SVD | Missed narrow passivity violations hiding *between* discrete frequency samples | Hamiltonian pencil imaginary-axis scan + dedicated fault test |
| Unconditional Bode-Blaschke phase alerts | Falsely flagged a causal 5-pole Butterworth LPF (+20 ps) as non-causal | Steep-rolloff / DC-gap truncation guard -> honest abstention |
| Nonlinear Gauss-Newton `N+2` filter fitting | Hallucinated fake coupling matrices on mismatched (`RL < 8 dB`) or noisy curves | Analytical synthesis strictly gated by RL, conditioning & RMSE |
| Dropping `NoiseData` on renorm / flat extrapolation | Lost noise tables during `Z0` conversion and produced bogus `nf_50ohm_db` | Preserve and Möbius-transform `Gamma_opt` + domain/finite checks |
| Silent passivity enforcement & 2-port-only mixed mode | Masked broken EM meshes and mishandled 4/8/12-port differential networks | Read-only checks (`exit_code = 2`) + generalized 2K-port mixed mode |
| Ignoring unsupported SPICE controlled sources | Returned plausible-looking but wrong S-parameters for bad `.subckt` files | Strict continuation & syntax parsing returning `exit_code = 3` |

---

## 7. Current Status & Further Reading

- **Status — Feature-Complete (`v1.10.0`, Maintenance Mode)**: The 41 built-in bounds (`31 core_rf + 10 rf_system`) and post-simulation checks cover day-to-day passive, active, phased-array, packaging, large-signal, and pre-fabrication workflows (incl. Ruling 1 `diagnose` exit codes, Ruling 2 `41/41` strict bound keys, deep-notch `arbitration` telemetry with opt-in `--mag-floor-db`, explicit `band_hz` on all spec results, and `cam-signoff` extra/duplicate pin LVS checks). Rather than growing into an endless formula catalog, future updates are limited to bug fixes and instrument file compatibility.
- **Scope limits**: `si-pi` `COM/ERL` values are simplified analytical estimates, not full IEEE 802.3 certification simulations. Input files (`.sNp`, `.cti`, `.mdf`, `.xnp`, `.lp`, `.d356`, `.rfpack.zip`) are never altered in place. Zero LLM runtime dependency and zero reverse `import rfauto`.
- **More docs**: [`FIDELITY.md`](FIDELITY.md) (assumptions & blind spots for B1–B41) · [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md) · [`TUTORIAL.md`](TUTORIAL.md) · [`GITHUB_ACTION.md`](GITHUB_ACTION.md) · [`DOCS_SPEC.md`](DOCS_SPEC.md).
