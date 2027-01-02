---
name: rfauto-contract
description: Standalone RF/microwave physical contract verifier and zero-coupling rfauto family plugin for Touchstone (.s1p/.s2p/.s4p/.sNp/.ts/TS 2.1), CITIfile (.cti), and MDIF (.mdf) S-parameters & noise data, 41 built-in RF-Bounds rules (31 core_rf + 10 rf_system; 6 .sNp data-driven + 35 analytical pre-flight; strict 41/41 key allowlist) with 27 live Pareto curves, 29 plugin metrics, 2,581-file tiered Touchstone corpus, zero-skrf fast loading, inter-grid Hamiltonian passivity, Pospieszalski/Bosma noise axioms, Triverio-FDR & Bode-Blaschke causality, AAA undersampling & group delay, batched all-port TDR mm localization, T-10 gated filter forensics (`filter-audit`), IEEE 370-inspired 2P/4P fixture, `vna-12term` & `trl-kit` checks, manufacturing/IPC-D-356A LVS/RF-DFM/CAM equivalence signoff (`cam-signoff`), 9-fault physics injector, 2P & 2K-port mixed-mode stability (K/B1/mu1/mu2/mu_DD/mu_CC/circles/MAG/MSG), constraint-relaxation hints, per-port/mode violation blame, VNA GUM uncertainty margin classification, stateless batch verification, Cpk/Clopper-Pearson corners, 6-control referee self-test, HTML Dashboard, Loop Bench Web Workbench (v1.10.1), 24 read-only + 1 fixture-writing MCP tool (`rf_inject_fault`), and dual-solver arbitration (with deep-notch diagnostics & opt-in `--mag-floor-db`).
---

# `rfauto-contract` Agent Skill (`v1.10.1`)

Use `rfauto-contract` as a read-only, deterministic physics compiler when planning, auditing, or comparing RF/microwave designs. It runs standalone with zero EM solver coupling, zero LLM dependency, and zero `rfauto` imports, and auto-mounts into `rfauto` via Python `entry_points` (`rfauto.hooks`, `rfauto.exporters`, `rfauto.candidate_gates`).

## Core CLI Commands

1. **Zero-YAML instant X-Ray triage, fault injection, stability, TDR mm localization, IEEE 370 fixture forensics & batch verification**:
   ```bash
   rfauto-contract diagnose [<file.sNp|.ts|.cti|.mdf> | --preset bfu520] --origin em_simulation|vna_measurement|auto --eps-eff 3.48 --stability [--z-ref 50] [--diff-pairs 1,2;3,4] --json --html rf_reports/xray.html
   rfauto-contract inject-fault <in.sNp> --fault intergrid_non_passive --out rf_reports/fault.s2p --manifest rf_reports/manifest.json --json
   rfauto-contract filter-audit <filter.s2p> --json         # bounded deterministic TRF polish; strict RL>=8 dB, RMSE<=0.05
   rfauto-contract vna-12term <error_terms.json> --json
   rfauto-contract trl-kit <thru.s2p> <reflect.s1p> <line.s2p> --json
   rfauto-contract cam-signoff [<cam_manifest.json>] [--cam-equiv-json receipt.json] [--ipc356 test.d356] [--cad-snp cad.s2p --cam-snp cam.s2p] --json  # lvs.expected_nets must list all connected nets incl. GND
   rfauto-contract array-scan <array.sNp> --positions <pos.json> [--weights w.json] [--scan-angles-deg a.json] --theta-max-deg 60 --json
   rfauto-contract ndf-stability <ndf.json> --json
   rfauto-contract large-signal <data.xnp|.lp|.csv|.json> [--small-signal-s2p ref.s2p] [--rth R --tj-max T] --json
   rfauto-contract stability <file.sNp> [--diff-pairs 1,2;3,4] [--z-ref 50] --json
   rfauto-contract tdr <file.sNp> --eps-eff 3.48 --json
   rfauto-contract batch-verify <files...> --eps-eff 3.48 --stability --json
   rfauto-contract fixture <file> --mode 2x-thru|1x-reflect|4n|deembed --eps-eff 3.48 --json
   rfauto-contract batch-diagnose datasets/real_world [--origin auto|em_simulation|vna_measurement] [--origin-manifest origins.json|.csv] --workers 4
   ```
2. **Rule taxonomy, JSON Schema export, and local zero-CDN Web Workbench (`v1.10.1`)**:
   ```bash
   rfauto-contract rules --json
   rfauto-contract schema --kind contract|budget|cam --out schemas/rfauto_contract.schema.json
   rfauto-contract web --host 127.0.0.1 --port 8765
   ```
3. **Bootstrap, pre-flight bounds (no `.sNp` required), and full contract verification**:
   ```bash
   rfauto-contract inspect <file.sNp> --init -o rf_reports/rf-contract.yaml
   rfauto-contract bounds <rf-contract.yaml> --json
   rfauto-contract check <rf-contract.yaml> [--accuracy-cert cert.json] --format cli,json,markdown,html,junit,sarif --out-dir rf_reports/
   ```
   (Never name report/cache directories `contract/`; use `rf_reports/` and `.rfauto_contract_cache/`.)
4. **Diffs, tamper lock, benchmark suite validation & judge self-test**:
   ```bash
   rfauto-contract diff <base.sNp> <cand.sNp> --contract <rf-contract.yaml> [--arbitrate [--mag-floor-db -25.0]] [--symmetric] [--fail-on-disagreement] [--port-map 1,2] [--auto-align-ports] --markdown
   rfauto-contract diff-reports <base.json> <head.json> --markdown
   rfauto-contract lock <rf-contract.yaml>          # or --verify
   rfauto-contract validate-suite benchmarks/suite_v1 --strict
   rfauto-contract budget link.yaml --markdown --html rf_reports/budget.html --emit-contracts-dir rf_reports/stages/
   rfauto-contract self-test
   ```

## Exit Codes & Verdict Interpretation

| Exit | Meaning | Action |
| :--- | :--- | :--- |
| `0` | `PASS` (or auto-detected active-expected `WARN`) | Read `interpretation`: passivity/causality alone do not prove mask compliance. |
| `1` | `FAIL` / passive or Tier-2 fail / incomplete-evidence `OUT_OF_SCOPE` (`diff` preserves `0` unless `--fail-on-out-of-scope`) | Check `root_causes`, `worst_freq_hz`, signed `margin`, `remediation_hint` (`OUT_OF_SCOPE` = missing precondition/evidence, never pass). |
| `2` | `HARD_VIOLATION` (corrupt data, Tier-1 axiom) / lock tamper | Stop optimizing immediately; spec/data violates a hard axiom, data is corrupt, or lock changed. |
| `3` | Schema / unknown bound key / I/O / input error | Fix YAML syntax, units, unknown keys (`41/41` strict allowlist), or file path. |

**Anti-misleading rule**: On ferrite isolators, circulators, or active amplifiers, non-reciprocity is expected — declare `reciprocal: false` rather than forcing symmetry.

## Progressive References

- [`references/bounds-assumptions.md`](references/bounds-assumptions.md) — All 41 `RF-Bounds` rules (B1–B41), aliases, tiers, and preconditions.
- [`references/schema-reference.md`](references/schema-reference.md) — `rf-contract.yaml` fields, all 29 metrics, Web Workbench `v1.10.1` API, and 25 MCP tools (24 read-only + `rf_inject_fault` fixture writer) + 2 resources.
