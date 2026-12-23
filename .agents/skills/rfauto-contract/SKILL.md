---
name: rfauto-contract
description: Standalone RF/microwave physical contract verifier and zero-coupling rfauto family plugin for Touchstone (.s1p/.s2p/.s4p/.sNp/.ts/TS 2.1), CITIfile (.cti), and MDIF (.mdf) S-parameters & noise data, 40 SymPy-verified RF-Bounds rules (30 core_rf + 10 rf_system; 6 .sNp data-driven + 34 analytical pre-flight) with 27 live Pareto curves, 26 plugin metrics, 2,581-file tiered Touchstone corpus, zero-skrf fast loading, Triverio-FDR causality, AAA undersampling, TDR & IEEE 370 fixture forensics, Cpk/Clopper-Pearson corners, 6-control referee self-test, HTML Dashboard, Loop Bench Web Workbench (v1.0.0), 13 read-only MCP tools, and dual-solver arbitration.
---

# `rfauto-contract` Agent Skill (`v1.0.0`)

Use `rfauto-contract` as a read-only, deterministic physics compiler when planning, auditing, or comparing RF/microwave designs. It runs standalone with zero EM solver coupling, zero LLM dependency, and zero `rfauto` imports, and auto-mounts into `rfauto` via Python `entry_points` (`rfauto.hooks`, `rfauto.exporters`, `rfauto.candidate_gates`).

## Core CLI Commands

1. **Zero-YAML instant X-Ray triage, IEEE 370 fixture forensics & parallel batch audit (with SHA-256 cache)**:
   ```bash
   rfauto-contract diagnose <file.sNp|.ts|.cti|.mdf> --origin em_simulation|vna_measurement --json --html rf_reports/xray.html
   rfauto-contract fixture <file> --mode 2x-thru|1x-reflect|4n|deembed --json
   rfauto-contract batch-diagnose datasets/real_world --workers 4
   ```
2. **Rule taxonomy, JSON Schema export, and local zero-CDN Web Workbench (`v1.0.0`)**:
   ```bash
   rfauto-contract rules --json
   rfauto-contract schema --out schemas/rfauto_contract.schema.json
   rfauto-contract web --host 127.0.0.1 --port 8765   # alias: serve
   ```
3. **Bootstrap, pre-flight bounds (no `.sNp` required), and full contract verification**:
   ```bash
   rfauto-contract inspect <file.sNp> --init -o rf_reports/rf-contract.yaml
   rfauto-contract bounds <rf-contract.yaml> --json
   rfauto-contract check <rf-contract.yaml> --format cli,json,markdown,html,junit,sarif --out-dir rf_reports/
   ```
   (Never name report/cache directories `contract/`; use `rf_reports/` and `.rfauto_contract_cache/`.)
4. **Diffs, tamper lock, benchmark suite validation & judge self-test**:
   ```bash
   rfauto-contract diff <base.sNp> <cand.sNp> --contract <rf-contract.yaml> --markdown
   rfauto-contract diff-reports <base.json> <head.json> --markdown
   rfauto-contract lock <rf-contract.yaml>          # or --verify
   rfauto-contract validate-suite benchmarks/suite_v1 --strict
   rfauto-contract budget link.yaml --markdown --html rf_reports/budget.html --emit-contracts-dir rf_reports/stages/
   rfauto-contract self-test
   ```

## Exit Codes & Verdict Interpretation

| Exit | Meaning | Action |
| :--- | :--- | :--- |
| `0` | `PASS` (or `OUT_OF_SCOPE` / Tier-3 `WARN`) | Read `interpretation`: passivity/causality alone do not prove mask compliance; `OUT_OF_SCOPE` means a precondition was missing. |
| `1` | `FAIL` / `CONDITIONAL_BOUND` (Tier 2) | Check `root_causes`, `worst_freq_hz`, signed `margin`, `remediation_hint`. |
| `2` | `HARD_VIOLATION` (Tier 1) / lock tamper | Stop optimizing immediately; spec/data violates a hard axiom or lock changed. |
| `3` | Schema / I/O / input error | Fix YAML syntax, units, unknown keys (`extra="forbid"`), or file path. |

**Anti-misleading rule**: On ferrite isolators, circulators, or active amplifiers, non-reciprocity is expected — declare `reciprocal: false` rather than forcing symmetry.

## Progressive References

- [`references/bounds-assumptions.md`](references/bounds-assumptions.md) — All 40 `RF-Bounds` rules (B1–B40), aliases, tiers, and preconditions.
- [`references/schema-reference.md`](references/schema-reference.md) — `rf-contract.yaml` fields, all 26 metrics, Web Workbench `v1.0.0` API, and 13 MCP tools + 2 resources.
