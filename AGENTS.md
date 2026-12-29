# `AGENTS.md` — Rapid-Start Handbook for AI Coding Agents

Read-only, zero-solver, zero-LLM RF/microwave physical contract verifier and Touchstone `.sNp` forensic judge (`rfauto-contract`, CLI alias `rf-contract`, `v1.9.1`). Part of the decoupled **RFAuto** ecosystem; 100% standalone.

## Task → Command Decision Table

| Task | Exact Command |
| :--- | :--- |
| Instant health check on any `.sNp` / `.ts` / `.cti` / `.mdf` file (no YAML needed) | `rfauto-contract diagnose <file> --origin vna_measurement --eps-eff 3.48 --stability [--z-ref 50] [--diff-pairs 1,2;3,4] --strict --json` |
| Deterministic 9-fault physics injector + ground-truth manifest | `rfauto-contract inject-fault <in.sNp> --fault intergrid_non_passive --out rf_reports/fault.s2p --manifest rf_reports/manifest.json --json` |
| Read-only filter forensics (poles/zeros, `Q_u`, T-10 gated Cameron `N+2`) | `rfauto-contract filter-audit <filter.s2p> --json` |
| Audit 12-term VNA error box coefficients (JSON) | `rfauto-contract vna-12term <error_terms.json> --json` |
| Audit 3-standard TRL calibration kit (Thru/Reflect/Line) | `rfauto-contract trl-kit <thru.s2p> <reflect.s1p> <line.s2p> --json` |
| 2-port stability (`K`/`B1`/`mu1`/`mu2`/circles/`MAG`/`MSG`) & N-port passivity check | `rfauto-contract stability <file.sNp> [--diff-pairs 1,2;3,4] [--z-ref 50] --json` |
| TDR impedance profile & mm-precision discontinuity localization | `rfauto-contract tdr <file.sNp> --eps-eff 3.48 --json` |
| Stateless low-latency batch verifier (zero disk cache) | `rfauto-contract batch-verify <files...> --eps-eff 3.48 --stability --json` |
| IEEE Std 370 fixture & de-embedding quality forensics | `rfauto-contract fixture <file> --mode 2x-thru --json` |
| Parallel batch audit across a folder (SHA-256 cached) | `rfauto-contract batch-diagnose <dir> --workers 4 --out rf_reports/batch.json` |
| Generate starter `rf-contract.yaml` in 5 seconds | `rfauto-contract inspect <file.sNp> --init -o rf_reports/contract.yaml` |
| Pre-flight physics bounds check (no `.sNp` required) | `rfauto-contract bounds <file.yaml> --json` |
| Full contract check (bounds + forensics + masks + corners + diff) | `rfauto-contract check <file.yaml> --format cli,json,markdown --out-dir rf_reports/` |
| Compare two solver exports with port-delay arbitration | `rfauto-contract diff <base.sNp> <cand.sNp> [--arbitrate] [--symmetric] [--fail-on-disagreement] [--port-map 1,2] [--auto-align-ports] --markdown` |
| Launch local zero-CDN Web Workbench (`zh`/`en`, dark/light) | `rfauto-contract web --host 127.0.0.1 --port 8765` |
| Pre-flight feasibility radar map (4 coupled canonical bounds) | `rfauto-contract feasibility --f-ghz 3.5 --bw-frac 0.06 --out rf_reports/feas.json --html rf_reports/feas.html` |
| Validate & inspect neutral `.rfpack.zip` bundle | `rfauto-contract rfpack-inspect bundle.rfpack.zip --json --html rf_reports/report.html` |
| Evaluate cascaded RF link budget (Gain/NF/IIP3/SFDR/MDS/EVM/ADC) | `rfauto-contract budget examples/link_budget_demo.yaml --markdown --html rf_reports/budget.html --emit-contracts-dir rf_reports/stages/` |
| SI/PI transient eye & simplified analytical COM/ERL signoff (`.s2p`/`.s4p`/`.subckt`) | `rfauto-contract si-pi channel.s4p --bit-rate-gbps 112 --modulation pam4 --json` |
| PDN target impedance & anti-resonance signoff (`.s1p`/`.s2p`) | `rfauto-contract pdn pdn.s2p --vdd-v 1.0 --delta-i-max-a 10 --json` |
| Manufacturing, IPC-D-356A LVS, RF-DFM & CAD/CAM equivalence signoff | `rfauto-contract cam-signoff <manifest.json> [--ipc356 test.d356] [--cad-snp cad.s2p --cam-snp cam.s2p] --json` |
| Mixer spurious planning (interval arithmetic) | `rfauto-contract spurious --f-rf-min-ghz 2.4 --f-rf-max-ghz 2.5 --f-if-min-ghz 0.4 --f-if-max-ghz 0.45 --json` |
| Phased-array Active Reflection Coefficient (ARC), TARC & scan-blindness check | `rfauto-contract array-scan <array.sNp> --positions <pos.json> [--weights w.json] [--scan-angles-deg a.json] --theta-max-deg 60 --json` |
| Internal multi-stage loop stability (NDF / Cauchy winding, GM/PM) | `rfauto-contract ndf-stability <ndf.json> --json` |
| Raw X-parameter (`.xnp`) or Load-Pull (`.lp`/`.csv`/`.json`) forensics | `rfauto-contract large-signal <data> [--small-signal-s2p ref.s2p] [--rth R --tj-max T] --json` |
| Referee self-test (6 positive/negative physics controls) | `rfauto-contract self-test` |
| List all 4 `entry_points`-backed plugin registries (`bounds`, `metrics`, `checks`, `formats`) | `rfauto-contract plugins --json` |

Other utilities: `rfauto-contract rules --json` (`40` bounds = `6` `.sNp` data-driven + `34` analytical pre-flight, `29` metrics), `rfauto-contract schema --kind contract|budget|cam --out schema.json`, `rfauto-contract lock <file.yaml>`, `rfauto-contract validate-suite benchmarks/suite_v1 --strict`, `rfauto-contract version`.

## Exit Code Contract

| Exit | Meaning | Agent Action |
| :--- | :--- | :--- |
| `0` | `PASS` (or `OUT_OF_SCOPE` / Tier-3 `WARN`) | Check `status` per rule — `OUT_OF_SCOPE` means a precondition was missing, not a proven pass. |
| `1` | `FAIL` (spec mask, yield, or Tier-2 conditional bound) | Read `root_causes`, `worst_freq_hz`, signed `margin` (positive = safe), and `remediation_hint`. |
| `2` | `HARD_VIOLATION` (Tier-1 axiom) or tamper-lock mismatch | Stop optimizing; data or target violates energy/reciprocity/causality axioms or lock changed. |
| `3` | Schema / I/O / parse error | Fix YAML syntax, explicit units, unknown keys (`extra="forbid"`), or file path. |

## Minimal Python API Recipes

```python
# 1. Fluent contract DSL
from rfauto_contract.dsl import Contract
report = Contract("Filter Check").passive(2).verify("path/to/filter.s2p")

# 2. Direct in-memory diagnosis (supports .sNp, .ts, .cti, .mdf, TS 2.1 mixed-mode)
from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.services.diagnosis import diagnose_network
diag = diagnose_network(load_touchstone("path/to/file.s2p"), origin="em_simulation")

# 3. Direct read-only MCP tool functions (no MCP SDK needed)
from rfauto_contract.integrations.mcp_server import (
    rf_check_bounds, rf_check_contract, rf_audit_sparam, rf_diff_sparams, rf_audit_fixture,
)
```

## Optional MCP Server (24 Read-Only + 1 Fixture-Writing Tool + 2 Resources)

Install with `pip install -e ".[mcp]"` (GitHub-only, no PyPI; or `git+https://github.com/geer1895/rfauto-contract.git@v1.9.1`), then run via stdio:

```bash
python -c "from rfauto_contract.integrations.mcp_server import run_stdio_server; run_stdio_server()"
```

Tools (`rf_inject_fault` is the sole file-generating fixture tool; all others are read-only): `rf_check_bounds`, `rf_check_contract`, `rf_audit_sparam`, `rf_diff_sparams`, `rf_calc_link_budget`, `rf_check_feasibility`, `rf_inspect_rfpack`, `rf_batch_diagnose`, `rf_check_corners`, `rf_synthesize_l_match`, `rf_audit_si_pi_channel`, `rf_audit_pdn_signoff`, `rf_audit_fixture`, `rf_inject_fault`, `rf_analyze_stability`, `rf_verify_batch`, `rf_audit_filter`, `rf_plan_spurious`, `rf_audit_cam_signoff`, `rf_analyze_tdr`, `rf_audit_vna_12term`, `rf_audit_trl_kit`, `rf_audit_array_scan`, `rf_audit_ndf_stability`, `rf_audit_large_signal`.
Resources: `rfauto-contract://catalog/bounds`, `rfauto-contract://catalog/metrics`.

## 9 Non-Negotiable Rules

1. **Never mutate source `.sNp`/`.cti`/`.mdf` files** and never silently apply "passivity enforcement" to hide bad simulations or calibration errors.
2. **Never invent missing preconditions** when a rule returns `OUT_OF_SCOPE` — report the abstention honestly or ask the user for the physical assumption (e.g., `ground_plane_mode`, `mu_static`, `passive_lti_matching`).
3. **Never name output or cache folders `contract/`** — shell cleanups like `rm -rf contract` can delete them. Use `rf_reports/` and `.rfauto_contract_cache/`.
4. **Never add `import rfauto`** inside `src/rfauto_contract/` (zero-coupling boundary) and **never add external CDN URLs** to `src/rfauto_contract/web/static/` or `reporters/html_singlefile.py`.
5. **Verify before finishing any code edit**: run `rfauto-contract self-test`, `ruff check src tests datasets/build_physics_corpus.py`, `mypy src`, and `pytest -q`.
6. **Missing evidence is never a zero violation**: never return full-signoff `PASS` (`signoff_eligible=True`) when `nominal` is missing (for non-`bounds_only` specs), ports are unmeasured (`measured_mask`), band coverage is inadequate, or non-finite singularities (e.g. PDN anti-resonance poles) are filtered out; keep `execution_success`, `evidence_complete`, `physics_verified`, `spec_satisfied`, and `signoff_eligible` distinct.
7. **Enforce consistent reference frames, units, and mathematical domains**: evaluate specs, GUM uncertainty, and exported masks under explicit units and unified power-wave reference impedance; probe interior extrema between Hamiltonian crossings; never round open NDF contours into hard RHP-pole violations; validate domain preconditions (e.g. MIMO singular value count, multi-band Bode-Fano integrals).
8. **Counterexample-first and metamorphic regressions**: every bug fix or new rule requires an independent failing counterexample with frozen physical ground truth before coding, plus metamorphic tests (spec reordering, reference-impedance invariance, unmeasured placeholder perturbation, strictness monotonicity) and negative controls preventing false rejections.
9. **No self-confirming validation & honest capability tiers**: never hand-stamp `contract_verified=True` or `physics_verified=True` on synthetic placeholders to claim end-to-end verification; freeze low-ROI rule sprawl while P0 correctness issues exist, keeping specialized domain tools progressively discoverable with explicit scope boundaries.

## Progressive Reference Map

- Machine-readable repo index for LLMs/Agents: [`llms.txt`](llms.txt)
- Illustrated high-level architecture overview: [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md) · [`docs/TECHNICAL_OVERVIEW_zh.md`](docs/TECHNICAL_OVERVIEW_zh.md)
- Deep skill instructions & rule tables: [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md) (mirrored at `.agents/skills/rfauto-contract/`)
- Exact physics tiers, assumptions & blind spots (B1–B40): [`docs/FIDELITY.md`](docs/FIDELITY.md)
- Hands-on walkthroughs: [`docs/TUTORIAL.md`](docs/TUTORIAL.md) · [`docs/TUTORIAL_zh.md`](docs/TUTORIAL_zh.md)
- Composite GitHub Action guide: [`docs/GITHUB_ACTION.md`](docs/GITHUB_ACTION.md)
- Ecosystem documentation standard: [`docs/DOCS_SPEC.md`](docs/DOCS_SPEC.md)
