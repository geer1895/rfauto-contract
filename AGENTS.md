# `AGENTS.md` — Rapid-Start Handbook for AI Coding Agents

Read-only, zero-solver, zero-LLM RF/microwave physical contract verifier and Touchstone `.sNp` forensic judge (`rfauto-contract`, CLI `rf-contract`, `v1.10.0`). **100% standalone**, GitHub-only (no PyPI).

## Core Task → Command Table

| Task | Command |
| :--- | :--- |
| Health check `.sNp`/`.ts`/`.cti`/`.mdf` (or bundled preset) | `rfauto-contract diagnose [<file> \| --preset bfu520] --origin vna_measurement\|em_simulation\|auto --eps-eff 3.48 --stability [--z-ref 50] [--diff-pairs 1,2;3,4] --strict --json` |
| Generate starter YAML / pre-flight bounds / full check | `rfauto-contract inspect <file.sNp> --init -o rf_reports/contract.yaml` / `bounds <file.yaml> --json` / `check <file.yaml> [--accuracy-cert cert.json] --format cli,json,markdown --out-dir rf_reports/` |
| Stability / TDR / Fixture / Filter forensics | `rfauto-contract stability <file.sNp> --json` / `tdr <file.sNp> --eps-eff 3.48 --json` / `fixture <file> --mode 2x-thru --json` / `filter-audit <filter.s2p> --json` (bounded deterministic TRF polish; strict `RL>=8 dB`, `RMSE<=0.05`) |
| Compare two solver exports (port-delay arbitration) | `rfauto-contract diff <base.sNp> <cand.sNp> [--arbitrate [--mag-floor-db -25.0]] [--symmetric] [--fail-on-disagreement] --markdown` |
| Batch audit / stateless verify / `.rfpack.zip` inspect | `rfauto-contract batch-diagnose <dir> [--origin-manifest origins.json\|.csv] --workers 4 --out rf_reports/batch.json` / `batch-verify <files...> --eps-eff 3.48 --stability --json` / `rfpack-inspect bundle.rfpack.zip --json` |
| Fault injector / referee self-test / local Web UI | `rfauto-contract inject-fault <in.sNp> --fault intergrid_non_passive --out rf_reports/fault.s2p --manifest rf_reports/manifest.json --json` / `self-test` / `web --host 127.0.0.1 --port 8765` |
| Domain tools (full flags in `SKILL.md` / `llms.txt`) | `feasibility`, `budget`, `si-pi`, `pdn`, `cam-signoff` (supports standalone `--cam-equiv-json`; `lvs.expected_nets` must list all connected nets incl. `GND`), `spurious`, `array-scan`, `ndf-stability`, `large-signal`, `vna-12term`, `trl-kit`, `rules --json` (`41` bounds, `29` metrics), `plugins --json`, `schema --kind contract\|budget\|cam` |

## Exit Code Contract

| Exit | Meaning | Agent Action |
| :--- | :--- | :--- |
| `0` | `PASS` (or auto-detected active-expected `WARN`) | Inspect per-rule `status` — never confuse `WARN` with full passive compliance. |
| `1` | `FAIL` (spec mask, yield, passive/Tier-2 fail) or incomplete-evidence `OUT_OF_SCOPE` (`diff` preserves `0` unless `--fail-on-out-of-scope`) | Read `root_causes`, `worst_freq_hz`, signed `margin`, and `remediation_hint` (`OUT_OF_SCOPE` = missing evidence, not proven pass). |
| `2` | `HARD_VIOLATION` (corrupt data, Tier-1 axiom) or lock mismatch | Stop optimizing; axiom violated, data corrupt, or tamper-lock changed. |
| `3` | Schema / unknown bound key / I/O / parse error | Fix YAML syntax, explicit units, unknown keys (`41/41` strict allowlist), or path. |

## Minimal Python API & Optional MCP

```python
from rfauto_contract.dsl import Contract
from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.integrations.mcp_server import rf_check_bounds, rf_check_contract, rf_audit_sparam, rf_diff_sparams, rf_audit_fixture

report = Contract("Filter Check").passive(2).verify("path/to/filter.s2p")
diag = diagnose_network(load_touchstone("path/to/file.s2p"), origin="em_simulation")
```

MCP (`24` read-only + `1` fixture-writing `rf_inject_fault` + `2` resources; full list in `SKILL.md`): install `pip install -e ".[mcp]"` (GitHub-only, no PyPI; or `git+https://github.com/geer1895/rfauto-contract.git@v1.10.0`), run `python -c "from rfauto_contract.integrations.mcp_server import run_stdio_server; run_stdio_server()"`.

## 9 Non-Negotiable Rules

1. **Never mutate source `.sNp`/`.cti`/`.mdf` files** and never silently apply "passivity enforcement" to hide bad simulations or calibration errors.
2. **Never invent missing preconditions** when a rule returns `OUT_OF_SCOPE` — report the abstention honestly or ask the user for the physical assumption.
3. **Never name output or cache folders `contract/`** — use `rf_reports/` and `.rfauto_contract_cache/`.
4. **Never add `import rfauto`** inside `src/rfauto_contract/` and **never add external CDN URLs** to `web/static/` or `reporters/html_singlefile.py`.
5. **Verify before finishing any code edit**: `rfauto-contract self-test`, `ruff check src tests datasets/build_physics_corpus.py`, `mypy src`, and `pytest -q`.
6. **Missing evidence is never a zero violation**: never return `signoff_eligible=True` / full-signoff `PASS` when `nominal` is missing (non-`bounds_only` specs), ports are unmeasured (`measured_mask`), band coverage is inadequate, or non-finite singularities (e.g. PDN poles) are filtered out; keep `execution_success`, `evidence_complete`, `physics_verified`, `spec_satisfied`, and `signoff_eligible` distinct.
7. **Consistent reference frames, units, and mathematical domains**: evaluate specs, GUM uncertainty, and exported masks under explicit units and unified power-wave reference impedance; probe interior extrema between Hamiltonian crossings; never round open NDF contours into hard RHP-pole violations; validate domain preconditions (MIMO singular value count, multi-band Bode-Fano integrals).
8. **Counterexample-first and metamorphic regressions**: every bug fix or new rule requires an independent failing counterexample with frozen ground truth before coding, plus metamorphic tests (spec reordering, `Z0` invariance, unmeasured placeholder perturbation, strictness monotonicity) and negative controls.
9. **No self-confirming validation & honest capability tiers**: never hand-stamp `contract_verified=True` or `physics_verified=True` on synthetic placeholders; freeze low-ROI rule sprawl while P0 correctness issues exist, keeping specialized tools progressively discoverable with explicit scope boundaries.

## Progressive Reference Map
- [`llms.txt`](llms.txt) · [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md) · [`docs/TECHNICAL_OVERVIEW_zh.md`](docs/TECHNICAL_OVERVIEW_zh.md) · [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md) (`.agents/skills/rfauto-contract/`) · [`docs/FIDELITY.md`](docs/FIDELITY.md) · [`docs/TUTORIAL.md`](docs/TUTORIAL.md) · [`docs/TUTORIAL_zh.md`](docs/TUTORIAL_zh.md) · [`docs/GITHUB_ACTION.md`](docs/GITHUB_ACTION.md) · [`docs/DOCS_SPEC.md`](docs/DOCS_SPEC.md)
