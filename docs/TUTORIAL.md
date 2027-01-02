# Hands-On Tutorial (`rfauto-contract`)

[English](TUTORIAL.md) | [简体中文](TUTORIAL_zh.md)

Five short, copy-pasteable walkthroughs using the real Touchstone datasets included in this repository. No EM solver, no commercial license, and no API key required.

---

## 1. Five-Second Touchstone X-Ray Triage

Inspect an active NXP BFU520 transistor measurement (including noise block) and generate a zero-CDN interactive HTML report:

```bash
rfauto-contract diagnose datasets/real_world/BFU520_05V0_010mA_NF_SP.s2p \
  --origin vna_measurement \
  --html rf_reports/bfu520_xray.html
```

Or launch the local Web Workbench (two themes, `zh`/`en`, zero external CDN):

```bash
rfauto-contract web --host 127.0.0.1 --port 8765
```

Inside **① Inspect**, you can toggle split/overlay S-parameter panes, pin a dashed **Memory Trace**, click anywhere on the **Smith Chart** to probe `Z / Y / VSWR / L·C`, inspect **Edwards-Sinsky `μ/μ'` + `NFmin`**, view the **N×N S-Matrix grid**, and synthesize exact 2-element **L-match** networks.

---

## 2. Bootstrap a Declarative `rf-contract.yaml`

Generate a valid starter contract from any existing `.sNp` file in five seconds:

```bash
rfauto-contract inspect datasets/real_world/data_ring_slot.s2p --init -o rf_reports/ring_slot.yaml
```

A minimal contract looks like this:

```yaml
schema_version: "0.1"
name: "Ring Slot W-Band Return Loss"
device:
  passive: true
  reciprocal: true
  num_ports: 2
specs:
  - id: s11_band
    metric: s_db
    port_out: 1
    port_in: 1
    band: ["83 GHz", "90 GHz"]
    op: "<="
    limit: "-10 dB"
forensics:
  check_passivity: true
  check_reciprocity: true
  check_causality: true
  causality_mode: warn
```

Run it from the CLI:

```bash
rfauto-contract check rf_reports/ring_slot.yaml --format cli,json,markdown --out-dir rf_reports/
```

Exit codes are strictly standardized:
- `0`: pass (or auto-detected active-expected `WARN`)
- `1`: spec mask, corner yield, passive/Tier-2 fail, or incomplete-evidence `OUT_OF_SCOPE` abstention
- `2`: corrupt data or Tier 1 hard physics violation (e.g., energy conservation or lossless 3-port axiom)
- `3`: YAML schema error, unknown bound configuration key (`41/41` strict allowlist), or unreadable file

> **Never name your output folder `contract/`** — shell cleanup commands like `rm -rf contract` can delete it accidentally. Use `rf_reports/` (the default) and `.rfauto_contract_cache/`.

---

## 3. Pre-Flight Physics Bounds Screening (Before Running EM)

Screen an impossible specification in milliseconds without launching any simulator:

```bash
rfauto-contract bounds benchmarks/suite_v1/L1_01_rc_matching.yaml
```

*(Uses canonical `matching_network_lossless: true`, `load_type: parallel_rc`, and `target_s11_db: -10.0`; removing `matching_network_lossless` returns `OUT_OF_SCOPE` cleanly — demonstrating the Assumptions-as-Code refusal guard.)*

Or use the Python fluent API:

```python
from rfauto_contract.dsl import Contract

report = (
    Contract("My 2-Port Device")
    .passive(2)
    .verify("datasets/real_world/data_ring_slot.s2p")
)
print(report.overall_status.value, report.exit_code)
```

List all **41 built-in `RF-Bounds` rules** (`31 core_rf` + `10 rf_system`) and 29 declarative metrics:

```bash
rfauto-contract rules
```

Open **② Bounds** in the Web Workbench to drag interactive parameter sliders and watch any of the **27 live Pareto trade-off curves** update in real time.

---

## 4. Multi-Corner PVT Yield & Cross-Solver Delay Arbitration

Evaluate a 20-corner 5G n77 bandpass filter family (`n77_bpf_5g`) directly in the Web Workbench (**④ Contract → Corner Yield Batch → Load 20-Corner 5G BPF**) to inspect:
- Pass rate (`yield_rate`)
- Exact one-sided **95% Clopper-Pearson lower confidence bound** (`LCB95`)
- Process capability index (`Cpk`)
- Worst failing corner envelope overlaid with forbidden red mask zones

For cross-solver comparison (e.g., HFSS vs openEMS or two mesh revisions):

```bash
rfauto-contract diff \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p \
  --markdown
```

Or open **③ Compare → Port-Delay Pair** in the Web Workbench to see the decoupled arbitration verdict distinguish a pure port reference-plane offset (`PORT_REFERENCE_OFFSET_OR_FLIP`, `P2: -4.00 ps`) from genuine solver divergence (`SOLVER_DIVERGENCE`).

---

## 5. CI Gates, `pytest`, Read-Only MCP, & `rfauto` Mounting

### Referee Self-Test (6 Calibrated Positive/Negative Controls)
```bash
rfauto-contract self-test
```

### GitHub Actions PR Gate
Reuse `.github/actions/rfauto-contract-gate/action.yml` in your workflow to run `self-test`, verify contracts, post a Markdown summary to `$GITHUB_STEP_SUMMARY`, and optionally upload `report.sarif`.

### `pytest` Plugin
```bash
pytest --rf-contract path/to/rf-contract.yaml
```

### Optional MCP Server (25 Atomic Tools: 24 Read-Only + 1 Fixture Writer)
```bash
pip install -e ".[mcp]"
# Or from GitHub tag (never PyPI):
# pip install "rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.10.1"
```
Exposes 24 strictly read-only MCP tools plus 1 fixture-writing tool (`rf_inject_fault`): `rf_check_bounds`, `rf_check_contract`, `rf_audit_sparam`, `rf_diff_sparams`, `rf_calc_link_budget`, `rf_check_feasibility`, `rf_inspect_rfpack`, `rf_batch_diagnose`, `rf_check_corners`, `rf_synthesize_l_match`, `rf_audit_si_pi_channel`, `rf_audit_pdn_signoff`, `rf_audit_fixture`, `rf_inject_fault`, `rf_analyze_stability`, `rf_verify_batch`, `rf_audit_filter`, `rf_plan_spurious`, `rf_audit_cam_signoff`, `rf_analyze_tdr`, `rf_audit_vna_12term`, `rf_audit_trl_kit`, `rf_audit_array_scan`, `rf_audit_ndf_stability`, and `rf_audit_large_signal`, plus 2 catalog resources (`rfauto-contract://catalog/bounds`, `rfauto-contract://catalog/metrics`).

### Zero-Coupling `rfauto` Host Plugin
Installing `rfauto-contract` in the same Python environment as `rfauto` automatically registers three pre-instantiated `entry_points`:
- `rfauto.hooks` → `contract` (`pre_solve`, `post_solve`, `arbitrate`)
- `rfauto.exporters` → `contract-report` (`html`, `json`, `markdown`, `sarif`, `junit`)
- `rfauto.candidate_gates` → `rfauto_contract` (strictly `dict[str, bool]`)

No `import rfauto` exists anywhere inside `src/rfauto_contract/`.
