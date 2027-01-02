# `rf-contract.yaml` Schema Reference (`v1.10.1`, backward-compatible `schema_version: "0.1"`)

All models use `pydantic` v2 with `ConfigDict(extra="forbid")`. Paths resolve relative to the directory containing `rf-contract.yaml`. Supports `.s1p/.s2p/.sNp`, Touchstone 2.0/2.1 `.ts` (including 2-port noise blocks and mixed-mode), CITIfile (`.cti`/`.citi`), and MDIF (`.mdf`/`.mdif`).

## Supported Spec Metrics (29 plugin metrics via `MetricRegistry`)

- **Scalar / Port**: `s_db`, `s_mag`, `return_loss_db`, `s_phase_deg`, `phase_unwrap_deg`, `phase_linearity_deg`, `vswr`, `group_delay_s`, `group_delay_ns`, `group_delay_aaa_ns`, `group_delay_ripple_ps`, `passband_ripple_db`, `phase_balance_deg`, `ild_db`
- **4-port Mixed-Mode** (requires `device.differential_pairs`): `sdd_db`, `sdd_mag`, `scd_db`, `sdc_db`, `scc_db`, `icr_db`
- **Active 2-port & Noise**: `stability_k`, `stability_b1`, `stability_mu`, `stability_mu_prime`, `mason_u_db`, `mag_db`, `msg_db`, `nfmin_db`, `nf_50ohm_db`

## Forensics & Anti-Reward-Hacking Fields

- `device.artifact_origin`: `em_simulation` (strict) | `vna_measurement` (IEEE 370 tolerances + `PQMi`/`RQMi`)
- `forensics.check_causality`: Two-stage Triverio 5th-order Chebyshev-I FDR + DC/HF bounds + single-channel LHP VF confirmation (`causality_mode: warn | fail | off`)
- `forensics.check_undersampling`: Nyquist guard + median-delay peel + capped AAA barycentric gap & pole FWHM
- `forensics.min_freq_points` / `max_freq_step`: Contract-locked minimum sweep density
- `arbitration.max_port_delay_calibration` (default `"10 ps"`), `allow_port_polarity_flip_detect` (default `true`)
- **Zero-trust error-bar certification (`zero_trust_error_bars_v1`)**: pass `--accuracy-cert cert.json` to `check` (or embed `accuracy_certificate.json` in `.rfpack.zip`, nested or flat schema) for exact nonlinear `|S| +/- dS` certification (`CERTIFIED_PASS`, `AMBIGUOUS_WITHIN_ERROR_BAR`, `CERTIFIED_FAIL`, `UNESTIMATED_ERROR_BAR`); non-`CERTIFIED_PASS` blocks signoff (`exit_code >= 1`, `signoff_eligible=false`).
- **CAM signoff**: `cam-signoff` accepts standalone `--cam-equiv-json <receipt.json>` without a manifest; `lvs.expected_nets` must enumerate all connected named nets present in IPC-D-356A (including ground/power nets such as `GND`).

## Local Web Workbench API (`rfauto-contract web`)

- `GET /api/health` — Version and status check (`1.10.1`)
- `GET /api/catalog` — All 41 `RF-Bounds` rules (`31 core_rf` + `10 rf_system`), `27` Pareto curve flags, & `29` plugin metrics
- `GET /api/i18n` — Bilingual (`zh`/`en`) UI translation bundle
- `GET /api/showcase` — 3 curated quick-demo networks (auto-falls back to 3 in-memory analytical demos when no `datasets/` folder is present)
- `GET /api/datasets?q=&category=&n_ports=&source_origin=&band=&has_noise=&corner_family=&page=&page_size=` — Read-only paginated explorer over `real_world` (241) + `physics_corpus` (2,340)
- `POST /api/self-test` — Run 6 calibrated positive/negative physics controls
- `POST /api/diagnose` — Instant X-Ray diagnosis + interactive chart JSON (upload content or dataset filename)
- `POST /api/diff` — Dual-network comparison and optional solver arbitration
- `POST /api/lmatch` — Analytical L-section matching synthesis
- `POST /api/export` — Export YAML starter contract or single-file HTML report
- `POST /api/bounds` — Evaluate an `RF-Bounds` rule from JSON config + live Pareto curve data
- `POST /api/pareto` — Live Pareto curve samples for a given rule
- `POST /api/cascade` / `POST /api/budget` — Cascaded RF link budget analysis
- `POST /api/feasibility` — 4-bound pre-flight feasibility radar map
- `POST /api/verify` — Verify raw YAML contract against optional dataset / corner family
- `POST /api/batch` — Multi-file contract/forensics batch check

## MCP Server (25 Tools + 2 Resources)

- **24 read-only tools**: `rf_check_bounds`, `rf_check_contract`, `rf_audit_sparam`, `rf_diff_sparams`, `rf_calc_link_budget`, `rf_check_feasibility`, `rf_inspect_rfpack`, `rf_batch_diagnose`, `rf_check_corners`, `rf_synthesize_l_match`, `rf_audit_si_pi_channel`, `rf_audit_pdn_signoff`, `rf_audit_fixture`, `rf_analyze_stability`, `rf_verify_batch`, `rf_audit_filter`, `rf_plan_spurious`, `rf_audit_cam_signoff`, `rf_analyze_tdr`, `rf_audit_vna_12term`, `rf_audit_trl_kit`, `rf_audit_array_scan`, `rf_audit_ndf_stability`, `rf_audit_large_signal`
- **1 fixture-writing tool**: `rf_inject_fault`
- **2 resources**: `rfauto-contract://catalog/bounds`, `rfauto-contract://catalog/metrics`

## Benchmark & Utility CLI Commands

```bash
rfauto-contract rules [--json]
rfauto-contract diagnose <file.sNp|.ts|.cti|.mdf> [--origin em_simulation|vna_measurement] [--stability] [--z-ref 50] [--diff-pairs 1,2;3,4] [--strict] [--json] [--html out.html]
rfauto-contract batch-diagnose <dir> [--workers 4] [--no-cache] [--origin em_simulation|vna_measurement] [--out report.json]
rfauto-contract web [--host 127.0.0.1] [--port 8765] [--datasets datasets/real_world]
rfauto-contract diff-reports <base.json> <head.json> [--markdown]
rfauto-contract mutate-task <bandpass_filter|matching_rc|small_antenna|lna_stage> --count 5 --seed 42 --out-dir DIR
rfauto-contract validate-suite <dir_or_yaml> [--strict] [--json]
rfauto-contract score-runs <runs_dir> --k 1,5 [--cutoff YYYY-MM-DD] [--out leaderboard.json]
```
