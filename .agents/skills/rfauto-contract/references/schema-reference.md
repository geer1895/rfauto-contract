# `rf-contract.yaml` Schema Reference (`v0.5.0`, backward-compatible `schema_version: "0.1"`)

All models use `pydantic` v2 with `ConfigDict(extra="forbid")`. Paths resolve relative to the directory containing `rf-contract.yaml`. Supports `.s1p/.s2p/.sNp` and Touchstone 2.0 `.ts` (including 2-port noise blocks).

## Supported Spec Metrics (26 plugin metrics via `MetricRegistry`)

- **Scalar / Port**: `s_db`, `s_mag`, `return_loss_db`, `s_phase_deg`, `phase_unwrap_deg`, `vswr`, `group_delay_s`, `group_delay_ns`, `group_delay_ripple_ps`, `passband_ripple_db`, `phase_balance_deg`, `ild_db`
- **4-port Mixed-Mode** (requires `device.differential_pairs`): `sdd_db`, `sdd_mag`, `scd_db`, `sdc_db`, `scc_db`, `icr_db`
- **Active 2-port & Noise**: `stability_k`, `stability_mu`, `stability_mu_prime`, `mason_u_db`, `mag_db`, `msg_db`, `nfmin_db`, `nf_50ohm_db`

## Forensics & Anti-Reward-Hacking Fields

- `device.artifact_origin`: `em_simulation` (strict) | `vna_measurement` (IEEE 370 tolerances + `PQMi`/`RQMi`)
- `forensics.check_causality`: Two-stage Triverio 5th-order Chebyshev-I FDR + DC/HF bounds + single-channel LHP VF confirmation (`causality_mode: warn | fail | off`)
- `forensics.check_undersampling`: Nyquist guard + median-delay peel + capped AAA barycentric gap & pole FWHM
- `forensics.min_freq_points` / `max_freq_step`: Contract-locked minimum sweep density
- `arbitration.max_port_delay_calibration` (default `"10 ps"`), `allow_port_polarity_flip_detect` (default `true`)

## Local Web Workbench API (`rfauto-contract web` / `serve`)

- `GET /api/health` — Version and status check (`0.5.0`)
- `GET /api/catalog` — All 40 `RF-Bounds` rules (`30 core_rf` + `10 rf_system`), `27` Pareto curve flags, & `26` plugin metrics
- `GET /api/i18n` — Bilingual (`zh`/`en`) UI translation bundle
- `GET /api/showcase` — 3 curated quick-demo networks (auto-falls back to 3 in-memory analytical demos when no `datasets/` folder is present)
- `GET /api/datasets?q=&category=&n_ports=&source_origin=&band=&has_noise=&corner_family=&page=&page_size=` — Read-only paginated explorer over `real_world` (241) + `physics_corpus` (2,340)
- `POST /api/self-test` — Run 6 calibrated positive/negative physics controls
- `POST /api/diagnose` — Instant X-Ray diagnosis + interactive chart JSON (upload content or dataset filename)
- `POST /api/bounds` — Evaluate an `RF-Bounds` rule from JSON config + live Pareto curve data
- `POST /api/verify` — Verify raw YAML contract against optional dataset / corner family

## Benchmark & Utility CLI Commands

```bash
rfauto-contract rules [--json]
rfauto-contract diagnose <file.sNp|.ts> [--origin em_simulation|vna_measurement] [--json] [--html out.html]
rfauto-contract batch-diagnose <dir> [--workers 4] [--no-cache] [--origin em_simulation|vna_measurement] [--json]
rfauto-contract web [--host 127.0.0.1] [--port 8765] [--datasets-dir datasets/real_world]   # alias: serve
rfauto-contract diff-reports <base.json> <head.json> [--markdown]
rfauto-contract mutate-task <bandpass_filter|matching_rc|small_antenna|lna_stage> --count 5 --seed 42 --out-dir DIR
rfauto-contract validate-suite <dir_or_yaml> [--strict] [--json]
rfauto-contract score-runs <runs_dir> --k 1,5 [--cutoff YYYY-MM-DD] [--out leaderboard.json]
```
