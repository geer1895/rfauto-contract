# Changelog

All notable changes to `rfauto-contract` (formerly `rf-contract`) are documented in this file.

## [1.10.1] - 2027-01-02

### Fixed (CI Typing Compatibility on Python 3.12 / 3.13)
- **NumPy `z0_real` mypy annotation (`services/diagnosis.py`)**: explicitly annotated `z0_real: npt.NDArray[np.float64] = np.asarray(net.z0_matrix().real, dtype=np.float64)` to fix `[var-annotated]` reported by `mypy src` on Python 3.12 / 3.13 CI runners. Zero runtime behavior change.

## [1.10.0] - 2027-01-02

### Fixed & Polished (Cold-Start UX, Ruling 1 CLI/MCP Parity & Wave 9+A Hardening)
- **CLI `diagnose` vs MCP `rf_audit_sparam` Ruling 1 parity (`integrations/mcp_server.py`)**: aligned `rf_audit_sparam` exit codes (`FAIL/rc=1` for passive excess, `rc=2` only for corrupt `integrity`/`noise_integrity`, `WARN/rc=0` for active-expected gain) and added `has_hard_violation`.
- **Wheel-safe Quickstart & `python -m rfauto_contract` (`__main__.py`, `services/presets.py`, `integrations/cli_commands/inspect_cmds.py`)**: added `python -m rfauto_contract`, `diagnose --preset {bfu520,data_delay_short,data_ro_1}`, and `diagnose --list-presets`; updated `README.md` / `README_zh.md` 60-Second Quickstart to run from any empty directory with zero `datasets/` clone required.
- **Readable Rich CLI table & unified `OUT_OF_SCOPE` `reason_code` (`reporters/cli_rich.py`, `checks/causality.py`, `services/diagnosis.py`)**: widened Rich layout (`width=132`, compact `Tier` & `Meas / Lim` columns) so `Message` is no longer truncated to ~5 chars; populated `details.reason_code` on all `checks.causality` `OUT_OF_SCOPE` branches; added `--z-ref 50` hint on unrenormalized VNA warnings.
- **Honest Web UI wheel copy & stale `40` -> `41` fixes**: replaced hardcoded `2,580+` / `2,581` wheel UI copy (`state.js` defaults `dsTotalAvailable: 3`, updated dynamically when a local corpus is mounted); fixed stale `40` -> `41` (`31 core_rf + 10 rf_system`) docstrings in `contract_cmds.py`, `presets.py`, `catalog.py`, and `mcp_server.py`.
- **Consolidated Wave 9+A & `--origin auto` / `--origin-manifest` changes**: fail-closed `zero_trust_error_bars_v1` (`D-01`: requires `discrete_amr_delta_s > 0` and `solver_residual_bound > 0`, rejects in-band `0.0` bars), FSV `<4` sample `INSUFFICIENT_SAMPLES` + `fsv_convention` (`D-02`), `touchstone_fast` `NON_FINITE_DATA` warning + `diff` non-finite `rc=3` (`D-03`), `noise_floor_db < 0` (`D-04`), `check --format json --out-dir` JSON errors (`X-11`), `numerically_converged` propagation (`X-16`), `feasibility` unverified-prior warnings (`X-21`), and single-file `diagnose --origin auto` / batch `--origin-manifest` with `origin_counts`.

## [1.9.1] - 2026-12-28

### Fixed & Hardened (Bounds Guards, Plugin Registry Safety & Strict JSON)
- **Bounds pack finite & positivity input guards (`bounds/packs/{_common,active,antenna,passive,system}.py`)**:
  - Added shared `_parse_finite_float` helper rejecting `bool`, `NaN`, `Inf`, and invalid signs without altering any of the 40 SymPy-verified analytical formulas (`40/40 + 40/40` unchanged).
  - Fixed `ApertureArrayRule` (`NaN` area silently returning `PASS`), `DohertyBackoffEfficiencyRule` (`NaN` peak OBO propagating), `SkinEffectLossRule` (negative `tan_delta` returning `PASS`, `z0 <= 0` `ZeroDivisionError`), `PowerHandlingBreakdownRule` (negative `e_max_v_per_m` squared silently, `b <= 0`), `WaveguideWallLossRule.check_preconditions` (uncaught `ValueError`), `RadarRangeEquationRule` (negative `rcs_m2` clamped to `-270 dBm`), and unguarded `temp_k`/`n_bits`/`f_in`/`n_tx`/`frob_norm_sq`/`distance`/`sigma_s_per_m`/`er` inputs across `active`, `antenna`, `passive`, and `system` packs so rules cleanly abstain with `OUT_OF_SCOPE`.
- **Entry-point plugin safety across all 4 registries (`bounds/registry.py`, `checks/registry.py`, `checks/metrics.py`, `io/registry.py`, `core/protocols.py`)**:
  - Instantiated class-shaped external `entry_point` targets (`isinstance(loaded, type)`) in `_coerce_bound_entries` and `_coerce_check_rules` instead of registering raw class objects.
  - Protected existing YAML aliases in `BoundRegistry` from hijacking by external `BoundRule` plugins.
  - Rejected mixed invalid or empty iterables with `TypeError` in `FormatReaderRegistry._coerce_format_specs` and `MetricRegistry.discover_entry_points`.
  - Distinguished `builtin_shadowed` from external `duplicate_ignored` collisions and made `discover_entry_points()` idempotent per `(group, name, value)` key.
- **Strict JSON & boolean guards (`integrations/cli_commands/`, `integrations/mcp_server.py`)**:
  - Enforced `allow_nan=False` on all 10 remaining `json.dumps` calls across CLI commands and MCP catalog resources.
  - Rejected `bool` values in `_to_complex_array` (`ndf-stability` CLI and `rf_audit_ndf_stability` MCP tool).

## [1.9.0] - 2026-12-28

> **Note:** This is the **Wave 4.1 plugin-architecture release** on the post-pruning `40 bounds / 29 metrics / 25 MCP tools` baseline, distinct from the historical pre-pruning `2026-12-23` `[1.9.0]` entry archived further below.

### Added & Refactored (4-Registry `entry_points` Plugin Architecture & Modularization)
- **4 canonical `entry_points`-backed lazy plugin registries (`pyproject.toml` `[project.entry-points]`)**:
  - `rfauto_contract.bounds`: upgraded `BoundRegistry` (`bounds/registry.py`) to true lazy loading (`register_lazy`, `loaded_rule_ids`, `load_all`) with `importlib.metadata.entry_points(group="rfauto_contract.bounds")` discovery and deduplication; converted `bounds/__init__.py` to PEP 562 lazy `__getattr__` exports so importing `bounds.registry` does not eagerly import rule packs.
  - Split 4,001L `bounds/analytical_bounds.py` into 4 cohesive domain packs under `bounds/packs/` (`passive.py` 14 rules, `active.py` 4 rules, `antenna.py` 4 rules, `system.py` 10 rules), keeping `bounds/analytical_bounds.py` (297L) as a backward-compatible re-export facade.
  - `rfauto_contract.metrics`: added `register_definition` and `entry_points("rfauto_contract.metrics")` discovery to `MetricRegistry` (`checks/metrics.py`, 29 built-ins unchanged).
  - `rfauto_contract.checks`: upgraded `CheckRegistry` (`checks/registry.py`) to lazy loading + `entry_points("rfauto_contract.checks")` discovery covering all 6 pipeline `CheckRule` plugins and 10 standalone forensic/signoff check modules (`tdr`, `stability`, `fixture_forensics`, `filter_forensics`, `si_pi_channel`, `pdn_signoff`, `cam_signoff`, `large_signal_forensics`, `array_scan`, `ndf_stability`).
  - `rfauto_contract.formats`: added `FormatReaderRegistry` (`io/registry.py`) with `entry_points("rfauto_contract.formats")` discovery and longest-matched-extension dispatch for `.rfpack.zip`, `.sNp`/`.ts`, `.cti`/`.citi`, `.mdf`/`.mdif`, `.xnp`, `.lp`, `.d356`/`.ipc`, and `.subckt`/`.sp`/`.ckt`.
  - Shared `PluginDescriptor` dataclass in `core/protocols.py`; extended `RuleCatalogService` (`services/catalog.py`) with `list_checks()`, `list_formats()`, and `list_plugins()`.
- **CLI modularization & `plugins` introspection command**:
  - Split 2,604L `integrations/cli.py` into `integrations/cli_commands/{_common,contract_cmds,inspect_cmds,analysis_cmds,bench_cmds}.py`, leaving `integrations/cli.py` as a 44L facade with identical commands/flags.
  - Added `rfauto-contract plugins --json` listing all 4 plugin registries and discovered `entry_points`.
- **Docs & tests**:
  - Fixed stale `"linprog 求解最大内接 Chebyshev 球"` wording in `docs/FIDELITY.md:80` to match the honest per-rule 4-axis implementation in `services/feasibility.py`.
  - Fixed `services/catalog.py` docstring (`27 metrics` -> `29 metrics`).
  - Added `tests/test_v190_plugin_registries.py`; updated `tests/sympy_bounds_audit.py` to use public `list_rule_ids()` and `tests/unit/test_sympy_audit_40.py` to monkeypatch `bounds.packs.passive` constants directly.

## [1.8.1] - 2026-12-28

### Fixed & Completed (CLI↔MCP Parity, Schema Persistence & Doc Sync)
- **CLI ↔ MCP parameter & exit-code parity**:
  - `integrations/cli.py`: added `--diff-pairs` and `--z-ref` to `stability` and `diagnose`; added `--arbitrate` to `diff` (mirroring `rf_diff_sparams`); added `--weights` and `--scan-angles-deg` (JSON file or inline JSON) to `array-scan`; added defensive `CheckStatus.FAIL` non-zero exit-code handling (`2` for `HARD_VIOLATION`, `1` otherwise) to `tdr`.
  - `integrations/mcp_server.py`: added `fail_on_out_of_scope: bool = False` to `rf_diff_sparams` (MCP tool count remains `25`).
- **Schema persistence & 0-drift verification**:
  - Generated and committed `schemas/link-budget.schema.json` and `schemas/cam-signoff.schema.json` alongside `schemas/rfauto_contract.schema.json`, guarded by automated 0-drift unit tests.
- **Honest docs & full `v1.8.x` synchronization**:
  - Replaced outdated `"linear-programming feasibility ball"` / `"基于线性规划的可行域评估"` wording in `docs/TECHNICAL_OVERVIEW{,_zh}.md` with honest independent per-rule 4-axis feasibility evaluation.
  - Synced `v1.8.1` and `v1.8.x` capabilities (`diff --symmetric/--fail-on-disagreement/--port-map/--auto-align-ports/--arbitrate`, `! Port[k]` / `!Data is not renormalized`, `topology_class` synonyms, and new CLI flags) across `pyproject.toml`, `__init__.py`, `AGENTS.md`, mirrored `SKILL.md` cards, `llms.txt`, `README*.md`, `docs/`, `action.yml`, and `web/static/*`.

## [1.8.0] - 2026-12-28

### Fixed & Enhanced (Real-World Multi-Port, Diff Symmetry & Encoding Hardening)
- **Touchstone comment metadata & `! Port Impedance` fix**:
  - `core/models.py`: added read-only `port_names: tuple[str, ...] = ()`, `is_renormalized: bool | None = None`, and `header_warnings: tuple[str, ...] = ()` to `NetworkData`, propagated across `core/renorm.py`, `checks/forensics.py` (`_zero_fill_unmeasured`), `forensics/fault_injector.py`, and `core/ports.py` (`permute_network`).
  - `io/touchstone_fast.py`, `io/touchstone21.py`, `io/touchstone.py`: added shared `parse_touchstone_comments(lines, n_ports)` (case-insensitive sparse `! Port[k] = <name>` and `!Data is not renormalized`). Fixed silent 50 Ohm overwrite when `! Port Impedance ...` comments are present (parses exact complex `z0(F, N)` or `(N,)`, raises `FallbackToSkrf` when unparseable).
  - `services/diagnosis.py` & `checks/forensics.py`: emit `metadata["renormalization_warning"]` and `checks.forensics.renormalization` WARN when `is_renormalized is False`; attach `port_name` to `blame_attribution` and `per_port_tdr` when available.
- **Multi-port non-Port-1 input & permutation alignment**:
  - `core/ports.py`: added `permute_network`, `detect_input_port`, `detect_output_ports`, `select_dominant_transmission_pair`, and `infer_port_alignment`.
  - `checks/arbitration.py`: select highest-energy off-diagonal pair in `_select_center_freq_channel`; report `worst_mag_diff_pair` and `per_pair_max_mag_diff_db`; detect `PORT_PERMUTATION_SUSPECTED` with suggested `--port-map`.
  - `reporters/charts.py`, `web/routes/inspect_routes.py`, `integrations/cli.py` (`inspect` / `inspect --init`), `checks/metrics.py` (`_m_phase_balance_deg`), `checks/cam_signoff.py`: stop truncating Port 5+, honor detected non-Port-1 inputs (e.g. `! Port[5] = P0`), preserve ordinary 2-port / Port-1 behavior, and warn on `port_names` permutations in CAM signoff.
- **Bidirectional symmetric `diff` & 4-cell `pass_fail_matrix`**:
  - `engine/runner.py` (`diff_networks`), `reporters/markdown_pr.py`, `integrations/cli.py`, `integrations/mcp_server.py`: preserved v1.4.1/v1.4.3 default fields and exit codes; added incremental `pass_fail_matrix` (`both_pass`, `both_fail`, `only_base_pass`, `only_candidate_pass`, fractions, `disagreement_bands_ghz`, `worst_port_pair`, `worst_disagreement_freq_hz`), `any_disagreement`, `any_improvement`, `bidirectional_status`, and opt-in `--symmetric` / `--fail-on-disagreement` / `--port-map` / `--auto-align-ports` (plus `max_mag_diff_db` / `max_complex_rel_err` / `fail_on_divergence` on `rf_diff_sparams`).
- **Multi-dot filenames, Chinese encodings, GBK consoles & `topology_class` synonyms**:
  - `io/touchstone.py`: rewrote `write_touchstone` in pure UTF-8 Python (no `skrf` `get_extn()` multi-dot truncation or `ISO-8859-1` crash; Touchstone v1.1 line wrapping; preserves `port_names`, `is_renormalized=False`, and complex/freq-varying `z0`).
  - `core/text_io.py`: added `PROGRESSIVE_ENCODINGS = ("gb18030", "latin-1")` progressive decoding used by Touchstone, TS 2.1, CITIfile, and MDIF loaders.
  - `integrations/cli.py`: reconfigure `stdout`/`stderr` with `errors="replace"` for Windows GBK terminals.
  - `core/models.py`: added `topology_class` synonym normalization (`power_divider`/`wilkinson`/`splitter`/`combiner` -> `divider`, etc.) and optional `topology_subtype: str | None = None` on `DeviceCapabilities` (keeping `extra="forbid"`).

## [1.7.0] - 2026-12-28

### Rescued, Fixed, Pruned & Hardened (Round-3 Three-Way Master Plan)
- **Rescued & completed**:
  - `services/spurious_plan.py` & `integrations/cli.py`: fixed `upconvert` high-side/low-side LO naming (`high_side`: `f_LO = f_IF + f_RF`, `low_side`: `f_LO = f_IF - f_RF`), fundamental exclusion, and `off_sign` algebraic sign bug; exposed `--mode`, `--f-lo-min-ghz`, `--f-lo-max-ghz`, `--guard-band-mhz`, and `--spur-table-dbc` on `spurious` CLI.
  - `services/budget.py` & `core/units.py`: restored `evaluate_broadband_mismatch_budget` (strict `HARD_VIOLATION` exit 2 on non-passive `.s2p` stages, zero silent clamping) + `evaluate_broadband_for_spec`, wired to `budget --broadband` CLI and `rf_calc_link_budget(..., base_dir=..., broadband=...)` MCP; restored `linear_mag_to_db`.
  - Web UI (`index.html`, `view_bounds.js`, `app.js`, `state.js`, `ui_strings.py`): refactored broken `polytopePanel` into an honest **4-Axis Independent Feasibility & Relaxation** panel (`feasibilityPanel`) rendering live `/api/feasibility` (`axes`, `feasible`, `minimal_relaxations`, `prior_points`). Deleted `_renderPolytopeSliceSvg`, stale `poly_*`/`tip_polytope`, and unused `qs_bfu_d`/`qs_ring_d`/`qs_vna_d`.
- **8 P1 physics/format bug fixes**:
  - `checks/fixture_forensics.py`: pass `2.0 * z_ref_ohm` (`100 Ω`) to `dd_net` and `0.5 * z_ref_ohm` (`25 Ω`) to `cc_net` in 4P differential IEEE 370 check.
  - `checks/time_domain.py` & `cli.py`: renormalize `net.s` when `z_ref != net.z0` before TDR calculation; removed misleading `causal_deconv_tdr` alias.
  - `io/touchstone.py`, `io/touchstone_fast.py`, `io/touchstone21.py`: unified `[Noise Data]` `Rn` normalization strictly to Touchstone option-line `# ... R <val>` across all 3 parsers; wrote actual `noise.z0_ohm` instead of hardcoded `50` in `write_touchstone_file`.
  - `checks/metrics.py` & `core/models.py`: `phase_balance_deg` accepts optional `nominal_phase_diff_deg` (default `0.0`) & explicit `port_out_2` via wrapped `±180°` error (0° Wilkinson, 90° hybrid, 180° balun).
  - `checks/pdn_signoff.py`: return `OUT_OF_SCOPE` when `shunt_relation_ok == False`; compute true open-circuit `Z_11` from `Z = Z_0 (I+S)(I-S)^{-1}` for 2P `mode="z11"`; renormalize non-uniform `net.z0`.
  - `bounds/stability_circles.py`: renormalize 2P `net` to `z_ref` (default `50 Ω`) before stability summary & circles.
  - `checks/cam_signoff.py`: parse IPC-D-356A `P  NNAME` long net aliases, fixed-column X/Y coordinates (cols 41:49 / 49:57 with compact fallback), consistent `OVER_ETCH_OPEN` (`half_dw_um >= trace_width_um`), and reused `analytical_bounds.py` `compute_skin_depth_m` & `compute_hammerstad_roughness_factor`.
  - `checks/large_signal_forensics.py`: audit parsed 4-index X-parameter harmonics (`harmonic_summary`) in `_audit_xnp()` and parse space-separated complex pairs in Load-Pull blocks.
- **P2 completions & 25-tool MCP parity**:
  - `checks/si_pi_channel.py`, `cli.py`, `mcp_server.py`: recompute `xtalk_rms_mv` inside CTLE boost sweep; expose `diff_pairs` in CLI `si-pi` and MCP `rf_audit_si_pi_channel`.
  - `checks/forensics.py`, `services/diagnosis.py`, `checks/aaa.py`, `checks/causality.py`, `checks/filter_forensics.py`: pass `differential_pairs` into passivity/reciprocity blame; lift `n_ports > 6` hard abstention to `n_ports > 16` in `check_intergrid_passivity`; moved `_aaa_zeros` to public `checks.aaa.aaa_zeros`.
  - `web/routes/contract_routes.py` & `reporters/html_singlefile.py`: added `.rfpack.zip` v2 keys (`poynting_audit`, `hb_receipt`, `load_pull_receipt`, `layout_ports`).
  - `engine/batch.py`, `services/batch_verify.py`, `io/citifile.py`: discover general `.s<N>p`/`.cti`/`.mdf` with relative path keys; honor `eps_eff` with `contract`; tolerate auxiliary non-S CITIFILE `DATA` blocks.
  - `integrations/mcp_server.py`: added 6 new tools (`rf_analyze_tdr`, `rf_audit_vna_12term`, `rf_audit_trl_kit`, `rf_audit_array_scan`, `rf_audit_ndf_stability`, `rf_audit_large_signal`) for **`25` total MCP tools** (`24` read-only + `1` fixture-writing `rf_inject_fault`); added `exit_code` to all 6 previously missing tools plus missing params (`eps_eff`/`include_stability`/`strict`/`differential_pairs`, `base_dir`/`broadband`, `diff_pairs`, `artifact_origin`).
- **Pruned bloat**: removed online solver-callback sampling (`corners.py`), `build_ota_chamber_budget` (`uncertainty.py`), `docs/readme_headers/` (8 sibling-repo templates), dead `require_unconditional_stability` in `examples/active_lna_small_signal/rf-contract.yaml`, and refactored all 27 Pareto curves via `_make_curve` with `compute_balun_cmrr_db`.

## [1.6.0] - 2026-12-27

### Fixed, Slimmed & Hardened (Operation True Gold Round 2)
- **9 P0/P1 physics & math bug fixes**:
  - `checks/forensics.py`: fixed Boyd-Balakrishnan Hamiltonian block `h21 = (gamma * gamma) * (c_mat.conj().T @ q_inv_c)` so inter-grid passivity crossings match analytical gain `gamma` instead of `gamma^2`; `services/diagnosis.py` now computes `compute_tdr_profiles_batch` once before looping over ports.
  - `checks/causality.py`: stripped Stage-1 `tau0_s` before Stage-2 Vector Fitting, enforced anti-aliasing phase step `<= pi/4`, normalized frequencies to `[0, 1]`, checked VF convergence honestly, and fixed active multi-channel `worst_min_trunc` (`max` instead of `min`). Eliminates all 94 VF `RuntimeWarning`s.
  - `checks/si_pi_channel.py`: added causal pulse delay shift `exp(-j*w*t0)` to eliminate `irfft` wrap-around ERL bias, implemented IEEE 802.3ck-inspired UI-spaced ERL, added real symbol-by-symbol DFE feedback in PRBS eye loop, removed bogus `0.5`/`0.25` COM noise cuts and scaled Rx noise by CTLE noise-bandwidth gain, recomputed multi-aggressor crosstalk after CTLE selection, fixed `.subckt` DC `f=0` inductor MNA singularity via branch-current stamping, and fixed 3-tap FFE positive pre-cursor handling.
  - `checks/filter_forensics.py`: reconstructed `S(Omega)` from final real-symmetric `(M, delta_loss)` before gating `fit_rel_rmse`, discovered common poles across `[M11, M21, M22]` with Froissart residue-energy pruning, checked reciprocity before symmetrizing, and computed `midband_il_db` directly at `f0`.
  - `checks/cam_signoff.py`: removed `scale_match: true` `HARD_VIOLATION` bypass, replaced `sqrt(|det|)` with singular values `(sigma_max, sigma_min)`, fixed 2x trapezoidal etch width error (`± 0.5 * delta_w_um`), added `mask_er / eps_eff_masked` soldermask loss participation factor, used bulk `eps_r` for via backdrill stub resonance, and wired `SubBoardSignoffSpec.lvs` / `snp_thresholds`.
  - `checks/large_signal_forensics.py`: added 4-index Keysight MDIF `.xnp` (`XS[p,h,q,k]`/`XT[p,h,q,k]`/`XF[p,h]`) preserving `h >= 2` and outer `VAR` declarations across blocks, Maury `.lp`/Focus `.lpd` block load-pull support, `vdd/idd`/`vds/ids` mapping, fractional PAE disambiguation, `drain_eff_pct` vs `100*Pout/Pdc` check, high-drive-only `.xnp` small-signal guard, and `X^(S)` renormalization to `z0_ohm`.
  - `checks/fixture_forensics.py`: added band-limited `f=0` extrapolation SE guard in `check_fixture_1x_reflect`, custom `differential_pairs` support in `check_fixture_4n`, polar unwrapped mag/phase interpolation plus Thru/Line match and overlap checks in `check_trl_kit`, and reverse error terms plus `HARD_VIOLATION` on `|e00| >= 1` / `|e33| >= 1` in `check_vna_12term_error_box`.
  - `bounds/stability_circles.py`, `bounds/mimo_tarc_ecc.py`, `services/spurious_plan.py`, `checks/pdn_signoff.py`: fixed NDF Q1 phase-margin quadrant bug (`+30 deg -> +150 deg`), DC-closeness & negative CCW encirclement reporting, 50 Ohm renorm in 4P stability; excluded deeply tapered edge elements (`|w| < 0.2*max|w|`) from false scan-blindness alarms; fixed coupled-LO half-IF interval collapse and added `upconvert` mode in `spurious_plan.py`; exposed PDN shunt consistency metric `1 + S11 ≈ S21` and boundary -3 dB Q guard.
  - `checks/uncertainty.py`, `checks/corners.py`, `engine/runner.py`, `bounds/nevanlinna_pick.py`, `io/touchstone.py`, `forensics/fault_injector.py`: aligned `evaluate_guard_band` to symmetric ILAC-G8 `[-U, +U]`, added `±180°` phase wrapping in `propagate_sparam_uncertainty_margin`, threaded `artifact_origin` & `differential_pairs` in `corners.py`/`runner.py`, made Guard 4 catch `CheckStatus.FAIL`, added native `[Noise Data]` fallback in `from_skrf_network` (eliminating 4 `skrf` RuntimeWarnings), and aligned inter-grid fault bump carrier phase at `f_peak`.
- **De-bloat, deduplication & honesty**:
  - Slimmed `services/feasibility.py` (1,298L -> ~340L): removed synthetic 4D coupled polytope and inline HTML shell; kept honest per-rule single-bound feasibility & constraint-relaxation hints (`reporters/feasibility_report.py`).
  - Cleaned `services/budget.py` (2,871L -> 2,059L): removed dead `evaluate_broadband_mismatch_budget`, unused re-exports, duplicate unit parsers (reused `core/units.py`), dead `iip3_stage_dicts`, dead ternary/redundant `max`; moved HTML/Markdown/SVG renderers to `reporters/budget_report.py`; guarded non-`(1, 2)` port `[Noise Data]` attachment and `rx_gain_dbi` vs `Antenna` double-counting.
  - Deleted `services/verification.py`, dead functions (`diagnose_any`, `_eval_cheby1_min_phase`, `_to_complex`, `_merge_counts`, `parse_db_or_scalar`, `linear_mag_to_db`, `compute_s1p_pick_min_rho`), ghost `smt` extra (`z3-solver`), duplicate `serve` CLI alias, dead `web/static/viz.js` helpers (`renderSparklineSvg`, `renderMultiphysicsSliceSvg`, `renderPulseWaterfallSvg`), and 23 dead i18n keys in `web/i18n_data/ui_strings.py`.
  - Refactored `services/pareto.py` to call `bounds/analytical_bounds.py` directly (fixing both `chu_harrington` +22% drift and `power_handling_breakdown` `er` drift); delegated `/api/cascade` to `services/budget.py`.
  - Updated MCP honesty & parity (`18 read-only + 1 fixture-writing tool rf_inject_fault`), added `.subckt` support in `rf_audit_si_pi_channel`, enriched `rf_audit_sparam` with `touchstone_sha256`/`f_min_ghz`/`f_max_ghz`/`detected_active`/`active_summary`, and added `--strict` exit-code support on `diagnose` CLI.

## [1.5.0] - 2026-12-27

### Fixed, Refactored & Consolidated (Operation True Gold)
- **Physics & verification fixes**:
  - `checks/cam_signoff.py`: replaced `1 / sqrt(W/h + 1.393)` microstrip Z0 proxy with exact Hammerstad-Jensen microstrip `Z0` (`compute_hammerstad_jensen_microstrip_z0`: narrow `W/h <= 1` logarithmic and wide `W/h > 1` branches with `eps_eff` / inferred bulk `eps_r`).
  - `checks/forensics.py`: aligned `check_intergrid_passivity` MIMO state-space fitting with unitary diagonal port-delay peeling `D(f) S(f) D(f)` so AAA poles and transfer data stay consistent without hiding passivity violations.
  - `checks/time_domain.py`: raised TDR grid cap from `1024` to `8192` with honest clamping warnings/metadata (`clamped_from_freqs`, `is_inverse_deconvolution=False`) and canonical method name `causal_windowed_tdr` (keeping `causal_deconv_tdr` as a backward-compatible alias).
  - `services/self_test.py`: required strict `PASS` (no longer accepting `OUT_OF_SCOPE`) on the `clean_causal_rc` referee control.
  - `checks/large_signal_forensics.py`: added Keysight MDIF `.xnp` parser (`VAR` / `BEGIN` / `END` blocks, `%` header, `#` option line, `RI`/`MA`/`DB`, frequency/drive/harmonic extraction).
  - `checks/filter_forensics.py`: added auto out-of-band port phase-loading de-embedding before Cameron `N+2` extraction using closed-form `1 + f + 1/Omega` OLS tail separation with honest `insufficient_oob_points` fallback.
  - `checks/uncertainty.py`: replaced flat `sensitivity=1.0` in `build_euramet_cg12_vna_budget` with analytical 12-term VNA Jacobians (`compute_vna_12term_sensitivities`) and replaced `math.floor()` cliff-collapse in `evaluate_joint_corner_mc_yield` with continuous Beta Clopper-Pearson corner bounds (`continuous_beta_corners`).
- **Deduplication & refactoring**:
  - Extracted canonical `redheffer_star_2port` to `core/network_math.py` and canonical `write_touchstone_file` to `io/touchstone.py`.
  - Split `evaluate_link_budget` in `services/budget.py` into focused helper functions (`_propagate_budget_gammas`, `_evaluate_measured_stage`, `_evaluate_adc_stage`, `_compute_budget_attributions`, `_compute_chain_link_and_evm`, `_build_budget_target_checks`).
- **Consolidation & de-hyping**:
  - Moved SymPy proof runner `src/rfauto_contract/bounds/sympy_audit.py` -> `tests/sympy_bounds_audit.py` (keeping zero-SymPy pure metadata in `bounds/catalog_meta.py`).
  - Consolidated 32 textbook-only analytical bound files into `src/rfauto_contract/bounds/analytical_bounds.py` while keeping all 8 S-parameter/data-driven bound modules separate and preserving all 40 rule IDs, formulas, tiers, and preconditions.
  - De-hyped docstrings/provenance in `services/feasibility.py` (constraint-relaxation hints, not formal SMT MUC), `checks/si_pi_channel.py` (simplified analytical COM/ERL), and `checks/fixture_forensics.py` (IEEE Std 370-inspired diagnostic checks).

## [1.4.4] - 2026-12-27

### Added & Fixed (Filter Forensics, `cam-signoff` Helm Bridge & Cross-Tool I/O Hardening)
- **`filter-audit` (`checks/filter_forensics.py`, `integrations/cli.py`, `integrations/mcp_server.py`)**:
  - Updated `_detect_passband` to accept `s11` and `passband_rl_gate_db=8.0`, raise `ValueError` on one-sided `f0_hz`/`bw_hz` or non-positive bandwidth (CLI exit `3`), scan contiguously along the `-3 dB` main lobe (without bridging harmonics), and trim to the outer `RL >= gate` span (`auto_rl_window`) while still tripping `FILTER_MISMATCHED_RL_LT_8DB` on overcoupled mid-band humps (falling back to `auto_3db_fallback` when unmatched).
  - Recorded `passband_detection_mode`, `bw_3db_hz`, and read-only `prototype_diagnostics` (`derived=True`, zero nonlinear optimization: `reflection_zeros_hz`, `qe_estimate`, `km_estimate`).
  - Fixed dual Y/Z failure to return the branch with the smaller RMSE/residual instead of unconditionally `res_y`.
  - Fixed CLI `filter-audit` and MCP `rf_audit_filter` to return `exit_code == 2` on `VerdictTier.HARD_VIOLATION` (`FILTER_NON_PASSIVE`).
- **`cam-signoff` <-> `rfauto-helm cam-equiv` bridge (`checks/cam_signoff.py`, `integrations/cli.py`, `integrations/mcp_server.py`)**:
  - Added `convert_helm_cam_equiv()` and `@model_validator(mode="before")` on `GeometricEquivSpec` handling wrapped `geometric_equiv_spec` and raw `rfauto-helm cam-equiv` payloads (anisotropic axis deviation, honest `scale_tol` from `scale_match`, and `checks.cam.helm_dc_lvs` `HARD_VIOLATION` exit `2`).
  - Added repeatable CLI `--cam-equiv-json` (making positional `manifest` optional), MCP `cam_equiv_json`, and non-recursive `sub_boards: list[SubBoardSignoffSpec] | None`.
  - Populated phase/reference-plane & polarity `remediation_hint` on `_check_cad_cam_snp_arbitration` failures (preserving strict `FAIL` verdict).
- **Cross-tool JSON & I/O hardening**:
  - `checks/large_signal_forensics.py`: parsed `rfauto-helm` `model_kind == "phd_x_parameters"` (4D `x_s_re/im`, `x_t_re/im`, or `points`) and unwrapped `load_pull_receipt`.
  - `checks/fixture_forensics.py`: parsed `[[re, im], ...]` and `[{"re", "im"}, ...]` complex JSON arrays in `vna-12term`.
  - `io/rfpack.py`: verified `files_sha256` entries when present in `manifest.json` and only JSON-decoded `.json` payloads.
  - `integrations/cli.py`: added eager root `--version` / `-V`, replaced `εr` with ASCII `er` in `feasibility`, and emitted explicit file-not-found errors in `array-scan --positions`.
  - `services/budget.py` & `benchmark/mutator.py`: added `allow_unicode=True` to `yaml.safe_dump`.
  - `io/contract_loader.py`: checked literal path `.exists()` before treating `[` as a glob.
  - `io/touchstone.py`: used `errors="replace"` on the `skrf` fallback path only (keeping TS 2.1 strict non-UTF-8 errors intact).

## [1.4.3] - 2026-12-27

### Fixed (Bug-Fix Maintenance Patch: Symmetric Overlap Grid, `cam-signoff`, `parse_bool` & Unicode)
- **CT-02 symmetric union overlap grid & unified `diff_networks` (`checks/arbitration.py`, `engine/runner.py`, `reporters/markdown_pr.py`, `integrations/cli.py`)**:
  - Added `_build_symmetric_overlap_grid(f_pri, f_sec, f_lo, f_hi, rtol=1e-9, atol=1e-3)` returning `(grid, only_in_base_count, only_in_candidate_count)` with bit-exact order independence (`grid(A, B) == grid(B, A)`), removing the `linspace(f_lo, f_hi, 101)` fallback and preserving `OUT_OF_SCOPE` for `f_lo >= f_hi`.
  - Symmetrized `raw_complex_rms` / `max_complex_rel_err` and `center_freq_shift_pct` denominators; upgraded `_center_freq_hz` for multi-port (`N > 2`) to prefer shared `"S21"` or pick the strongest joint off-diagonal channel (`center_freq_metric_channel`).
  - Clamped `mag1_db` / `mag2_db` to `noise_floor_db` (default `-45.0`) before computing `|ΔS|` and FSV curves, eliminating zero-floor `283.6 dB` artifacts on `z0_mismatch`.
  - Unified `diff_networks()` to pull `overlap_mean_mag_diff_db`, `overlap_max_complex_abs_diff`, `overlap_grid_points`, `only_in_base_count`, `only_in_candidate_count`, and `center_freq_metric_channel` directly from `arbitrate_solvers().details` (guaranteeing `0.0 <= mean_mag_diff_db <= max_mag_diff_db`).
  - Failed CLI thresholds (`--max-delta-db` / `--max-rel-err`) when `arb.status == FAIL` with `None` metrics (e.g., port-count mismatch); mapped `"OUT_OF_SCOPE"` explicitly in `render_diff_markdown()`; added opt-in `--fail-on-out-of-scope` flag (default `False`) on `diff`.
- **CT-03 & resampling / `cam-signoff` hardening (`checks/cam_signoff.py`, `checks/fixture_forensics.py`, `checks/si_pi_channel.py`, `services/budget.py`, `web/routes/inspect_routes.py`)**:
  - In `_check_cad_cam_snp_arbitration`: verified strictly ascending frequencies (`OUT_OF_SCOPE` if not), renormalized both networks to `thresholds.z_ref_ohm`, reused `_build_symmetric_overlap_grid`, and skipped TDR cleanly when either network has `< 4` frequency points (`max_tdr_delta_z0_ohm=None`, `tdr_status="OUT_OF_SCOPE"`, `tdr_reason="TDR requires at least 4 frequency samples"`, returning `FAIL` only if S-parameter delta exceeds threshold else `OUT_OF_SCOPE` with exit `0`).
  - Scoped `_compute_max_tdr_delta_z0` to the common causal window `[0, min(0.85*t_c[-1], 0.85*t_m[-1])]`.
  - Restricted `check_trl_kit` interpolation to the `[f_ov_lo, f_ov_hi]` overlap; guarded `evaluate_multi_aggressor_crosstalk` against out-of-range `f_nyq_hz` clamping (recording warnings and skipping out-of-range Nyquist samples); returned `OUT_OF_SCOPE` in `evaluate_broadband_mismatch_budget` when explicit `freqs_hz` falls outside any measured stage range; made Web `_compute_pair_metrics` and `_compute_residual_trace` use `_build_symmetric_overlap_grid`.
- **Strict `parse_bool`, UTF-16 fallback, YAML Unicode & dynamic Web footer (`core/units.py`, `bounds/*.py`, `services/pareto.py`, `services/budget.py`, `plugins/rfauto.py`, `web/routes/inspect_routes.py`, `io/touchstone.py`, `integrations/cli.py`, `web/i18n_data/ui_strings.py`)**:
  - Added strict `parse_bool()` (accepting `bool`, `0`/`1`, and `true`/`false`/`yes`/`no`/`on`/`off` strings; raising `ValueError` otherwise) and replaced bare `bool(...)` traps across 8 modules.
  - Passed `io.StringIO(read_text_auto(file_path))` (with `.name`) to the `skrf.Network` fallback in `io/touchstone.py` for UTF-16 BOM support.
  - Added `allow_unicode=True` to `yaml.safe_dump` in CLI `inspect --init` and Web `/api/export`.
  - Replaced stale `"v1.1.0 · Bench Dark / Lab Paper"` in `ui_strings.py` with dynamic `f"v{__version__} · Bench Dark / Lab Paper"`.

## [1.4.2] - 2026-12-26

### Fixed (Adversarial Black-Box QA Audit Fixes)
- **Web `/api/batch` & malformed payloads (`web/routes/contract_routes.py`, `web/routes/bounds_routes.py`, `web/routes/inspect_routes.py`, `web/server.py`)**: fixed `FrozenInstanceError` on uploaded corners using `dataclasses.replace`; validated `datasets`/`uploads` list types and `cascade` stage dict types (returning HTTP `400`/`422` instead of `500`); fixed double `.s2p` extension on YAML export; replaced stale `v1.1.0` server startup banner with dynamic `__version__`.
- **Touchstone / CITIFILE parsing (`io/touchstone_fast.py`, `io/touchstone21.py`, `io/citifile.py`, `io/touchstone.py`)**: distinguished genuine TS 1.0 2-port noise blocks from descending S-parameter sweeps (e.g. 21-point `10 -> 1 GHz` no longer truncated or turned into fake noise data); preserved non-finite S-parameters in TS 2.1 and CITIFILE for read-only forensic reporting; warned when `load_touchstone()` returns only block 0 of a multi-block `.mdf` file.
- **NaN-safe charts & honest batch/diagnosis reporting (`reporters/charts.py`, `services/diagnosis.py`, `services/batch_verify.py`, `services/root_cause.py`, `engine/batch.py`)**: routed all JSON chart series through `_safe_float()` and skipped non-finite SVG vertices so `NaN`/`Inf` files never trigger HTTP `500` or Rich tracebacks; made `batch-verify` require `forensics_clean` for `ok=True`; failed hard (`FAIL`, exit `2`) in `diagnose` on corrupt `integrity` or `noise_integrity` while preserving non-fatal X-Ray triage for active/non-reciprocal devices; omitted `nfmin_min_db`/`nfmin_max_db` on corrupt noise blocks; added root-cause codes `DATA_INTEGRITY_NON_FINITE`, `NOISE_DATA_CORRUPT`, and `NON_RECIPROCAL_NETWORK`; validated `origin` across diagnosis and batch entry points.
- **`inspect --init` & CLI input hardening (`integrations/cli.py`, `integrations/mcp_server.py`, `benchmark/scoring.py`, `benchmark/mutator.py`)**: sorted frequencies with `:.10g` precision, widened single-point bands, renormalized to `50 Ω` before computing starter limits, emitted RFC-8259 JSON (`null` instead of `NaN`), and exited `3` on `--init` for non-finite data; rejected `inf`/`nan` angles (and huge grids) in `array-scan`; caught malformed JSON arrays in `vna-12term`, corrupt archives/Touchstone payloads in `rfpack-inspect`/`rf_inspect_rfpack`, and `ValueError` in `rf_audit_fixture`; rejected one-sided `--band-low`, multi-format `check` without `--out-dir`, conflicting `--markdown --json` in `diff`, non-object `diff-reports`, empty `[]`/non-object `score-runs` JSON, and `mutate-task --count <= 0`; synced CLI/MCP options (`si-pi` `--optimize-eq`/`--fext`/`--next` + exit `2`, MCP `ctle_boost_db`/`dfe_taps`/`mode`/`eps_eff`).
- **RF-Bounds unit parsing & physical guards (`core/units.py`, `bounds/*.py`, `services/matching.py`, `checks/time_domain.py`, `engine/runner.py`, `checks/pdn_signoff.py`, `checks/large_signal_forensics.py`)**: added `parse_power_dbm`, `parse_gain_dbi`, `parse_dbc_hz`, `parse_percent_points` (fixing `"5%"` -> `0.05%` 100x bug in `evm_snr_phase_noise`), and unified `parse_efficiency_ratio` (rejecting `1.05`/`1.5`/`2.0`/`>100%`); blocked `radiation_efficiency > 1`, `nf_db < 0`, `target_fbw <= 0`, `rth_k_per_w <= 0`, and `z_ref <= 0`; fixed `synthesize_l_match` port bounds and `net.z0` renormalization; used per-port TS 2.1 `[Reference]` in TDR and diagnosis; aligned `diff_networks` `mean_mag_diff_db` renormalization and returned `diff_status="OUT_OF_SCOPE"` on incomparable networks; abstained `OUT_OF_SCOPE` on explicit `pdn --mode shunt_thru_z21` for 1-port inputs.

## [1.4.1] - 2026-12-26

### Fixed (Bug-Fix Maintenance Release)
- **BOM-safe text loader (`core/text_io.py`)**: added `decode_text_bytes()` and `read_text_auto()` honoring UTF-32 LE/BE, UTF-16 LE/BE, and UTF-8 BOMs (defaulting to UTF-8) and wired them into CLI JSON/positions/diff-reports, YAML contract + lock loader, link budget loader, Touchstone header sniffer and parsers (`.sNp`/`.ts`/TS 2.1), CITIFILE, MDIF, `.rfpack.zip`, IPC-D-356A, SPICE `.subckt`, large-signal loaders, and benchmark scoring; wrapped `UnicodeDecodeError` cleanly into `TouchstoneLoadError` / `ContractLoadError` / `LinkBudgetLoadError` / `ValueError` / exit `3`.
- **IEEE Std 370 fixture & metrology forensics (`checks/fixture_forensics.py`)**:
  - `check_fixture_2x_thru`: collected all issues independently (no `elif` masking), added `min_thru_s21_db=-10.0`, `max_abs_rho=0.5`, `z_min_ohm=10.0`, `z_max_ohm=180.0`, returned `FAIL` (`FIXTURE_SHORT_OR_OPEN` / `FIXTURE_THRU_FAULT`) instead of `CLEAN/PASS` on symmetric shorts/opens or low `|S21|`, kept passivity/reciprocity as `HARD_VIOLATION`, and added `median_s21_db` and `fault_localization_port2`.
  - `_check_fixture_2x_thru_diff_4p`: propagated DD/CC `FAIL` instead of downgrading to `WARN`.
  - `check_fixture_1x_reflect`: failed matched/low-reflectivity loads (`FIXTURE_LOW_REFLECTIVITY`) while keeping `FIXTURE_PHASE_SIGN_MISMATCH` as `WARN`.
  - `check_fixture_4n`: added `min_sdd21_db=-10.0` failing open/low-thru networks while keeping skew/`SCD21` as `WARN`.
  - `check_deembed_quality`: elevated `r_pas.status == FAIL` to `HARD_VIOLATION / FAIL` while preserving diagnostic classifications.
  - `check_trl_kit`: elevated reciprocity failure to `HARD_VIOLATION / FAIL` and abstained `OUT_OF_SCOPE` on non-overlapping Thru/Line spans.
  - `check_vna_12term_error_box`: checked `np.all(np.isfinite(...))` on optional `e30`, tracking terms, and `trl_line_phase_deg` (`HARD_VIOLATION / ERROR_BOX_NON_FINITE`).
- **Diff reporting & thresholds (`engine/runner.py`, `reporters/markdown_pr.py`, `integrations/cli.py`)**: switched `overlap_mean_mag_diff_db` from `np.searchsorted` to `np.interp`; added `max_mag_diff_db`, `max_complex_rel_err`, `has_contract`, `arbitration_status`, `diverged`, and `diff_status` (`REGRESSED` / `DIVERGED` / `DIVERGED_NO_CONTRACT` / `ALIGNED_NO_CONTRACT` / `OK`); added CLI `--max-delta-db`, `--max-rel-err`, and `--fail-on-divergence`.
- **`rfpack-inspect` & `run_rfpack` (`integrations/cli.py`, `integrations/mcp_server.py`, `engine/runner.py`)**: always ran live `ContractRunner().run_rfpack(bundle)` (recording `embedded_contract_report_status`), exposed `warnings`/`failures`/`root_causes`/`forensics_clean`, propagated non-zero exit codes in MCP `rf_inspect_rfpack`, and returned `OUT_OF_SCOPE` for empty `{}` optional payload dicts.
- **Undersampling deep-null masking (`checks/undersampling.py`)**: added `phase_mag_floor_db=-20.5` to mask deep-null phase flips and sparse-notch edge comparisons while preserving `-20.0 dB` baselines; recorded `phase_mag_floor_db` and `deep_null_steps_masked`.
- **Bounds enum & B20 below-cutoff mode (`bounds/waveguide_cutoff.py`, `bounds/cavity_q.py`, `bounds/power_breakdown.py`)**: validated `geometry` whitelists (else `OUT_OF_SCOPE`) and added `mode="shielded_below_cutoff"` / `"below_cutoff"` (with `freq_max` alias) on `WaveguideCutoffRule`.
- **Sibling check hardening (`checks/large_signal_forensics.py`, `checks/cam_signoff.py`, `checks/filter_forensics.py`, `checks/si_pi_channel.py`)**: flagged negative watt powers and out-of-range `drain_eff_pct` even when `pae is None`; failed `OVER_ETCH_OPEN` when `delta_w_um >= trace_width_um`, checked `is_finite` in CAD-vs-CAM `.sNp` arbitration, and set `units="splits"` on split-only checks; enforced passivity inside `audit_filter_network`; added `passive: bool = True` on `SiPiChannelSpec` enforcing main-channel passivity on `.sNp` and passive `.subckt` inputs (exempting active `G`/`E` controlled-source `.subckt` netlists).

## [1.4.0] - 2026-12-25

### Added (`C-140CT-CAM-SIGNOFF`)
- **NDF Internal Loop Stability Auditor (`bounds/stability_circles.py`, CLI `ndf-stability`)**: added pure-NumPy read-only `compute_ndf_loop_stability()` using branch-cut-free Cauchy winding (`arg(NDF[i+1]*conj(NDF[i]))`), undersampling `OUT_OF_SCOPE` guard, negative-real-axis gain margin & `|RR|=1` phase margin for single-loop inputs, Platzker multi-stage / return-matrix support, and `rfauto-contract ndf-stability --json` (exit `0/1/2/3`, JSON-safe finite).
- **Raw X-Parameter & Load-Pull Large-Signal Forensics (`checks/large_signal_forensics.py`, CLI `large-signal`)**: added read-only `parse_xnp_file()`, `parse_load_pull_file()`, and `audit_large_signal_file()` checking thermodynamic energy conservation, PAE/drain-efficiency consistency, passive `|Gamma_L| <= 1`, low-drive `X^(S)` vs `.s2p` correspondence, conjugate `X^(T)/X^(S)` leakage, and thermal junction SOA with `rfauto-contract large-signal --json` (exit `0/1/2/3`). Zero change to rule/metric/MCP counts (`40/29/19`).
- **Phased-Array Active Scan & Scan-Blindness Forensics (`bounds/mimo_tarc_ecc.py`, CLI `array-scan`)**: added pure-NumPy read-only `compute_phased_array_active_scan()` (per-element active reflection coefficient `Gamma_m(theta, phi)`, scan-angle TARC, blindness threshold, TR-module reverse-power hazard `|Gamma_m| > 1`), optional `B11` config integration, and `rfauto-contract array-scan --json` (exit `0/1/2/3`, JSON-safe finite output, zero change to rule/metric/MCP counts).
- **Read-Only Manufacturing, LVS, RF-DFM & CAD-vs-CAM Signoff (`checks/cam_signoff.py`, CLI `cam-signoff`, `schema --kind cam`, 19th MCP `rf_audit_cam_signoff`)**:
  - Geometric CAD-vs-CAM equivalence gate (copper layer count, scale `|s - 1| <= 1e-6`, chirality `det > 0`, Hausdorff distance, XOR area ratio; `HARD_VIOLATION` -> `exit_code == 2` on unit/scale error, mirror flip, or missing layer).
  - Clean-room 80-column `IPC-D-356A` (`.d356`) parser (`317` through-hole / `327` SMT test records) + bare-board LVS net-compare (`0` shorts, `0` opens, `0` swapped RF ports; `HARD_VIOLATION` -> `exit_code == 2`).
  - RF stackup & DFM physical checks: via backdrill stub resonance (`f_notch = c0 / (4 * l_stub_max * sqrt(eps_eff)) >= 1.5 * f_max`), un-windowed LPI solder mask loading (`Delta Z0`, `Delta IL`), trapezoidal etch sidewall (`45-75 deg`) + Hammerstad-Jensen / Huray snowball foil roughness `Z0` corners, and ground via-fence pitch `<= lambda_g(f_max) / 8` + reference-plane split guard.
  - Optional CAD-vs-CAM `.sNp` arbitration gate (`|S_CAM - S_CAD|_max` and batched TDR `max |Delta Z0|`).
- **18th MCP Tool `rf_plan_spurious` (`integrations/mcp_server.py`)**: wrapped the existing interval-arithmetic mixer spurious planner (`services/spurious_plan.py`) as an atomic read-only MCP tool (**17 -> 19 MCP tools + 2 resources**).

### Fixed (`C-1`..`C-4`, `C-F1`, `C-F2`)
- **`C-1` (`checks/causality.py`)**: `analyze_bode_blaschke_phase` now detects band-truncated steep-rolloff lowpass (`|H(f_max)| < |H_max| - 15 dB`) and bandpass (`f_min > 0.05 * f_max`) responses and abstains honestly (`band_truncated_response`, deferring causality to `triverio_fdr_and_causal_vf`) instead of misclassifying causal filters as `"non_causal_phase_advance"`, and uses conjugate-symmetric `(±j*omega)` AAA with Froissart doublet residue pruning.
- **`C-2` (`checks/si_pi_channel.py`)**: `parse_spice_subckt_to_network` no longer silently swallows unparseable controlled sources via `except ValueError: continue`; raises deterministic `ValueError` (`exit_code == 3`) on unsupported syntax and supports standard SPICE `R`, `L`, `C`, `G` (2-term/4-term VCCS), and `E` (4-term VCVS) state-space `.subckt` files.
- **`C-3` (`checks/arbitration.py`)**: fixed IEEE Std 1597.1-2008 Clause 5.2 FSV `FDM` divisors (`2/N`, `6/N`, `7.2/N`) and `FDM(f) = 2 * (|FDM1| + |FDM2| + |FDM3|)`.
- **`C-4` (`checks/filter_forensics.py`)**: populated diagonal `M_SS = m_mat[0, 0]` and `M_LL = m_mat[N+1, N+1]` from `d_11.imag` / `d_22.imag` and pruned Froissart doublets (`|res| / max_res < 1e-3`) before `est_order` while strictly preserving graveyard rule `T-10`.
- **`C-F1` / `C-F2` (surgical debloat)**: replaced duplicate `compute_tdr_profile` body in `checks/time_domain.py` with delegation to `compute_tdr_profiles_batch`, and removed unused `_VF_LOCK` / `import threading` in `checks/causality.py`.
- **Causality warning hygiene (`checks/causality.py`)**: scoped `warnings.filterwarnings` around `skrf.VectorFitting.vector_fit()` to suppress misleading upstream `passivity_enforce()` recommendations while keeping read-only checks strictly untouched.

## [1.3.0] - 2026-12-25

### Added (`C-130CT-12M`)
- **Inter-Grid Hamiltonian Passivity Check (`checks/forensics.py`)**: added `check_intergrid_passivity` using Boyd-Balakrishnan-Kabamba (1989) Hamiltonian pencil imaginary-axis eigenvalues over AAA/Loewner strictly stable rational fits (constant delay-peeled envelope fast path; honest `OUT_OF_SCOPE` abstention if ill-conditioned) and added the 9th deterministic fault `"intergrid_non_passive"` to `forensics/fault_injector.py`. Removed silent `|r_fine| > 1.2` clipping in `checks/undersampling.py`.
- **Noise Correlation & Bosma Passive-Noise Axioms (`core/models.py`, `checks/forensics.py`)**: enforced the Pospieszalski / Rothe-Dahlke PSD inequality `0 <= Fmin_lin - 1 <= 4 * N` (with `N = Rn * G_opt`, Z0-normalized) in `NoiseData.integrity_issues()` and added `check_bosma_noise_consistency` when `NoiseData` is paired with a passive 2-port S-matrix.
- **2K-Port Mixed-Mode Active Stability & Generalized Nyquist Diagnostics (`bounds/stability_circles.py`)**: replaced the blanket `N != 2` passivity-only collapse with exact 2x2 `DD` / `CC` Edwards-Sinsky `mu1`/`mu2`, `K`, `B1`, `MAG`/`MSG`, cross-mode `DC`/`CD` coupling diagnostics, and multi-port corner Nyquist determinant checks (`open(+1)`, `short(-1)`, `ind(+j)`, `cap(-j)`).
- **Wrapping-Free AAA Group Delay & Bode-Blaschke Excess-Phase Diagnostics (`checks/metrics.py`, `checks/causality.py`)**: added `group_delay_aaa_ns` and `phase_linearity_deg` (`27 -> 29` metrics) with analytic barycentric derivatives (Schneider-Werner at support points) and honest `gradient_fallback`, plus `analyze_bode_blaschke_phase` distinguishing minimum-phase, RHP all-pass Blaschke excess phase, transport delay, and non-causal phase advance.
- **Read-Only Filter Forensics (`checks/filter_forensics.py`, CLI `filter-audit`, 17th MCP `rf_audit_filter`)**: pole/zero extraction via AAA arrowhead pencil, Cohn (1959) unloaded `Q_u` estimate, and conditioning-gated read-only Cameron (2003) `N+2` transversal coupling matrix synthesis. Strictly enforces graveyard T-10: zero detuned Gauss-Newton optimization, immediate `OUT_OF_SCOPE` abstention when passband `RL < 8 dB` or conditioning/fit gates fail.
- **Fixture & Calibration CLI Expansion (`checks/fixture_forensics.py`, `integrations/cli.py`)**: exposed `vna-12term` (wrapping `check_vna_12term_error_box`), added 4-port differential `2x-thru` (`DD`/`CC`/`SCD21`), added `check_trl_kit` + `trl-kit` CLI for 3-standard TRL singularity auditing, and upgraded `diagnose_network` to batched all-port TDR (`compute_tdr_profiles_batch`).
- **Full `.rfpack.zip` Thermodynamic & Energy-Balance Inspection (`io/rfpack.py`, `engine/runner.py`)**: kept `manifest.schema_version = "1.0"` and added `poynting_audit`, `hb_receipt`, `load_pull_receipt`, and `layout_ports` (`14 -> 18` optional keys, backward-compatible with 17-key ecosystem contract) with PAE, drain efficiency, energy conservation, thermal/SOA, Smith `|Gamma_L| < 1`, and enhanced `farfield` (`total_efficiency <= radiation_efficiency <= 1`) checks.
- **`.s16p` Vectorization & Performance**: `np.fromstring` fast float parsing in `touchstone_fast.py` and `touchstone21.py`, batched `np.fft.irfft` TDR in `time_domain.py`, `full_matrices=False` SVD in `aaa.py`, vectorized broadcasted Triverio FDR with shared frequency-grid precomputation and inline Horner polynomial evaluation in `causality.py`, removed coarse global `_VF_LOCK` contention (thread-local `np.errstate`), and cached singleton `MetricRegistry` + single renormalization per `MaskAssertionsCheck.evaluate()`.

## [1.2.0] - 2026-12-25

### Added (`C-120CT-RFEXAM`)
- **RF Physics Fault Injector (`IDEA-32`)**: added `rfauto_contract.forensics.fault_injector`, CLI `rfauto-contract inject-fault`, and MCP tool `rf_inject_fault` supporting 8 deterministic fault modes (`non_passive`, `non_causal`, `fixture_deembed_error`, `reciprocity_break`, `mixed_mode_ref_mismatch`, `active_device_disguise`, `invalid_noise_data`, `undersampling_aliasing`) with ground-truth manifest JSON (`fault_type`, `params`, `seed`, `expected_flags`, `source_sha256`, `output_sha256`). Strictly read-only on source files.
- **Full 2-Port & Multi-Port Stability Analysis (`IDEA-87`)**: added `compute_b1_factor` and `compute_stability_analysis` in `bounds/stability_circles.py` (`K`, `B1`, `mu1`/`mu2`, source/load stability circles, `MAG`/`MSG`, multi-port strict passivity sufficiency), metric `stability_b1` (`26 -> 27` metrics), CLI `stability` + `diagnose --stability`, and MCP tool `rf_analyze_stability`.
- **TDR Millimeter-Precision Fault Localization (`IDEA-88`)**: added `localize_tdr_fault` in `checks/time_domain.py` outputting physical discontinuity distance in `mm` (given `--eps-eff`) and polarity (`open` / `short` / `inductive_peak` / `capacitive_dip` / `matched`), wired into `tdr` CLI, `diagnose --eps-eff`, and `fixture --eps-eff`.
- **Minimal Unsatisfiable Core (`IDEA-89`)**: added `compute_minimal_relaxations` and `compute_report_muc_relaxations` in `services/feasibility.py`, attaching structured single/pair `minimal_relaxations` whenever coupled pre-flight bounds fail.
- **Per-Port & Per-Mode Energy-Violation Blame Attribution (`IDEA-90`)**: added `compute_passivity_blame` and `compute_reciprocity_blame` in `checks/forensics.py`, reporting dominant port shares and `DD`/`CC`/`DC`/`CD` mixed-mode shares for 4/8/12P networks at `worst_freq_hz`.
- **VNA GUM S-Parameter Uncertainty Propagation (`IDEA-35`)**: added `propagate_sparam_uncertainty_margin` in `checks/uncertainty.py` supporting `u_mag`, `u_phase_deg`, or 2×2 `cov_ri`, classifying margins cleanly into `PASS` / `UNCERTAIN` / `FAIL`, wired into `ContractRunner`.
- **Stateless Low-Latency Batch Verifier (`IDEA-36`)**: added `rfauto_contract.services.batch_verify.verify_network_batch`, CLI `batch-verify`, and MCP tool `rf_verify_batch` for zero-cache, zero-mutation benchmark & RL evaluation (**16 MCP tools + 2 resources**).
- **Band-Limited Causality Diagnostics (`IDEA-33`)**: enriched `checks/causality.py` `OUT_OF_SCOPE` verdicts with `coverage_ratio`, `dc_gap_ratio`, `decade_coverage`, `dominant_truncation_source`, and clear engineering explanation/remediation hints.

### Fixed (`IDEA-34`)
- `diagnose` on active 2-port devices (`detected_active=True`) now emits `ACTIVE_DEVICE_GAIN_EXPECTED` (`severity="info"`) instead of misleading `PASSIVITY_UNCONVERGED_MESH`, while passive contracts strictly preserve `PASSIVITY_UNCONVERGED_MESH` and **`exit_code == 2`**.

## [1.1.0] - 2026-12-24

### Added (`C-110CT-SYMPY40`)
- Upgraded `bounds/sympy_audit.py` from `2/40` to **`40/40` genuine bidirectional SymPy <-> production live cross-checks** (`symbolic_checked_count=40`, `live_impl_checked_count=40`, `failed=[]`), covering all 34 analytical pre-flight bounds and all 6 `.sNp` data-driven bounds (`B3`, `B5`, `B8`, `B11`, `B13`, `B14`) with synthetic Touchstone artifacts and negative controls in `tests/unit/test_sympy_audit_40.py`.
- Added read-only `NoiseData.integrity_issues()` forensics (NaN/Inf, duplicate/non-ascending frequencies, `nfmin_db < 0`, `|gamma_opt| >= 1`, `rn_ohm <= 0`) surfaced as `checks.forensics.noise_integrity` and `metadata.noise_integrity` in `services/diagnosis.py`.
- Added comprehensive `tests/unit/test_enh04_multiport_noise.py` regression suite (39 tests covering 4/8/12-port mixed-mode, non-50 Ω noise renorm, corrupt noise blocks, multi-line TS 2.1 noise, >4 KB headers, `[Begin Information]`, hyphenated tokens, and partial `measured_mask`).

### Fixed (`ENH-04` & SymPy Discrepancies)
- **SymPy/production calibration (6 discrepancies)**: exact `10/ln(10)` Cohn coefficient (`B7`), denominator `|1 + Gamma_opt|^2` in `B13` audit, exact `20*pi/ln(10)` dielectric loss coefficient in `bounds/skin_effect_loss.py` (`B15`), piecewise `w/h < 1` + higher-order mode cutoffs in `B21`, exact Bessel derivative root check `J1'(ka)Y1'(kb) - J1'(kb)Y1'(ka) == 0` in `B30` (`sym_b30_coax_te11_bessel_root`), and exact Gaussian phase-noise EVM floor in `B39` (`sym_b39_evm_gaussian_pn`). Fixed docstring `run_b1_b62_sympy_audit` -> `run_b1_b40_sympy_audit`.
- **[CRITICAL]** Preserved `net.noise` in `core/renorm.py:renormalize_network()` instead of silently dropping `noise=None`.
- **[CRITICAL]** Möbius-transformed a 50 Ω source into the `NoiseData.z0_ohm` reference frame in `checks/metrics.py` (`nf_50ohm_db`) and `bounds/noise_circles.py` (`source_gamma_in_noise_frame`).
- Refused silent flat-clamp extrapolation in `checks/metrics.py:_make_noise_fn()`, added frequency-proximity guard in `reporters/charts.py`, and guarded non-finite `nfmin_db` in `web/routes/common.py`.
- Hardened Touchstone 2.1 parsing (`io/touchstone.py`, `io/touchstone21.py`, `io/touchstone_fast.py`): streaming header sniff past 4 KB (16 MB cap), aligned default 2-port order (`21_12`), skipped `[Begin Information]..[End Information]`, accepted hyphenated `D1-2` mixed-mode tokens, preserved mode-consistency warning (`Z_D != 4*Z_C`) on `[Reference]`, and parsed multi-line wrapped `[Noise Data]` with `[Number of Noise Frequencies]` and non-finite retention.
- Generalized mixed-mode transformations and metrics to **4/8/12 ports** (`K >= 1` differential pairs) across `core/models.py`, `checks/mask_assertions.py`, `checks/metrics.py`, `checks/si_pi_channel.py` (with 50 Ω renorm before mixed-mode), and `reporters/charts.py` (fixing `scd21_db` previously reading `Sdc21`).
- Honored partial `measured_mask` BEFORE renormalization across `checks/forensics.py` (`check_integrity`, `check_passivity`, `check_reciprocity`) and `services/diagnosis.py`, preventing zero-fill contamination.

## [1.0.0] - 2026-12-24

### Changed (Debloat & Honest Convergence)
- **Reset public version to `1.0.0`** following surgical debloat ("去伪存真 · 大瘦身与缺陷根治").
- Removed speculative / non-core modules and JSON-shell `.rfpack.zip v3` payload checkers (`xparam_xnp`, `xparam_forensics`, `multiphysics_signoff`, `quantum_signoff`, `tapeout_gate`, `merkle_lineage`, `rfproof_html`, `broadband_synthesis`, `cryo_quantum`, `emc_esd`, `pa_phase_isac`, `array_mimo_ruze`, `v5_routes`, `view_v5`, offline WASM demo, GitLab/Jenkins/Bazel templates, and static IBIS-AMI S-expression parser).
- Restored **40 cohesive SymPy-verified `RF-Bounds` rules** (`30 core_rf + 10 rf_system`, B1–B40; honestly documenting **6 `.sNp` data-driven** vs **34 analytical pre-flight** rules).
- Replaced 62-rule polytope padding with the 4 genuinely coupled canonical constraints (`bode_fano_canonical`, `chu_harrington`, `cohn_filter_loss`, `friis_noise`).
- Labeled SI/PI COM/ERL outputs honestly as simplified analytical approximations (not full standards-certified COM/ERL simulation).
- Removed JSON-only `check_pdn_signoff_payload`; PDN signoff requires real 1/2-port Touchstone files.

### Added (Wired B-Tier Gold)
- Unified `.cti` (CITIfile), `.mdf` (MDIF), and Touchstone 2.1 `[Mixed-Mode Order]` dispatch directly inside `io/touchstone.py:load_touchstone()`.
- Exposed IEEE Std 370 fixture forensics (`2x-thru`, `1x-reflect`, `4n`, `deembed`) via CLI `rfauto-contract fixture` and read-only MCP tool `rf_audit_fixture` (**13 tools + 2 resources**).

## [3.0.0] - 2026-12-23

### Released
- **18-Month Grand Signoff Final Release (`3.0.0`, Wave `W24`)**:
  - Finalized `rfauto-contract` from `3.0.0rc1` to **`3.0.0`** across package metadata, Web Workbench assets, MCP install guidance, all 4 CI platforms (GitHub Actions, GitLab CI, Jenkins, Bazel `MODULE.bazel` `"3.0.0"`), Agent skills, illustrated technical overviews, and all 22 version-pinned tests.
  - Preserves all 8 refreshed W22 bilingual dual-theme SVGs byte-for-byte, `62` SymPy-verified `RF-Bounds` rules (`52 core_rf + 10 rf_system`, B1–B62, `coverage_ratio=1.0`), `26` plugin metrics, `27` live Pareto curves, `12` atomic read-only MCP tools + `2` catalog resources, `10` super-loops non-bypassable `exit_code == 2` red-team defense, 8-pillar pre-tapeout final signoff gate, WCAG 2.1 AA Loop Bench v5.x, `< 3 MB` offline WASM demo, zero CDN, and strictly zero PyPI.

## [3.0.0rc1] - 2026-12-23

### Changed
- **Q6 Release Candidate Convergence (`3.0.0rc1`, `C-300CT-RC1`)**:
  - Pre-converged package version (`pyproject.toml`, `__init__.py`), Web Workbench assets (`tokens.css`, `components.css`, `index.html`, `server.py`, `ui_strings.py`), MCP install hint, all 4 CI platforms (`action.yml`, GitLab CI, Jenkins, and Bazel `MODULE.bazel` SemVer `"3.0.0-rc.1"`), and all 20 version-pinned tests to `3.0.0rc1`.
  - Refreshed all **8 W22 bilingual dual-theme SVGs** (`assets/rfauto-ecosystem[-zh]-{light,dark}.svg` and `assets/contract-architecture[-zh]-{light,dark}.svg`), matching the locked family ecosystem SHA-256 checksums byte-for-byte.
  - Unified `docs/TECHNICAL_OVERVIEW.md` and `docs/TECHNICAL_OVERVIEW_zh.md` onto the complete 18-month Q6 RC stack (62 SymPy-verified bounds B1–B62, 26 metrics, 27 Pareto curves, 12 read-only MCP tools + 2 resources, `.rfpack.zip v3` 10-key verification, 8-pillar pre-tapeout final signoff gate, Merkle lineage, 10 super-loops red-team defense, WCAG 2.1 AA Loop Bench v5.x, and `< 3 MB` offline WASM demo).

## [2.9.0] - 2026-12-23

### Improved
- **WCAG 2.1 AA Accessibility Calibration (`web/static/tokens.css`, `components.css`, `layout.css`, `index.html`, `i18n_data/ui_strings.py`, `C-290CT-1`)**:
  - Updated stale `v0.9.0` CSS headers to `v2.9.0`, reserved `--copper-dim` strictly for non-text decorative borders/fills, and upgraded `::selection` to high-contrast `--int`/`--int-ink` (`6.93:1` Bench Dark, `5.41:1` Lab Paper).
  - Added bilingual `.rf-skip-link` (`#main-content`, `tabindex="-1"`), global `:focus-visible` keyboard outline ring (`>= 4.86:1`), `role="tabpanel"` on all `#v5Panel-*` views, `aria-label` on `#v5Tabs` and `#glossaryClose`, and `skip_main` `I18N` entry.
- **Full-Stack CI Templates & Offline WASM Documentation**:
  - Synced `action.yml`, `ci/gitlab/.gitlab-ci.yml`, `ci/jenkins/Jenkinsfile`, `ci/bazel/rules_rfcontract/MODULE.bazel`, and `docs/GITHUB_ACTION.md` to `v2.9.0` (GitHub-only install, strictly zero PyPI) with end-to-end GitLab/Jenkins/Bazel and `< 3 MB` offline WASM verification guidance.

### Added
- **WCAG AA & CI Docs Automated Gate (`tests/unit/test_w21_wcag_and_ci_docs.py`)**:
  - Exact WCAG 2.1 relative-luminance contrast checks across both themes (`>= 4.5:1` text, `>= 3.0:1` focus ring), skip-link / ARIA / `:focus-visible` assertions, zero stale CSS headers, full-stack CI template checks (zero bare PyPI), and `< 3 MB` WASM verification.

## [2.8.0] - 2026-12-23

### Security & Hardening
- **RFPack v3 Red-Team Defenses in `ContractRunner.run_rfpack()` (`engine/runner.py`, `C-280CT-1`)**:
  - Added `rfpack.hil_measurement` integrity and passivity guard rejecting `passivity_enforced_silently=True`, `afr_passive_ok=False`, passive DUT `max_singular_value > 1.001`, non-finite values (`NaN`/`Inf`), and explicit `HARD_VIOLATION` with non-bypassable `exit_code == 2`.
  - Added single-bundle `rfpack.merkle_lineage` self-consistency audit independently recomputing `compute_rfpack_merkle_root(src)` and rejecting mismatched declared roots (`bundle_merkle_root` / `merkle_root` / `root_hash`) or self-loops (`exit_code == 2`). Also aligned built-in demo bundle in `web/routes/v5_routes.py` to emit authentic computed Merkle roots.
  - Hardened `rfpack.si_pi_com` to reject spoofed `status="PASS"` payloads carrying `passivity_enforced_silently=True`, `aggressor_passive=False`, singular values `> 1.001`, or non-finite values (`exit_code == 2`).
- **Formal Proof Contradiction Guard (`services/broadband_synthesis.py`)**:
  - Rejected logically contradictory resealed proofs claiming `verified=True, feasible=True` with non-empty `unsat_core`.

### Added
- **10 Super-Loops Red-Team Penetration Suite (`tests/unit/test_w20_superloops_redteam.py`)**:
  - End-to-end negative vectors covering all 10 super-loops (`formal_proof`, `merkle_lineage`, `multipactor_margin`, `tapeout_certificate`, `si_pi_com`, `pdn_signoff`, `xparam_nonlinear`, `quantum_epr` + Foster/Caves, `multiphysics_stress`, `hil_measurement`), asserting non-bypassable `HARD_VIOLATION (exit_code == 2)`.

## [2.7.0] - 2026-12-23

### Added
- **Pre-Tapeout Final Signoff Gate Rule Engine (`checks/tapeout_gate.py`, `C-270CT-1`)**:
  - Added `evaluate_tapeout_signoff_gate(...)` aggregating all 8 signoff pillars (`physics_bounds_b1_b62`, `uncertainty_gum_mc`, `pdn_signoff`, `multiphysics_thermo_ruze`, `multipactor_margin`, `fab_drc_ipc2581_gerber`, `tamper_lock`, `merkle_lineage`) and issuing tamper-evident §15.1 `tapeout_certificate.json` (`verdict`, `exit_code`, `all_checks_signed`, `certificate_sha256`, `passivity_enforced_silently=False`, `allow_nan=False`).
  - Added `verify_tapeout_certificate_payload(...)` integrated into `ContractRunner.run_rfpack` (`rfpack.tapeout_certificate`), hard-blocking forged approvals, digest tampering, missing required locks, or broken lineage with `HARD_VIOLATION (exit_code == 2)`.
  - Added CLI command `rfauto-contract tapeout-signoff` (`--topology`, `--lineage`, `--lock-sha256`, `--expected-lock-sha256`, `--drc-json`, `--out`, `--html`, `--json`) and pre-tapeout certificate summary card inside zero-CDN `.rfproof` HTML reports.

## [2.6.0] - 2026-12-23

### Added
- **Dual-Signed `.rfproof` HTML Report for `.rfpack.zip v3` 10 Keys (`reporters/rfproof_html.py`, `cli.py`, `C-260CT-1`)**:
  - Upgraded `rfauto-contract rfpack-inspect --html <out.rfproof.html>` to render a zero-CDN bilingual dark/paper single-file proof listing all 10 §15.1 keys (presence, 64-hex SHA-256, verdict badge, compact metrics), dual-signed digests (`bundle_manifest_sha256` + `proof_envelope_sha256`, optional HMAC-SHA256 verification), and a non-collapsible `HARD_VIOLATION (exit_code = 2)` banner.
- **Cross-Bundle `merkle_lineage` Consistency Audit (`checks/merkle_lineage.py`, `cli.py`, `integrations/mcp_server.py`)**:
  - Added `compute_rfpack_merkle_root(...)` and `audit_merkle_lineage_chain(...)` verifying binary SHA-256 Merkle roots and acyclic `parent_roots` DAG continuity; tampering, broken links, or cycles return `HARD_VIOLATION (exit_code == 2)`. Wired into `rfpack-inspect --lineage` and optional `lineage_paths` on `rf_inspect_rfpack` (preserving 12 read-only MCP tools + 2 resources).

### Fixed
- **COM Pulse-Response Waterfall SVG X-Axis Clearance (`web/static/viz.js`)**:
  - Increased default `height` from `290` to `308`, set `botH = 84` (`+7`/`+8` ticks at `y = 278`), and centered `Cursor offset (UI)` at `y = 300` (`22 px >= 16 px` vertical clearance).

## [2.5.0] - 2026-12-23

### Added
- **Loop Bench v5.x Visual Signoff Suite (`web/routes/v5_routes.py`, `web/static/view_v5.js`, `viz.js`, `C-250CT-1`)**:
  - Added `POST /api/multiphysics-slice` (coupled 2D temperature / von Mises stress / Ruze surface RMS / multipactor margin slice viewer with inline SVG colorbar, threshold alerts, non-finite guard & honest `exit_code == 2` on breakdown).
  - Upgraded `POST /api/sipi` with optional `optimize_eq` and `pulse_response_waterfall` (no-EQ vs equalized pulse curve + pre/main/post cursor ISI waterfall SVG chart).
  - Added `POST /api/rfpack-v3-inspect` (supports built-in demo, violation negative control, raw `.rfpack.zip` upload, and base64 JSON) returning SHA-256 checksums, presence, and verdicts for all 10 §15.1 v3 payload keys.

## [2.4.0] - 2026-12-23

### Added
- **Joint CTLE + 3-Tap Tx-FFE + Clamped Rx-DFE Equalizer Optimizer (`checks/si_pi_channel.py`, `C-240CT-1`)**:
  - Added deterministic `optimize_channel_equalizer(...)` and optional `optimize_eq`, `ctle_grid_db`, `ffe_pre1_grid`, `ffe_post1_grid`, `dfe_tap_limits_v` fields enforcing $\sum |c_k| \le 1$ ($c_0 > 0$) and per-tap $|b_j| \le b_{\max,j}$.
- **Multi-Aggressor FEXT / NEXT Crosstalk Signoff (`checks/si_pi_channel.py`, `integrations/mcp_server.py`)**:
  - Added `evaluate_multi_aggressor_crosstalk(...)` computing uncorrelated power-sum `icn_fext_mv`, `icn_next_mv`, `icn_total_mv`, `ps_fext_nyq_db`, `ps_next_nyq_db`, and `icr_nyq_db`, injected directly into COM/eye denominators, with strict aggressor passivity enforcement (`HARD_VIOLATION` `exit_code == 2`).

## [2.3.0] - 2026-12-23

### Added
- **Full B1–B62 SymPy Symbolic Proof Audit (`bounds/sympy_audit.py`, `C-230CT-1`)**:
  - Added canonical 1:1 `BOUNDS_AUDIT_CATALOG` (`62 = 52 core_rf + 10 rf_system`) and lazy-SymPy `run_b1_b62_sympy_audit()` proving **62/62** rules (filling previously unbundled B3–B18 & B24 and pinning B59 Koch 2007 positive sign, B61 Caves limit, B43 Floquet TM0, B45 TRP conservation).
- **Expanded Read-Only MCP Server (`10 → 12` tools + `2` resources)**:
  - Added `rf_audit_si_pi_channel` and `rf_audit_pdn_signoff` (strictly read-only, `allow_nan=False`, zero silent clamping); enriched `rfauto-contract://catalog/bounds` entries with `b_code`, `fidelity_tier`, and `sympy_verified`.

### Changed
- **Comprehensive `docs/FIDELITY.md` Overhaul (`v2.3.0 / Loop Bench v5.0`)**:
  - Replaced stale `v1.6.0 / 40 / B1–B40` header with exact ordered B1–B62 main table + standardized forensics/signoff/RFPack v3 module matrix, protected by automated regex anti-drift tests.

## [2.2.0] - 2026-12-23

### Added
- **5 SymPy-Verified Cryogenic Quantum Bounds B58–B62 (`bounds/cryo_quantum.py`, `57 → 62`: `52 core_rf + 10 rf_system`, `26 metrics`, `C-220CT-1`)**:
  - `quantum_purcell_t1_limit`, `quantum_dispersive_chi_bound`, `quantum_critical_photon_ncrit`, `quantum_caves_noise_limit` (Caves quantum floor breach → `HARD_VIOLATION` `exit_code == 2`; explicit `phase_sensitive=True` → `OUT_OF_SCOPE`), and `cryo_readout_power_budget`.
- **RFPack v3 Quantum EPR & 3D Q3D/IR-Drop PDN Signoff (`checks/quantum_signoff.py`, `checks/pdn_signoff.py`, `engine/runner.py`)**:
  - Wired `check_quantum_epr_payload` (Foster sum rule, EPR bounds, Purcell/n_crit) and `check_pdn_signoff_payload` (broadband target impedance + 3D Q3D DC IR-Drop) into `ContractRunner.run_rfpack`.

### Fixed
- **Loop Bench v5.0 `⑤ Signoff` CSS Horizontal Overflow (`web/static/layout.css`, `web/static/components.css`)**:
  - Added `.nx-stack > * { min-width: 0; }` and wrapped `.rf-code-pre` (`max-width: 100%; min-width: 0; box-sizing: border-box; overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere;`) eliminating the `1509.2px > 1280px` overflow on SI/PI PAM4 & PDN views.

## [2.1.0] - 2026-12-23

### Added
- **3D Thermo-Elastic Ruze & Multipactor/Corona RFPack Signoff (`checks/multiphysics_signoff.py`, `engine/runner.py`, `C-210CT-1`)**:
  - Wired `check_multiphysics_stress_payload` (exact Ruze gain loss + scatter sidelobe rise estimate, yield/thermal checks; non-finite / `< -273.15 C` / negative stress → `HARD_VIOLATION` `exit_code == 2`) and `check_multipactor_margin_payload` (`margin_db < 0` or `HARD_VIOLATION` → `exit_code == 2`, `0..6 dB` → `FAIL` `exit_code == 1`) into `ContractRunner.run_rfpack`.
- **5 New SymPy-Verified EMC/ESD Bounds B53–B57 (`bounds/emc_esd.py`, `52 → 57`: `47 core_rf + 10 rf_system`, `26 metrics`)**:
  - First-principles formulas only (zero copyrighted regulatory limit tables): `emc_radiated_emission_dipole`, `emc_conducted_lisn_emission`, `emc_common_mode_cable_current`, `emc_aperture_slot_shielding` ($l_{\max} \ge \lambda/2 \to 0\text{ dB}$), and `esd_metallic_enclosure_se` (Schelkunoff `R + A + B`).

## [2.0.0] - 2026-12-23

### Added
- **Zero-CDN `<3 MB` Offline WebAssembly 1.0 Health-Check Bundle (`scripts/build_offline_wasm_demo.py`, `docs/web-demo/`, `C-200CT-1`)**:
  - Pure-Python stdlib emitter producing standalone `rfcontract_core.wasm` (646 bytes, zero imports) and single-file base64-embedded `index.html` (`10.7 KB` total `< 3 MB`, strict CSP `default-src 'none'`, `Bench Dark`/`Lab Paper`, `ZH`/`EN`, drag-and-drop `.s1p`/`.s2p` offline audit, Node.js `WebAssembly.instantiate` parity `<= 1e-12`).
- **Loop Bench v5.0 Suite (`web/routes/v5_routes.py`, `web/static/view_v5.js`)**:
  - Added 5 read-only API routes & UI tabs: `/api/sipi` (112G PAM4), `/api/pdn` (target impedance & anti-resonance), `/api/xparam` (Load-Pull/X-param with `exit_code == 2` violation demo), `/api/fleet` (joint corner + GUM MC Clopper–Pearson yield), and `/api/formal-proof` (witness & minimal UNSAT core).
- **Enterprise CI Delivery Pack (strictly ZERO PyPI)**:
  - Added `ci/gitlab/.gitlab-ci.yml`, `ci/jenkins/Jenkinsfile`, and `ci/bazel/rules_rfcontract/` preserving exit codes `0/1/2/3`.

## [2.0.0a1] - 2026-12-23

### Added
- **Formal SMT/SymPy UNSAT-Core Prover & `formal_proof.json` (`services/broadband_synthesis.py`, `services/feasibility.py`, `engine/runner.py`, `C-200CT-A1`)**:
  - Optional `[smt]` extra (`z3-solver>=4.12`, MIT) with seamless SymPy/HiGHS deletion-based MUS fallback (`prove_feasibility_formal`, `verify_formal_proof_certificate`).
  - Emits tamper-evident §15.1 `formal_proof.json` (`certificate_sha256`, `allow_nan=False`), verified automatically inside `ContractRunner.run_rfpack` (`HARD_VIOLATION` `exit_code == 2` on seal tampering; `FAIL` on verified infeasibility).
- **Broadband SRFT & Brune–Darlington Lossless Synthesis (`services/broadband_synthesis.py`)**:
  - Hurwitz/PR verification + Darlington Cauer ladder extraction (`synthesize_brune_darlington`) and Feldtkeller-factored SRFT matching (`synthesize_srft_equalizer`) enforcing $|S_{11}|^2 + |S_{21}|^2 \le 1 + 10^{-10}$.
- **JCGM 101/102 Complex MC, EURAMET cg-12, OTA & Joint Corner+MC Yield (`checks/uncertainty.py`, `services/budget.py`)**:
  - `propagate_complex_mc_jcgm102`, `build_euramet_cg12_vna_budget`, `build_ota_chamber_budget`, and `evaluate_joint_corner_mc_yield` (with Clopper–Pearson lower confidence bound and hard `exit_code == 2` on non-finite corners).

## [1.9.0] - 2026-12-23

### Added
- **6 New SymPy-Verified RF Bounds B47–B52 (`bounds/pa_phase_isac.py`, `46 → 52`: `42 core_rf + 10 rf_system`, `26 metrics`, `C-190CT-1`)**:
  - `pa_finite_knee_class_f_e_j` (Class-B/J/F/F⁻¹/E with finite knee; `> 100%` → `HARD_VIOLATION` `exit_code == 2`), `chireix_outphasing_efficiency`, `hajimiri_lee_isf_phase_noise`, `pll_integrated_jitter_bound`, `radar_isac_range_doppler_crlb`, and `isac_angle_sensing_comm_tradeoff`.
- **Read-Only Nonlinear X-Parameter `.xnp` & Load-Pull Forensics (`io/xparam_xnp.py`, `checks/xparam_forensics.py`)**:
  - Parses harmonic waves + `X(F/S/T)` + Load-Pull tables with `source_sha256` and zero mutation; enforces multi-harmonic energy conservation & `PAE <= 100%` (`HARD_VIOLATION`, `exit_code == 2`), distinguishes passive tuner `|Gamma_L| > 1` (`HARD_VIOLATION`) from active injection (`WARN`), and validates optional `.rfpack.zip v3` `xparam_nonlinear` payloads inside `ContractRunner.run_rfpack`.

## [1.8.0] - 2026-12-23

### Added
- **IEEE Std 370 1x-Reflect / 4N & TRL/SOLT/ECal 12-Term Error-Box Forensics (`checks/fixture_forensics.py`, `C-180CT-1`)**:
  - `check_fixture_1x_reflect`: Open/Short `.s1p` one-way loss, TDR delay, de-embedded phase sign consistency, precursor check, and non-bypassable passivity `HARD_VIOLATION`.
  - `check_fixture_4n`: 4-port differential mixed-mode (`SDD`/`SCC`/`SCD`/`SDC`) conversion anomaly & intra-pair skew audit.
  - `check_vna_12term_error_box`: forward/reverse 12-term error-box passivity, directivity, isolation, tracking ripple, and TRL `0°/180°` phase-singularity warnings.
- **SARIF 2.1.0 `locations` & `partialFingerprints` (`reporters/sarif_reporter.py`)**:
  - Normalized relative POSIX `artifactLocation.uri` (zero Windows drive letters), logical rule/frequency locations, and deterministic SHA-256 `partialFingerprints`.
- **GIL-Free Multiprocess Batch Diagnosis (`engine/batch.py`)**:
  - Added `executor="process"` (`ProcessPoolExecutor` with top-level pickleable worker for Windows `spawn`), parent-owned `ResultCache`, and `executor_used` reporting.
- **6 New SymPy-Verified RF Bounds B41–B46 (`bounds/array_mimo_ruze.py`, `40 → 46`: `36 core_rf + 10 rf_system`)**:
  - `hannan_element_gain_limit`, `wheeler_grating_lobe_scan_limit`, `array_scan_blindness_floquet`, `mimo_ecc_3d_pattern`, `mimo_meg_trp_conservation` (passive `TRP > P_in` → `HARD_VIOLATION` `exit_code == 2`), and `ruze_surface_error_loss`.

### Fixed
- **Web Workbench UI Polish**: cleared stale `v2.0.0` footer & asset query strings (live-bound to `/api/health` version `v1.8.0`), updated `40 → 46` bound strings, and added atomic `.is-theme-switching` class preventing Bench Dark ↔ Lab Paper transition contrast flicker.

## [1.6.0] - 2026-12-23

### Added
- **Read-Only Advanced RF Format Parsers (`io/touchstone21.py`, `io/citifile.py`, `io/mdif.py`, `C-160CT-1`)**:
  - `touchstone21.py`: full Touchstone 2.0/2.1 support (`[Version]`, `[Number of Ports]`, `[Two-Port Data Order]` `12_21`/`21_12`, `[Reference]`, `[Matrix Format]` `Full`/`Lower`/`Upper`, `[Mixed-Mode Order]` with exact unitary transform $S_{\text{se}} = M^H S_{\text{mm}} M$, `[Network Data]`, `[Noise Data]`, `[End]`).
  - `citifile.py`: HP/Keysight `CITIFILE A.01.00`/`A.01.01` parser (`RI`/`MAGANGLE`/`DBANGLE`).
  - `mdif.py`: Generalized MDIF (`.mdf`) multi-parameter sweep parser returning `MdifDataset` (`MdifBlock` list ready for corner yield evaluation).
- **Broadband Complex Redheffer Mismatch Ripple (`services/budget.py`)**:
  - Added singularity-free vectorized `redheffer_star_2port` and `evaluate_broadband_mismatch_budget` computing `mismatch_ripple_pp_db`, worst VSWR, and worst frequency while enforcing `HARD_VIOLATION` (`exit_code == 2`) on non-passive stages.
- **Mixer Spurious Planner (`services/spurious_plan.py`, CLI `spurious`)**:
  - Interval-arithmetic enumeration of $|m f_{\text{LO}} \pm n f_{\text{RF}}|$ products with IF overlap detection, high/low-side injection auto-comparison, and IF filter rejection advice.

## [1.5.0] - 2026-12-23

### Added
- **IEEE 802.3ck/dj 112G/224G PAM4 COM + ERL & Static IBIS-AMI Parser (`checks/si_pi_channel.py`, `C-150CT-1`)**:
  - Extended `evaluate_si_pi_channel` with `modulation="pam4"` (3-eye openings, $f_{\text{Nyq}} = R_b/4$), Tx FFE, Rx CTLE preset sweep, clamped Rx DFE, deterministic **COM (dB)**, **ERL (dB)**, and strict `OUT_OF_SCOPE` guard when $f_{\max} < f_{\text{Nyq}}$.
  - Added pure static read-only S-expression parser `parse_ibis_ami_text` / `parse_ibis_ami_file` (bounded nesting depth, zero DLL/`.so` loading, zero `eval`/`exec`).
- **PDN Target Impedance & Anti-Resonance Signoff (`checks/pdn_signoff.py`)**:
  - Added `evaluate_pdn_signoff` supporting 1-port `Z11(f)`, 2-port Shunt-Thru `Z21(f)`, scalar & piecewise `target_profile`, anti-resonance peak detection with $Q_{\text{est}}$, decoupling remediation hints, honest `OUT_OF_SCOPE`, and non-bypassable `HARD_VIOLATION` (`exit_code == 2`) on non-passive PDNs.
  - Wired optional `ContractSpec.pdn` and CLI `rfauto-contract pdn`.
- **`.rfpack.zip v3` 10-Key Registry & Automated Payload Checks (`io/rfpack.py`, `engine/runner.py`)**:
  - Registered all 10 §15.1 optional keys (`formal_proof`, `si_pi_com`, `pdn_signoff`, `xparam_nonlinear`, `quantum_epr`, `multiphysics_stress`, `multipactor_margin`, `hil_measurement`, `merkle_lineage`, `tapeout_certificate`) while keeping `schema_version = "1.0"`.
  - Upgraded `ContractRunner.run_rfpack` to verify embedded `mesh_quality` (`n_inverted > 0 -> exit_code 2`), passive `farfield` (`radiation_efficiency > 1 -> exit_code 2`), `thermal_drift` (`converged=False -> FAIL`), `calibration_profile`, `si_pi_com`, and `pdn_signoff`.

## [1.2.0] - 2026-12-23

### Changed
- **Wave W6 Ecosystem Convergence (`C-120CT-1`, local release candidate milestone)**:
  - Refreshed all 8 bilingual dual-theme SVG assets in `assets/` (4 byte-identical family ecosystem v2 SVGs + 4 `contract-architecture` SVGs) from the Hub generator.
  - Updated `docs/TECHNICAL_OVERVIEW{,_zh}.md`, `docs/FIDELITY.md`, `docs/GITHUB_ACTION.md`, `AGENTS.md`, `llms.txt`, `README{,_zh}.md`, and byte-identical dual `SKILL.md` mirrors to cover the complete W1–W5 verification stack (`bounds=40, core_rf=30, metrics=26`, 10-tool read-only MCP, Loop Bench v4.0, certified feasibility polytope, SI/PI eye signoff, artifact-resistant non-DC TDR).
  - Kept zero-PyPI, zero-CDN, zero-`import rfauto`, read-only `.sNp`/`.subckt`/`.rfpack.zip`, and `exit_code == 2` hard-violation guarantees unchanged.

## [1.1.0] - 2026-12-23

### Added
- **SI/PI Transient Eye-Diagram & Channel Signoff (`checks/si_pi_channel.py`, `C-110CT-1`)**:
  - Added read-only `evaluate_si_pi_channel` supporting 2-port single-ended and 4-port differential (`SDD21`/`SDD11`/`SCD21`) Touchstone networks plus safe AST/MNA parsing of `rfauto-helm` passive SPICE `.subckt` macromodels (both `LAPLACE` and `Foster RLGC` networks).
  - Computes causal pulse response, exact Peak Distortion Analysis (PDA) worst-case eye opening, deterministic fixed-seed PRBS eye height (mV) & width (UI), Nyquist IL/RL, and COM-style SNR margin (with optional link-budget noise linkage and honest `OUT_OF_SCOPE` when Nyquist exceeds `f_max`).
  - Wired optional `si_pi` field into `ContractSpec` / `ContractRunner` and added CLI `rfauto-contract si-pi`.

### Improved
- **Artifact-Resistant Non-DC TDR (`checks/time_domain.py`)**: Added `method="auto" | "hermitian_irfft" | "causal_deconv_tdr"` using smooth C1 phase-slope-preserving low-frequency extrapolation and 4-term Blackman-Harris (-92 dB sidelobe) apodization, reducing Gibbs/truncation false precursors on non-DC causal lines while retaining full detection of genuine acausal precursors.
- **Lab Paper Theme WCAG AA Contrast (`web/static/tokens.css`, `components.css`)**: Strengthened `--t3`, `--t2`, and `--border-strong` tokens plus `#homeDrop small` and `#dismissGuideBtn` contrast in daylight `Lab Paper` theme.

## [1.0.0] - 2026-12-23

### Added
- **Certified Feasibility Polytope Synthesis (`services/feasibility.py`, `C-100-1`)**:
  - Upgraded pre-flight feasibility screening with `compute_feasibility_polytope`: conservative linear half-spaces $A x \le b$ over `[fbw, rl_db, il_db, ka]`, `scipy.optimize.linprog` maximum inscribed Chebyshev ball `(center, radius)`, 2D certified polygon slices (`fbw_vs_rl`, `fbw_vs_il`, `ka_vs_fbw`), optional `rfauto-kb` `spec_targets.json` overlay, and full 40-bound back-check guaranteeing `false_positive_count == 0` (tagged `derived=True, not_a_solver_result=True`).
- **10-Tool Read-Only MCP Server (`integrations/mcp_server.py`)**:
  - Expanded from 5 to 10 atomic read-only tools (+ 2 catalog resources) by adding `rf_check_feasibility`, `rf_inspect_rfpack`, `rf_batch_diagnose`, `rf_check_corners`, and `rf_synthesize_l_match`.
  - Added optional `measured_mask` and `z_ref_ohm` parameters to `rf_audit_sparam`, keeping `FastMCP` lazy-imported and zero PyPI references (`@v1.0.0`).
- **Loop Bench v4.0 Web Workbench (`web/`)**:
  - Added interactive Feasibility Polytope 2D slice + Chebyshev ball + prior overlay panel (`POST /api/feasibility`).
  - Added `.rfpack.zip v2` full-payload bundle inspector tab (`POST /api/rfpack` now returns decoded v1+v2 `payloads` and `v2_present_keys`).
  - Kept zero-CDN, `Bench Dark`/`Lab Paper` dual theme, symmetrical `ZH`/`EN` i18n, `?` tooltips, glossary, and zero `oscilloscope` guarantees.

## [0.9.5] - 2026-12-22

### Added
- **GUM (JCGM 100:2008) Uncertainty Propagation & Guard-Banding (`checks/uncertainty.py`, `C-095-1`)**:
  - Implemented `UncertaintyComponent`, `UncertaintyBudget` (strict Pydantic v2 `extra="forbid"`, optional correlation matrix), `propagate_gum_uncertainty` (Welch–Satterthwaite effective DOF $\nu_{\text{eff}}$, coverage factor $k_{95}$, expanded uncertainty $U_{95\%}$), and ILAC-G8 / ISO 14253-1 `evaluate_guard_band` (`PASS_GUARD_BANDED`, `GUARD_BAND_WARN`, `FAIL_OUT_OF_SPEC`, honest `OUT_OF_SCOPE` when missing).
  - Wired optional `uncertainty` budget field into `ContractSpec` (`core/models.py`) and `ContractRunner.run_in_memory`.
- **Adjoint-Guided WCC & Finite-Sample Yield Estimators (`checks/corners.py`)**:
  - Added `screen_adjoint_wcc` consuming `gradients.json` sensitivities to rank top-$K \le 10$ worst-case corners and emit `CORNER_COVERAGE_GAP` when submitted corners miss the worst direction.
  - Added deterministic `estimate_yield_importance_sampling` (with Kish ESS collapse guard), `estimate_yield_subset_simulation` (Au & Beck 2001), and `compute_split_conformal_margin_bound`.
- **Adaptive Feedback Exporter (`io/rfpack.py`)**: Added `build_adaptive_feedback` and `export_adaptive_solver_hints` emitting upgraded `contract_mask.json` (`refine_windows_hz`) and `solver_hints.json` (`schema_version="1.0"`, `priority_anchor_freqs_hz`, `refinement_bands_hz`, `suggested_tol_rel`, `source="rfauto-contract"`) from `undersampling` and `arbitration` diagnostics.

## [0.9.0] - 2026-12-22

### Added
- **IEEE Std 1597.1 FSV & $K \ge 3$ consensus arbitration (`checks/arbitration.py`, `C-090-1`)**:
  - Implemented `compute_fsv_metrics` (`ADM`, `FDM`, `GDM`, 6-tier IEEE qualitative scale `Excellent..Very Poor`).
  - Upgraded complex resampling to magnitude + unwrapped phase (anti-ringing on electrically long lines) with Re/Im spline fallback near deep nulls.
  - Added $O(N^2)$ correlation-graph port polarity detection lifting the `N <= 4` brute-force limit.
  - Added `arbitrate_consensus(networks, ...)` computing symmetric $K \times K$ pairwise FSV GDM matrix, consensus medoid, and outlier solver flags.
- **Read-only IEEE Std 370 2x-Thru fixture forensics (`checks/fixture_forensics.py`)**: Added `check_fixture_2x_thru` and `check_deembed_quality` separating `CLEAN`, `FIXTURE_OVER_DEEMBED`, `FIXTURE_UNDER_DEEMBED`, `FIXTURE_ASYMMETRY`, `FIXTURE_NON_PASSIVE`, and `DUT_DEFECT_SUSPECTED` (zero source mutation or passivity clamping).

### Fixed
- **Zero silent exception swallowing in `checks/undersampling.py`**: Replaced `except Exception: pass` with structured `aaa_warnings` and `aaa_fallback_pairs` telemetry; upgraded $N \ge 8$ port-pair selection (all $N$ reflections + energy/curvature-ranked crosstalk pairs, `>= 2N` pairs) to prevent weak crosstalk notch misses.
- **Multi-port TDR & Hermitian DC extrapolation (`services/diagnosis.py`, `checks/time_domain.py`)**: Replaced hardcoded `port=1` with full-port `1..N` TDR (`details["per_port_tdr"]`, worst-port summary); added phase-consistent Hermitian low-frequency DC extrapolation and optional `taper_frac` boundary taper.
- **`.rfproof` HTML polish (`reporters/charts.py`, `reporters/html_singlefile.py`, `integrations/cli.py`)**: Added `use_css_tokens` dark/paper theme adaptation on static Bode/Smith/TDR SVGs, responsive `.canvas-box svg` scaling, and `td.nowrap` preventing mid-word breaks on `HARD_VIOLATION` / `rule_id`.

## [0.8.0] - 2026-12-22

### Added
- **Mixed `.sNp` / `.rfpack.zip` Cascaded Link Budget (`services/budget.py`, `C-080-1`)**:
  - Extended `StageSpec` (still `extra="forbid"`) with optional `sparam_path`, `rfpack_path` (mutually exclusive, SHA-256 verified), `in_port`, `out_port`, `eval_freq` (strict in-band interpolation, no extrapolation), and `z_source_ohm`.
  - Computes cascaded complex $\Gamma_S / \Gamma_{\text{out}} / \Gamma_{\text{in}}$, `vswr_in`, `mismatch_loss_db`, available power gain `available_gain_db` ($G_a$), and exact IEEE `NoiseData` ($F_{\min}, \Gamma_{\text{opt}}, R_n$) mismatched noise factor; emits `HARD_VIOLATION` (`exit_code == 2`) on non-passive measured passive stages without silent clamping and honest `OUT_OF_SCOPE` when active noise data is absent.
  - Added per-stage telemetry (`source_kind`, `source_sha256`, `eval_freq_hz`, `gamma_in_mag`, `gamma_out_mag`, `noise_model`) and a measured 2-port summary table in `render_budget_markdown`.
- **`ContractRunner.run_rfpack()` (`engine/runner.py`)**: First-class bundle verifier validating relative paths and Touchstone SHA-256 before running forensics and optional contract assertions.
- **`.rfpack.zip v2` optional payloads & full-payload `.rfproof` HTML (`io/rfpack.py`, `reporters/html_singlefile.py`, `cli.py`)**: Registered `solver_hints`, `mesh_quality`, `geometry_spec`, `farfield`, `budget_context`, `thermal_drift`, `calibration_profile`, and `causal_receipt` (backward-compatible `manifest.schema_version="1.0"`). Upgraded `rfpack-inspect --html` to render all present payloads with zero-CDN dual-theme bilingual cards and `?` tooltips.

### Fixed
- **Unified 50 Ω power-wave renormalization in `checks/mask_assertions.py`**: Non-50 Ω networks now reuse `core.renorm.renormalize_network` identically to `forensics.py` and `arbitration.py`, recording normalization provenance in `CheckResult.details`.

## [0.7.0] - 2026-12-22

### Added
- **System-level cascaded RF link budget (`services/budget.py` & `rfauto-contract budget`)**:
  - Strict Pydantic v2 (`extra="forbid"`) models (`LinkBudgetSpec`, `StageSpec`, `ChainTargets`, `RfLinkParams`) with SI unit parsing via `core.units`.
  - Directly reuses SymPy-verified functions (`bounds.friis_noise`, `bounds.iip3_sfdr`, `bounds.p1db_iip3` when `memoryless_cubic_compressive=True`, `bounds.thermal_mds`, `bounds.evm_floor`, `bounds.adc_enob`, `bounds.link_budget`) with zero duplicated math.
  - Honest `OUT_OF_SCOPE` abstention when active stages omit required NF or linearity inputs; thermodynamic passive-loss noise factors at `temp_k` (default `290 K`).
  - Per-stage cumulative Gain/NF/IIP3/IP1dB, fractional noise and `1/IIP3` distortion attribution, `nf_bottleneck_stage` / `linearity_bottleneck_stage` / `bottleneck_stage`, conservative coherent voltage-sum IIP3 warning bound, and validated per-stage contract emission (`emit_stage_contracts`).
  - Analytic **margin elasticity & sensitivity attribution** (`d_nf_sys_db_per_db_nf`, `d_iip3_sys_db_per_db_iip3`, `d_iip3_sys_db_per_db_gain`) in JSON output, Markdown sensitivity table, zero-CDN inline SVG Tornado Sensitivity Chart (`render_budget_html`), and Loop Bench v3.1 budget table with `?` tooltip.
  - Zero-CDN bilingual dual-theme HTML waterfall report (`render_budget_html`) and PR-friendly Markdown report (`render_budget_markdown`).
- **Closed-form vectorized 2×2 singular-value passivity fast path (`checks/forensics.py`)**: Added `compute_2x2_sigma_max` for 2-port `.s2p` networks using vectorized closed-form Frobenius/determinant math with a cancellation-free scaled sum-of-squares fallback for near-degenerate/unitary/extreme-scale inputs and safe NaN/Inf propagation.
- **MCP Tool #5 (`integrations/mcp_server.py`)**: Added read-only `rf_calc_link_budget(budget_yaml)` (total 5 atomic tools + 2 catalog resources; keeps `bounds_count == 40`, `core_rf_count == 30`, `metrics_count == 26`).
- **Root Composite GitHub Action (`action.yml`) & `docs/GITHUB_ACTION.md`**: Supports `mode: check | diagnose | diff | budget`, Markdown `$GITHUB_STEP_SUMMARY`, optional `sarif-file` output, and strictly GitHub-only install (no PyPI).
- **Loop Bench v3.1 Cascaded Link Budget UI**: Added `POST /api/budget` (`web/routes/bounds_routes.py`, built-in 5.8 GHz RX demo preset), compact panel in `view_bounds.js` / `index.html`, and symmetrical bilingual `I18N` / `GLOSSARY` entries with `?` tooltips for `IIP3`, `SFDR`, `MDS`, `ENOB`, and `Bottleneck Stage`.

## [0.6.0] - 2026-12-22

### Added
- **Neutral portable interchange `v1.0` (`io/rfpack.py`)**: `export_rfpack`, `load_rfpack` (strict relative-path & Touchstone SHA-256 verification), `export_contract_mask`, `load_corner_manifest`, and `build_contract_from_prior` (`spec_targets.json` → validated `ContractSpec` draft).
- **Pre-flight physical feasibility map (`services/feasibility.py` & `rfauto-contract feasibility`)**: Deterministic screening across Bode-Fano, Chu-Harrington, Cohn finite-Qu loss, and Friis noise with optional `spec_targets.json` prior overlay and zero-CDN dual-theme SVG radar HTML export.
- **Signed Offline `.rfproof` HTML reports (`reporters/html_singlefile.py`)**: Embeds Touchstone/contract SHA-256 fingerprints, physical axiom receipt, optional Solver Accuracy Certificate card (`--cert`), optional Historical Failure Notes card (`--kb-home`), and real `__version__` footer (fixing stale version string).
- **De-embedding guidance in arbitration & diff**: Added `suggested_deembed_delay_ps` and `deembed_guidance` when port reference-plane offsets are isolated, plus explicit `--json` flag on `rfauto-contract diff`.
- **New CLI & Web routes**: `rfauto-contract rfpack-inspect`, `--corners-manifest` / `--cert` / `--export-mask` / `--rfpack-out` on `check`, `--cert` / `--kb-home` / `--rfpack-out` on `diagnose`, `--from-prior` on `inspect`, and `POST /api/rfpack` (raw `.rfpack.zip` or base64 JSON, 16 MB guard).
- **GitHub-only Release CI & pre-staged browser demo**: Added `.github/workflows/release.yml` (wheel + sdist + `SHA256SUMS.txt`, zero PyPI upload), `examples/public_arena_60s.py`, `tests/unit/test_family_contract_conformance.py`, and zero-CDN offline `docs/web-demo/index.html` (staged locally; GitHub Pages not enabled).

### Changed
- Removed all bare PyPI install commands (`pip install "rfauto-contract[mcp]"`) across docs and MCP server hints in favor of `pip install -e ".[mcp]"` and pinned `git+https://github.com/geer1895/rfauto-contract.git@v0.6.0` instructions.

## [0.5.1] - 2026-12-22

### Fixed
- **`rfauto` plugin bridge (`plugins/rfauto.py`)**:
  - Extended `_extract_network_from_mapping` to accept `"path"` alongside `"touchstone_path"` so `touchstone_exported` events emitted by `rfauto` are verified instead of skipped.
  - Added backward-compatible summary keys (`passed`, `verdict`, `worst_spec_margin`) to `pre_solve`/`spec_preflight` and `post_solve`/`touchstone_exported` hook responses, plus `rlvr_total_reward`.
  - Serialized `rlvr_reward` as a JSON-friendly dictionary via `model_dump(mode="json")` (or `None`) in both `RfAutoContractHook.on_event` and `RfAutoContractOperation.execute`, and included `rlvr_total_reward` and `worst_spec_margin` in `RfAutoContractOperation.execute`.
- Added regression tests in `tests/integration/test_rfauto_plugin_bridge.py` covering `touchstone_exported` with `"path"`, `pre_solve` impossible 3-port fields, and JSON-serializable `rlvr_reward` / `rlvr_total_reward` / `worst_spec_margin`.

## [0.5.0] — 2026-12-21

### Initial Public Release Highlights (including Web Workbench `v2.0.0` & Host Integration Fixes)
- **40 SymPy-verified `RF-Bounds` (`30 core_rf` + `10 rf_system`) & 27 live Pareto curves**: Added B29–B40 (`multisection_transformer`, `coax_te11_cutoff`, `waveguide_wall_loss`, `diff_skew_mode_conversion`, `bondwire_via_inductance`, `antenna_far_field_distance`, `doherty_backoff_efficiency`, `pa_thermal_junction`, `image_rejection_irr`, `thermal_mds_sensitivity`, `evm_snr_phase_noise`, `p1db_iip3_cubic_relation`) with 40/40 live presets and 40/40 bilingual interactive forms.
- **2,581-file tiered Touchstone corpus (`datasets/`)**: Combined 241 real open-source files (`datasets/real_world/`, BSD-3-Clause/MIT) with 2,340 deterministic synthetic physics files (`datasets/physics_corpus/`, Apache-2.0) generated by `datasets/build_physics_corpus.py` (2,220 verified + 120 adversarial controls) and 16 PVT corner families (e.g., 20-corner `n77_bpf_5g`).
- **Modular Web Workbench (`v2.0.0`, zero-CDN, bilingual `zh`/`en`)**: Two canonical themes (`Bench Dark` / `Lab Paper`), 11 ES modules, 6-step interactive Quick Guide, Memory Trace pin/overlay, Smith click-to-probe, N×N S-Matrix thumbnail grid, L-Match synthesis, Edwards-Sinsky `μ/μ'` + `NFmin` plots, RF Cascade Chain waterfall builder, 20-corner PVT yield view, paginated 2,581+ corpus explorer, async `Ctrl+K` palette, 6-control Referee Self-Test, and **3 built-in analytical demo networks** for wheel-only installs with no `datasets/` directory.
- **Public documentation & Agent readiness**: Added `AGENTS.md`, synced `SKILL.md` / `bounds-assumptions.md` (B1–B40) / `schema-reference.md`, bilingual `README.md` / `README_zh.md` with plain-language 30-second overviews, 4 bilingual light/dark ecosystem vector SVGs, `docs/DOCS_SPEC.md`, `docs/readme_headers/` (EN/ZH), `docs/TUTORIAL*.md`, `LICENSE` (Apache-2.0), `THIRD_PARTY_LICENSES.md`, `CONTRIBUTING.md`, and `SECURITY.md`.
- **Full-stack hardening & `rfauto` host integration fixes**:
  - **Fixed** `measured_mask` propagation in contract mode across `ForensicsCheck.evaluate`, `ContractRunner.run_in_memory`, `Contract.verify`, and `plugins/rfauto.py` (`_run_contract_if_present`, `RfAutoContractHook`, `RfAutoContractCandidateGate`, `RfAutoContractOperation`) so unidirectional excitations honestly abstain (`OUT_OF_SCOPE`) on reciprocity with `measured_mask_applied=True`.
  - **Improved** `network_from_rfauto` `TypeError` guidance when passed legacy `freq_ghz` / `ndarray s_params` objects.
  - Fixed `arbitrate_solvers` delay-offset detection (`PORT_REFERENCE_OFFSET_OR_FLIP`), `root_cause.py` `category="bound"` trigger, `coupled_line_directivity` `coupling_db=0` `inf` JSON leak, `addMaskRuleToYaml` `S21` port indices, `mixed_mode` `sdd22_db`, `NFmin` independent-axis plotting, atomic temp+`os.replace` cache writes, thread-safe dataset cache locking, 40×4 bound fuzz tests, and static CSS/ID/i18n integrity tests.
- **Renamed to `rfauto-contract` (`rfauto_contract`)** with backward-compatible `rf-contract` CLI alias and `--rf-contract` pytest option; default cache directory updated to `.rfauto_contract_cache/`.
- **Zero-coupling `rfauto` SPI plugin bridge (`src/rfauto_contract/plugins/rfauto.py`)**:
  - Exported entry points: `rfauto.hooks` (`RfAutoContractHook`), `rfauto.exporters` (`RfAutoContractExporter`), `rfauto.candidate_gates` (`RfAutoContractCandidateGate`).
  - Pure structural duck typing for `SParamData` & `SolveReceipt` (zero `rfauto` imports enforced by AST test), honoring `measured_mask` (#314 reciprocity discipline) plus `Operation`/`Calculator` adapters.
- **Pure-NumPy zero-`skrf` Touchstone 1.0/2.0 loader (`io/touchstone_fast.py`)**: Parses `.sNp` and `.ts` (including 2-port noise blocks, UTF-8-SIG BOM) without importing `skrf` on the hot path; lazy `skrf` fallback handles exotic `Y`/`Z`/`H`/`G`, `[Mixed-Mode Order]`, per-frequency `Port Impedance`, and complex `R` tokens (`241/241` real files parsed cleanly).
- **Root-cause synthesis, thread-safe causality & statistical corners**:
  - `services/root_cause.py` synthesizes actionable engineering root causes across forensics, TDR, bounds, arbitration, and spec failures.
  - Module-level `_VF_LOCK` in `checks/causality.py` eliminates multi-threaded warning leaks; 4-state causality reporting in `batch-diagnose` (`58 PASS / 35 WARN / 145 OUT_OF_SCOPE / 0 FAIL` on 241 real files).
  - `checks/corners.py` adds `Cpk`, `margin_mean`, `margin_std`, and exact 95% Clopper-Pearson binomial yield lower confidence bound (`yield_lcb_95`).
  - `core/renorm.py::renormalize_network` raises `ValueError` on `Re(z0) <= 0` so callers honestly abstain (`OUT_OF_SCOPE`).
- **Zero-drift JSON Schema (`schemas/rfauto_contract.schema.json`)**: Auto-generated via `rfauto-contract schema` and equality-locked in unit tests.
- **MCP Server v0.5 (`integrations/mcp_server.py`)**: 4 read-only tools (`rf_check_bounds`, `rf_check_contract`, `rf_audit_sparam`, `rf_diff_sparams`) + 2 read-only catalog resources (`rfauto-contract://catalog/bounds`, `rfauto-contract://catalog/metrics`).
- **Curated 12-task anti-reward-hacking benchmark suite (`benchmarks/suite_v1/`)**: `12/12 PASS` under `validate-suite --strict`.
- **Expanded 4-layer verification**: SymPy proofs for Balun/Coupler/Friis/Foster/Coax `30 Ω` + 100-trial random passive unitary S-matrix fuzzing (`0` false positives) + AST check locking zero `rfauto` imports in `src/rfauto_contract/`.

## [0.4.0] — 2026-12-20

### Added
- **241 deduplicated real-world Touchstone datasets (`datasets/real_world/` + `MANIFEST.json`)**: **>12× expansion** from `v0.3.0`, adding full `scikit-rf` (`<=500 KB`) corpora alongside `kit370`, `SQualCheck`, and large VNA/HFSS/CST/Helic TS2.0 `.ts` files with SHA-256 deduplication and category indexing.
- **Content-addressed SHA-256 cache & parallel batch engine**: Added `engine/cache.py` (`.rf_contract_cache/`, ignored by Git) and `engine/batch.py` (`batch_diagnose_dir`). Verified across 244 files: **cold `28.72s` (~118 ms/file), hot cache hit `0.096s` (299× speedup)**, `0` parse/runtime errors.
- **10 new SymPy-verified `RF-Bounds` rules (B19–B28, total 28 rules)**: `balun_phase_amp_balance`, `waveguide_cutoff_mode` (rectangular/circular TE/TM), `microstrip_dispersion_mode` (Hammerstad-Jensen + transverse/TE1 surface-wave), `phase_noise_leeson_jitter`, `iip3_sfdr_cascade`, `radar_range_equation` (`R^-4`), `mimo_capacity_svd` (Foschini-Telatar & Jensen ceiling), `q_factor_resonator_cavity`, `power_handling_breakdown` (coax `b/a=exp(0.5)` / `30 Ω` optimum SymPy-verified), and `thermal_noise_adc_enob`.
- **Modular backend architecture**:
  - `checks/metrics.py`: Plugin `MetricRegistry` decoupling all 26 declarative metrics (adds `return_loss_db`, `icr_db`, `phase_unwrap_deg`).
  - `services/`: `RuleCatalogService`, `DatasetCatalogService` (path-traversal guarded), `VerificationService`, and `diagnosis.py`.
  - `reporters/charts.py`: Extracted SVG chart renderers and added `extract_interactive_chart_data()`.
- **Interactive HTML Dashboard v2 (`reporters/html_singlefile.py`)**: Zero-CDN single-file report with Light/Dark theme toggle (`localStorage`), KPI summary cards, RLVR reward badge, interactive HTML5 Canvas Bode/Smith/TDR charts with crosshair hover & live `Z = R+jX Ω` readout, plus live rule search and status pills.
- **Local Zero-CDN Web Workbench (`rf-contract serve`)**: Added `src/rf_contract/web/{api,ui,server}.py` — stateless JSON API (`/api/health`, `/api/catalog`, `/api/datasets`, `/api/diagnose`, `/api/bounds`, `/api/verify`) and 4-tab Dark/Light SPA (`X-Ray Diagnose`, `28 RF-Bounds`, `YAML Studio`, `Dataset Explorer`) with zero external URLs and path-traversal protection.
- **New CLI commands**: `rf-contract rules [--json]`, `rf-contract batch-diagnose <dir> [--workers N] [--no-cache]`, and `rf-contract serve [--host] [--port] [--datasets-dir]`.

### Fixed
- Guarded empty-frequency Touchstone files (`freq_hz.size == 0` / `IndexError`) in `io/touchstone.py` and turned them into clean `TouchstoneLoadError`s.
- Fixed circular import (`__version__` moved to top of `src/rf_contract/__init__.py`; lazy import in `engine/batch.py`).
- Fixed JS quote-escaping & added HTML/DOM text escaping (`escHtml` / `textContent`) in `src/rf_contract/web/ui.py`.

## [0.3.0] — 2026-12-19

### Added
- **Real-world open-source Touchstone corpus (`datasets/real_world/`)**: 20 verified files with `MANIFEST.json` (NXP BFU520 w/ noise, Mini-Circuits ZX10Q 4P, Agilent E5071B, R&S ZNB8, SQualCheck CABLE1 RX/TX 4P, IEEE 370 `kit370` microstrips, Ansys Designer BPF, HFSS 1/2/3/8P, CST 4P & 6P TS2.0 `.ts`, Helic 6P TS2.0 `.ts`, ring slot antenna, WR-2.2 waveguide, 3P tee).
- **Touchstone 2.0 (`.ts`) & `NoiseData` I/O**: Immutable `NoiseData` (`Fmin`, `Gamma_opt`, `Rn`) attached to `NetworkData`, `from_skrf_network()` adapter, fixed `scikit-rf` 2.3 `noisy`/`noise_freq.f` extraction.
- **6 new `RF-Bounds` rules (B13–B18, total 18 rules)**: `noise_circles_match`, `stability_circles`, `skin_effect_loss` (dielectric + skin + Hammerstad roughness), `harmonic_filter_order` (Butterworth/Chebyshev/Elliptic exact order), `link_budget_shannon` (FSPL + `kTB` + Shannon capacity, adds `km` unit), and `coupled_line_directivity` (4-port coupler thru-loss conservation).
- **Time-domain TDR forensics (`checks/time_domain.py`)**: Kaiser-windowed Hermitian IRFFT step impedance `Z(t)` and acausal precursor energy ratio.
- **8 new declarative metrics**: `ild_db`, `stability_mu_prime`, `mason_u_db`, `mag_db`, `msg_db`, `group_delay_ripple_ps`, `nfmin_db`, `nf_50ohm_db`.
- **Python Fluent DSL (`Contract`) & `ContractReport.assert_pass()`**: Chainable API accepting `NetworkData`, `skrf.Network`, or Touchstone paths with `.to_yaml()`/`.save()`.
- **Zero-CDN interactive HTML dashboard**: Pure-SVG Bode + mask boxes, Smith Chart (`S11`, `VSWR=2`, optional `Gamma_opt`), TDR `Z(t)`, and vanilla-JS filter pills.
- **CLI & Benchmark upgrades**: `rf-contract diagnose`, `rf-contract diff-reports`, `rf-contract mutate-task` (4 self-screened L1 prototypes).
- **MCP v0.3 alignment**: `artifact_origin` on `rf_audit_sparam`, `arbitrate=True` on `rf_diff_sparams`, unified `is_error` flag, strictly read-only.
- **Runnable `examples/` & reusable GitHub Action**: Fixtures for `passive_filter_3p5ghz` (`EC=0, yield=1.0`), `active_lna_small_signal` (`EC=0`), new `real_world_bfu520_lna` (`EC=0`), and `.github/actions/rf-contract-gate/action.yml`.

### Performance & Fixed
- **~154× speedup** across the 20-file real-world audit (`18m15s → 7.12s`; 6401-pt 4-port `CABLE1_TX_pair.s4p` `449s → 1.47s`, **306× faster**).
- Vectorized 3D batched power-wave renormalization (`< 1e-14` vs `scikit-rf`).
- Fixed DC (`f = 0 Hz`) divide-by-zero & `math.log(0)` domain errors in Triverio FDR causality; decimated dense sweeps and restricted Stage-2 VF confirmation to the worst channel.
- Added dominant-pair selection (`max_pairs=12`) for high-port (`N > 4`) files and capped AAA fine-grid evaluation size in `undersampling.py`.

## [0.2.0] — 2026-12-19
- Frickey/Kurokawa power-wave renormalization, two-stage Triverio FDR causality, Helton (1981) direct-`jω` discrete `.s1p` matching bound with 5 `OUT_OF_SCOPE` guards.
- Upgraded `RF-Bounds` to 12 rules (B1 Takagi 3-port, B4 dual-mode/ground-plane/exact RLC vs Bode-Fano, B5 singularity-free Mason `U` + `μ > 1`, B6 cryogenic Friis, B8–B12 Foster/Rozanov/Aperture/MIMO/PA).
- Detrended AAA hidden-notch undersampling detection, 4-port mixed-mode `sdd_db`/`scd_db`, decoupled dual-solver arbitration (delay offset & polarity flip), gated minimax RLVR, SHA-256 contract lock, `inspect --init`, `lock`, `self-test`, SARIF 2.1.0, progressive `SKILL.md`, and 9-case golden regression corpus.

## [0.1.0] — 2026-12-19
- Initial standalone `rf-contract` architecture (M0–M5): hexagonal core, 7 `RF-Bounds`, S-parameter forensics, benchmark suite validator, unbiased `Pass@k`/`Pass^k`, Typer CLI, 5 reporters, `pytest11` plugin, and 4 read-only MCP tools.
