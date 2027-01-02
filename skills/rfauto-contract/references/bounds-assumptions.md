# RF-Bounds Rules & Preconditions (`v1.10.0`, B1–B41)

All **41** built-in rules (`31 core_rf` + `10 rf_system`, with `27` live Pareto curves; strict `41/41` unknown-key rejection returning `ERROR/rc=3`) enforce **Assumptions-as-Code**: missing preconditions always return `OUT_OF_SCOPE` rather than guessing and causing a false positive.

| ID | Rule ID | Domain | YAML Aliases | Tier | Summary & Critical Preconditions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | `bounds.lossless_reciprocal_3port` | `core_rf` | `lossless_3port`, `three_port_axiom` | Tier 1 | Takagi bound `|S11|+|S22|+|S33| >= max(0, s2+s3-s1)`. Set `internal_absorptive_elements: true` for Wilkinson/Gysel. |
| B2 | `bounds.bode_fano_canonical` | `core_rf` | `bode_fano` | Tier 1/2 | Closed-form Bode-Fano for 4 canonical RC/RL loads (`s0=inf` vs `s0=0`). Requires `passive_lti_matching: true`. |
| B3 | `bounds.nevanlinna_pick` | `core_rf` | `pick`, `helton_matching` | Tier 1/2 | Pick matrix (analytic) + **Helton (1981) direct `jw` outer factorization + Nehari SVD** (discrete `.s1p`) with 5 `OUT_OF_SCOPE` guards. |
| B4 | `bounds.chu_harrington` | `core_rf` | `chu`, `esa_q`, `small_antenna` | Tier 2 | Chu/McLean `Q` (`ka <= 1.0`). Defaults to dual-mode; requires `ground_plane_mode` and `min_radiation_efficiency`. |
| B5 | `bounds.active_two_port` | `core_rf` | `active_2port`, `mason_u` | Tier 1 | `mu > 1` / `mu' > 1`, `MAG`/`MSG`, singularity-free Mason `U` (`Re(S21*conj(S12))`). |
| B6 | `bounds.friis_noise` | `rf_system` | `friis` | Tier 1/2 | Cascaded Friis noise floor using available power gain `G_a`; supports cryogenic `physical_temp_k`. |
| B7 | `bounds.cohn_filter_loss` | `core_rf` | `cohn_loss` | Tier 3 | Narrowband finite-`Qu` center IL reference (`WARN` only when `FBW <= 15%`, `FBW * Qu > 1.0`, `order <= 64`; otherwise `OUT_OF_SCOPE` / `COHN_LOW_QU_OUT_OF_SCOPE`). |
| B8 | `bounds.foster_reactance` | `core_rf` | `foster` | Tier 1 | `dX/dw > |X|/w >= 0` and `dB/dw > |B|/w >= 0` for lossless passive LTI 1-ports. |
| B9 | `bounds.rozanov_absorber` | `core_rf` | `rozanov` | Tier 1/2 | Metal-backed absorber thickness-bandwidth causal limit; requires `mu_static`. |
| B10 | `bounds.aperture_array` | `core_rf` | `aperture`, `grating_lobe` | Tier 2 | Planar aperture gain ceiling & highest-frequency grating-lobe spacing bound. |
| B11 | `bounds.mimo_tarc_ecc` | `core_rf` | `mimo_tarc`, `mimo_ecc` | Tier 1/3 | `TARC <= sigma_max(S) <= 1`; warns on S-param ECC when `eta_rad < 0.90`. |
| B12 | `bounds.pa_efficiency` | `core_rf` | `pa_eff` | Tier 2/3 | Ideal Fourier drain-efficiency & PAE ceilings per PA class. |
| B13 | `bounds.noise_circles_match` | `core_rf` | `noise_circles`, `nf_match` | Tier 1 | Exact `F(Gamma_s)`, `Fmin` floor, 50-Ohm NF, and constant-NF circles from `.s2p` noise block or explicit params. |
| B14 | `bounds.stability_circles` | `core_rf` | `stability`, `oscillation_risk` | Tier 1/2 | Source/load stability circles `(C_S, R_S, C_L, R_L)`, `mu`/`mu'`, and 50-Ohm origin instability check. |
| B15 | `bounds.skin_effect_loss` | `core_rf` | `trace_loss`, `dielectric_loss` | Tier 2/3 | Minimum causal trace attenuation (dielectric + skin depth + Hammerstad-Jensen roughness). |
| B16 | `bounds.harmonic_filter_order` | `core_rf` | `filter_order`, `min_order` | Tier 1 | Exact minimum order `N_min` for Butterworth / Chebyshev / Elliptic prototypes. |
| B17 | `bounds.link_budget_shannon` | `rf_system` | `link_budget`, `shannon_capacity` | Tier 1 | FSPL, thermal `kTB` noise floor, achievable SNR, and Shannon capacity `B log2(1+SNR)`. |
| B18 | `bounds.coupled_line_directivity` | `core_rf` | `coupler_power`, `hybrid_conservation` | Tier 1 | Passive 4-port coupler power conservation & minimum thru-port insertion loss from coupling `C_dB`. |
| B19 | `bounds.balun_phase_amp_balance` | `core_rf` | `balun_cmrr`, `cmrr` | Tier 1 | Exact balun CMRR ceiling from amplitude imbalance (dB) and phase imbalance (deg). |
| B20 | `bounds.waveguide_cutoff_mode` | `core_rf` | `waveguide_cutoff`, `wg_mode` | Tier 1 | Rectangular & circular waveguide TE/TM single-mode band (`fc1 < f < fc2`, Bessel roots). |
| B21 | `bounds.microstrip_dispersion_mode` | `core_rf` | `microstrip_mode`, `surface_wave` | Tier 2 | Hammerstad-Jensen quasi-TEM microstrip guard below transverse resonance & `TE1` surface-wave cutoff. |
| B22 | `bounds.phase_noise_leeson_jitter` | `rf_system` | `leeson_jitter`, `phase_noise` | Tier 1/2 | Leeson oscillator SSB phase-noise floor and integrated RMS jitter lower bound. |
| B23 | `bounds.iip3_sfdr_cascade` | `rf_system` | `iip3_sfdr`, `linearity_cascade` | Tier 1/2 | Cascaded linearity `IIP3` and two-tone spurious-free dynamic range (`SFDR`) bound. |
| B24 | `bounds.radar_range_equation` | `rf_system` | `radar_range`, `radar_snr` | Tier 1 | Exact monostatic radar received-power (`R^-4`) and SNR ceiling. |
| B25 | `bounds.mimo_capacity_svd` | `rf_system` | `foschini_telatar`, `mimo_capacity` | Tier 1 | Foschini-Telatar / Jensen MIMO spectral efficiency ceiling from channel matrix or `(Nt, Nr, SNR)`. |
| B26 | `bounds.q_factor_resonator_cavity` | `core_rf` | `cavity_q`, `resonator_qu` | Tier 2 | Metallic cavity unloaded `Q_u` upper bound (`TE101` rectangular / `TM010` circular, Pozar §6.3). |
| B27 | `bounds.power_handling_breakdown` | `core_rf` | `power_breakdown`, `rf_breakdown` | Tier 1/2 | Coax & waveguide dielectric breakdown RF peak-power ceiling (coax `30 Ω` optimum). |
| B28 | `bounds.thermal_noise_adc_enob` | `rf_system` | `adc_enob`, `aperture_jitter` | Tier 1 | Clock aperture-jitter + quantization `ENOB` ceiling (Walden 1999 / IEEE Std 1241). |
| B29 | `bounds.multisection_transformer` | `core_rf` | `chebyshev_transformer`, `quarter_wave` | Tier 2 | Max fractional bandwidth of N-section Binomial/Chebyshev quarter-wave transformer (Pozar §5.5–5.6). |
| B30 | `bounds.coax_te11_cutoff` | `core_rf` | `coax_cutoff`, `coax_tem` | Tier 1 | Exact Bessel root ensuring coaxial operating frequency stays strictly below `TE11` cutoff. |
| B31 | `bounds.waveguide_wall_loss` | `core_rf` | `wg_attenuation`, `wg_loss` | Tier 2 | Lower bound on rectangular waveguide `TE10` insertion loss from wall skin loss (Pozar §3.3). |
| B32 | `bounds.diff_skew_mode_conversion` | `core_rf` | `diff_skew`, `scd21_skew` | Tier 1 | Exact `SCD21` mode-conversion ceiling caused by intra-pair skew `Δt` (`|SDD21|²+|SCD21|²=|S21|²`). |
| B33 | `bounds.bondwire_via_inductance` | `core_rf` | `bondwire`, `via_inductance` | Tier 2 | Rosa/Grover bondwire (`l/d >= 4`) & Goldfarb-Pucel via parasitic inductance mismatch ceiling. |
| B34 | `bounds.antenna_far_field_distance` | `core_rf` | `far_field`, `fraunhofer` | Tier 1 | Balanis §2.2.4 Fraunhofer far-field distance `2D²/λ` (phase taper ≤ 22.5°). |
| B35 | `bounds.doherty_backoff_efficiency` | `core_rf` | `doherty_eff`, `obo_efficiency` | Tier 2/3 | Ideal Doherty PA load-modulated efficiency ceiling vs. output back-off (Raab 1987). |
| B36 | `bounds.pa_thermal_junction` | `core_rf` | `junction_temp`, `pa_thermal` | Tier 1/2 | Exact thermal junction ceiling from RF power, `PAE`, thermal resistance `R_th`, and duty cycle. |
| B37 | `bounds.image_rejection_irr` | `rf_system` | `iq_image`, `irr` | Tier 1 | Exact quadrature I/Q image-rejection ceiling from gain & phase mismatch (Razavi §4.2.3). |
| B38 | `bounds.thermal_mds_sensitivity` | `rf_system` | `mds`, `rx_sensitivity` | Tier 1 | Exact thermal `kTB + NF + SNRmin` receiver sensitivity lower bound. |
| B39 | `bounds.evm_snr_phase_noise` | `rf_system` | `evm_floor`, `evm_snr` | Tier 1/2 | Unavoidable RMS EVM lower bound from link SNR and LO integrated RMS phase jitter. |
| B40 | `bounds.p1db_iip3_cubic_relation` | `rf_system` | `cubic_ip3`, `p1db_iip3` | Tier 3 | Memoryless cubic consistency benchmark (`IIP3 - IP1dB ≈ 9.636 dB`, `WARN` only). |
| B41 | `bounds.multiport_power_feasibility` | `core_rf` | `multiport_power`, `power_feasibility` | Tier 1 | Passive multi-port column power-conservation pre-flight (`sum |S_ij|^2 <= 1 + tol`) with strict port-range and finite `tol >= 0` checks. |
