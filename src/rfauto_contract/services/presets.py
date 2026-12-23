"""Domain taxonomy & verified presets for all 40 RF-Bounds (30 core_rf + 10 rf_system)."""

from __future__ import annotations

from typing import Any

SYSTEM_KEYS: frozenset[str] = frozenset(
    {
        "link_budget_shannon",
        "phase_noise_leeson_jitter",
        "iip3_sfdr_cascade",
        "radar_range_equation",
        "mimo_capacity_svd",
        "thermal_noise_adc_enob",
        # v2.0.0 additions
        "image_rejection_irr",
        "thermal_mds_sensitivity",
        "evm_snr_phase_noise",
        "p1db_iip3_cubic_relation",
    }
)

BOUND_PRESETS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "lossless_reciprocal_3port": (
        {"passive": True, "reciprocal": True, "num_ports": 3},
        {"lossless_ideal": True, "all_ports_matched": True},
    ),
    "bode_fano_canonical": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "matching_network_lossless": True,
            "load_type": "parallel_rc",
            "r_ohm": 50.0,
            "c_f": "1 pF",
            "f_low": "2 GHz",
            "f_high": "4 GHz",
            "target_s11_db": -10.0,
        },
    ),
    "nevanlinna_pick": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "passive_lti_matching": True,
            "load_sparam": "data_ro_1.s1p",
            "f_low": "550 GHz",
            "f_high": "700 GHz",
            "target_s11_db": -10.0,
        },
    ),
    "chu_harrington": (
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {
            "f0": "2.4 GHz",
            "enclosing_sphere_radius": "10 mm",
            "ground_plane_mode": "free_space_isolated",
            "min_radiation_efficiency": 0.9,
            "target_s11_db": -10.0,
            "target_fbw": 0.05,
            "matching_stages": "none",
        },
    ),
    "active_two_port": (
        {
            "passive": False,
            "reciprocal": False,
            "num_ports": 2,
            "topology_class": "lna",
            "linear_small_signal": True,
        },
        {
            "single_stage_device": True,
            "transistor_sparam": "BFU520_05V0_010mA_NF_SP.s2p",
            "target_gain_db": 14.0,
        },
    ),
    "friis_noise": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {
            "stages": [
                {"gain_db": 15.0, "nf_db": 1.2},
                {"gain_db": 10.0, "nf_db": 6.0},
            ],
            "target_system_nf_db": 2.0,
            "physical_temp_k": 290.0,
        },
    ),
    "cohn_filter_loss": (
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "filter"},
        {
            "order": 5,
            "prototype": "chebyshev",
            "ripple_db": 0.1,
            "f_low": "3.4 GHz",
            "f_high": "3.6 GHz",
            "estimated_qu": 150.0,
        },
    ),
    "foster_reactance": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {"lossless": True, "load_sparam": "data_delay_short.s1p"},
    ),
    "rozanov_absorber": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "metal_backed": True,
            "normal_incidence": True,
            "f_low": "4 GHz",
            "f_high": "12 GHz",
            "thickness": "5 mm",
            "mu_static": 1.0,
            "target_reflection_db": -10.0,
        },
    ),
    "aperture_array": (
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {
            "f_max": "30 GHz",
            "element_spacing": "5 mm",
            "max_scan_deg": 45.0,
            "lattice_type": "rectangular",
        },
    ),
    "mimo_tarc_ecc": (
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "antenna"},
        {"check_s_param_ecc": True, "radiation_efficiency": 0.92},
    ),
    "pa_efficiency": (
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "pa"},
        {"pa_mode": "class_b", "target_drain_efficiency": 0.70},
    ),
    "noise_circles_match": (
        {
            "passive": False,
            "reciprocal": False,
            "num_ports": 2,
            "topology_class": "lna",
            "linear_small_signal": True,
        },
        {"nfmin_db": 0.8, "gamma_opt": "0.3+0.2j", "rn_ohm": 15.0, "target_nf_db": 1.5},
    ),
    "stability_circles": (
        {
            "passive": False,
            "reciprocal": False,
            "num_ports": 2,
            "topology_class": "lna",
            "linear_small_signal": True,
        },
        {"load_sparam": "BFU520_05V0_010mA_NF_SP.s2p", "require_unconditional": True},
    ),
    "skin_effect_loss": (
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "interconnect"},
        {
            "freq": "10 GHz",
            "length": "50 mm",
            "er_eff": 3.5,
            "tan_delta": 0.004,
            "max_loss_db": 3.0,
        },
    ),
    "harmonic_filter_order": (
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "filter"},
        {
            "prototype": "chebyshev",
            "ws_ratio": 1.5,
            "passband_ripple_db": 0.1,
            "stopband_atten_db": 40.0,
            "declared_order": 5,
        },
    ),
    "link_budget_shannon": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {
            "freq": "2.4 GHz",
            "distance": "1 km",
            "bandwidth": "20 MHz",
            "tx_power_dbm": 20.0,
            "tx_gain_dbi": 2.0,
            "rx_gain_dbi": 2.0,
            "nf_db": 5.0,
            "target_snr_db": 15.0,
        },
    ),
    "coupled_line_directivity": (
        {"passive": True, "reciprocal": True, "num_ports": 4},
        {"coupling_db": 10.0, "max_thru_loss_db": 0.8},
    ),
    "balun_phase_amp_balance": (
        {"passive": True, "reciprocal": True, "num_ports": 3},
        {"amp_imbalance_db": 0.5, "phase_imbalance_deg": 5.0, "target_cmrr_db": 20.0},
    ),
    "waveguide_cutoff_mode": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {
            "geometry": "rectangular",
            "a": "22.86 mm",
            "b": "10.16 mm",
            "freq": "10 GHz",
        },
    ),
    "microstrip_dispersion_mode": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {
            "er": 3.55,
            "substrate_height": "0.508 mm",
            "trace_width": "1.1 mm",
            "freq_max": "10 GHz",
        },
    ),
    "phase_noise_leeson_jitter": (
        {"passive": False, "reciprocal": False, "num_ports": 1},
        {
            "f0": "10 GHz",
            "offset_freq": "1 MHz",
            "q_loaded": 200.0,
            "nf_db": 3.0,
            "p_sig_dbm": 10.0,
            "target_pn_dbc_hz": -120.0,
        },
    ),
    "iip3_sfdr_cascade": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {
            "stages": [
                {"gain_db": 15.0, "iip3_dbm": 5.0},
                {"gain_db": 12.0, "iip3_dbm": 10.0},
            ],
            "noise_floor_dbm": -100.0,
            "target_iip3_dbm": -5.0,
        },
    ),
    "radar_range_equation": (
        {"passive": False, "reciprocal": False, "num_ports": 1},
        {
            "tx_power_dbm": 60.0,
            "tx_gain_dbi": 30.0,
            "rx_gain_dbi": 30.0,
            "freq": "10 GHz",
            "rcs_m2": 1.0,
            "range": "10 km",
            "bandwidth": "10 MHz",
            "rx_nf_db": 4.0,
            "target_snr_db": 10.0,
        },
    ),
    "mimo_capacity_svd": (
        {"passive": True, "reciprocal": True, "num_ports": 4},
        {
            "n_tx": 4,
            "n_rx": 4,
            "snr_db": 20.0,
            "bandwidth": "20 MHz",
            "target_rate_bps": 1e8,
        },
    ),
    "q_factor_resonator_cavity": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {
            "geometry": "rectangular",
            "a": "22.86 mm",
            "b": "10.16 mm",
            "d": "22.86 mm",
            "target_qu": 4000.0,
        },
    ),
    "power_handling_breakdown": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {
            "geometry": "coax",
            "inner_r": "1.5 mm",
            "outer_r": "3.5 mm",
            "er": 1.0,
            "e_max_v_per_m": 3000000.0,
            "target_power_w": 100000.0,
        },
    ),
    "thermal_noise_adc_enob": (
        {"passive": False, "reciprocal": False, "num_ports": 1},
        {"f_in": "1 GHz", "jitter": "100 fs", "n_bits": 12, "target_enob": 9.0},
    ),
    # v2.0.0 additions (B29-B40)
    "multisection_transformer": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {
            "z0_ohm": 50.0,
            "zl_ohm": 100.0,
            "n_sections": 3,
            "prototype": "chebyshev",
            "target_s11_db": -20.0,
            "target_fbw": 0.65,
        },
    ),
    "coax_te11_cutoff": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {"inner_r": "0.635 mm", "outer_r": "1.46 mm", "er": 1.0, "freq_max": "40 GHz"},
    ),
    "waveguide_wall_loss": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {
            "a": "22.86 mm",
            "b": "10.16 mm",
            "freq": "10 GHz",
            "length": "100 mm",
            "sigma_s_per_m": 5.8e7,
            "max_loss_db": 0.1,
        },
    ),
    "diff_skew_mode_conversion": (
        {"passive": True, "reciprocal": True, "num_ports": 4},
        {"freq": "28 GHz", "skew": "2 ps", "s21_db": 0.0, "max_scd21_db": -12.0},
    ),
    "bondwire_via_inductance": (
        {"passive": True, "reciprocal": True, "num_ports": 2},
        {
            "structure": "bondwire",
            "length": "500 um",
            "diameter": "25 um",
            "freq": "10 GHz",
            "max_s11_db": -10.0,
        },
    ),
    "antenna_far_field_distance": (
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {"freq": "28 GHz", "aperture_d": "100 mm", "chamber_distance": "2.5 m"},
    ),
    "doherty_backoff_efficiency": (
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "pa"},
        {"obo_db": 6.0, "doherty_peak_obo_db": 6.0206, "target_drain_efficiency": 0.65},
    ),
    "pa_thermal_junction": (
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "pa"},
        {
            "p_out_w": 10.0,
            "pae": 0.50,
            "gain_db": 15.0,
            "r_th_c_per_w": 4.5,
            "t_ambient_c": 50.0,
            "t_j_max_c": 150.0,
            "duty_cycle": 1.0,
        },
    ),
    "image_rejection_irr": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {"amp_imbalance_db": 0.3, "phase_imbalance_deg": 2.0, "target_irr_db": 30.0},
    ),
    "thermal_mds_sensitivity": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {
            "bandwidth": "20 MHz",
            "nf_db": 5.0,
            "snr_min_db": 10.0,
            "temp_k": 290.0,
            "target_sensitivity_dbm": -82.0,
        },
    ),
    "evm_snr_phase_noise": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {"snr_db": 28.0, "rms_phase_noise_deg": 1.0, "target_evm_pct": 5.6},
    ),
    "p1db_iip3_cubic_relation": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {
            "memoryless_cubic_compressive": True,
            "ip1db_dbm": 0.0,
            "iip3_dbm": 9.6,
            "tol_db": 1.5,
        },
    ),
    # v1.8.0 (W9) additions (B41-B46)
    "hannan_element_gain_limit": (
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {
            "cell_area_m2": 2.25e-4,
            "freq": "10 GHz",
            "scan_angle_deg": 30.0,
            "element_efficiency": 0.9,
            "claimed_element_gain_dbi": 3.5,
        },
    ),
    "wheeler_grating_lobe_scan_limit": (
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {
            "element_spacing": "15 mm",
            "f_max": "10 GHz",
            "max_scan_deg": 60.0,
            "lattice": "rectangular",
        },
    ),
    "array_scan_blindness_floquet": (
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {
            "freq": "10 GHz",
            "dx": "15 mm",
            "dy": "15 mm",
            "er": 2.2,
            "substrate_thickness": "0.508 mm",
            "max_scan_deg": 45.0,
            "phi_deg": 0.0,
            "blindness_tol": 0.05,
        },
    ),
    "mimo_ecc_3d_pattern": (
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "antenna"},
        {"ecc": 0.12, "ecc_max": 0.5},
    ),
    "mimo_meg_trp_conservation": (
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "antenna"},
        {
            "trp_w": 0.85,
            "p_in_w": 1.0,
            "meg1_db": -3.1,
            "meg2_db": -3.4,
            "max_meg_imbalance_db": 3.0,
        },
    ),
    "ruze_surface_error_loss": (
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {"sigma_rms": "0.25 mm", "freq": "10 GHz", "max_loss_db": 0.5},
    ),
    # v1.9.0 (W10) additions (B47-B52)
    "pa_finite_knee_class_f_e_j": (
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "pa"},
        {
            "pa_class": "class_f",
            "vk_over_vdd": 0.1,
            "harmonic_order": 3,
            "ron_over_rl": 0.0,
            "claimed_efficiency": 0.72,
        },
    ),
    "chireix_outphasing_efficiency": (
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "pa"},
        {
            "obo_db": 6.0,
            "theta_comp_deg": 30.0,
            "vk_over_vdd": 0.1,
            "claimed_efficiency": 0.50,
        },
    ),
    "hajimiri_lee_isf_phase_noise": (
        {"passive": False, "reciprocal": False, "num_ports": 1},
        {
            "offset": "1 MHz",
            "gamma_rms": 0.5,
            "q_max_c": 1.0e-12,
            "i_n2_a2_per_hz": 1.0e-22,
            "c0_dc": 0.1,
            "f_flicker": "100 kHz",
            "target_pn_dbc_hz": -125.0,
        },
    ),
    "pll_integrated_jitter_bound": (
        {"passive": False, "reciprocal": False, "num_ports": 1},
        {
            "f_carrier": "10 GHz",
            "f_low": "10 kHz",
            "f_high": "10 MHz",
            "inband_pn_dbc_hz": -100.0,
            "loop_bw": "500 kHz",
            "vco_pn_1mhz_dbc_hz": -115.0,
            "p_dc_mw": 20.0,
            "max_jitter": "500 fs",
        },
    ),
    "radar_isac_range_doppler_crlb": (
        {"passive": False, "reciprocal": False, "num_ports": 1},
        {
            "bandwidth": "100 MHz",
            "t_coh": "1 ms",
            "freq": "77 GHz",
            "snr_db": 15.0,
            "target_range_std": "0.1 m",
            "target_vel_std_mps": 0.5,
        },
    ),
    "isac_angle_sensing_comm_tradeoff": (
        {"passive": False, "reciprocal": False, "num_ports": 1},
        {
            "n_ant": 8,
            "element_spacing": "5 mm",
            "freq": "28 GHz",
            "snr_db": 15.0,
            "theta_deg": 0.0,
            "alpha_comm": 0.5,
            "bandwidth": "100 MHz",
            "target_angle_std_deg": 2.0,
        },
    ),
    # v2.1.0 (W13) additions (B53-B57)
    "emc_radiated_emission_dipole": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "mode": "loop",
            "freq": "100 MHz",
            "current_a": 1.0e-3,
            "loop_area_m2": 1.0e-4,
            "distance": "3 m",
            "limit_dbuv_m": 40.0,
        },
    ),
    "emc_conducted_lisn_emission": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "noise_current_a": 1.0e-4,
            "z_lisn_ohm": 50.0,
            "filter_il_db": 20.0,
            "limit_dbuv": 60.0,
        },
    ),
    "emc_common_mode_cable_current": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "freq": "100 MHz",
            "cable_length": "1 m",
            "distance": "3 m",
            "limit_dbuv_m": 40.0,
            "measured_i_cm_a": 2.0e-6,
        },
    ),
    "emc_aperture_slot_shielding": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "freq": "1 GHz",
            "max_dim": "15 mm",
            "thickness": "2 mm",
            "n_apertures": 1,
            "claimed_se_db": 20.0,
        },
    ),
    "esd_metallic_enclosure_se": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "freq": "100 MHz",
            "thickness": "1 mm",
            "sigma_s_per_m": 3.5e7,
            "mu_r": 1.0,
            "claimed_se_db": 60.0,
        },
    ),
    # v2.2.0 (W14) additions (B58-B62)
    "quantum_purcell_t1_limit": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "f_q_ghz": 5.0,
            "f_r_ghz": 6.5,
            "g_mhz": 50.0,
            "kappa_mhz": 2.0,
            "filter_factor": 1.0,
            "claimed_t1_us": 40.0,
        },
    ),
    "quantum_dispersive_chi_bound": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "f_q_ghz": 5.0,
            "f_r_ghz": 6.5,
            "g_mhz": 50.0,
            "alpha_mhz": -250.0,
            "claimed_chi_mhz": -0.238,
        },
    ),
    "quantum_critical_photon_ncrit": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "f_q_ghz": 5.0,
            "f_r_ghz": 6.5,
            "g_mhz": 50.0,
            "n_bar": 10.0,
        },
    ),
    "quantum_caves_noise_limit": (
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {
            "freq": "6.5 GHz",
            "gain_db": 20.0,
            "claimed_noise_temp_k": 0.25,
        },
    ),
    "cryo_readout_power_budget": (
        {"passive": True, "reciprocal": True, "num_ports": 1},
        {
            "n_lines": 8,
            "p_in_dbm": -30.0,
            "atten_db": 20.0,
            "p_passive_w": 1.0e-6,
            "p_active_w": 0.0,
            "cooling_power_w": 1.0e-4,
        },
    ),
}
