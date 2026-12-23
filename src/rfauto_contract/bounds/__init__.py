"""Pre-flight RF-Bounds theoretical feasibility oracle (62 rules, Assumptions-as-Code)."""

from rfauto_contract.bounds.active_two_port import ActiveTwoPortRule, compute_two_port_invariants
from rfauto_contract.bounds.adc_enob import AdcEnobJitterRule, compute_adc_enob_ceiling
from rfauto_contract.bounds.aperture_array import (
    ApertureArrayRule,
    compute_max_aperture_gain_dbi,
    compute_max_grating_free_spacing_m,
)
from rfauto_contract.bounds.array_mimo_ruze import (
    ArrayScanBlindnessFloquetRule,
    HannanElementGainRule,
    MimoEcc3dPatternRule,
    MimoMegTrpConservationRule,
    RuzeSurfaceErrorLossRule,
    WheelerGratingLobeRule,
    compute_hannan_element_gain_dbi,
    compute_mimo_ecc_from_patterns,
    compute_ruze_gain_loss_db,
    compute_ruze_max_sigma_rms_m,
    compute_wheeler_grating_free_spacing_m,
    solve_tm0_surface_wave_beta_k0,
)
from rfauto_contract.bounds.balun_cmrr import BalunCmrrRule, compute_balun_cmrr_db
from rfauto_contract.bounds.bode_fano import BodeFanoCanonicalRule, compute_bode_fano_min_gamma
from rfauto_contract.bounds.bondwire_via import (
    BondwireViaInductanceRule,
    compute_bondwire_inductance_h,
    compute_series_inductor_s11_db,
    compute_via_inductance_h,
)
from rfauto_contract.bounds.cavity_q import (
    CavityQFactorRule,
    compute_cyl_tm010_qu,
    compute_rect_te101_qu,
)
from rfauto_contract.bounds.chu_harrington import (
    ChuHarringtonRule,
    compute_chu_q,
    compute_exact_rlc_fbw,
    compute_max_fbw,
)
from rfauto_contract.bounds.coax_te11 import (
    CoaxTe11CutoffRule,
    compute_coax_te11_cutoff_hz,
    compute_coax_z0_ohm,
)
from rfauto_contract.bounds.cohn_loss import CohnFilterLossRule, compute_cohn_il_db, prototype_g_sum
from rfauto_contract.bounds.coupler_conservation import (
    CouplerConservationRule,
    compute_coupler_min_thru_loss_db,
)
from rfauto_contract.bounds.cryo_quantum import (
    CryoReadoutPowerBudgetRule,
    QuantumCavesNoiseLimitRule,
    QuantumCriticalPhotonRule,
    QuantumDispersiveChiRule,
    QuantumPurcellT1Rule,
    compute_caves_noise_temp_min_k,
    compute_critical_photon_ncrit,
    compute_cryo_stage_power_w,
    compute_purcell_t1_us,
    compute_transmon_dispersive_chi_mhz,
)
from rfauto_contract.bounds.diff_skew import (
    DiffSkewModeConversionRule,
    compute_skew_mode_conversion,
)
from rfauto_contract.bounds.doherty_backoff import (
    DohertyBackoffEfficiencyRule,
    compute_class_b_backoff_efficiency,
    compute_doherty_efficiency,
)
from rfauto_contract.bounds.emc_esd import (
    EmcApertureSlotShieldingRule,
    EmcCommonModeCurrentRule,
    EmcConductedLisnRule,
    EmcRadiatedEmissionRule,
    EsdMetallicEnclosureSeRule,
    compute_aperture_slot_se_db,
    compute_emc_radiated_e_dbuv_m,
    compute_lisn_conducted_dbuv,
    compute_max_common_mode_current_a,
    compute_schelkunoff_se_db,
)
from rfauto_contract.bounds.evm_floor import EvmSnrPhaseNoiseRule, compute_evm_floor_pct
from rfauto_contract.bounds.far_field import (
    AntennaFarFieldDistanceRule,
    compute_field_boundaries_m,
    compute_spherical_phase_error_deg,
)
from rfauto_contract.bounds.filter_order import HarmonicFilterOrderRule, compute_min_filter_order
from rfauto_contract.bounds.foster_reactance import FosterReactanceRule
from rfauto_contract.bounds.friis_noise import (
    FriisNoiseRule,
    compute_friis_nf_db,
    compute_passive_loss_noise_factor,
)
from rfauto_contract.bounds.iip3_sfdr import (
    Iip3SfdrCascadeRule,
    compute_cascaded_iip3_dbm,
    compute_sfdr_db,
)
from rfauto_contract.bounds.image_rejection import ImageRejectionIrrRule, compute_irr_db
from rfauto_contract.bounds.link_budget import (
    LinkBudgetShannonRule,
    compute_fspl_db,
    compute_shannon_capacity_bps,
)
from rfauto_contract.bounds.microstrip_mode import (
    MicrostripModeRule,
    compute_microstrip_eps_eff,
    compute_microstrip_higher_mode_cutoffs_hz,
)
from rfauto_contract.bounds.mimo_capacity import (
    MimoCapacitySvdRule,
    compute_mimo_jensen_upper_bound_bps,
    compute_mimo_svd_capacity_bps,
)
from rfauto_contract.bounds.mimo_tarc_ecc import MimoTarcEccRule
from rfauto_contract.bounds.multisection_transformer import (
    MultisectionTransformerRule,
    compute_multisection_max_fbw,
)
from rfauto_contract.bounds.network_axioms import (
    LosslessReciprocal3PortRule,
    compute_3port_reflection_sum_bound,
)
from rfauto_contract.bounds.nevanlinna_pick import (
    NevanlinnaPickRule,
    compute_s1p_helton_min_rho,
    compute_s1p_pick_min_rho,
    pick_matrix,
    solve_pick_min_rho,
)
from rfauto_contract.bounds.noise_circles import (
    NoiseCirclesMatchRule,
    compute_noise_circle,
    compute_noise_factor_at_gamma,
)
from rfauto_contract.bounds.p1db_iip3 import (
    EXACT_CUBIC_IIP3_MINUS_IP1DB_DB,
    P1dbIip3CubicRule,
    compute_cubic_iip3_from_p1db_dbm,
)
from rfauto_contract.bounds.pa_efficiency import (
    PaEfficiencyRule,
    compute_pa_drain_efficiency_ceiling,
)
from rfauto_contract.bounds.pa_phase_isac import (
    ChireixOutphasingRule,
    HajimiriLeeIsfRule,
    IsacAngleSensingCommRule,
    PaFiniteKneeRule,
    PllIntegratedJitterRule,
    RadarIsacRangeDopplerCrlbRule,
    compute_chireix_efficiency,
    compute_hajimiri_lee_pn_dbc_hz,
    compute_pa_finite_knee_efficiency,
    compute_pll_integrated_jitter_s,
    compute_radar_crlb,
    compute_ula_angle_crlb_rad,
)
from rfauto_contract.bounds.pa_thermal import PaThermalJunctionRule, compute_pa_junction_temp_c
from rfauto_contract.bounds.phase_noise_jitter import (
    PhaseNoiseLeesonJitterRule,
    compute_leeson_phase_noise_dbc_hz,
    integrate_phase_noise_to_jitter_s,
)
from rfauto_contract.bounds.power_breakdown import (
    PowerHandlingBreakdownRule,
    compute_coax_max_power_w,
    compute_rect_wg_te10_max_power_w,
)
from rfauto_contract.bounds.radar_range import RadarRangeEquationRule, compute_radar_rx_power_dbm
from rfauto_contract.bounds.registry import BoundRegistry, create_default_bound_registry
from rfauto_contract.bounds.rozanov_absorber import (
    RozanovAbsorberRule,
    compute_rozanov_min_thickness_m,
)
from rfauto_contract.bounds.skin_effect_loss import (
    SkinEffectLossRule,
    compute_dielectric_loss_db_per_m,
    compute_hammerstad_roughness_factor,
    compute_skin_depth_m,
)
from rfauto_contract.bounds.stability_circles import StabilityCirclesRule, compute_stability_circles
from rfauto_contract.bounds.thermal_mds import (
    ThermalMdsSensitivityRule,
    compute_mds_sensitivity_dbm,
)
from rfauto_contract.bounds.waveguide_cutoff import (
    WaveguideCutoffRule,
    compute_circ_wg_cutoff_hz,
    compute_rect_wg_cutoff_hz,
)
from rfauto_contract.bounds.waveguide_loss import (
    WaveguideWallLossRule,
    compute_rect_wg_te10_alpha_db_per_m,
)

__all__ = [
    "EXACT_CUBIC_IIP3_MINUS_IP1DB_DB",
    "ActiveTwoPortRule",
    "AdcEnobJitterRule",
    "AntennaFarFieldDistanceRule",
    "ApertureArrayRule",
    "BalunCmrrRule",
    "BodeFanoCanonicalRule",
    "BondwireViaInductanceRule",
    "BoundRegistry",
    "CavityQFactorRule",
    "ChuHarringtonRule",
    "CoaxTe11CutoffRule",
    "CohnFilterLossRule",
    "CouplerConservationRule",
    "DiffSkewModeConversionRule",
    "DohertyBackoffEfficiencyRule",
    "EvmSnrPhaseNoiseRule",
    "FosterReactanceRule",
    "FriisNoiseRule",
    "HarmonicFilterOrderRule",
    "Iip3SfdrCascadeRule",
    "ImageRejectionIrrRule",
    "LinkBudgetShannonRule",
    "LosslessReciprocal3PortRule",
    "MicrostripModeRule",
    "MimoCapacitySvdRule",
    "MimoTarcEccRule",
    "MultisectionTransformerRule",
    "NevanlinnaPickRule",
    "NoiseCirclesMatchRule",
    "P1dbIip3CubicRule",
    "PaEfficiencyRule",
    "PaThermalJunctionRule",
    "PhaseNoiseLeesonJitterRule",
    "PowerHandlingBreakdownRule",
    "RadarRangeEquationRule",
    "RozanovAbsorberRule",
    "SkinEffectLossRule",
    "StabilityCirclesRule",
    "ThermalMdsSensitivityRule",
    "WaveguideCutoffRule",
    "WaveguideWallLossRule",
    "compute_3port_reflection_sum_bound",
    "compute_adc_enob_ceiling",
    "compute_balun_cmrr_db",
    "compute_bode_fano_min_gamma",
    "compute_bondwire_inductance_h",
    "compute_cascaded_iip3_dbm",
    "compute_chu_q",
    "compute_circ_wg_cutoff_hz",
    "compute_class_b_backoff_efficiency",
    "compute_coax_max_power_w",
    "compute_coax_te11_cutoff_hz",
    "compute_coax_z0_ohm",
    "compute_cohn_il_db",
    "compute_coupler_min_thru_loss_db",
    "compute_cubic_iip3_from_p1db_dbm",
    "compute_cyl_tm010_qu",
    "compute_dielectric_loss_db_per_m",
    "compute_doherty_efficiency",
    "compute_evm_floor_pct",
    "compute_exact_rlc_fbw",
    "compute_field_boundaries_m",
    "compute_friis_nf_db",
    "compute_fspl_db",
    "compute_hammerstad_roughness_factor",
    "compute_irr_db",
    "compute_leeson_phase_noise_dbc_hz",
    "compute_max_aperture_gain_dbi",
    "compute_max_fbw",
    "compute_max_grating_free_spacing_m",
    "compute_mds_sensitivity_dbm",
    "compute_microstrip_eps_eff",
    "compute_microstrip_higher_mode_cutoffs_hz",
    "compute_mimo_jensen_upper_bound_bps",
    "compute_mimo_svd_capacity_bps",
    "compute_min_filter_order",
    "compute_multisection_max_fbw",
    "compute_noise_circle",
    "compute_noise_factor_at_gamma",
    "compute_pa_drain_efficiency_ceiling",
    "compute_pa_junction_temp_c",
    "compute_passive_loss_noise_factor",
    "compute_radar_rx_power_dbm",
    "compute_rect_te101_qu",
    "compute_rect_wg_cutoff_hz",
    "compute_rect_wg_te10_alpha_db_per_m",
    "compute_rect_wg_te10_max_power_w",
    "compute_rozanov_min_thickness_m",
    "compute_s1p_helton_min_rho",
    "compute_s1p_pick_min_rho",
    "compute_series_inductor_s11_db",
    "compute_sfdr_db",
    "compute_shannon_capacity_bps",
    "compute_skew_mode_conversion",
    "compute_skin_depth_m",
    "compute_spherical_phase_error_deg",
    "compute_stability_circles",
    "compute_two_port_invariants",
    "compute_via_inductance_h",
    "create_default_bound_registry",
    "integrate_phase_noise_to_jitter_s",
    "pick_matrix",
    "prototype_g_sum",
    "compute_hannan_element_gain_dbi",
    "compute_mimo_ecc_from_patterns",
    "compute_ruze_gain_loss_db",
    "compute_ruze_max_sigma_rms_m",
    "compute_wheeler_grating_free_spacing_m",
    "ChireixOutphasingRule",
    "HajimiriLeeIsfRule",
    "IsacAngleSensingCommRule",
    "PaFiniteKneeRule",
    "PllIntegratedJitterRule",
    "RadarIsacRangeDopplerCrlbRule",
    "compute_chireix_efficiency",
    "compute_hajimiri_lee_pn_dbc_hz",
    "compute_pa_finite_knee_efficiency",
    "compute_pll_integrated_jitter_s",
    "compute_radar_crlb",
    "compute_ula_angle_crlb_rad",
    "solve_tm0_surface_wave_beta_k0",
    "ArrayScanBlindnessFloquetRule",
    "HannanElementGainRule",
    "MimoEcc3dPatternRule",
    "MimoMegTrpConservationRule",
    "RuzeSurfaceErrorLossRule",
    "WheelerGratingLobeRule",
    "EmcApertureSlotShieldingRule",
    "EmcCommonModeCurrentRule",
    "EmcConductedLisnRule",
    "EmcRadiatedEmissionRule",
    "EsdMetallicEnclosureSeRule",
    "compute_aperture_slot_se_db",
    "compute_emc_radiated_e_dbuv_m",
    "compute_lisn_conducted_dbuv",
    "compute_max_common_mode_current_a",
    "compute_schelkunoff_se_db",
    "CryoReadoutPowerBudgetRule",
    "QuantumCavesNoiseLimitRule",
    "QuantumCriticalPhotonRule",
    "QuantumDispersiveChiRule",
    "QuantumPurcellT1Rule",
    "compute_caves_noise_temp_min_k",
    "compute_critical_photon_ncrit",
    "compute_cryo_stage_power_w",
    "compute_purcell_t1_us",
    "compute_transmon_dispersive_chi_mhz",
    "solve_pick_min_rho",
]
