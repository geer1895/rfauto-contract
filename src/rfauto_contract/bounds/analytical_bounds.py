"""Backward-compatible facade re-exporting all 32 analytical RF-Bounds rules and helpers.

Implementations are organized into cohesive domain packs under
``rfauto_contract.bounds.packs``: ``passive``, ``active``, ``antenna``, and ``system``.
"""

from __future__ import annotations

from rfauto_contract.bounds.packs._common import _C0 as _C0
from rfauto_contract.bounds.packs._common import _ETA0 as _ETA0
from rfauto_contract.bounds.packs._common import _K_BOLTZMANN as _K_BOLTZMANN
from rfauto_contract.bounds.packs._common import _MU0 as _MU0
from rfauto_contract.bounds.packs.active import IEEE_T0_K as IEEE_T0_K
from rfauto_contract.bounds.packs.active import (
    DohertyBackoffEfficiencyRule as DohertyBackoffEfficiencyRule,
)
from rfauto_contract.bounds.packs.active import FriisNoiseRule as FriisNoiseRule
from rfauto_contract.bounds.packs.active import PaEfficiencyRule as PaEfficiencyRule
from rfauto_contract.bounds.packs.active import PaThermalJunctionRule as PaThermalJunctionRule
from rfauto_contract.bounds.packs.active import (
    compute_class_b_backoff_efficiency as compute_class_b_backoff_efficiency,
)
from rfauto_contract.bounds.packs.active import (
    compute_doherty_efficiency as compute_doherty_efficiency,
)
from rfauto_contract.bounds.packs.active import compute_friis_nf_db as compute_friis_nf_db
from rfauto_contract.bounds.packs.active import (
    compute_pa_drain_efficiency_ceiling as compute_pa_drain_efficiency_ceiling,
)
from rfauto_contract.bounds.packs.active import (
    compute_pa_junction_temp_c as compute_pa_junction_temp_c,
)
from rfauto_contract.bounds.packs.active import (
    compute_passive_loss_noise_factor as compute_passive_loss_noise_factor,
)
from rfauto_contract.bounds.packs.antenna import _VALID_GROUND_MODES as _VALID_GROUND_MODES
from rfauto_contract.bounds.packs.antenna import SPEED_OF_LIGHT_M_S as SPEED_OF_LIGHT_M_S
from rfauto_contract.bounds.packs.antenna import (
    AntennaFarFieldDistanceRule as AntennaFarFieldDistanceRule,
)
from rfauto_contract.bounds.packs.antenna import ApertureArrayRule as ApertureArrayRule
from rfauto_contract.bounds.packs.antenna import ChuHarringtonRule as ChuHarringtonRule
from rfauto_contract.bounds.packs.antenna import RozanovAbsorberRule as RozanovAbsorberRule
from rfauto_contract.bounds.packs.antenna import compute_chu_q as compute_chu_q
from rfauto_contract.bounds.packs.antenna import compute_exact_rlc_fbw as compute_exact_rlc_fbw
from rfauto_contract.bounds.packs.antenna import (
    compute_field_boundaries_m as compute_field_boundaries_m,
)
from rfauto_contract.bounds.packs.antenna import (
    compute_max_aperture_gain_dbi as compute_max_aperture_gain_dbi,
)
from rfauto_contract.bounds.packs.antenna import compute_max_fbw as compute_max_fbw
from rfauto_contract.bounds.packs.antenna import (
    compute_max_grating_free_spacing_m as compute_max_grating_free_spacing_m,
)
from rfauto_contract.bounds.packs.antenna import (
    compute_rozanov_min_thickness_m as compute_rozanov_min_thickness_m,
)
from rfauto_contract.bounds.packs.antenna import (
    compute_spherical_phase_error_deg as compute_spherical_phase_error_deg,
)
from rfauto_contract.bounds.packs.passive import _ALPHA_D_DB_COEFF as _ALPHA_D_DB_COEFF
from rfauto_contract.bounds.packs.passive import _DB_PER_NEPER as _DB_PER_NEPER
from rfauto_contract.bounds.packs.passive import _NP_TO_DB as _NP_TO_DB
from rfauto_contract.bounds.packs.passive import BalunCmrrRule as BalunCmrrRule
from rfauto_contract.bounds.packs.passive import (
    BondwireViaInductanceRule as BondwireViaInductanceRule,
)
from rfauto_contract.bounds.packs.passive import CavityQFactorRule as CavityQFactorRule
from rfauto_contract.bounds.packs.passive import CoaxTe11CutoffRule as CoaxTe11CutoffRule
from rfauto_contract.bounds.packs.passive import CohnFilterLossRule as CohnFilterLossRule
from rfauto_contract.bounds.packs.passive import CouplerConservationRule as CouplerConservationRule
from rfauto_contract.bounds.packs.passive import (
    DiffSkewModeConversionRule as DiffSkewModeConversionRule,
)
from rfauto_contract.bounds.packs.passive import HarmonicFilterOrderRule as HarmonicFilterOrderRule
from rfauto_contract.bounds.packs.passive import MicrostripModeRule as MicrostripModeRule
from rfauto_contract.bounds.packs.passive import (
    MultisectionTransformerRule as MultisectionTransformerRule,
)
from rfauto_contract.bounds.packs.passive import (
    PowerHandlingBreakdownRule as PowerHandlingBreakdownRule,
)
from rfauto_contract.bounds.packs.passive import SkinEffectLossRule as SkinEffectLossRule
from rfauto_contract.bounds.packs.passive import WaveguideCutoffRule as WaveguideCutoffRule
from rfauto_contract.bounds.packs.passive import WaveguideWallLossRule as WaveguideWallLossRule
from rfauto_contract.bounds.packs.passive import (
    _infer_passband_il_target_db as _infer_passband_il_target_db,
)
from rfauto_contract.bounds.packs.passive import compute_balun_cmrr_db as compute_balun_cmrr_db
from rfauto_contract.bounds.packs.passive import (
    compute_bondwire_inductance_h as compute_bondwire_inductance_h,
)
from rfauto_contract.bounds.packs.passive import (
    compute_circ_wg_cutoff_hz as compute_circ_wg_cutoff_hz,
)
from rfauto_contract.bounds.packs.passive import (
    compute_coax_max_power_w as compute_coax_max_power_w,
)
from rfauto_contract.bounds.packs.passive import (
    compute_coax_te11_cutoff_hz as compute_coax_te11_cutoff_hz,
)
from rfauto_contract.bounds.packs.passive import compute_coax_z0_ohm as compute_coax_z0_ohm
from rfauto_contract.bounds.packs.passive import compute_cohn_il_db as compute_cohn_il_db
from rfauto_contract.bounds.packs.passive import (
    compute_coupler_min_thru_loss_db as compute_coupler_min_thru_loss_db,
)
from rfauto_contract.bounds.packs.passive import compute_cyl_tm010_qu as compute_cyl_tm010_qu
from rfauto_contract.bounds.packs.passive import (
    compute_dielectric_loss_db_per_m as compute_dielectric_loss_db_per_m,
)
from rfauto_contract.bounds.packs.passive import (
    compute_hammerstad_roughness_factor as compute_hammerstad_roughness_factor,
)
from rfauto_contract.bounds.packs.passive import (
    compute_microstrip_eps_eff as compute_microstrip_eps_eff,
)
from rfauto_contract.bounds.packs.passive import (
    compute_microstrip_higher_mode_cutoffs_hz as compute_microstrip_higher_mode_cutoffs_hz,
)
from rfauto_contract.bounds.packs.passive import (
    compute_min_filter_order as compute_min_filter_order,
)
from rfauto_contract.bounds.packs.passive import (
    compute_multisection_max_fbw as compute_multisection_max_fbw,
)
from rfauto_contract.bounds.packs.passive import compute_rect_te101_qu as compute_rect_te101_qu
from rfauto_contract.bounds.packs.passive import (
    compute_rect_wg_cutoff_hz as compute_rect_wg_cutoff_hz,
)
from rfauto_contract.bounds.packs.passive import (
    compute_rect_wg_te10_alpha_db_per_m as compute_rect_wg_te10_alpha_db_per_m,
)
from rfauto_contract.bounds.packs.passive import (
    compute_rect_wg_te10_max_power_w as compute_rect_wg_te10_max_power_w,
)
from rfauto_contract.bounds.packs.passive import (
    compute_series_inductor_s11_db as compute_series_inductor_s11_db,
)
from rfauto_contract.bounds.packs.passive import (
    compute_skew_mode_conversion as compute_skew_mode_conversion,
)
from rfauto_contract.bounds.packs.passive import compute_skin_depth_m as compute_skin_depth_m
from rfauto_contract.bounds.packs.passive import (
    compute_via_inductance_h as compute_via_inductance_h,
)
from rfauto_contract.bounds.packs.passive import prototype_g_sum as prototype_g_sum
from rfauto_contract.bounds.packs.system import _K_B as _K_B
from rfauto_contract.bounds.packs.system import (
    EXACT_CUBIC_IIP3_MINUS_IP1DB_DB as EXACT_CUBIC_IIP3_MINUS_IP1DB_DB,
)
from rfauto_contract.bounds.packs.system import AdcEnobJitterRule as AdcEnobJitterRule
from rfauto_contract.bounds.packs.system import EvmSnrPhaseNoiseRule as EvmSnrPhaseNoiseRule
from rfauto_contract.bounds.packs.system import Iip3SfdrCascadeRule as Iip3SfdrCascadeRule
from rfauto_contract.bounds.packs.system import ImageRejectionIrrRule as ImageRejectionIrrRule
from rfauto_contract.bounds.packs.system import LinkBudgetShannonRule as LinkBudgetShannonRule
from rfauto_contract.bounds.packs.system import MimoCapacitySvdRule as MimoCapacitySvdRule
from rfauto_contract.bounds.packs.system import P1dbIip3CubicRule as P1dbIip3CubicRule
from rfauto_contract.bounds.packs.system import (
    PhaseNoiseLeesonJitterRule as PhaseNoiseLeesonJitterRule,
)
from rfauto_contract.bounds.packs.system import RadarRangeEquationRule as RadarRangeEquationRule
from rfauto_contract.bounds.packs.system import (
    ThermalMdsSensitivityRule as ThermalMdsSensitivityRule,
)
from rfauto_contract.bounds.packs.system import compute_adc_enob_ceiling as compute_adc_enob_ceiling
from rfauto_contract.bounds.packs.system import (
    compute_cascaded_iip3_dbm as compute_cascaded_iip3_dbm,
)
from rfauto_contract.bounds.packs.system import (
    compute_cubic_iip3_from_p1db_dbm as compute_cubic_iip3_from_p1db_dbm,
)
from rfauto_contract.bounds.packs.system import compute_evm_floor_pct as compute_evm_floor_pct
from rfauto_contract.bounds.packs.system import compute_fspl_db as compute_fspl_db
from rfauto_contract.bounds.packs.system import compute_irr_db as compute_irr_db
from rfauto_contract.bounds.packs.system import (
    compute_leeson_phase_noise_dbc_hz as compute_leeson_phase_noise_dbc_hz,
)
from rfauto_contract.bounds.packs.system import (
    compute_mds_sensitivity_dbm as compute_mds_sensitivity_dbm,
)
from rfauto_contract.bounds.packs.system import (
    compute_mimo_jensen_upper_bound_bps as compute_mimo_jensen_upper_bound_bps,
)
from rfauto_contract.bounds.packs.system import (
    compute_mimo_svd_capacity_bps as compute_mimo_svd_capacity_bps,
)
from rfauto_contract.bounds.packs.system import (
    compute_radar_rx_power_dbm as compute_radar_rx_power_dbm,
)
from rfauto_contract.bounds.packs.system import compute_sfdr_db as compute_sfdr_db
from rfauto_contract.bounds.packs.system import (
    compute_shannon_capacity_bps as compute_shannon_capacity_bps,
)
from rfauto_contract.bounds.packs.system import (
    integrate_phase_noise_to_jitter_s as integrate_phase_noise_to_jitter_s,
)

__all__ = [
    "AdcEnobJitterRule",
    "AntennaFarFieldDistanceRule",
    "ApertureArrayRule",
    "BalunCmrrRule",
    "BondwireViaInductanceRule",
    "CavityQFactorRule",
    "ChuHarringtonRule",
    "CoaxTe11CutoffRule",
    "CohnFilterLossRule",
    "CouplerConservationRule",
    "DiffSkewModeConversionRule",
    "DohertyBackoffEfficiencyRule",
    "EXACT_CUBIC_IIP3_MINUS_IP1DB_DB",
    "EvmSnrPhaseNoiseRule",
    "FriisNoiseRule",
    "HarmonicFilterOrderRule",
    "IEEE_T0_K",
    "Iip3SfdrCascadeRule",
    "ImageRejectionIrrRule",
    "LinkBudgetShannonRule",
    "MicrostripModeRule",
    "MimoCapacitySvdRule",
    "MultisectionTransformerRule",
    "P1dbIip3CubicRule",
    "PaEfficiencyRule",
    "PaThermalJunctionRule",
    "PhaseNoiseLeesonJitterRule",
    "PowerHandlingBreakdownRule",
    "RadarRangeEquationRule",
    "RozanovAbsorberRule",
    "SPEED_OF_LIGHT_M_S",
    "SkinEffectLossRule",
    "ThermalMdsSensitivityRule",
    "WaveguideCutoffRule",
    "WaveguideWallLossRule",
    "_ALPHA_D_DB_COEFF",
    "_C0",
    "_DB_PER_NEPER",
    "_ETA0",
    "_K_B",
    "_K_BOLTZMANN",
    "_MU0",
    "_NP_TO_DB",
    "_VALID_GROUND_MODES",
    "_infer_passband_il_target_db",
    "compute_adc_enob_ceiling",
    "compute_balun_cmrr_db",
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
    "compute_pa_drain_efficiency_ceiling",
    "compute_pa_junction_temp_c",
    "compute_passive_loss_noise_factor",
    "compute_radar_rx_power_dbm",
    "compute_rect_te101_qu",
    "compute_rect_wg_cutoff_hz",
    "compute_rect_wg_te10_alpha_db_per_m",
    "compute_rect_wg_te10_max_power_w",
    "compute_rozanov_min_thickness_m",
    "compute_series_inductor_s11_db",
    "compute_sfdr_db",
    "compute_shannon_capacity_bps",
    "compute_skew_mode_conversion",
    "compute_skin_depth_m",
    "compute_spherical_phase_error_deg",
    "compute_via_inductance_h",
    "integrate_phase_noise_to_jitter_s",
    "prototype_g_sum",
]
