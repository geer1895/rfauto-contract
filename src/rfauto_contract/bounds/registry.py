"""Registry and dispatcher for all 62 pre-flight RF-Bounds theoretical feasibility rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rfauto_contract.bounds.active_two_port import ActiveTwoPortRule
from rfauto_contract.bounds.adc_enob import AdcEnobJitterRule
from rfauto_contract.bounds.aperture_array import ApertureArrayRule
from rfauto_contract.bounds.array_mimo_ruze import (
    ArrayScanBlindnessFloquetRule,
    HannanElementGainRule,
    MimoEcc3dPatternRule,
    MimoMegTrpConservationRule,
    RuzeSurfaceErrorLossRule,
    WheelerGratingLobeRule,
)
from rfauto_contract.bounds.balun_cmrr import BalunCmrrRule
from rfauto_contract.bounds.bode_fano import BodeFanoCanonicalRule
from rfauto_contract.bounds.bondwire_via import BondwireViaInductanceRule
from rfauto_contract.bounds.cavity_q import CavityQFactorRule
from rfauto_contract.bounds.chu_harrington import ChuHarringtonRule
from rfauto_contract.bounds.coax_te11 import CoaxTe11CutoffRule
from rfauto_contract.bounds.cohn_loss import CohnFilterLossRule
from rfauto_contract.bounds.coupler_conservation import CouplerConservationRule
from rfauto_contract.bounds.cryo_quantum import (
    CryoReadoutPowerBudgetRule,
    QuantumCavesNoiseLimitRule,
    QuantumCriticalPhotonRule,
    QuantumDispersiveChiRule,
    QuantumPurcellT1Rule,
)
from rfauto_contract.bounds.diff_skew import DiffSkewModeConversionRule
from rfauto_contract.bounds.doherty_backoff import DohertyBackoffEfficiencyRule
from rfauto_contract.bounds.emc_esd import (
    EmcApertureSlotShieldingRule,
    EmcCommonModeCurrentRule,
    EmcConductedLisnRule,
    EmcRadiatedEmissionRule,
    EsdMetallicEnclosureSeRule,
)
from rfauto_contract.bounds.evm_floor import EvmSnrPhaseNoiseRule
from rfauto_contract.bounds.far_field import AntennaFarFieldDistanceRule
from rfauto_contract.bounds.filter_order import HarmonicFilterOrderRule
from rfauto_contract.bounds.foster_reactance import FosterReactanceRule
from rfauto_contract.bounds.friis_noise import FriisNoiseRule
from rfauto_contract.bounds.iip3_sfdr import Iip3SfdrCascadeRule
from rfauto_contract.bounds.image_rejection import ImageRejectionIrrRule
from rfauto_contract.bounds.link_budget import LinkBudgetShannonRule
from rfauto_contract.bounds.microstrip_mode import MicrostripModeRule
from rfauto_contract.bounds.mimo_capacity import MimoCapacitySvdRule
from rfauto_contract.bounds.mimo_tarc_ecc import MimoTarcEccRule
from rfauto_contract.bounds.multisection_transformer import MultisectionTransformerRule
from rfauto_contract.bounds.network_axioms import LosslessReciprocal3PortRule
from rfauto_contract.bounds.nevanlinna_pick import NevanlinnaPickRule
from rfauto_contract.bounds.noise_circles import NoiseCirclesMatchRule
from rfauto_contract.bounds.p1db_iip3 import P1dbIip3CubicRule
from rfauto_contract.bounds.pa_efficiency import PaEfficiencyRule
from rfauto_contract.bounds.pa_phase_isac import (
    ChireixOutphasingRule,
    HajimiriLeeIsfRule,
    IsacAngleSensingCommRule,
    PaFiniteKneeRule,
    PllIntegratedJitterRule,
    RadarIsacRangeDopplerCrlbRule,
)
from rfauto_contract.bounds.pa_thermal import PaThermalJunctionRule
from rfauto_contract.bounds.phase_noise_jitter import PhaseNoiseLeesonJitterRule
from rfauto_contract.bounds.power_breakdown import PowerHandlingBreakdownRule
from rfauto_contract.bounds.radar_range import RadarRangeEquationRule
from rfauto_contract.bounds.rozanov_absorber import RozanovAbsorberRule
from rfauto_contract.bounds.skin_effect_loss import SkinEffectLossRule
from rfauto_contract.bounds.stability_circles import StabilityCirclesRule
from rfauto_contract.bounds.thermal_mds import ThermalMdsSensitivityRule
from rfauto_contract.bounds.waveguide_cutoff import WaveguideCutoffRule
from rfauto_contract.bounds.waveguide_loss import WaveguideWallLossRule
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.protocols import BoundRule


class BoundRegistry:
    """Extensible registry mapping YAML bound keys and canonical rule IDs to BoundRule plugins."""

    def __init__(self) -> None:
        self._rules: dict[str, BoundRule] = {}
        self._aliases: dict[str, str] = {}

    def register(self, rule: BoundRule, *aliases: str) -> None:
        """Register a BoundRule under its canonical rule_id and optional YAML short keys."""
        self._rules[rule.rule_id] = rule
        short_key = rule.rule_id.removeprefix("bounds.")
        self._aliases[short_key] = rule.rule_id
        for alias in aliases:
            self._aliases[alias] = rule.rule_id

    def get(self, name: str) -> BoundRule | None:
        """Look up a rule by canonical rule_id or registered alias."""
        if name in self._rules:
            return self._rules[name]
        canonical = self._aliases.get(name)
        if canonical is not None:
            return self._rules.get(canonical)
        return None

    def list_rule_ids(self) -> list[str]:
        """Return sorted canonical rule IDs registered in this registry."""
        return sorted(self._rules.keys())

    def evaluate_all(self, spec: ContractSpec, base_dir: Path) -> list[CheckResult]:
        """Evaluate every bound entry declared in spec.bounds with structured results."""
        results: list[CheckResult] = []
        for raw_key, config in spec.bounds.items():
            cfg: dict[str, Any] = dict(config)
            if cfg.get("enabled") is False:
                results.append(
                    CheckResult(
                        rule_id=raw_key if raw_key.startswith("bounds.") else f"bounds.{raw_key}",
                        category="bound",
                        tier=VerdictTier.CONDITIONAL_BOUND,
                        status=CheckStatus.SKIPPED,
                        message=f"Bound rule '{raw_key}' explicitly disabled.",
                    )
                )
                continue

            rule = self.get(raw_key)
            if rule is None:
                results.append(
                    CheckResult(
                        rule_id=raw_key if raw_key.startswith("bounds.") else f"bounds.{raw_key}",
                        category="bound",
                        tier=VerdictTier.CONDITIONAL_BOUND,
                        status=CheckStatus.ERROR,
                        message=f"Unknown RF bound rule key: {raw_key!r}.",
                        remediation_hint=f"Use one of: {', '.join(self.list_rule_ids())}.",
                    )
                )
                continue

            try:
                results.append(rule.evaluate(spec, cfg, base_dir))
            except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
                results.append(
                    CheckResult(
                        rule_id=rule.rule_id,
                        category="bound",
                        tier=VerdictTier.CONDITIONAL_BOUND,
                        status=CheckStatus.ERROR,
                        message=f"Invalid bound parameters: {exc}",
                    )
                )
        return results


def create_default_bound_registry() -> BoundRegistry:
    """Create a BoundRegistry pre-populated with all 62 built-in RF-Bounds rules."""
    registry = BoundRegistry()
    registry.register(LosslessReciprocal3PortRule(), "lossless_3port", "three_port_axiom")
    registry.register(BodeFanoCanonicalRule(), "bode_fano")
    registry.register(NevanlinnaPickRule(), "pick", "helton_matching")
    registry.register(ChuHarringtonRule(), "chu", "esa_q", "small_antenna")
    registry.register(ActiveTwoPortRule(), "active_2port", "mason_u")
    registry.register(FriisNoiseRule(), "friis")
    registry.register(CohnFilterLossRule(), "cohn_loss")
    registry.register(FosterReactanceRule(), "foster")
    registry.register(RozanovAbsorberRule(), "rozanov")
    registry.register(ApertureArrayRule(), "aperture", "grating_lobe")
    registry.register(MimoTarcEccRule(), "mimo_tarc", "mimo_ecc")
    registry.register(PaEfficiencyRule(), "pa_eff")
    registry.register(NoiseCirclesMatchRule(), "noise_circles", "nf_match")
    registry.register(StabilityCirclesRule(), "stability", "oscillation_risk")
    registry.register(SkinEffectLossRule(), "trace_loss", "dielectric_loss")
    registry.register(HarmonicFilterOrderRule(), "filter_order", "min_order")
    registry.register(LinkBudgetShannonRule(), "link_budget", "shannon_capacity")
    registry.register(CouplerConservationRule(), "coupler_power", "hybrid_conservation")
    registry.register(BalunCmrrRule(), "balun_cmrr", "cmrr")
    registry.register(WaveguideCutoffRule(), "waveguide_cutoff", "wg_mode")
    registry.register(MicrostripModeRule(), "microstrip_mode", "surface_wave")
    registry.register(PhaseNoiseLeesonJitterRule(), "phase_noise", "leeson_jitter")
    registry.register(Iip3SfdrCascadeRule(), "iip3_sfdr", "linearity_cascade")
    registry.register(RadarRangeEquationRule(), "radar_range", "radar_snr")
    registry.register(MimoCapacitySvdRule(), "mimo_capacity", "foschini_telatar")
    registry.register(CavityQFactorRule(), "cavity_q", "resonator_qu")
    registry.register(PowerHandlingBreakdownRule(), "power_breakdown", "rf_breakdown")
    registry.register(AdcEnobJitterRule(), "adc_enob", "aperture_jitter")
    # v2.0.0 additions (B29-B40)
    registry.register(MultisectionTransformerRule(), "quarter_wave", "chebyshev_transformer")
    registry.register(CoaxTe11CutoffRule(), "coax_cutoff", "coax_tem")
    registry.register(WaveguideWallLossRule(), "wg_loss", "wg_attenuation")
    registry.register(DiffSkewModeConversionRule(), "diff_skew", "scd21_skew")
    registry.register(BondwireViaInductanceRule(), "bondwire", "via_inductance")
    registry.register(AntennaFarFieldDistanceRule(), "far_field", "fraunhofer")
    registry.register(DohertyBackoffEfficiencyRule(), "doherty_eff", "obo_efficiency")
    registry.register(PaThermalJunctionRule(), "pa_thermal", "junction_temp")
    registry.register(ImageRejectionIrrRule(), "irr", "iq_image")
    registry.register(ThermalMdsSensitivityRule(), "mds", "rx_sensitivity")
    registry.register(EvmSnrPhaseNoiseRule(), "evm_floor", "evm_snr")
    registry.register(P1dbIip3CubicRule(), "p1db_iip3", "cubic_ip3")
    # v1.8.0 (W9) additions (B41-B46)
    registry.register(HannanElementGainRule(), "hannan_gain", "hannan_element_gain")
    registry.register(WheelerGratingLobeRule(), "wheeler_scan", "grating_lobe_scan")
    registry.register(ArrayScanBlindnessFloquetRule(), "scan_blindness", "floquet_blindness")
    registry.register(MimoEcc3dPatternRule(), "mimo_ecc_3d", "ecc_3d")
    registry.register(MimoMegTrpConservationRule(), "mimo_meg_trp", "trp_conservation")
    registry.register(RuzeSurfaceErrorLossRule(), "ruze_loss", "ruze_surface_error")
    # v1.9.0 (W10) additions (B47-B52)
    registry.register(PaFiniteKneeRule(), "pa_finite_knee", "class_f_e_j")
    registry.register(ChireixOutphasingRule(), "chireix", "outphasing_eff")
    registry.register(HajimiriLeeIsfRule(), "isf_phase_noise", "hajimiri_lee")
    registry.register(PllIntegratedJitterRule(), "pll_jitter", "jitter_fom")
    registry.register(RadarIsacRangeDopplerCrlbRule(), "isac_crlb", "range_doppler_crlb")
    registry.register(IsacAngleSensingCommRule(), "isac_angle", "sensing_comm_pareto")
    # v2.1.0 (W13) additions (B53-B57)
    registry.register(EmcRadiatedEmissionRule(), "emc_radiated", "radiated_emission")
    registry.register(EmcConductedLisnRule(), "emc_conducted", "lisn_emission")
    registry.register(EmcCommonModeCurrentRule(), "emc_cm_current", "cm_cable_current")
    registry.register(EmcApertureSlotShieldingRule(), "emc_slot_se", "aperture_se")
    registry.register(EsdMetallicEnclosureSeRule(), "esd_shielding", "schelkunoff_se")
    # v2.2.0 (W14) additions (B58-B62)
    registry.register(QuantumPurcellT1Rule(), "purcell_t1", "quantum_purcell")
    registry.register(QuantumDispersiveChiRule(), "dispersive_chi", "transmon_chi")
    registry.register(QuantumCriticalPhotonRule(), "ncrit", "critical_photon")
    registry.register(QuantumCavesNoiseLimitRule(), "caves_limit", "quantum_noise_limit")
    registry.register(CryoReadoutPowerBudgetRule(), "cryo_power", "readout_thermal_budget")
    return registry
