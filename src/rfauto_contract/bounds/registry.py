"""Lazy entry-point-backed registry and dispatcher for all 41 RF-Bounds rules."""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, cast

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.protocols import BoundRule, PluginDescriptor

ENTRY_POINT_GROUP = "rfauto_contract.bounds"

_BUILTIN_RULE_SPECS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "bounds.lossless_reciprocal_3port",
        "rfauto_contract.bounds.network_axioms",
        "LosslessReciprocal3PortRule",
        ("lossless_3port", "three_port_axiom"),
    ),
    (
        "bounds.bode_fano_canonical",
        "rfauto_contract.bounds.bode_fano",
        "BodeFanoCanonicalRule",
        ("bode_fano",),
    ),
    (
        "bounds.nevanlinna_pick",
        "rfauto_contract.bounds.nevanlinna_pick",
        "NevanlinnaPickRule",
        ("pick", "helton_matching"),
    ),
    (
        "bounds.chu_harrington",
        "rfauto_contract.bounds.packs.antenna",
        "ChuHarringtonRule",
        ("chu", "esa_q", "small_antenna"),
    ),
    (
        "bounds.active_two_port",
        "rfauto_contract.bounds.active_two_port",
        "ActiveTwoPortRule",
        ("active_2port", "mason_u"),
    ),
    (
        "bounds.friis_noise",
        "rfauto_contract.bounds.packs.active",
        "FriisNoiseRule",
        ("friis",),
    ),
    (
        "bounds.cohn_filter_loss",
        "rfauto_contract.bounds.packs.passive",
        "CohnFilterLossRule",
        ("cohn_loss",),
    ),
    (
        "bounds.foster_reactance",
        "rfauto_contract.bounds.foster_reactance",
        "FosterReactanceRule",
        ("foster",),
    ),
    (
        "bounds.rozanov_absorber",
        "rfauto_contract.bounds.packs.antenna",
        "RozanovAbsorberRule",
        ("rozanov",),
    ),
    (
        "bounds.aperture_array",
        "rfauto_contract.bounds.packs.antenna",
        "ApertureArrayRule",
        ("aperture", "grating_lobe"),
    ),
    (
        "bounds.mimo_tarc_ecc",
        "rfauto_contract.bounds.mimo_tarc_ecc",
        "MimoTarcEccRule",
        ("mimo_tarc", "mimo_ecc"),
    ),
    (
        "bounds.pa_efficiency",
        "rfauto_contract.bounds.packs.active",
        "PaEfficiencyRule",
        ("pa_eff",),
    ),
    (
        "bounds.noise_circles_match",
        "rfauto_contract.bounds.noise_circles",
        "NoiseCirclesMatchRule",
        ("noise_circles", "nf_match"),
    ),
    (
        "bounds.stability_circles",
        "rfauto_contract.bounds.stability_circles",
        "StabilityCirclesRule",
        ("stability", "oscillation_risk"),
    ),
    (
        "bounds.skin_effect_loss",
        "rfauto_contract.bounds.packs.passive",
        "SkinEffectLossRule",
        ("trace_loss", "dielectric_loss"),
    ),
    (
        "bounds.harmonic_filter_order",
        "rfauto_contract.bounds.packs.passive",
        "HarmonicFilterOrderRule",
        ("filter_order", "min_order"),
    ),
    (
        "bounds.link_budget_shannon",
        "rfauto_contract.bounds.packs.system",
        "LinkBudgetShannonRule",
        ("link_budget", "shannon_capacity"),
    ),
    (
        "bounds.coupled_line_directivity",
        "rfauto_contract.bounds.packs.passive",
        "CouplerConservationRule",
        ("coupler_power", "hybrid_conservation"),
    ),
    (
        "bounds.balun_phase_amp_balance",
        "rfauto_contract.bounds.packs.passive",
        "BalunCmrrRule",
        ("balun_cmrr", "cmrr"),
    ),
    (
        "bounds.waveguide_cutoff_mode",
        "rfauto_contract.bounds.packs.passive",
        "WaveguideCutoffRule",
        ("waveguide_cutoff", "wg_mode"),
    ),
    (
        "bounds.microstrip_dispersion_mode",
        "rfauto_contract.bounds.packs.passive",
        "MicrostripModeRule",
        ("microstrip_mode", "surface_wave"),
    ),
    (
        "bounds.phase_noise_leeson_jitter",
        "rfauto_contract.bounds.packs.system",
        "PhaseNoiseLeesonJitterRule",
        ("phase_noise", "leeson_jitter"),
    ),
    (
        "bounds.iip3_sfdr_cascade",
        "rfauto_contract.bounds.packs.system",
        "Iip3SfdrCascadeRule",
        ("iip3_sfdr", "linearity_cascade"),
    ),
    (
        "bounds.radar_range_equation",
        "rfauto_contract.bounds.packs.system",
        "RadarRangeEquationRule",
        ("radar_range", "radar_snr"),
    ),
    (
        "bounds.mimo_capacity_svd",
        "rfauto_contract.bounds.packs.system",
        "MimoCapacitySvdRule",
        ("mimo_capacity", "foschini_telatar"),
    ),
    (
        "bounds.q_factor_resonator_cavity",
        "rfauto_contract.bounds.packs.passive",
        "CavityQFactorRule",
        ("cavity_q", "resonator_qu"),
    ),
    (
        "bounds.power_handling_breakdown",
        "rfauto_contract.bounds.packs.passive",
        "PowerHandlingBreakdownRule",
        ("power_breakdown", "rf_breakdown"),
    ),
    (
        "bounds.thermal_noise_adc_enob",
        "rfauto_contract.bounds.packs.system",
        "AdcEnobJitterRule",
        ("adc_enob", "aperture_jitter"),
    ),
    # v2.0.0 additions (B29-B40)
    (
        "bounds.multisection_transformer",
        "rfauto_contract.bounds.packs.passive",
        "MultisectionTransformerRule",
        ("quarter_wave", "chebyshev_transformer"),
    ),
    (
        "bounds.coax_te11_cutoff",
        "rfauto_contract.bounds.packs.passive",
        "CoaxTe11CutoffRule",
        ("coax_cutoff", "coax_tem"),
    ),
    (
        "bounds.waveguide_wall_loss",
        "rfauto_contract.bounds.packs.passive",
        "WaveguideWallLossRule",
        ("wg_loss", "wg_attenuation"),
    ),
    (
        "bounds.diff_skew_mode_conversion",
        "rfauto_contract.bounds.packs.passive",
        "DiffSkewModeConversionRule",
        ("diff_skew", "scd21_skew"),
    ),
    (
        "bounds.bondwire_via_inductance",
        "rfauto_contract.bounds.packs.passive",
        "BondwireViaInductanceRule",
        ("bondwire", "via_inductance"),
    ),
    (
        "bounds.antenna_far_field_distance",
        "rfauto_contract.bounds.packs.antenna",
        "AntennaFarFieldDistanceRule",
        ("far_field", "fraunhofer"),
    ),
    (
        "bounds.doherty_backoff_efficiency",
        "rfauto_contract.bounds.packs.active",
        "DohertyBackoffEfficiencyRule",
        ("doherty_eff", "obo_efficiency"),
    ),
    (
        "bounds.pa_thermal_junction",
        "rfauto_contract.bounds.packs.active",
        "PaThermalJunctionRule",
        ("pa_thermal", "junction_temp"),
    ),
    (
        "bounds.image_rejection_irr",
        "rfauto_contract.bounds.packs.system",
        "ImageRejectionIrrRule",
        ("irr", "iq_image"),
    ),
    (
        "bounds.thermal_mds_sensitivity",
        "rfauto_contract.bounds.packs.system",
        "ThermalMdsSensitivityRule",
        ("mds", "rx_sensitivity"),
    ),
    (
        "bounds.evm_snr_phase_noise",
        "rfauto_contract.bounds.packs.system",
        "EvmSnrPhaseNoiseRule",
        ("evm_floor", "evm_snr"),
    ),
    (
        "bounds.p1db_iip3_cubic_relation",
        "rfauto_contract.bounds.packs.system",
        "P1dbIip3CubicRule",
        ("p1db_iip3", "cubic_ip3"),
    ),
    (
        "bounds.multiport_power_feasibility",
        "rfauto_contract.bounds.power_feasibility",
        "MultiportPowerFeasibilityRule",
        ("multiport_power", "power_feasibility"),
    ),
)

_BUILTIN_PACK_EP_NAMES: frozenset[str] = frozenset({"passive", "active", "antenna", "system"})


def _make_rule_factory(module_name: str, class_name: str) -> Callable[[], BoundRule]:
    def _factory() -> BoundRule:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        return cast(BoundRule, cls())

    return _factory


def _coerce_bound_entries(loaded: Any) -> list[tuple[BoundRule, tuple[str, ...]]]:
    """Normalize an entry-point object into (BoundRule, aliases) pairs."""
    target = (
        loaded()
        if isinstance(loaded, type) or (callable(loaded) and not hasattr(loaded, "evaluate"))
        else loaded
    )
    if hasattr(target, "rule_id") and hasattr(target, "evaluate"):
        return [(cast(BoundRule, target), ())]
    if isinstance(target, tuple) and len(target) == 2 and hasattr(target[0], "evaluate"):
        rule_obj, aliases = target
        if isinstance(rule_obj, type):
            rule_obj = rule_obj()
        return [(cast(BoundRule, rule_obj), tuple(str(a) for a in aliases))]
    if isinstance(target, Iterable) and not isinstance(target, (str, bytes, dict)):
        out: list[tuple[BoundRule, tuple[str, ...]]] = []
        for item in target:
            if hasattr(item, "rule_id") and hasattr(item, "evaluate"):
                inst = item() if isinstance(item, type) else item
                out.append((cast(BoundRule, inst), ()))
            elif isinstance(item, tuple) and len(item) == 2 and hasattr(item[0], "evaluate"):
                rule_obj, aliases = item
                inst = rule_obj() if isinstance(rule_obj, type) else rule_obj
                out.append((cast(BoundRule, inst), tuple(str(a) for a in aliases)))
            else:
                raise TypeError(f"Unsupported bound plugin entry item: {item!r}")
        if not out:
            raise TypeError(f"Empty bound plugin entry iterable: {loaded!r}")
        return out
    raise TypeError(f"Unsupported bound plugin entry object: {loaded!r}")


class BoundRegistry:
    """Lazy, extensible registry mapping YAML bound keys and rule IDs to BoundRule plugins."""

    def __init__(self) -> None:
        self._rules: dict[str, BoundRule] = {}
        self._factories: dict[str, Callable[[], BoundRule]] = {}
        self._aliases: dict[str, str] = {}
        self._builtin_ids: set[str] = set()
        self._seen_eps: set[tuple[str, str, str]] = set()
        self._plugin_descriptors: list[PluginDescriptor] = []

    def register(
        self,
        rule: BoundRule,
        *aliases: str,
        protect_existing_aliases: bool = False,
    ) -> None:
        """Register an instantiated BoundRule under its canonical rule_id and YAML aliases."""
        self._rules[rule.rule_id] = rule
        self._factories.pop(rule.rule_id, None)
        short_key = rule.rule_id.removeprefix("bounds.")
        if not protect_existing_aliases or short_key not in self._aliases:
            self._aliases[short_key] = rule.rule_id
        for alias in aliases:
            if not protect_existing_aliases or alias not in self._aliases:
                self._aliases[alias] = rule.rule_id

    def register_lazy(
        self,
        rule_id: str,
        factory: Callable[[], BoundRule],
        *aliases: str,
        builtin: bool = False,
    ) -> None:
        """Register a lazy factory without importing the backing rule module yet."""
        if rule_id not in self._rules:
            self._factories[rule_id] = factory
        if builtin:
            self._builtin_ids.add(rule_id)
        short_key = rule_id.removeprefix("bounds.")
        self._aliases[short_key] = rule_id
        for alias in aliases:
            self._aliases[alias] = rule_id

    def discover_entry_points(self, group: str = ENTRY_POINT_GROUP) -> list[str]:
        """Discover and register external BoundRule plugins via importlib.metadata.entry_points."""
        added: list[str] = []
        eps = importlib.metadata.entry_points(group=group)
        for ep in eps:
            ep_key = (group, ep.name, ep.value)
            if ep_key in self._seen_eps:
                continue
            self._seen_eps.add(ep_key)
            if ep.name in _BUILTIN_PACK_EP_NAMES and ep.value.startswith(
                "rfauto_contract.bounds.packs."
            ):
                # Keep built-in domain packs strictly lazy instead of eagerly importing them.
                self._plugin_descriptors.append(
                    PluginDescriptor(
                        group=group,
                        name=ep.name,
                        value=ep.value,
                        status="builtin_shadowed",
                    )
                )
                continue
            try:
                loaded = ep.load()
                entries = _coerce_bound_entries(loaded)
                reg_ids: list[str] = []
                skipped_ids: list[str] = []
                for rule, aliases in entries:
                    if rule.rule_id in self._rules or rule.rule_id in self._factories:
                        skipped_ids.append(rule.rule_id)
                        continue
                    self.register(rule, *aliases, protect_existing_aliases=True)
                    reg_ids.append(rule.rule_id)
                    added.append(rule.rule_id)
                if reg_ids:
                    status = "loaded"
                elif skipped_ids and any(sid in self._builtin_ids for sid in skipped_ids):
                    status = "builtin_shadowed"
                else:
                    status = "duplicate_ignored"
                self._plugin_descriptors.append(
                    PluginDescriptor(
                        group=group,
                        name=ep.name,
                        value=ep.value,
                        status=status,
                        registered_ids=tuple(reg_ids),
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive external plugin boundary
                self._plugin_descriptors.append(
                    PluginDescriptor(
                        group=group,
                        name=ep.name,
                        value=ep.value,
                        status="error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
        return added

    def discovered_plugins(self) -> list[PluginDescriptor]:
        """Return entry-point discovery metadata recorded by this registry."""
        return list(self._plugin_descriptors)

    def _resolve(self, canonical: str) -> BoundRule | None:
        if canonical in self._rules:
            return self._rules[canonical]
        factory = self._factories.get(canonical)
        if factory is None:
            return None
        rule = factory()
        self._rules[canonical] = rule
        self._factories.pop(canonical, None)
        return rule

    def get(self, name: str) -> BoundRule | None:
        """Look up a rule by canonical rule_id or registered alias, loading lazily on demand."""
        if name in self._rules or name in self._factories:
            return self._resolve(name)
        canonical = self._aliases.get(name)
        if canonical is not None:
            return self._resolve(canonical)
        return None

    def list_rule_ids(self) -> list[str]:
        """Return sorted canonical rule IDs without eagerly importing lazy modules."""
        return sorted(set(self._rules.keys()) | set(self._factories.keys()))

    def loaded_rule_ids(self) -> list[str]:
        """Return sorted canonical rule IDs that have already been instantiated."""
        return sorted(self._rules.keys())

    def load_all(self) -> list[BoundRule]:
        """Eagerly resolve all registered lazy factories and return all rules."""
        return [rule for rid in self.list_rule_ids() if (rule := self._resolve(rid)) is not None]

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

        # Auto-run Gold-1 passive power-conservation pre-flight when spec.specs has rules
        # unless the caller already configured or explicitly disabled it in spec.bounds.
        pf_id = "bounds.multiport_power_feasibility"
        already_handled = any(
            k in spec.bounds
            for k in (
                pf_id,
                "multiport_power_feasibility",
                "multiport_power",
                "power_feasibility",
            )
        )
        if not already_handled and spec.device.passive and spec.specs:
            pf_rule = self.get(pf_id)
            if pf_rule is not None:
                pf_res = pf_rule.evaluate(spec, {}, base_dir)
                if pf_res.status != CheckStatus.OUT_OF_SCOPE:
                    results.append(pf_res)
        return results


def create_default_bound_registry(*, load_entry_points: bool = True) -> BoundRegistry:
    """Create a lazy BoundRegistry with all 41 built-in RF-Bounds rules (+ entry_points)."""
    registry = BoundRegistry()
    for rule_id, module_name, class_name, aliases in _BUILTIN_RULE_SPECS:
        registry.register_lazy(
            rule_id, _make_rule_factory(module_name, class_name), *aliases, builtin=True
        )
    if load_entry_points:
        registry.discover_entry_points()
    return registry
