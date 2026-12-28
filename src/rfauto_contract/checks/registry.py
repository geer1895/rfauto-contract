"""Lazy entry-point-backed registry for pipeline CheckRules and standalone check modules."""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

from rfauto_contract.core.protocols import CheckRule, PluginDescriptor

ENTRY_POINT_GROUP = "rfauto_contract.checks"


@dataclass(frozen=True, slots=True)
class CheckModuleSpec:
    """Descriptor for a lazily loaded check module (pipeline or standalone signoff/forensic)."""

    check_id: str
    kind: str  # "pipeline" | "standalone"
    module_name: str
    entry_name: str
    description: str


_BUILTIN_PIPELINE_SPECS: tuple[CheckModuleSpec, ...] = (
    CheckModuleSpec(
        "checks.forensics",
        "pipeline",
        "rfauto_contract.checks.forensics",
        "ForensicsCheck",
        "Passivity, reciprocity, integrity, and inter-grid Hamiltonian checks.",
    ),
    CheckModuleSpec(
        "checks.causality",
        "pipeline",
        "rfauto_contract.checks.causality",
        "CausalityCheck",
        "Band-limited Triverio-FDR and LHP vector-fitting causality checks.",
    ),
    CheckModuleSpec(
        "checks.undersampling",
        "pipeline",
        "rfauto_contract.checks.undersampling",
        "UndersamplingCheck",
        "Nyquist, unwrapped phase step, and AAA undersampling checks.",
    ),
    CheckModuleSpec(
        "checks.mask_assertions",
        "pipeline",
        "rfauto_contract.checks.mask_assertions",
        "MaskAssertionsCheck",
        "Declarative frequency-band spec mask assertions via MetricRegistry.",
    ),
    CheckModuleSpec(
        "checks.corners",
        "pipeline",
        "rfauto_contract.checks.corners",
        "CornersCheck",
        "Multi-corner Cpk and Clopper-Pearson yield signoff checks.",
    ),
    CheckModuleSpec(
        "checks.arbitration",
        "pipeline",
        "rfauto_contract.checks.arbitration",
        "ArbitrationCheck",
        "Dual-solver IEEE 1597.1 FSV and delay-aligned arbitration checks.",
    ),
)

_BUILTIN_STANDALONE_SPECS: tuple[CheckModuleSpec, ...] = (
    CheckModuleSpec(
        "checks.tdr",
        "standalone",
        "rfauto_contract.checks.time_domain",
        "check_tdr_profile",
        "Batched all-port TDR impedance profile and mm discontinuity localization.",
    ),
    CheckModuleSpec(
        "checks.stability",
        "standalone",
        "rfauto_contract.bounds.stability_circles",
        "compute_stability_analysis",
        "2-port and 2K-port mixed-mode stability (K/B1/mu/circles/MAG/MSG).",
    ),
    CheckModuleSpec(
        "checks.fixture_forensics",
        "standalone",
        "rfauto_contract.checks.fixture_forensics",
        "check_fixture_2x_thru",
        "IEEE 370-inspired 2x-thru, 1x-reflect, 4N, TRL-kit, and 12-term checks.",
    ),
    CheckModuleSpec(
        "checks.filter_forensics",
        "standalone",
        "rfauto_contract.checks.filter_forensics",
        "audit_filter_network",
        "Read-only filter poles/zeros, Q_u, and T-10 gated Cameron N+2 forensics.",
    ),
    CheckModuleSpec(
        "checks.si_pi_channel",
        "standalone",
        "rfauto_contract.checks.si_pi_channel",
        "evaluate_si_pi_channel",
        "SI/PI transient eye, crosstalk, EQ, and simplified COM/ERL signoff.",
    ),
    CheckModuleSpec(
        "checks.pdn_signoff",
        "standalone",
        "rfauto_contract.checks.pdn_signoff",
        "evaluate_pdn_signoff",
        "PDN target impedance and anti-resonance peak signoff.",
    ),
    CheckModuleSpec(
        "checks.cam_signoff",
        "standalone",
        "rfauto_contract.checks.cam_signoff",
        "evaluate_cam_signoff",
        "Manufacturing, IPC-D-356A LVS, RF-DFM, and CAD/CAM equivalence signoff.",
    ),
    CheckModuleSpec(
        "checks.large_signal_forensics",
        "standalone",
        "rfauto_contract.checks.large_signal_forensics",
        "audit_large_signal_file",
        "Raw X-parameter (.xnp) and Load-Pull (.lp/.csv/.json) energy/SOA forensics.",
    ),
    CheckModuleSpec(
        "checks.array_scan",
        "standalone",
        "rfauto_contract.bounds.mimo_tarc_ecc",
        "compute_phased_array_active_scan",
        "Phased-array ARC, scan TARC, and scan-blindness checks.",
    ),
    CheckModuleSpec(
        "checks.ndf_stability",
        "standalone",
        "rfauto_contract.bounds.stability_circles",
        "compute_ndf_loop_stability",
        "Internal multi-stage loop stability via NDF / Cauchy winding.",
    ),
)


def _make_check_factory(module_name: str, class_name: str) -> Callable[[], CheckRule]:
    def _factory() -> CheckRule:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        return cast(CheckRule, cls())

    return _factory


def _coerce_check_rules(loaded: Any) -> list[CheckRule]:
    target = (
        loaded()
        if isinstance(loaded, type) or (callable(loaded) and not hasattr(loaded, "evaluate"))
        else loaded
    )
    if hasattr(target, "rule_id") and hasattr(target, "evaluate"):
        return [cast(CheckRule, target)]
    if isinstance(target, Iterable) and not isinstance(target, (str, bytes, dict)):
        out: list[CheckRule] = []
        for item in target:
            if hasattr(item, "rule_id") and hasattr(item, "evaluate"):
                inst = item() if isinstance(item, type) else item
                out.append(cast(CheckRule, inst))
            else:
                raise TypeError(f"Unsupported check plugin entry item: {item!r}")
        if not out:
            raise TypeError(f"Empty check plugin entry iterable: {loaded!r}")
        return out
    raise TypeError(f"Unsupported check plugin entry object: {loaded!r}")


class CheckRegistry:
    """Ordered, lazy, entry-point-backed registry of pipeline and standalone checks."""

    def __init__(self) -> None:
        self._rules: dict[str, CheckRule] = {}
        self._factories: dict[str, Callable[[], CheckRule]] = {}
        self._order: list[str] = []
        self._module_specs: dict[str, CheckModuleSpec] = {}
        self._builtin_ids: set[str] = set()
        self._seen_eps: set[tuple[str, str, str]] = set()
        self._plugin_descriptors: list[PluginDescriptor] = []

    def register(self, rule: CheckRule) -> None:
        """Register an instantiated pipeline CheckRule preserving canonical order."""
        rid = rule.rule_id
        self._rules[rid] = rule
        self._factories.pop(rid, None)
        if rid not in self._order:
            self._order.append(rid)

    def register_lazy(
        self, check_id: str, factory: Callable[[], CheckRule], *, builtin: bool = False
    ) -> None:
        """Register a lazy factory for a pipeline CheckRule preserving canonical order."""
        if check_id not in self._rules:
            self._factories[check_id] = factory
        if builtin:
            self._builtin_ids.add(check_id)
        if check_id not in self._order:
            self._order.append(check_id)

    def register_module_spec(self, spec: CheckModuleSpec, *, builtin: bool = False) -> None:
        """Register metadata for a pipeline or standalone check module."""
        self._module_specs[spec.check_id] = spec
        if builtin:
            self._builtin_ids.add(spec.check_id)

    def discover_entry_points(self, group: str = ENTRY_POINT_GROUP) -> list[str]:
        """Discover external CheckRule plugins via importlib.metadata.entry_points."""
        added: list[str] = []
        for ep in importlib.metadata.entry_points(group=group):
            ep_key = (group, ep.name, ep.value)
            if ep_key in self._seen_eps:
                continue
            self._seen_eps.add(ep_key)
            try:
                loaded = ep.load()
                rules = _coerce_check_rules(loaded)
                reg_ids: list[str] = []
                skipped_ids: list[str] = []
                for rule in rules:
                    rid = rule.rule_id
                    if rid in self._rules or rid in self._factories:
                        skipped_ids.append(rid)
                        continue
                    self.register(rule)
                    reg_ids.append(rid)
                    added.append(rid)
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

    def _resolve(self, check_id: str) -> CheckRule | None:
        if check_id in self._rules:
            return self._rules[check_id]
        factory = self._factories.get(check_id)
        if factory is None:
            return None
        rule = factory()
        self._rules[check_id] = rule
        self._factories.pop(check_id, None)
        return rule

    def get(self, check_id: str) -> CheckRule | None:
        """Resolve a pipeline CheckRule by ID (loads lazily on first access)."""
        return self._resolve(check_id)

    def get_module_spec(self, check_id: str) -> CheckModuleSpec | None:
        """Return CheckModuleSpec metadata for a pipeline or standalone check ID."""
        return self._module_specs.get(check_id)

    def resolve_entrypoint(self, check_id: str) -> Any:
        """Lazily import and return the entry class/function for any registered check module."""
        spec = self._module_specs.get(check_id)
        if spec is None:
            raise KeyError(f"Unknown check module id: {check_id!r}")
        mod = importlib.import_module(spec.module_name)
        return getattr(mod, spec.entry_name)

    def list_rules(self) -> list[CheckRule]:
        """Return all pipeline CheckRule instances in canonical evaluation order."""
        return [rule for rid in self._order if (rule := self._resolve(rid)) is not None]

    def list_check_ids(self, *, kind: str | None = None) -> list[str]:
        """Return registered check IDs (pipeline + standalone + external) without importing."""
        out: list[str] = []
        seen: set[str] = set()
        for cid in self._order:
            spec = self._module_specs.get(cid)
            k = spec.kind if spec is not None else "pipeline"
            if kind is None or k == kind:
                out.append(cid)
                seen.add(cid)
        for cid, spec in self._module_specs.items():
            if cid in seen:
                continue
            if kind is None or spec.kind == kind:
                out.append(cid)
                seen.add(cid)
        return out

    def list_catalog(self) -> list[dict[str, str]]:
        """Return JSON-serializable catalog entries for all registered checks."""
        items: list[dict[str, str]] = []
        for cid in self.list_check_ids():
            spec = self._module_specs.get(cid)
            if spec is not None:
                items.append(
                    {
                        "check_id": spec.check_id,
                        "kind": spec.kind,
                        "module": spec.module_name,
                        "entry": spec.entry_name,
                        "description": spec.description,
                    }
                )
            else:
                rule = self._rules.get(cid)
                items.append(
                    {
                        "check_id": cid,
                        "kind": "pipeline",
                        "module": type(rule).__module__ if rule is not None else "",
                        "entry": type(rule).__name__ if rule is not None else "",
                        "description": "External entry-point CheckRule plugin.",
                    }
                )
        return items


def create_default_check_registry(*, load_entry_points: bool = True) -> CheckRegistry:
    """Create the default check registry with 6 pipeline rules + 10 standalone check modules."""
    registry = CheckRegistry()
    for spec in _BUILTIN_PIPELINE_SPECS:
        registry.register_module_spec(spec, builtin=True)
        registry.register_lazy(
            spec.check_id, _make_check_factory(spec.module_name, spec.entry_name), builtin=True
        )
    for spec in _BUILTIN_STANDALONE_SPECS:
        registry.register_module_spec(spec, builtin=True)
    if load_entry_points:
        registry.discover_entry_points()
    return registry
