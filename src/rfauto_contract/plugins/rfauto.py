"""Zero-coupling rfauto SPI plugin bridge (pure structural duck typing, zero rfauto imports).

Entry points exported via pyproject.toml:
- rfauto.hooks           -> RfAutoContractHook      (on_event)
- rfauto.exporters       -> RfAutoContractExporter  (export)
- rfauto.candidate_gates -> RfAutoContractCandidateGate (name, check / __call__)

Also provides structural Operation (describe/execute) and Calculator (evaluate/meta) adapters.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds.registry import create_default_bound_registry
from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractReport, ContractSpec, NetworkData
from rfauto_contract.core.units import parse_bool
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.contract_loader import load_contract, load_contract_from_text
from rfauto_contract.io.touchstone import from_skrf_network, load_touchstone
from rfauto_contract.reporters import (
    JsonReporter,
    JUnitXmlReporter,
    MarkdownPRReporter,
    SarifReporter,
    SingleFileHtmlReporter,
)
from rfauto_contract.services.diagnosis import diagnose_network


def network_from_rfauto(obj: Any) -> tuple[NetworkData, np.ndarray | None]:
    """Extract (NetworkData, optional measured_mask) via duck typing with zero rfauto imports.

    Accepts:
    - NetworkData
    - Touchstone file path (str | Path)
    - skrf.Network (.f, .s, .z0)
    - rfauto.spi.models.SParamData (.freqs_hz, .s_matrix, .port_z, .source)
    - rfauto.spi.models.SolveReceipt (.s_params, .measured_mask, .engine_identity, .artifacts)
    """
    if isinstance(obj, NetworkData):
        return obj, None
    if isinstance(obj, (str, Path)):
        return load_touchstone(obj), None

    measured_mask: np.ndarray | None = None
    target = obj

    if hasattr(obj, "s_params"):
        raw_mask = getattr(obj, "measured_mask", None)
        if raw_mask is not None:
            measured_mask = np.asarray(raw_mask, dtype=bool)
        target = obj.s_params

    if hasattr(target, "freqs_hz") and hasattr(target, "s_matrix") and hasattr(target, "port_z"):
        freqs = np.asarray(target.freqs_hz, dtype=np.float64)
        s_mat = np.asarray(target.s_matrix, dtype=np.complex128)
        z0 = np.asarray(target.port_z, dtype=np.complex128)
        src = str(getattr(target, "source", "") or "rfauto:sparam")
        net = NetworkData(
            freq_hz=freqs,
            s=s_mat,
            z0=z0,
            name=src,
            source_path=None,
        )
        return net, measured_mask

    if hasattr(target, "f") and hasattr(target, "s") and hasattr(target, "z0"):
        return from_skrf_network(target), measured_mask

    if hasattr(obj, "freq_ghz") or isinstance(getattr(obj, "s_params", None), np.ndarray):
        raise TypeError(
            "Unsupported legacy network object (detected freq_ghz or ndarray s_params). "
            "Convert to SParamData(freqs_hz=..., s_matrix=..., port_z=...), SolveReceipt, "
            "NetworkData, skrf.Network, or a Touchstone .sNp file path; "
            f"got {type(obj).__name__}"
        )

    raise TypeError(
        "Unsupported network object: expected NetworkData, Path, skrf.Network, "
        f"SParamData, or SolveReceipt; got {type(obj).__name__}"
    )


def _extract_network_from_mapping(payload: Mapping[str, Any]) -> tuple[NetworkData | None, Any]:
    for key in ("receipt", "solve_receipt", "s_params", "network", "touchstone_path", "path"):
        val = payload.get(key)
        if val is not None:
            return network_from_rfauto(val)
    return None, None


def _extract_accuracy_cert_from_mapping(
    payload: Mapping[str, Any],
) -> Mapping[str, Any] | str | Path | None:
    """Extract optional zero-trust accuracy_certificate dict/path via duck typing."""

    def _coerce(val: Any) -> Mapping[str, Any] | str | Path | None:
        if isinstance(val, str):
            return val if val.strip() else None
        if isinstance(val, (Mapping, Path)):
            return val
        return None

    for key in ("accuracy_certificate", "accuracy_cert"):
        hit = _coerce(payload.get(key))
        if hit is not None:
            return hit

    for nest_key in ("convergence", "artifacts"):
        nest = payload.get(nest_key)
        if isinstance(nest, Mapping):
            for key in ("accuracy_certificate", "accuracy_cert"):
                hit = _coerce(nest.get(key))
                if hit is not None:
                    return hit

    for rec_key in ("receipt", "solve_receipt"):
        rec = payload.get(rec_key)
        if rec is None:
            continue
        for key in ("accuracy_certificate", "accuracy_cert"):
            hit = _coerce(getattr(rec, key, None))
            if hit is not None:
                return hit
        for nest_key in ("convergence", "artifacts"):
            nest = getattr(rec, nest_key, None)
            if isinstance(nest, Mapping):
                for key in ("accuracy_certificate", "accuracy_cert"):
                    hit = _coerce(nest.get(key))
                    if hit is not None:
                        return hit
    return None


def _run_contract_if_present(
    payload: Mapping[str, Any],
    *,
    nominal: NetworkData | None = None,
    bounds_only: bool = False,
    measured_mask: np.ndarray | None = None,
) -> ContractReport | None:
    runner = ContractRunner()
    accuracy_cert = _extract_accuracy_cert_from_mapping(payload)
    if payload.get("contract_yaml"):
        loaded = load_contract_from_text(
            str(payload["contract_yaml"]), source_name="rfauto_inline.yaml"
        )
        if nominal is not None or bounds_only:
            return runner.run_in_memory(
                loaded.spec,
                base_dir=loaded.base_dir,
                nominal=nominal,
                bounds_only=bounds_only,
                measured_mask=measured_mask,
                accuracy_cert=accuracy_cert,
            )
        return runner.run_loaded(
            loaded, bounds_only=bounds_only, accuracy_cert=accuracy_cert
        )
    if payload.get("contract_path"):
        loaded = load_contract(payload["contract_path"])
        if nominal is not None or bounds_only:
            return runner.run_in_memory(
                loaded.spec,
                base_dir=loaded.base_dir,
                nominal=nominal,
                bounds_only=bounds_only,
                measured_mask=measured_mask,
                accuracy_cert=accuracy_cert,
            )
        return runner.run_loaded(
            loaded, bounds_only=bounds_only, accuracy_cert=accuracy_cert
        )
    return None


def _extract_credibility_summary(
    rep: ContractReport, *, require_signoff: bool = True
) -> dict[str, Any]:
    cred = dict(rep.metadata.get("credibility_states") or {})
    eb_eval = rep.metadata.get("error_bar_certification")
    eb_status: str | None = (
        str(eb_eval.get("overall_status"))
        if isinstance(eb_eval, Mapping) and eb_eval.get("overall_status") is not None
        else (
            str(cred.get("error_bar_status"))
            if cred.get("error_bar_status") is not None
            else None
        )
    )
    ev_complete = cred.get("evidence_complete")
    signoff_eligible = cred.get("signoff_eligible")
    eb_ok = (eb_status == "CERTIFIED_PASS") if eb_status is not None else True
    signoff_ok = (signoff_eligible is not False) if require_signoff else True
    passed = bool(
        rep.exit_code == 0
        and rep.forensics_clean
        and rep.overall_status != CheckStatus.OUT_OF_SCOPE
        and ev_complete is not False
        and signoff_ok
        and eb_ok
    )
    return {
        "credibility_states": cred,
        "signoff_eligible": signoff_eligible,
        "evidence_complete": ev_complete,
        "error_bar_status": eb_status,
        "error_bar_certification": eb_eval if isinstance(eb_eval, Mapping) else None,
        "passed": passed,
        "blocked": not passed,
    }


class RfAutoContractHook:
    """rfauto.hooks plugin (HookPlugin protocol: on_event(event, payload))."""

    name: str = "contract"

    def on_event(self, event: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Handle rfauto lifecycle events without ever crashing unknown hooks."""
        ev = str(event)
        if ev in ("pre_solve", "spec_preflight"):
            rep = _run_contract_if_present(payload, bounds_only=True)
            if rep is None:
                return {"event": ev, "ok": True, "skipped": True, "reason": "no_contract"}
            return {
                "event": ev,
                "ok": rep.exit_code == 0,
                "passed": bool(rep.exit_code == 0),
                "verdict": rep.overall_status.value,
                "exit_code": rep.exit_code,
                "overall_status": rep.overall_status.value,
                "worst_spec_margin": rep.worst_spec_margin,
                "report": rep.model_dump(mode="json"),
            }

        if ev in ("post_solve", "touchstone_exported"):
            net, mask = _extract_network_from_mapping(payload)
            rep = _run_contract_if_present(
                payload, nominal=net, bounds_only=False, measured_mask=mask
            )
            has_contract = bool(payload.get("contract_yaml") or payload.get("contract_path"))
            if rep is None:
                if net is None:
                    return {"event": ev, "ok": True, "skipped": True, "reason": "no_sparam"}
                origin = str(payload.get("artifact_origin") or "em_simulation")
                rep = diagnose_network(net, origin=origin, measured_mask=mask)
            csum = _extract_credibility_summary(rep, require_signoff=has_contract)
            passed_post = bool(csum["passed"])
            return {
                "event": ev,
                "ok": passed_post,
                "passed": passed_post,
                "blocked": bool(csum["blocked"]),
                "verdict": rep.overall_status.value,
                "exit_code": rep.exit_code,
                "overall_status": rep.overall_status.value,
                "forensics_clean": rep.forensics_clean,
                "credibility_states": csum["credibility_states"],
                "signoff_eligible": csum["signoff_eligible"],
                "evidence_complete": csum["evidence_complete"],
                "error_bar_status": csum["error_bar_status"],
                "error_bar_certification": csum["error_bar_certification"],
                "worst_spec_margin": rep.worst_spec_margin,
                "rlvr_reward": (
                    rep.rlvr_reward.model_dump(mode="json")
                    if rep.rlvr_reward is not None
                    else None
                ),
                "rlvr_total_reward": (
                    float(rep.rlvr_reward.total_reward) if rep.rlvr_reward is not None else None
                ),
                "root_causes": rep.metadata.get("root_causes", []),
                "report": rep.model_dump(mode="json"),
            }

        if ev in ("arbitrate", "cross_solver"):
            p_raw = payload.get("primary")
            s_raw = payload.get("secondary")
            if p_raw is None or s_raw is None:
                return {"event": ev, "ok": True, "skipped": True, "reason": "missing_pair"}
            p_net, _ = network_from_rfauto(p_raw)
            s_net, _ = network_from_rfauto(s_raw)
            res = arbitrate_solvers(p_net, s_net)
            return {
                "event": ev,
                "ok": res.status != CheckStatus.FAIL,
                "status": res.status.value,
                "result": res.model_dump(mode="json"),
            }

        return {"event": ev, "ok": True, "skipped": True}


class RfAutoContractExporter:
    """rfauto.exporters plugin (ExporterPlugin protocol: export(payload, target, **kwargs))."""

    name: str = "contract-report"

    def export(self, payload: Any, target: Any, **kwargs: Any) -> dict[str, Any]:
        """Render a ContractReport or network object into HTML/JSON/Markdown/SARIF/JUnit."""
        fmt = str(kwargs.get("format", "html")).lower()
        origin = str(kwargs.get("artifact_origin", "em_simulation"))
        nominal: NetworkData | None = None

        if isinstance(payload, ContractReport):
            report = payload
        else:
            nominal, mask = network_from_rfauto(payload)
            report = diagnose_network(nominal, origin=origin, measured_mask=mask)

        if fmt == "html":
            rendered = SingleFileHtmlReporter().render(report, nominal=nominal)
        elif fmt == "json":
            rendered = JsonReporter().render(report)
        elif fmt in ("markdown", "md"):
            rendered = MarkdownPRReporter().render(report)
        elif fmt == "sarif":
            rendered = SarifReporter().render(report)
        elif fmt == "junit":
            rendered = JUnitXmlReporter().render(report)
        else:
            raise ValueError(f"Unsupported export format: {fmt!r}")

        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        return {
            "format": fmt,
            "target": str(out_path),
            "overall_status": report.overall_status.value,
            "exit_code": report.exit_code,
        }


class RfAutoContractCandidateGate:
    """rfauto.candidate_gates plugin (name + check(candidate) -> dict[str, bool])."""

    name: str = "rfauto_contract"

    def check(self, candidate: Mapping[str, Any]) -> dict[str, bool]:
        """Evaluate candidate physics and optional contract rules; strictly bool values."""
        net, mask = _extract_network_from_mapping(candidate)
        has_contract = bool(candidate.get("contract_yaml") or candidate.get("contract_path"))
        if net is None and not has_contract:
            return {"rfauto_contract_applicable": True}

        if has_contract:
            is_bounds_only = net is None
            rep = _run_contract_if_present(
                candidate, nominal=net, bounds_only=is_bounds_only, measured_mask=mask
            )
            assert rep is not None
            csum = _extract_credibility_summary(rep, require_signoff=not is_bounds_only)
            return {
                "rfauto_contract_pass": bool(csum["passed"]),
                "rfauto_contract_forensics_clean": bool(rep.forensics_clean),
            }

        assert net is not None
        origin = str(candidate.get("artifact_origin") or "em_simulation")
        diag = diagnose_network(net, origin=origin, measured_mask=mask)
        by_id = {r.rule_id: r.status for r in diag.results}
        return {
            "rfauto_contract_integrity": bool(
                by_id.get("checks.forensics.integrity") != CheckStatus.FAIL
            ),
            "rfauto_contract_passivity": bool(
                by_id.get("checks.forensics.passivity") != CheckStatus.FAIL
            ),
            "rfauto_contract_causality": bool(
                by_id.get("checks.causality") != CheckStatus.FAIL
            ),
            "rfauto_contract_undersampling": bool(
                by_id.get("checks.undersampling") != CheckStatus.FAIL
            ),
        }

    __call__ = check


class RfAutoContractOperation:
    """Structural rfauto.spi.protocols.Operation adapter (describe/execute)."""

    def describe(self) -> dict[str, Any]:
        return {
            "name": "rfauto_contract.verify",
            "side_effect": "read",
            "description": "Verify S-parameter artifacts and physical RF bounds contracts.",
            "inputs": ["contract_path", "contract_yaml", "touchstone_path", "bounds_only"],
            "outputs": ["overall_status", "exit_code", "forensics_clean", "rlvr_reward", "report"],
        }

    def execute(self, **kwargs: Any) -> dict[str, Any]:
        net, mask = _extract_network_from_mapping(kwargs)
        bounds_only = parse_bool(kwargs.get("bounds_only", False), default=False)
        rep = _run_contract_if_present(
            kwargs, nominal=net, bounds_only=bounds_only, measured_mask=mask
        )
        has_contract = bool(kwargs.get("contract_yaml") or kwargs.get("contract_path"))
        if rep is None:
            if net is None:
                raise ValueError("Provide 'contract_path', 'contract_yaml', or a network.")
            origin = str(kwargs.get("artifact_origin") or "em_simulation")
            rep = diagnose_network(net, origin=origin, measured_mask=mask)
        csum = _extract_credibility_summary(
            rep, require_signoff=(has_contract and not bounds_only)
        )
        return {
            "ok": bool(csum["passed"]),
            "passed": bool(csum["passed"]),
            "blocked": bool(csum["blocked"]),
            "overall_status": rep.overall_status.value,
            "exit_code": rep.exit_code,
            "forensics_clean": rep.forensics_clean,
            "credibility_states": csum["credibility_states"],
            "signoff_eligible": csum["signoff_eligible"],
            "evidence_complete": csum["evidence_complete"],
            "error_bar_status": csum["error_bar_status"],
            "error_bar_certification": csum["error_bar_certification"],
            "worst_spec_margin": rep.worst_spec_margin,
            "rlvr_reward": (
                rep.rlvr_reward.model_dump(mode="json") if rep.rlvr_reward is not None else None
            ),
            "rlvr_total_reward": (
                float(rep.rlvr_reward.total_reward) if rep.rlvr_reward is not None else None
            ),
            "report": rep.model_dump(mode="json"),
        }


class RfAutoBoundCalculator:
    """Structural rfauto.spi.protocols.Calculator adapter (evaluate/meta)."""

    def __init__(self, rule_key: str) -> None:
        self.rule_key = rule_key

    def meta(self) -> dict[str, Any]:
        reg = create_default_bound_registry()
        rule = reg.get(self.rule_key)
        if rule is None:
            raise KeyError(f"Unknown RF-Bounds rule: {self.rule_key!r}")
        return {
            "name": f"rfauto_contract.{self.rule_key}",
            "description": getattr(rule, "provenance", ""),
            "group": "rfauto_contract.bounds",
            "params": {},
            "required": [],
        }

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        device = dict(
            kwargs.pop("device", None) or {"passive": True, "reciprocal": True, "num_ports": 2}
        )
        spec = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": f"Calc: {self.rule_key}",
                "device": device,
                "bounds": {self.rule_key: dict(kwargs)},
            }
        )
        rep = ContractRunner().run_in_memory(spec, bounds_only=True)
        return rep.model_dump(mode="json")


# Pre-instantiated stateless singletons for direct importlib.metadata entry_points loading.
# rfauto.core.spi_plugins stores ep.load() directly without calling obj().
rfauto_contract_hook = RfAutoContractHook()
rfauto_contract_exporter = RfAutoContractExporter()
rfauto_contract_gate = RfAutoContractCandidateGate()
