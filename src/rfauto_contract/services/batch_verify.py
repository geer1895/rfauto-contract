"""Stateless low-latency batch verifier API for benchmarks and RL evaluators.

Zero disk caching, zero source-file mutation, zero LLM dependencies.
Accepts in-memory NetworkData objects, skrf.Network instances, Touchstone paths,
or plain dicts containing ``freq_hz``, ``s``, and optional ``z0``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds.stability_circles import compute_stability_analysis
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.contract_loader import load_contract
from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.services.diagnosis import diagnose_network


def _coerce_network(item: Any) -> NetworkData:
    if isinstance(item, NetworkData):
        return item
    if isinstance(item, (str, Path)):
        return load_touchstone(item)
    if isinstance(item, dict):
        freq_hz = np.asarray(item["freq_hz"], dtype=np.float64)
        s = np.asarray(item["s"], dtype=np.complex128)
        n_ports = int(s.shape[1])
        z0 = (
            np.asarray(item["z0"], dtype=np.complex128)
            if "z0" in item and item["z0"] is not None
            else np.full(n_ports, 50.0 + 0j, dtype=np.complex128)
        )
        return NetworkData(
            freq_hz=freq_hz,
            s=s,
            z0=z0,
            name=str(item.get("name") or "network"),
        )
    # Optional duck-typed skrf.Network support without top-level import.
    if hasattr(item, "f") and hasattr(item, "s") and hasattr(item, "z0"):
        from rfauto_contract.io.touchstone import from_skrf_network

        return from_skrf_network(item)
    raise TypeError(f"Unsupported network item type: {type(item).__name__}")


def verify_single_network(
    item: Any,
    *,
    contract: ContractSpec | str | Path | None = None,
    origin: str = "em_simulation",
    include_stability: bool = False,
    eps_eff: float | None = None,
    runner: ContractRunner | None = None,
) -> dict[str, Any]:
    """Verify a single network statelessly and return a deterministic JSON-safe verdict."""
    t0 = time.perf_counter()
    try:
        net = _coerce_network(item)
        if contract is None:
            rep = diagnose_network(
                net,
                origin=origin,
                eps_eff=eps_eff,
                include_stability=include_stability,
            )
        else:
            spec = contract if isinstance(contract, ContractSpec) else load_contract(contract).spec
            active_runner = runner or ContractRunner()
            rep = active_runner.run_in_memory(spec, nominal=net)
            if eps_eff is not None and net.is_finite:
                from rfauto_contract.checks.time_domain import check_tdr_profile

                tdr_res = check_tdr_profile(net, eps_eff=eps_eff)
                rep.results = [r for r in rep.results if r.rule_id != "checks.tdr"] + [tdr_res]
            if include_stability and net.is_finite:
                rep.metadata["stability_analysis"] = compute_stability_analysis(net)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "name": str(item) if isinstance(item, (str, Path)) else "network",
            "ok": False,
            "status": CheckStatus.ERROR.value,
            "exit_code": 3,
            "reason_code": "INPUT_LOAD_ERROR",
            "error": str(exc),
            "elapsed_ms": round(elapsed_ms, 3),
        }

    by_id = {r.rule_id: r for r in rep.results}
    r_pas = by_id.get("checks.forensics.passivity")
    r_rec = by_id.get("checks.forensics.reciprocity")
    r_cau = by_id.get("checks.causality")
    r_us = by_id.get("checks.undersampling")
    r_tdr = by_id.get("checks.tdr")

    rc_list = [str(c.get("code")) for c in (rep.metadata.get("root_causes") or [])]
    reason_code: str | None = None
    if rep.overall_status == CheckStatus.OUT_OF_SCOPE:
        for res_item in rep.results:
            if res_item.status == CheckStatus.OUT_OF_SCOPE:
                det = res_item.details or {}
                cand = det.get("reason_code") or det.get("evidence_missing")
                if cand:
                    reason_code = str(cand)
                    break
        if reason_code is None:
            reason_code = rc_list[0] if rc_list else "OUT_OF_SCOPE"
    elif rep.overall_status == CheckStatus.FAIL and rc_list:
        reason_code = rc_list[0]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out: dict[str, Any] = {
        "name": net.name or (net.source_path.name if net.source_path else "network"),
        "n_ports": net.n_ports,
        "n_freqs": net.n_freqs,
        "ok": (
            rep.exit_code == 0
            and rep.overall_status not in (CheckStatus.FAIL, CheckStatus.OUT_OF_SCOPE)
            and bool(rep.forensics_clean)
        ),
        "status": rep.overall_status.value,
        "exit_code": int(rep.exit_code),
        "reason_code": reason_code,
        "forensics_clean": bool(rep.forensics_clean),
        "detected_active": bool(rep.metadata.get("detected_active", False)),
        "passivity_sigma_max": r_pas.measured if r_pas is not None else None,
        "reciprocity_max_err": r_rec.measured if r_rec is not None else None,
        "causality_status": r_cau.status.value if r_cau is not None else None,
        "undersampling_status": r_us.status.value if r_us is not None else None,
        "worst_spec_margin": rep.worst_spec_margin,
        "root_causes": rc_list,
        "elapsed_ms": round(elapsed_ms, 3),
    }
    if r_tdr is not None and isinstance(r_tdr.details.get("fault_localization"), dict):
        out["tdr_localization"] = r_tdr.details["fault_localization"]
    if include_stability and isinstance(rep.metadata.get("stability_analysis"), dict):
        stab = rep.metadata["stability_analysis"]
        out["stability"] = {
            k: v for k, v in stab.items() if k != "series"
        }
    json.dumps(out, allow_nan=False)
    return out


def verify_network_batch(
    networks: Sequence[Any],
    *,
    contract: ContractSpec | str | Path | None = None,
    origin: str = "em_simulation",
    include_stability: bool = False,
    eps_eff: float | None = None,
    max_workers: int = 1,
) -> list[dict[str, Any]]:
    """Statelessly verify a batch of networks in order with zero disk mutation."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
    if not networks:
        return []
    resolved_spec = (
        contract
        if (contract is None or isinstance(contract, ContractSpec))
        else load_contract(contract).spec
    )
    shared_runner = ContractRunner() if resolved_spec is not None else None
    if max_workers == 1 or len(networks) == 1:
        return [
            verify_single_network(
                item,
                contract=resolved_spec,
                origin=origin,
                include_stability=include_stability,
                eps_eff=eps_eff,
                runner=shared_runner,
            )
            for item in networks
        ]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(
                verify_single_network,
                item,
                contract=resolved_spec,
                origin=origin,
                include_stability=include_stability,
                eps_eff=eps_eff,
                runner=shared_runner,
            )
            for item in networks
        ]
        return [f.result() for f in futs]
