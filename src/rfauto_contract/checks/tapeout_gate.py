"""Pre-tapeout final signoff gate rule engine issuing tamper-evident tapeout_certificate.json."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rfauto_contract.checks.merkle_lineage import (
    audit_merkle_lineage_chain,
    compute_rfpack_merkle_root,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.io.rfpack import load_rfpack

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

TAPEOUT_PILLARS: tuple[str, ...] = (
    "physics_bounds_b1_b62",
    "uncertainty_gum_mc",
    "pdn_signoff",
    "multiphysics_thermo_ruze",
    "multipactor_margin",
    "fab_drc_ipc2581_gerber",
    "tamper_lock",
    "merkle_lineage",
)


def compute_tapeout_certificate_sha256(cert: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a tapeout certificate excluding ``certificate_sha256``."""
    body = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _res_exit(res: CheckResult) -> int:
    if res.tier == VerdictTier.HARD_VIOLATION and res.status == CheckStatus.FAIL:
        return 2
    if res.status == CheckStatus.FAIL:
        return 1
    return 0


def _pillar(
    status: str,
    exit_code: int,
    message: str,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "exit_code": exit_code,
        "message": message,
        "details": dict(details) if details is not None else {},
    }


def _evaluate_fab_drc(
    drc: Mapping[str, Any] | None,
    *,
    min_trace_um_lim: float,
    min_space_um_lim: float,
    min_annular_ring_um_lim: float,
) -> dict[str, Any]:
    if drc is None:
        return _pillar("OUT_OF_SCOPE", 0, "No fab_drc (IPC-2581 / Gerber X3) payload provided.")

    raw_st = str(drc.get("status") or "").strip().upper()
    if raw_st == "HARD_VIOLATION":
        return _pillar("HARD_VIOLATION", 2, "fab_drc reported HARD_VIOLATION.", drc)

    numeric_checks: list[tuple[str, float]] = [
        ("min_trace_um", min_trace_um_lim),
        ("min_space_um", min_space_um_lim),
        ("annular_ring_um", min_annular_ring_um_lim),
    ]
    failures: list[str] = []
    for key, lim in numeric_checks:
        if key not in drc or drc[key] is None:
            continue
        raw = drc[key]
        if isinstance(raw, bool):
            return _pillar("HARD_VIOLATION", 2, f"fab_drc.{key} must be numeric, got bool.", drc)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return _pillar("HARD_VIOLATION", 2, f"fab_drc.{key} is non-numeric: {raw!r}.", drc)
        if not math.isfinite(val) or val < 0.0:
            return _pillar(
                "HARD_VIOLATION", 2, f"fab_drc.{key}={val!r} is negative or non-finite.", drc
            )
        if val < lim:
            failures.append(f"{key}={val:g} um < {lim:g} um")

    ov = drc.get("overhang_violations")
    if ov is not None:
        if isinstance(ov, bool):
            return _pillar("HARD_VIOLATION", 2, "fab_drc.overhang_violations cannot be bool.", drc)
        try:
            ov_i = int(ov)
        except (TypeError, ValueError):
            return _pillar("HARD_VIOLATION", 2, f"Invalid overhang_violations: {ov!r}.", drc)
        if ov_i < 0:
            return _pillar("HARD_VIOLATION", 2, "overhang_violations cannot be negative.", drc)
        if ov_i > 0:
            failures.append(f"overhang_violations={ov_i} > 0")

    if raw_st == "FAIL" or failures:
        detail = "; ".join(failures) if failures else "status=FAIL"
        return _pillar("FAIL", 1, f"fab_drc failed: {detail}.", drc)
    return _pillar("PASS", 0, "fab_drc (IPC-2581 / Gerber X3 / overhang) PASS.", drc)


def evaluate_tapeout_signoff_gate(
    rfpack_path: str | Path,
    *,
    topology: str = "generic",
    certificate_id: str | None = None,
    contract: ContractSpec | str | Path | None = None,
    lineage_paths: Sequence[str | Path] | None = None,
    lock_sha256: str | None = None,
    expected_lock_sha256: str | None = None,
    require_lock: bool = True,
    fab_drc: Mapping[str, Any] | None = None,
    min_trace_um: float = 50.0,
    min_space_um: float = 50.0,
    min_annular_ring_um: float = 25.0,
    uncertainty_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 8 pre-tapeout pillars and issue a tamper-evident ``tapeout_certificate``."""
    from rfauto_contract.engine.runner import ContractRunner

    src = Path(rfpack_path)
    if not src.is_file():
        raise FileNotFoundError(f"RFPack bundle not found: {src}")

    bundle_sha256 = hashlib.sha256(src.read_bytes()).hexdigest()
    loaded = load_rfpack(src)
    payloads: dict[str, Any] = loaded["payloads"]
    merkle_info = compute_rfpack_merkle_root(src)
    merkle_root = str(merkle_info["merkle_root"]).lower()

    # Run bundle verification without self-checking an existing tapeout_certificate
    report = ContractRunner().run_rfpack(
        src,
        contract=contract,
        verify_tapeout_cert=False,
    )
    by_rule: dict[str, CheckResult] = {r.rule_id: r for r in report.results}

    # Pillar 1: physics_bounds_b1_b62 (core forensics, bounds, si_pi, xparam, quantum, formal_proof)
    p1_excluded = {
        "rfpack.pdn_signoff",
        "checks.pdn.signoff",
        "rfpack.multiphysics_stress",
        "rfpack.multipactor_margin",
        "rfpack.merkle_lineage",
        "rfpack.tapeout_certificate",
    }
    p1_results = [r for r in report.results if r.rule_id not in p1_excluded]
    p1_hard = [r.rule_id for r in p1_results if _res_exit(r) == 2]
    p1_fail = [r.rule_id for r in p1_results if _res_exit(r) == 1]
    if p1_hard:
        p1 = _pillar(
            "HARD_VIOLATION",
            2,
            f"Hard violation(s) in physics/forensics: {', '.join(p1_hard)}.",
            {"hard_rules": p1_hard, "failed_rules": p1_fail},
        )
    elif p1_fail:
        p1 = _pillar(
            "FAIL",
            1,
            f"Failed physics/spec check(s): {', '.join(p1_fail)}.",
            {"failed_rules": p1_fail},
        )
    else:
        p1 = _pillar(
            "PASS",
            0,
            f"All {len(p1_results)} physics/forensics checks passed or abstained honestly.",
            {"checked_count": len(p1_results)},
        )

    # Pillar 2: uncertainty_gum_mc
    unc_blk = (
        uncertainty_result
        if uncertainty_result is not None
        else payloads.get("uncertainty_gum_mc")
    )
    if isinstance(unc_blk, Mapping):
        u_st = str(unc_blk.get("status") or "PASS").strip().upper()
        u_ec = 2 if u_st == "HARD_VIOLATION" else (1 if u_st == "FAIL" else 0)
        p2 = _pillar(u_st, u_ec, f"uncertainty_gum_mc status={u_st}.", unc_blk)
    elif isinstance(payloads.get("corner_manifest"), Mapping):
        cm = payloads["corner_manifest"]
        cm_st = str(cm.get("status") or "PASS").strip().upper()
        cm_ec = 2 if cm_st == "HARD_VIOLATION" else (1 if cm_st == "FAIL" else 0)
        p2 = _pillar(cm_st, cm_ec, f"corner_manifest status={cm_st}.", cm)
    else:
        p2 = _pillar("OUT_OF_SCOPE", 0, "No uncertainty_gum_mc or corner_manifest payload.")

    # Pillar 3: pdn_signoff
    pdn_r = by_rule.get("rfpack.pdn_signoff") or by_rule.get("checks.pdn.signoff")
    if pdn_r is not None:
        ec = _res_exit(pdn_r)
        st = "HARD_VIOLATION" if ec == 2 else pdn_r.status.value
        p3 = _pillar(st, ec, pdn_r.message, pdn_r.details)
    else:
        p3 = _pillar("OUT_OF_SCOPE", 0, "No pdn_signoff payload present.")

    # Pillar 4: multiphysics_thermo_ruze
    ms_r = by_rule.get("rfpack.multiphysics_stress")
    if ms_r is not None:
        ec = _res_exit(ms_r)
        st = "HARD_VIOLATION" if ec == 2 else ms_r.status.value
        p4 = _pillar(st, ec, ms_r.message, ms_r.details)
    else:
        p4 = _pillar("OUT_OF_SCOPE", 0, "No multiphysics_stress payload present.")

    # Pillar 5: multipactor_margin
    mp_r = by_rule.get("rfpack.multipactor_margin")
    if mp_r is not None:
        ec = _res_exit(mp_r)
        st = "HARD_VIOLATION" if ec == 2 else mp_r.status.value
        p5 = _pillar(st, ec, mp_r.message, mp_r.details)
    else:
        p5 = _pillar("OUT_OF_SCOPE", 0, "No multipactor_margin payload present.")

    # Pillar 6: fab_drc_ipc2581_gerber
    raw_drc = fab_drc if fab_drc is not None else payloads.get("fab_drc")
    p6 = _evaluate_fab_drc(
        raw_drc if isinstance(raw_drc, Mapping) else None,
        min_trace_um_lim=min_trace_um,
        min_space_um_lim=min_space_um,
        min_annular_ring_um_lim=min_annular_ring_um,
    )

    # Pillar 7: tamper_lock
    eff_lock = (lock_sha256 or "").strip().lower()
    exp_lock = (expected_lock_sha256 or "").strip().lower()
    if not loaded["sha256_verified"]:
        p7 = _pillar("HARD_VIOLATION", 2, "Bundle Touchstone SHA-256 verification failed.")
    elif require_lock and not eff_lock:
        p7 = _pillar("HARD_VIOLATION", 2, "Missing required tamper lock_sha256.")
    elif eff_lock and not _HEX64_RE.match(eff_lock):
        p7 = _pillar("HARD_VIOLATION", 2, f"Malformed lock_sha256: {eff_lock!r}.")
    elif eff_lock and exp_lock and eff_lock != exp_lock:
        p7 = _pillar(
            "HARD_VIOLATION",
            2,
            f"lock_sha256 mismatch ({eff_lock[:12]}... != expected {exp_lock[:12]}...).",
        )
    elif eff_lock:
        p7 = _pillar(
            "PASS",
            0,
            "Tamper lock_sha256 and bundle SHA-256 verified.",
            {"lock_sha256": eff_lock, "bundle_sha256_verified": True},
        )
    else:
        p7 = _pillar(
            "OUT_OF_SCOPE",
            0,
            "Tamper lock not required (require_lock=False); bundle SHA-256 verified.",
            {"bundle_sha256_verified": True},
        )

    # Pillar 8: merkle_lineage
    if lineage_paths or isinstance(payloads.get("merkle_lineage"), Mapping):
        chain = [*(lineage_paths or ()), src]
        lineage_audit = audit_merkle_lineage_chain(chain)
        l_ec = int(lineage_audit["exit_code"])
        p8 = _pillar(
            str(lineage_audit["status"]),
            l_ec,
            str(lineage_audit["message"]),
            {
                "chain_length": lineage_audit["chain_length"],
                "dag_valid": lineage_audit["dag_valid"],
                "violations": lineage_audit["violations"],
            },
        )
    else:
        p8 = _pillar("OUT_OF_SCOPE", 0, "No merkle_lineage payload or parent chain provided.")

    pillars: dict[str, dict[str, Any]] = {
        "physics_bounds_b1_b62": p1,
        "uncertainty_gum_mc": p2,
        "pdn_signoff": p3,
        "multiphysics_thermo_ruze": p4,
        "multipactor_margin": p5,
        "fab_drc_ipc2581_gerber": p6,
        "tamper_lock": p7,
        "merkle_lineage": p8,
    }
    hard_pillars = [k for k in TAPEOUT_PILLARS if int(pillars[k]["exit_code"]) == 2]
    fail_pillars = [k for k in TAPEOUT_PILLARS if int(pillars[k]["exit_code"]) == 1]

    overall_exit = 2 if hard_pillars else (1 if fail_pillars else 0)
    verdict = (
        "HARD_BLOCKED"
        if overall_exit == 2
        else ("REJECTED" if overall_exit == 1 else "APPROVED")
    )
    status = "HARD_VIOLATION" if overall_exit == 2 else ("FAIL" if overall_exit == 1 else "PASS")

    cert_id = certificate_id or f"TO-{bundle_sha256[:12].upper()}"
    cert: dict[str, Any] = {
        "schema_version": "1.0",
        "certificate_id": cert_id,
        "topology": str(topology),
        "verdict": verdict,
        "exit_code": overall_exit,
        "status": status,
        "all_checks_signed": overall_exit == 0,
        "pillars": pillars,
        "failed_pillars": fail_pillars,
        "hard_violation_pillars": hard_pillars,
        "bundle_sha256": bundle_sha256,
        "merkle_root": merkle_root,
        "lock_sha256": eff_lock or None,
        "lock_verified": p7["exit_code"] == 0 and p7["status"] == "PASS",
        "merkle_verified": p8["exit_code"] == 0 and p8["status"] == "PASS",
        "passivity_enforced_silently": False,
        "derived": True,
    }
    cert["certificate_sha256"] = compute_tapeout_certificate_sha256(cert)
    json.dumps(cert, allow_nan=False)
    return cert


def verify_tapeout_certificate_payload(
    payload: Mapping[str, Any],
    *,
    other_hard_violation: bool = False,
    other_failed: bool = False,
) -> CheckResult:
    """Validate an embedded ``tapeout_certificate.json`` against tampering and forgery."""
    rule_id = "rfpack.tapeout_certificate"
    details = dict(payload)

    def _hard(msg: str) -> CheckResult:
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=1.0,
            limit=0.0,
            margin=-1.0,
            units="violations",
            provenance="RFPack v3 tapeout_certificate integrity & anti-forgery gate.",
            message=f"HARD_VIOLATION: {msg}",
            remediation_hint="Re-run `rfauto-contract tapeout-signoff`; never forge approvals.",
            details=details,
        )

    if payload.get("passivity_enforced_silently") is True:
        return _hard("certificate reports passivity_enforced_silently=True.")

    # 1. Verify tamper-evident SHA-256 digest when present
    raw_sha = payload.get("certificate_sha256")
    if raw_sha is not None:
        if not isinstance(raw_sha, str) or not _HEX64_RE.match(raw_sha.strip().lower()):
            return _hard(f"malformed certificate_sha256: {raw_sha!r}.")
        recomputed = compute_tapeout_certificate_sha256(payload)
        if raw_sha.strip().lower() != recomputed:
            return _hard(
                f"certificate_sha256 mismatch ({raw_sha[:12]}... != {recomputed[:12]}...)."
            )

    verdict = str(payload.get("verdict") or "").strip().upper()
    raw_status = str(payload.get("status") or "").strip().upper()
    raw_exit = payload.get("exit_code")
    all_signed = payload.get("all_checks_signed")
    hard_list = [str(x) for x in (payload.get("hard_violation_pillars") or [])]
    fail_list = [str(x) for x in (payload.get("failed_pillars") or [])]

    # Inspect individual pillar dicts to prevent forged top-level summaries.
    pillars_raw = payload.get("pillars")
    if pillars_raw is not None:
        if not isinstance(pillars_raw, Mapping):
            return _hard("malformed pillars field: expected mapping.")
        for p_name, p_val in pillars_raw.items():
            if not isinstance(p_val, Mapping):
                continue
            p_st = str(p_val.get("status") or "").strip().upper()
            p_verdict = str(p_val.get("verdict") or "").strip().upper()
            p_ec = p_val.get("exit_code")
            is_hard_p = (
                p_ec == 2
                or p_st == "HARD_VIOLATION"
                or p_verdict == "HARD_BLOCKED"
            )
            is_fail_p = p_ec == 1 or p_st == "FAIL" or p_verdict == "REJECTED"
            if is_hard_p and str(p_name) not in hard_list:
                hard_list.append(str(p_name))
            elif is_fail_p and str(p_name) not in fail_list:
                fail_list.append(str(p_name))

    claims_approved = (all_signed is True) or (verdict == "APPROVED")
    if claims_approved and (
        raw_exit in (1, 2)
        or raw_status in ("FAIL", "HARD_VIOLATION")
        or bool(hard_list)
        or bool(fail_list)
        or other_hard_violation
        or other_failed
    ):
        return _hard(
            "forged or inconsistent approval: all_checks_signed=True/APPROVED "
            "conflicts with failed or HARD_VIOLATION pillar(s)."
        )

    if verdict == "HARD_BLOCKED" or raw_status == "HARD_VIOLATION" or raw_exit == 2 or hard_list:
        return _hard(
            f"tapeout_certificate blocked (verdict={verdict or raw_status}, "
            f"hard_violation_pillars={hard_list})."
        )

    if (
        verdict == "REJECTED"
        or raw_status == "FAIL"
        or raw_exit == 1
        or fail_list
        or all_signed is False
    ):
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            provenance="RFPack v3 tapeout_certificate gate.",
            message=(
                f"tapeout_certificate REJECTED (status={raw_status or verdict}, "
                f"failed_pillars={fail_list})."
            ),
            remediation_hint="Resolve failed signoff pillars and re-issue certificate.",
            details=details,
        )

    return CheckResult(
        rule_id=rule_id,
        category="rfpack",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        provenance="RFPack v3 tapeout_certificate integrity & anti-forgery gate.",
        message=(
            f"tapeout_certificate PASS (id={payload.get('certificate_id', 'N/A')}, "
            f"verdict={verdict or 'PASS'})."
        ),
        details=details,
    )
