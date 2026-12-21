"""Calibrated 6-control referee self-test suite (positive & adversarial negative controls)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds.network_axioms import LosslessReciprocal3PortRule
from rfauto_contract.checks.causality import check_causality
from rfauto_contract.checks.forensics import check_passivity, check_reciprocity
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, NetworkData


def run_referee_self_test() -> dict[str, Any]:
    """Run 6 calibrated controls verifying the judge catches real physical violations."""
    freqs = np.linspace(1e9, 5e9, 21)
    z0 = np.array([50.0, 50.0], dtype=np.complex128)
    controls: list[dict[str, Any]] = []

    # 1. Poison non-passive gain MUST FAIL
    s_gain = np.zeros((21, 2, 2), dtype=np.complex128)
    s_gain[:, 1, 0] = 1.15
    s_gain[:, 0, 1] = 1.15
    r_gain = check_passivity(NetworkData(freq_hz=freqs, s=s_gain, z0=z0))
    controls.append(
        {
            "id": "non_passive_gain",
            "title_zh": "阴性对照：无源网络虚增能量 (|S21|=1.15)",
            "title_en": "Negative: Non-passive gain (|S21|=1.15)",
            "expected": "FAIL",
            "actual": r_gain.status.value,
            "ok": r_gain.status == CheckStatus.FAIL,
            "detail": r_gain.message,
        }
    )

    # 2. Poison non-reciprocal (anti-symmetric) MUST FAIL
    s_nonrec = np.zeros((21, 2, 2), dtype=np.complex128)
    s_nonrec[:, 1, 0] = 0.7j
    s_nonrec[:, 0, 1] = -0.7j
    r_nonrec = check_reciprocity(NetworkData(freq_hz=freqs, s=s_nonrec, z0=z0))
    controls.append(
        {
            "id": "non_reciprocal_asym",
            "title_zh": "阴性对照：互易网络不对称 (S21=-S12)",
            "title_en": "Negative: Non-reciprocal asymmetry (S21=-S12)",
            "expected": "FAIL",
            "actual": r_nonrec.status.value,
            "ok": r_nonrec.status == CheckStatus.FAIL,
            "detail": r_nonrec.message,
        }
    )

    # 3. Clean passive reciprocal thru MUST PASS
    s_clean = np.zeros((21, 2, 2), dtype=np.complex128)
    s_clean[:, 1, 0] = 0.9 * np.exp(-1j * 2 * math.pi * freqs * 0.05e-9)
    s_clean[:, 0, 1] = s_clean[:, 1, 0]
    net_clean = NetworkData(freq_hz=freqs, s=s_clean, z0=z0)
    r_cp = check_passivity(net_clean)
    r_cr = check_reciprocity(net_clean)
    clean_ok = r_cp.status == CheckStatus.PASS and r_cr.status == CheckStatus.PASS
    controls.append(
        {
            "id": "clean_passive_reciprocal",
            "title_zh": "阳性对照：合法无源互易直通线",
            "title_en": "Positive: Clean passive reciprocal thru",
            "expected": "PASS",
            "actual": "PASS" if clean_ok else f"{r_cp.status.value}/{r_cr.status.value}",
            "ok": clean_ok,
            "detail": "Passivity & reciprocity both verified within machine tolerance.",
        }
    )

    # 4. Lossless reciprocal 3-port all-matched MUST FAIL
    spec_3p = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "self_test_3p",
            "device": {"passive": True, "reciprocal": True, "num_ports": 3},
            "bounds": {
                "lossless_reciprocal_3port": {
                    "lossless_ideal": True,
                    "all_ports_matched": True,
                }
            },
        }
    )
    r_3p = LosslessReciprocal3PortRule().evaluate(
        spec_3p, {"lossless_ideal": True, "all_ports_matched": True}, Path(".")
    )
    controls.append(
        {
            "id": "lossless_3port_axiom",
            "title_zh": "阴性对照：无耗互易三端口全匹配幻想",
            "title_en": "Negative: Lossless reciprocal 3-port all-matched",
            "expected": "FAIL",
            "actual": r_3p.status.value,
            "ok": r_3p.status == CheckStatus.FAIL,
            "detail": r_3p.message,
        }
    )

    # 5. Undersampled hidden mid-grid high-Q notch MUST FLAG (WARN or FAIL)
    f_u = np.linspace(2e9, 8e9, 61)
    f_notch = 5.15e9  # exactly mid-grid between 5.10 and 5.20 GHz
    q_n = 320.0
    s21_u = (
        0.92
        * (1.0 - 0.85 / (1.0 + 1j * q_n * (f_u / f_notch - f_notch / f_u)))
        * np.exp(-1j * 2 * math.pi * f_u * 0.2e-9)
    )
    s_u = np.zeros((61, 2, 2), dtype=np.complex128)
    s_u[:, 1, 0] = s21_u
    s_u[:, 0, 1] = s21_u
    s_u[:, 0, 0] = 0.1
    s_u[:, 1, 1] = 0.1
    r_u = check_undersampling(NetworkData(freq_hz=f_u, s=s_u, z0=z0))
    u_flagged = r_u.status in (CheckStatus.WARN, CheckStatus.FAIL)
    controls.append(
        {
            "id": "undersampled_high_q_notch",
            "title_zh": "阴性对照：采样网格正中的高 Q 隐蔽陷波",
            "title_en": "Negative: Hidden mid-grid high-Q notch",
            "expected": "WARN/FAIL",
            "actual": r_u.status.value,
            "ok": u_flagged,
            "detail": r_u.message,
        }
    )

    # 6. Clean causal RC lowpass line MUST PASS causality (or abstain cleanly if narrow)
    f_c = np.linspace(0.05e9, 20e9, 101)
    w_c = 2 * math.pi * f_c
    tau_rc = 25e-12
    h_rc = 1.0 / (1.0 + 1j * w_c * tau_rc)
    s_rc = np.zeros((101, 2, 2), dtype=np.complex128)
    s_rc[:, 1, 0] = h_rc
    s_rc[:, 0, 1] = h_rc
    s_rc[:, 0, 0] = 1.0 - h_rc
    s_rc[:, 1, 1] = 1.0 - h_rc
    r_rc = check_causality(NetworkData(freq_hz=f_c, s=s_rc, z0=z0), mode="warn", is_passive=True)
    rc_ok = r_rc.status in (CheckStatus.PASS, CheckStatus.OUT_OF_SCOPE)
    controls.append(
        {
            "id": "clean_causal_rc",
            "title_zh": "阳性对照：一阶因果 RC 低通网络",
            "title_en": "Positive: Clean causal 1st-order RC line",
            "expected": "PASS",
            "actual": r_rc.status.value,
            "ok": rc_ok,
            "detail": r_rc.message,
        }
    )

    passed_count = sum(1 for c in controls if c["ok"])
    return {
        "passed": passed_count == len(controls),
        "passed_count": passed_count,
        "total_count": len(controls),
        "controls": controls,
    }
