"""60-second reproducible public forensics showcase (zero private data, standalone)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.core.models import NetworkData
from rfauto_contract.io.rfpack import export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map
from rfauto_contract.services.self_test import run_referee_self_test


def run_showcase() -> dict[str, object]:
    """Run five fast deterministic checks demonstrating rfauto-contract v0.6.0."""
    st = run_referee_self_test()
    assert st["passed"], f"Self-test failed: {st}"

    fmap = compute_feasibility_map(f_ghz=3.5, bw_frac=0.06, er=3.55, loss_budget_db=2.0)

    freqs = np.linspace(2.5e9, 4.5e9, 101)
    tau = 120e-12
    s_base = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_base[:, 0, 0] = 0.12 * np.exp(-1j * 2.0 * np.pi * freqs * 20e-12)
    s_base[:, 1, 1] = 0.12 * np.exp(-1j * 2.0 * np.pi * freqs * 20e-12)
    s_base[:, 1, 0] = s_base[:, 0, 1] = 0.88 * np.exp(-1j * 2.0 * np.pi * freqs * tau)
    net_base = NetworkData(freq_hz=freqs, s=s_base, z0=np.full(2, 50.0 + 0j), name="base")

    # Simulate an 8 ps port-2 reference-plane offset in a secondary EM solver.
    d_tau = 8.0e-12
    s_shift = s_base.copy()
    s_shift[:, 1, 1] *= np.exp(1j * 2.0 * np.pi * freqs * 2.0 * d_tau)
    s_shift[:, 1, 0] *= np.exp(1j * 2.0 * np.pi * freqs * d_tau)
    s_shift[:, 0, 1] *= np.exp(1j * 2.0 * np.pi * freqs * d_tau)
    net_shift = NetworkData(freq_hz=freqs, s=s_shift, z0=np.full(2, 50.0 + 0j), name="solver_b")
    arb = arbitrate_solvers(net_base, net_shift)

    # Synthetic active/non-passive negative control.
    s_bad = s_base.copy()
    s_bad[:, 1, 0] = 1.35
    net_bad = NetworkData(freq_hz=freqs, s=s_bad, z0=np.full(2, 50.0 + 0j), name="bad_gain")
    diag_ok = diagnose_network(net_base)
    diag_bad = diagnose_network(net_bad)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        s2p = write_touchstone(net_base, tmp / "nominal.s2p")
        bundle = export_rfpack(
            tmp / "arena.rfpack.zip",
            s2p,
            contract_report=diag_ok.model_dump(mode="json"),
        )
        loaded = load_rfpack(bundle)

    return {
        "self_test": f"{st['passed_count']}/{st['total_count']} PASS",
        "feasibility_cohn_il3_db": fmap["axes"]["cohn_loss"]["il_order3_db"],
        "base_forensics_clean": diag_ok.forensics_clean,
        "negative_control_clean": diag_bad.forensics_clean,
        "arbitration_code": arb.details.get("diagnostic_code"),
        "suggested_deembed_delay_ps": arb.details.get("suggested_deembed_delay_ps"),
        "rfpack_sha256_verified": loaded["sha256_verified"],
        "rfpack_touchstone_sha256": loaded["touchstone_sha256"][:16] + "...",
    }


if __name__ == "__main__":
    print(json.dumps(run_showcase(), indent=2, ensure_ascii=False, allow_nan=False))
