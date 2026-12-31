"""Rule B11 (Tier 1/3): Multi-port TARC energy ceiling, phased-array ARC & lossy ECC guard."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.renorm import needs_renormalization, renormalize_network
from rfauto_contract.core.units import parse_dimensionless
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone

_C0 = 299_792_458.0


def compute_phased_array_active_scan(
    net: NetworkData,
    *,
    element_positions_m: np.ndarray | list[tuple[float, float]] | list[list[float]],
    scan_angles_deg: list[tuple[float, float]] | None = None,
    weights: np.ndarray | list[complex] | list[float] | None = None,
    blindness_gamma: float = 0.90,
    active_gamma_limit: float | None = None,
    z_ref_ohm: float = 50.0,
    passive_tol: float = 1e-3,
    passive: bool = True,
) -> dict[str, Any]:
    """Compute per-element Active Reflection Coefficient (ARC) and TARC over scan angles.

    Uses exact linear network superposition ``b = S(f) @ a`` with uniform-phase steering
    ``a_n(f, theta, phi) = w_n * exp(-j*k0*(x_n*sin(theta)*cos(phi) + y_n*sin(theta)*sin(phi)))``
    where ``k0 = 2 * pi * f / c0``. Strictly read-only on ``net`` and emits JSON-safe finite
    numbers (``worst_active_vswr`` is ``None`` when ``worst_active_gamma >= 1.0``).
    """
    if net.n_ports < 2:
        raise ValueError(f"Phased-array active scan requires >= 2 ports, got {net.n_ports}.")
    if not math.isfinite(z_ref_ohm) or z_ref_ohm <= 0.0:
        raise ValueError(f"z_ref_ohm must be finite and positive, got {z_ref_ohm!r}.")
    if not math.isfinite(blindness_gamma) or not (0.0 < blindness_gamma <= 1.0):
        raise ValueError(f"blindness_gamma must be in (0, 1], got {blindness_gamma!r}.")
    if active_gamma_limit is not None and (
        not math.isfinite(active_gamma_limit) or active_gamma_limit <= 0.0
    ):
        raise ValueError(
            f"active_gamma_limit must be finite and positive, got {active_gamma_limit!r}."
        )

    pos = np.asarray(element_positions_m, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] != net.n_ports or pos.shape[1] != 2:
        raise ValueError(
            f"element_positions_m must have shape ({net.n_ports}, 2), got {pos.shape}."
        )
    if not np.all(np.isfinite(pos)):
        raise ValueError("element_positions_m contains non-finite values.")

    if weights is None:
        w = np.ones(net.n_ports, dtype=np.complex128)
    else:
        w = np.asarray(weights, dtype=np.complex128)
        if w.shape != (net.n_ports,) or not np.all(np.isfinite(w)):
            raise ValueError(f"weights must be finite with shape ({net.n_ports},).")
    w_norm = float(np.linalg.norm(w))
    if w_norm <= 0.0:
        raise ValueError("weights must have non-zero norm.")

    if scan_angles_deg is None:
        angles: list[tuple[float, float]] = [
            (float(theta), float(phi))
            for phi in (0.0, 90.0)
            for theta in (0.0, 15.0, 30.0, 45.0, 60.0)
        ]
    else:
        angles = [(float(th), float(ph)) for th, ph in scan_angles_deg]
        if not angles:
            raise ValueError("scan_angles_deg must be non-empty.")
        for th, ph in angles:
            if not (math.isfinite(th) and math.isfinite(ph)):
                raise ValueError("scan_angles_deg contains non-finite angles.")

    work = (
        renormalize_network(net, z_ref=z_ref_ohm)
        if needs_renormalization(net.z0, z_ref_ohm)
        else net
    )
    freqs = np.asarray(work.freq_hz, dtype=np.float64)
    s_mat = np.asarray(work.s, dtype=np.complex128)
    if not np.all(np.isfinite(freqs)) or not np.all(np.isfinite(s_mat)):
        raise ValueError("Network contains non-finite frequencies or S-parameters.")

    sv = np.linalg.svd(s_mat, compute_uv=False)
    sigma_max = np.max(sv, axis=1)
    worst_sv_idx = int(np.argmax(sigma_max))
    max_sigma = float(sigma_max[worst_sv_idx])
    hard_violation = bool(passive and max_sigma > 1.0 + passive_tol)

    k0 = (2.0 * np.pi / _C0) * freqs  # (F,)
    worst_gamma = -1.0
    worst_gamma_info: dict[str, Any] = {}
    worst_tarc = -1.0
    worst_tarc_info: dict[str, Any] = {}
    blindness_events: list[dict[str, Any]] = []
    reverse_power_events: list[dict[str, Any]] = []
    active_elems = np.abs(w) > 1e-15
    w_peak = float(np.max(np.abs(w)))
    # Deeply tapered edge elements (|w_n| < 0.20 * max|w|) can exhibit |b_n / a_n| > 1
    # purely from mutual coupling driven by high-weight neighbors; exclude them from
    # triggering false array-wide scan-blindness alarms.
    core_elems = active_elems & ((np.abs(w) / w_peak) >= 0.20)
    if not bool(np.any(core_elems)):
        core_elems = active_elems
    taper_excluded_ports = [int(i) + 1 for i in np.where(active_elems & ~core_elems)[0]]

    # Vectorized over all frequencies for each scan angle (theta, phi).
    for theta_deg, phi_deg in angles:
        th_rad = math.radians(theta_deg)
        ph_rad = math.radians(phi_deg)
        u = math.sin(th_rad) * math.cos(ph_rad)
        v = math.sin(th_rad) * math.sin(ph_rad)
        proj = pos[:, 0] * u + pos[:, 1] * v  # (N,)
        phase = -1j * np.outer(k0, proj)  # (F, N)
        a_vec = w[None, :] * np.exp(phase)  # (F, N)
        b_vec = np.einsum("fmn,fn->fm", s_mat, a_vec)  # (F, N)

        tarc_f = np.linalg.norm(b_vec, axis=1) / w_norm  # (F,)
        ti = int(np.argmax(tarc_f))
        t_val = float(tarc_f[ti])
        if t_val > worst_tarc:
            worst_tarc = t_val
            worst_tarc_info = {
                "freq_hz": float(freqs[ti]),
                "theta_deg": theta_deg,
                "phi_deg": phi_deg,
                "tarc": t_val,
            }

        gamma_mag = np.zeros_like(b_vec, dtype=np.float64)
        gamma_mag[:, active_elems] = np.abs(b_vec[:, active_elems] / a_vec[:, active_elems])
        gamma_core = np.zeros_like(gamma_mag)
        gamma_core[:, core_elems] = gamma_mag[:, core_elems]
        fi, ei = np.unravel_index(int(np.argmax(gamma_core)), gamma_core.shape)
        g_val = float(gamma_core[fi, ei])
        if g_val > worst_gamma:
            worst_gamma = g_val
            worst_gamma_info = {
                "freq_hz": float(freqs[fi]),
                "theta_deg": theta_deg,
                "phi_deg": phi_deg,
                "element_port": int(ei) + 1,
                "active_gamma_mag": g_val,
                "active_s11_db": float(20.0 * math.log10(max(g_val, 1e-12))),
            }

        if g_val >= blindness_gamma and len(blindness_events) < 32:
            blindness_events.append(
                {
                    "freq_hz": float(freqs[fi]),
                    "theta_deg": theta_deg,
                    "phi_deg": phi_deg,
                    "element_port": int(ei) + 1,
                    "active_gamma_mag": g_val,
                }
            )
        fi_r, ei_r = np.unravel_index(int(np.argmax(gamma_mag)), gamma_mag.shape)
        g_rev = float(gamma_mag[fi_r, ei_r])
        if g_rev > 1.0 + 1e-4 and len(reverse_power_events) < 32:
            reverse_power_events.append(
                {
                    "freq_hz": float(freqs[fi_r]),
                    "theta_deg": theta_deg,
                    "phi_deg": phi_deg,
                    "element_port": int(ei_r) + 1,
                    "active_gamma_mag": g_rev,
                    "taper_low_drive": bool(not core_elems[ei_r]),
                }
            )

    worst_vswr: float | None = (
        float((1.0 + worst_gamma) / (1.0 - worst_gamma)) if worst_gamma < 1.0 - 1e-12 else None
    )
    has_blindness = bool(blindness_events)
    has_reverse_power = bool(reverse_power_events)
    limit_failed = bool(active_gamma_limit is not None and worst_gamma > active_gamma_limit)

    if hard_violation:
        status = CheckStatus.FAIL.value
        exit_code = 2
    elif limit_failed or has_blindness:
        status = CheckStatus.FAIL.value
        exit_code = 1
    else:
        status = CheckStatus.PASS.value
        exit_code = 0

    return {
        "status": status,
        "exit_code": exit_code,
        "hard_violation": hard_violation,
        "n_ports": int(net.n_ports),
        "n_freqs": int(freqs.size),
        "n_scan_angles": len(angles),
        "z_ref_ohm": float(z_ref_ohm),
        "max_sigma_s": max_sigma,
        "max_sigma_freq_hz": float(freqs[worst_sv_idx]),
        "worst_tarc": worst_tarc,
        "worst_tarc_at": worst_tarc_info,
        "worst_active_gamma": worst_gamma,
        "worst_active_s11_db": float(20.0 * math.log10(max(worst_gamma, 1e-12))),
        "worst_active_vswr": worst_vswr,
        "worst_active_gamma_at": worst_gamma_info,
        "blindness_gamma_threshold": float(blindness_gamma),
        "active_gamma_limit": float(active_gamma_limit) if active_gamma_limit is not None else None,
        "scan_blindness_detected": has_blindness,
        "blindness_events": blindness_events,
        "taper_excluded_ports": taper_excluded_ports,
        "reverse_power_hazard_detected": has_reverse_power,
        "reverse_power_events": reverse_power_events,
        "passivity_enforced_silently": False,
    }


class MimoTarcEccRule:
    """B11: Verify TARC(a) <= sigma_max(S) <= 1, optional phased-array ARC, and lossy ECC guard."""

    rule_id = "bounds.mimo_tarc_ecc"
    provenance = "M. S. Sharawi, Printed MIMO Antenna Engineering; fairbeam Issue #235."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")
        if spec.device.num_ports < 2:
            return False, assumptions, "MIMO TARC/ECC requires num_ports >= 2."
        has_ecc = config.get("check_s_param_ecc") is True
        has_tarc = bool(config.get("sparam"))
        if not has_ecc and not has_tarc:
            return False, assumptions, "Specify 'sparam' for TARC or 'check_s_param_ecc: true'."
        return True, assumptions, ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        # Guard: Refuse pure S-parameter ECC claim when radiation efficiency < 0.90.
        if config.get("check_s_param_ecc") is True:
            raw_eff = config.get("radiation_efficiency")
            if raw_eff is None:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.MODEL_BENCHMARK,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        "Abstained: S-parameter ECC requires declared radiation_efficiency >= 0.90 "
                        "or far-field complex radiation patterns."
                    ),
                )
            eff = parse_dimensionless(raw_eff)
            if not math.isfinite(eff) or eff < 0.0 or eff > 1.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=eff if math.isfinite(eff) else None,
                    limit=1.0,
                    margin=(1.0 - eff) if (math.isfinite(eff) and eff > 1.0) else None,
                    units="efficiency",
                    assumptions_checked=[*assumptions, f"radiation_efficiency = {eff!r}"],
                    provenance=self.provenance,
                    message=(
                        f"HARD_VIOLATION: radiation_efficiency={eff!r} is outside "
                        "physical passive bounds [0.0, 1.0]."
                    ),
                    details={"reason_code": "INVALID_RADIATION_EFFICIENCY"},
                )
            if eff < 0.90:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.MODEL_BENCHMARK,
                    status=CheckStatus.WARN,
                    measured=eff,
                    limit=0.90,
                    margin=eff - 0.90,
                    units="efficiency",
                    assumptions_checked=[*assumptions, f"radiation_efficiency = {eff:.2f}"],
                    provenance=self.provenance,
                    message=(
                        f"S-parameter ECC rejected for lossy MIMO antenna (eta={eff:.2f} < 0.90): "
                        "high ohmic loss masks mutual coupling and yields fake low ECC."
                    ),
                    remediation_hint=(
                        "Compute ECC from 3D far-field complex radiation patterns "
                        "instead of S-parameters."
                    ),
                    details={"reason_code": "LOSSY_ECC_SPARAM_INVALID"},
                )

        raw_sp = config.get("sparam")
        if raw_sp:
            sp_path = resolve_relative_path(raw_sp, base_dir)
            try:
                net = renormalize_network(load_touchstone(sp_path), z_ref=50.0)
            except TouchstoneLoadError as exc:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Abstained: failed to load sparam ({exc}).",
                )
            sv = np.linalg.svd(net.s, compute_uv=False)
            sigma_max = np.max(sv, axis=1)
            worst_idx = int(np.argmax(sigma_max))
            worst_tarc = float(sigma_max[worst_idx])
            worst_freq = float(net.freq_hz[worst_idx])
            tol = float(config.get("tarc_tol", 1e-3))
            margin = (1.0 + tol) - worst_tarc
            passed = margin >= 0.0
            details: dict[str, Any] = {}
            tier = VerdictTier.HARD_VIOLATION
            msg = (
                f"Worst-case passive MIMO TARC ceiling sigma_max(S) = {worst_tarc:.5f} "
                f"at {worst_freq/1e9:.4g} GHz (limit <= {1.0 + tol:.5f})."
            )
            if passed and config.get("element_positions_m") is not None:
                raw_angles = config.get("scan_angles_deg")
                angles = (
                    [(float(a[0]), float(a[1])) for a in raw_angles]
                    if raw_angles is not None
                    else None
                )
                blind_g = float(config.get("blindness_gamma", 0.90))
                max_ag = (
                    float(config["max_active_gamma"])
                    if config.get("max_active_gamma") is not None
                    else None
                )
                scan = compute_phased_array_active_scan(
                    net,
                    element_positions_m=config["element_positions_m"],
                    scan_angles_deg=angles,
                    blindness_gamma=blind_g,
                    active_gamma_limit=max_ag,
                    passive_tol=tol,
                    passive=True,
                )
                details["active_scan"] = scan
                if scan["exit_code"] == 1:
                    passed = False
                    tier = VerdictTier.CONDITIONAL_BOUND
                    lim = max_ag if max_ag is not None else blind_g
                    margin = lim - float(scan["worst_active_gamma"])
                    worst_freq = float(scan["worst_active_gamma_at"]["freq_hz"])
                    msg = (
                        f"Phased-array active scan exceeded limit: max |Gamma_active| = "
                        f"{scan['worst_active_gamma']:.4f} ({scan['worst_active_s11_db']:.2f} dB) "
                        f"at {worst_freq/1e9:.4g} GHz "
                        f"(blindness={scan['scan_blindness_detected']}, "
                        f"reverse_power={scan['reverse_power_hazard_detected']})."
                    )
                else:
                    msg += (
                        f" Active scan max |Gamma_m| = {scan['worst_active_gamma']:.4f} "
                        f"({scan['worst_active_s11_db']:.2f} dB)."
                    )
            is_tarc = tier == VerdictTier.HARD_VIOLATION
            if is_tarc:
                res_measured = worst_tarc
                res_limit = 1.0 + tol
                res_units = "TARC_max"
            else:
                res_measured = float(details["active_scan"]["worst_active_gamma"])
                raw_lim = config.get("max_active_gamma")
                res_limit = (
                    float(raw_lim)
                    if raw_lim is not None
                    else float(config.get("blindness_gamma", 0.90))
                )
                res_units = "active_gamma"
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=tier,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=res_measured,
                limit=res_limit,
                margin=margin,
                units=res_units,
                worst_freq_hz=worst_freq,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=msg,
                details=details,
            )

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.PASS,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message="MIMO ECC radiation efficiency guard satisfied (eta >= 0.90).",
        )
