"""Deterministic RF physics fault injector (9 controllable faults + ground-truth manifest).

Read-only with respect to source Touchstone files: never mutates or overwrites the input.
Designed for self-calibration, adversarial regression testing, and dynamic benchmark generation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.models import NetworkData, NoiseData
from rfauto_contract.io.touchstone import load_touchstone

SUPPORTED_FAULTS: tuple[str, ...] = (
    "non_passive",
    "non_causal",
    "fixture_deembed_error",
    "reciprocity_break",
    "mixed_mode_ref_mismatch",
    "active_device_disguise",
    "invalid_noise_data",
    "undersampling_aliasing",
    "intergrid_non_passive",
)

_MM_DEFAULT_LABELS: dict[int, list[str]] = {
    2: ["D1,2", "C1,2"],
    4: ["D1,2", "D3,4", "C1,2", "C3,4"],
}


@dataclass(frozen=True, slots=True)
class FaultInjectionResult:
    """Result of injecting a controlled physical fault into a NetworkData object."""

    network: NetworkData
    fault_type: str
    params: dict[str, Any]
    seed: int
    expected_flags: list[str]
    touchstone_version: str = "1.0"
    mixed_mode_order: list[str] | None = None
    mixed_mode_ref_ohm: list[float] | None = None
    raw_noise_lines: list[str] | None = None
    notes: str = ""

    def to_manifest(
        self,
        *,
        source_sha256: str,
        output_sha256: str,
        source_path: str | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Build a deterministic JSON-serializable ground-truth fault manifest."""
        doc: dict[str, Any] = {
            "schema_version": "1.0",
            "fault_type": self.fault_type,
            "params": self.params,
            "seed": int(self.seed),
            "expected_flags": list(self.expected_flags),
            "source_sha256": source_sha256,
            "output_sha256": output_sha256,
            "source_path": source_path,
            "output_path": output_path,
            "n_ports": self.network.n_ports,
            "n_freqs": self.network.n_freqs,
            "touchstone_version": self.touchstone_version,
            "notes": self.notes,
        }
        if self.mixed_mode_order is not None:
            doc["mixed_mode_order"] = list(self.mixed_mode_order)
        if self.mixed_mode_ref_ohm is not None:
            doc["mixed_mode_ref_ohm"] = list(self.mixed_mode_ref_ohm)
        json.dumps(doc, allow_nan=False)
        return doc


def _format_complex_pair(val: complex, fmt: str) -> str:
    if fmt == "RI":
        return f"{val.real:.10g} {val.imag:.10g}"
    if fmt == "MA":
        return f"{abs(val):.10g} {math.degrees(math.atan2(val.imag, val.real)):.10g}"
    if fmt == "DB":
        mag_db = 20.0 * math.log10(max(abs(val), 1e-15))
        return f"{mag_db:.10g} {math.degrees(math.atan2(val.imag, val.real)):.10g}"
    raise ValueError(f"Unsupported Touchstone format: {fmt!r}")


def _write_noise_block(
    lines: list[str],
    noise: NoiseData | None,
    raw_noise_lines: list[str] | None,
) -> None:
    if raw_noise_lines is not None:
        lines.append("[Noise Data]")
        lines.extend(raw_noise_lines)
        return
    if noise is None:
        return
    lines.append("[Noise Data]")
    z0_n = float(noise.z0_ohm)
    for i in range(noise.freq_hz.shape[0]):
        f_ghz = float(noise.freq_hz[i]) / 1e9
        nfmin = float(noise.nfmin_db[i])
        g = complex(noise.gamma_opt[i])
        g_mag = abs(g)
        g_ang = math.degrees(math.atan2(g.imag, g.real))
        rn_norm = float(noise.rn_ohm[i]) / z0_n
        lines.append(
            f"{f_ghz:.10g} {nfmin:.8g} {g_mag:.8g} {g_ang:.8g} {rn_norm:.8g}"
        )


def write_touchstone_file(
    net: NetworkData,
    out_path: str | Path,
    *,
    fmt: str = "RI",
    touchstone_version: str = "1.0",
    mixed_mode_order: list[str] | None = None,
    mixed_mode_ref_ohm: list[float] | None = None,
    raw_noise_lines: list[str] | None = None,
    comment: str | None = None,
    force: bool = False,
    source_path: Path | None = None,
) -> Path:
    """Write a NetworkData object to a Touchstone 1.x or 2.1 file without touching source."""
    dst = Path(out_path).resolve()
    if source_path is not None and dst == Path(source_path).resolve():
        raise ValueError(f"Refusing to overwrite input source file: {dst}")
    if dst.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {dst} (pass force=True).")

    fmt_u = fmt.upper()
    if fmt_u not in ("RI", "MA", "DB"):
        raise ValueError(f"Unsupported format {fmt!r}; expected RI, MA, or DB.")

    n_ports = net.n_ports
    z0_row = net.z0_matrix()[0].real
    z0_uniform = bool(np.allclose(z0_row, z0_row[0], atol=1e-9))
    use_v21 = (
        touchstone_version in ("2.0", "2.1")
        or mixed_mode_order is not None
        or mixed_mode_ref_ohm is not None
        or not z0_uniform
        or (net.noise is not None and n_ports == 2)
        or raw_noise_lines is not None
    )

    lines: list[str] = []
    if comment:
        lines.append(f"! {comment}")

    if use_v21:
        ver = "2.1" if mixed_mode_order is not None or touchstone_version == "2.1" else "2.0"
        lines.append(f"[Version] {ver}")
        lines.append(f"# GHZ S {fmt_u} R 50")
        lines.append(f"[Number of Ports] {n_ports}")
        if n_ports == 2:
            lines.append("[Two-Port Data Order] 21_12")
        lines.append(f"[Number of Frequencies] {net.n_freqs}")
        if net.noise is not None and n_ports == 2:
            lines.append(f"[Number of Noise Frequencies] {net.noise.freq_hz.shape[0]}")
        elif raw_noise_lines is not None and n_ports == 2:
            lines.append(f"[Number of Noise Frequencies] {len(raw_noise_lines)}")
        if mixed_mode_ref_ohm is not None:
            refs_str = " ".join(f"{r:.8g}" for r in mixed_mode_ref_ohm)
            lines.append(f"[Reference] {refs_str}")
        else:
            refs_str = " ".join(f"{float(r):.8g}" for r in z0_row)
            lines.append(f"[Reference] {refs_str}")
        if mixed_mode_order is not None:
            lines.append(f"[Mixed-Mode Order] {' '.join(mixed_mode_order)}")
        lines.append("[Matrix Format] Full")
        lines.append("[Network Data]")
    else:
        lines.append(f"# GHZ S {fmt_u} R {float(z0_row[0]):.8g}")

    for k in range(net.n_freqs):
        f_ghz = float(net.freq_hz[k]) / 1e9
        if n_ports == 2:
            pairs = [
                _format_complex_pair(complex(net.s[k, 0, 0]), fmt_u),
                _format_complex_pair(complex(net.s[k, 1, 0]), fmt_u),
                _format_complex_pair(complex(net.s[k, 0, 1]), fmt_u),
                _format_complex_pair(complex(net.s[k, 1, 1]), fmt_u),
            ]
            lines.append(f"{f_ghz:.10g} " + " ".join(pairs))
        else:
            for r in range(n_ports):
                row_pairs = [
                    _format_complex_pair(complex(net.s[k, r, c]), fmt_u)
                    for c in range(n_ports)
                ]
                prefix = f"{f_ghz:.10g} " if r == 0 else "  "
                lines.append(prefix + " ".join(row_pairs))

    if use_v21 and (net.noise is not None or raw_noise_lines is not None):
        _write_noise_block(lines, net.noise, raw_noise_lines)
    if use_v21:
        lines.append("[End]")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def _inject_non_passive(
    net: NetworkData, params: dict[str, Any], rng: np.random.Generator
) -> FaultInjectionResult:
    excess = float(params.get("excess", 0.035))
    if not math.isfinite(excess) or excess <= 0.0:
        raise ValueError(f"excess must be finite and > 0, got {excess!r}")
    s_mod = net.s.copy()
    k_default = int(rng.integers(max(1, net.n_freqs // 4), max(2, (3 * net.n_freqs) // 4)))
    k_peak = int(params.get("freq_idx", k_default))
    k_peak = max(0, min(net.n_freqs - 1, k_peak))
    width = max(1, int(params.get("width_bins", max(2, net.n_freqs // 12))))
    idx = np.arange(net.n_freqs, dtype=np.float64)
    bump = np.exp(-0.5 * ((idx - k_peak) / float(width)) ** 2)
    target_sigma = 1.0 + excess

    # Scale at each frequency along the leading singular mode (or reciprocal boost) so
    # sigma_max cleanly reaches 1 + excess without breaking reciprocity unnecessarily.
    for k in range(net.n_freqs):
        if bump[k] < 1e-3:
            continue
        sv = np.linalg.svd(s_mod[k], compute_uv=False)
        if sv[0] < 1e-9:
            s_mod[k, 0, 0] = (1.0 + excess * bump[k])
            continue
        desired = max(float(sv[0]), 1.0 + excess * float(bump[k]))
        scale = desired / float(sv[0])
        if k == k_peak:
            scale = max(scale, target_sigma / float(sv[0]))
        s_sym = s_mod[k] * scale
        s_mod[k] = s_sym

    out_net = NetworkData(
        freq_hz=net.freq_hz, s=s_mod, z0=net.z0, name=f"{net.name}_non_passive", noise=net.noise
    )
    eff_params = {
        "excess": round(excess, 6),
        "target_sigma_max": round(target_sigma, 6),
        "peak_freq_hz": float(net.freq_hz[k_peak]),
        "width_bins": width,
    }
    return FaultInjectionResult(
        network=out_net,
        fault_type="non_passive",
        params=eff_params,
        seed=int(params["_seed"]),
        expected_flags=["passivity_fail", "PASSIVITY_UNCONVERGED_MESH"],
        notes="Localized singular-value boost inducing subtle passivity violation.",
    )


def _inject_non_causal(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    if "advance_ps" in params:
        advance_ps = float(params["advance_ps"])
    else:
        # Guarantee impulse shifts well ahead of t < -2/f_max even on delayed thru lines.
        f_max = float(net.freq_hz[-1])
        est_delay_ps = 0.0
        if net.n_ports >= 2 and net.n_freqs >= 4:
            s21 = net.s[:, 1, 0]
            valid = np.abs(s21) > 1e-5
            if int(np.sum(valid)) >= 3:
                d_w = 2.0 * math.pi * np.diff(net.freq_hz)
                d_phi = np.angle(s21[1:] * np.conj(s21[:-1]))
                pv = valid[1:] & valid[:-1] & (d_w > 0.0)
                if np.any(pv):
                    est_delay_ps = max(0.0, -float(np.median(d_phi[pv] / d_w[pv])) * 1e12)
        advance_ps = max(300.0, est_delay_ps + (3.0e12 / max(f_max, 1.0)))
    if not math.isfinite(advance_ps) or advance_ps <= 0.0:
        raise ValueError(f"advance_ps must be finite and > 0, got {advance_ps!r}")
    # Positive phase slope exp(+j*2*pi*f*t_adv) advances the impulse response into t < 0
    # creating a classic non-causal pre-cursor while preserving passivity (|S| unchanged).
    s_mod = net.s.copy()
    tau_s = advance_ps * 1e-12
    phase_adv = np.exp(1j * 2.0 * math.pi * net.freq_hz * tau_s)
    s_mod = s_mod * phase_adv[:, None, None]
    out_net = NetworkData(
        freq_hz=net.freq_hz, s=s_mod, z0=net.z0, name=f"{net.name}_non_causal", noise=net.noise
    )
    return FaultInjectionResult(
        network=out_net,
        fault_type="non_causal",
        params={"advance_ps": round(advance_ps, 4), "mechanism": "acausal_time_advance"},
        seed=int(params["_seed"]),
        expected_flags=["causality_warn_or_fail", "tdr_precursor"],
        notes="Acausal positive phase advance pushing impulse energy into t < 0.",
    )


def _redheffer_star_2x2(s_a: np.ndarray, s_b: np.ndarray) -> np.ndarray:
    """Exact lossless-safe 2-port Redheffer star product S_a ★ S_b over shape (F, 2, 2)."""
    a11, a12, a21, a22 = s_a[:, 0, 0], s_a[:, 0, 1], s_a[:, 1, 0], s_a[:, 1, 1]
    b11, b12, b21, b22 = s_b[:, 0, 0], s_b[:, 0, 1], s_b[:, 1, 0], s_b[:, 1, 1]
    denom = 1.0 - a22 * b11
    denom = np.where(np.abs(denom) > 1e-15, denom, 1e-15 + 0j)
    out = np.empty_like(s_a)
    out[:, 0, 0] = a11 + a12 * b11 * a21 / denom
    out[:, 0, 1] = a12 * b12 / denom
    out[:, 1, 0] = b21 * a21 / denom
    out[:, 1, 1] = b22 + b21 * a22 * b12 / denom
    return out


def _lossless_line_s(
    freqs_hz: np.ndarray, z_line: float, z0: float, delay_s: float
) -> np.ndarray:
    """Exact unitary 2-port S-matrix for a uniform lossless transmission line."""
    theta = 2.0 * math.pi * freqs_hz * delay_s
    c_t = np.cos(theta)
    s_t = np.sin(theta)
    denom = 2.0 * z0 * z_line * c_t + 1j * (z_line * z_line + z0 * z0) * s_t
    s11 = 1j * (z_line * z_line - z0 * z0) * s_t / denom
    s21 = (2.0 * z0 * z_line) / denom
    out = np.empty((freqs_hz.size, 2, 2), dtype=np.complex128)
    out[:, 0, 0] = s11
    out[:, 1, 1] = s11
    out[:, 1, 0] = s21
    out[:, 0, 1] = s21
    return out


def _inject_fixture_deembed_error(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    if net.n_ports < 2:
        raise ValueError("fixture_deembed_error requires at least a 2-port network.")
    mode = str(params.get("mode", "over")).strip().lower()
    if mode not in ("over", "under"):
        raise ValueError(f"mode must be 'over' or 'under', got {mode!r}")
    if "delay_ps" in params:
        delay_ps = float(params["delay_ps"])
    else:
        f_max = float(net.freq_hz[-1])
        delay_ps = max(180.0, 2.0e12 / max(f_max, 1.0)) if mode == "over" else 120.0
    if not math.isfinite(delay_ps) or delay_ps <= 0.0:
        raise ValueError(f"delay_ps must be finite and > 0, got {delay_ps!r}")
    s_mod = net.s.copy()
    tau_s = delay_ps * 1e-12
    sign = 1.0 if mode == "over" else -1.0
    if mode == "over":
        # Over-de-embedding removes too much fixture delay -> acausal phase advance on port 1/2.
        rot = np.exp(1j * sign * 2.0 * math.pi * net.freq_hz * tau_s)
        s_mod[:, 0, 0] *= rot * rot
        s_mod[:, 1, 1] *= rot * rot
        s_mod[:, 1, 0] *= rot
        s_mod[:, 0, 1] *= rot
        flags = ["fixture_over_deembed", "tdr_precursor"]
    else:
        # Exact passive lossless Redheffer cascade of unmatched launch sections (left & right).
        z_launch = float(params.get("launch_z_ohm", 82.0))
        z0_ref = float(np.real(net.z0_matrix()[0, 0]))
        s_launch = _lossless_line_s(net.freq_hz, z_launch, z0_ref, tau_s)
        if net.n_ports == 2:
            s_mod = _redheffer_star_2x2(_redheffer_star_2x2(s_launch, s_mod), s_launch)
        else:
            s_pair = s_mod[:, :2, :2]
            s_mod[:, :2, :2] = _redheffer_star_2x2(
                _redheffer_star_2x2(s_launch, s_pair), s_launch
            )
        flags = ["fixture_under_deembed", "launch_impedance_step"]

    eff_params: dict[str, Any] = {"mode": mode, "delay_ps": round(delay_ps, 4)}
    if mode == "under":
        eff_params["launch_z_ohm"] = float(params.get("launch_z_ohm", 82.0))
    out_net = NetworkData(
        freq_hz=net.freq_hz,
        s=s_mod,
        z0=net.z0,
        name=f"{net.name}_fixture_{mode}",
        noise=net.noise,
    )
    return FaultInjectionResult(
        network=out_net,
        fault_type="fixture_deembed_error",
        params=eff_params,
        seed=int(params["_seed"]),
        expected_flags=flags,
        notes=f"Fixture {mode}-de-embedding error injected ({delay_ps:.1f} ps).",
    )


def _inject_reciprocity_break(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    if net.n_ports < 2:
        raise ValueError("reciprocity_break requires at least a 2-port network.")
    delta = float(params.get("delta", 0.08))
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError(f"delta must be finite and > 0, got {delta!r}")
    port_i = int(params.get("port_out", 2)) - 1
    port_j = int(params.get("port_in", 1)) - 1
    if not (0 <= port_i < net.n_ports and 0 <= port_j < net.n_ports) or port_i == port_j:
        raise ValueError(
            f"Invalid port pair ({port_i + 1}, {port_j + 1}) for {net.n_ports}-port network."
        )

    s_mod = net.s.copy()
    # Apply antisymmetric phase-quadrature perturbation so |S_ij - S_ji| >= delta while
    # keeping passive magnitude bounded when delta is small.
    perturb = 0.5 * delta * 1j
    s_mod[:, port_i, port_j] = s_mod[:, port_i, port_j] + perturb
    s_mod[:, port_j, port_i] = s_mod[:, port_j, port_i] - perturb
    out_net = NetworkData(
        freq_hz=net.freq_hz, s=s_mod, z0=net.z0, name=f"{net.name}_nonreciprocal", noise=net.noise
    )
    return FaultInjectionResult(
        network=out_net,
        fault_type="reciprocity_break",
        params={
            "delta": round(delta, 6),
            "port_out": port_i + 1,
            "port_in": port_j + 1,
        },
        seed=int(params["_seed"]),
        expected_flags=["reciprocity_fail"],
        notes=f"Antisymmetric S[{port_i + 1},{port_j + 1}] - S[{port_j + 1},{port_i + 1}] break.",
    )


def _inject_mixed_mode_ref_mismatch(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    if net.n_ports not in (2, 4):
        raise ValueError(
            f"mixed_mode_ref_mismatch supports 2- or 4-port networks, got {net.n_ports}."
        )
    zd_ohm = float(params.get("z_diff_ohm", 100.0))
    zc_ohm = float(params.get("z_comm_ohm", 40.0))  # violates Z_D == 4 * Z_C (should be 25)
    imbalance_ohm = float(params.get("imbalance_ohm", 15.0))
    if zd_ohm <= 0.0 or zc_ohm <= 0.0:
        raise ValueError("z_diff_ohm and z_comm_ohm must be > 0.")

    mm_order = list(_MM_DEFAULT_LABELS[net.n_ports])
    half = net.n_ports // 2
    mm_refs = [zd_ohm] * half + [zc_ohm] * half
    # Also introduce single-ended port impedance imbalance so non-uniform Z0 is visible
    # even when read as a standard network.
    z0_mod = net.z0_matrix()[0].copy()
    for p in range(net.n_ports):
        z0_mod[p] = complex(50.0 + (imbalance_ohm if p % 2 == 1 else 0.0), 0.0)

    # Transform to mixed-mode coordinates for authentic TS 2.1 [Mixed-Mode Order] storage.
    from rfauto_contract.io.touchstone21 import build_mixed_mode_transform

    m_mat = build_mixed_mode_transform(mm_order, net.n_ports)
    s_mm = m_mat[None, :, :] @ net.s @ m_mat.conj().T[None, :, :]
    out_net = NetworkData(
        freq_hz=net.freq_hz,
        s=s_mm,
        z0=z0_mod,
        name=f"{net.name}_mm_ref_mismatch",
        noise=net.noise,
    )
    zd_over_zc = zd_ohm / zc_ohm
    return FaultInjectionResult(
        network=out_net,
        fault_type="mixed_mode_ref_mismatch",
        params={
            "z_diff_ohm": zd_ohm,
            "z_comm_ohm": zc_ohm,
            "zd_over_zc_ratio": round(zd_over_zc, 4),
            "expected_zd_over_zc": 4.0,
            "imbalance_ohm": imbalance_ohm,
        },
        seed=int(params["_seed"]),
        expected_flags=["mixed_mode_ref_mismatch", "z0_imbalance"],
        touchstone_version="2.1",
        mixed_mode_order=mm_order,
        mixed_mode_ref_ohm=mm_refs,
        notes=f"Mixed-mode reference violates Z_D = 4*Z_C ({zd_ohm:g} vs 4*{zc_ohm:g}).",
    )


def _inject_active_device_disguise(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    if net.n_ports != 2:
        raise ValueError("active_device_disguise requires a 2-port network.")
    gain_db = float(params.get("gain_db", 14.0))
    rev_iso_db = float(params.get("rev_iso_db", -28.0))
    nfmin_db = float(params.get("nfmin_db", 1.2))
    if gain_db <= 0.0:
        raise ValueError(f"gain_db must be > 0 for active device disguise, got {gain_db!r}")

    s_mod = np.zeros_like(net.s)
    gain_lin = 10.0 ** (gain_db / 20.0)
    iso_lin = 10.0 ** (rev_iso_db / 20.0)
    # Realistic unconditionally stable LNA-like response with phase delay & valid NoiseData.
    phase = np.exp(-1j * 2.0 * math.pi * net.freq_hz * 120e-12)
    s_mod[:, 0, 0] = 0.18 * phase
    s_mod[:, 1, 1] = 0.20 * phase
    s_mod[:, 1, 0] = gain_lin * phase
    s_mod[:, 0, 1] = iso_lin * phase

    n_nf = min(net.n_freqs, 11)
    f_nf = np.linspace(float(net.freq_hz[0]), float(net.freq_hz[-1]), n_nf)
    nf_vals = np.linspace(nfmin_db, nfmin_db + 0.6, n_nf)
    g_opt = np.asarray(0.25 * np.exp(1j * np.linspace(0.2, 1.1, n_nf)), dtype=np.complex128)
    rn_vals = np.linspace(8.0, 12.0, n_nf)
    noise = NoiseData(freq_hz=f_nf, nfmin_db=nf_vals, gamma_opt=g_opt, rn_ohm=rn_vals, z0_ohm=50.0)
    z0_mod = np.array([50.0 + 0j, 50.0 + 0j], dtype=np.complex128)
    out_net = NetworkData(
        freq_hz=net.freq_hz,
        s=s_mod,
        z0=z0_mod,
        name=f"{net.name}_active_disguise",
        noise=noise,
    )
    return FaultInjectionResult(
        network=out_net,
        fault_type="active_device_disguise",
        params={
            "gain_db": round(gain_db, 4),
            "rev_iso_db": round(rev_iso_db, 4),
            "nfmin_db": round(nfmin_db, 4),
            "has_noise_data": True,
        },
        seed=int(params["_seed"]),
        expected_flags=[
            "detected_active",
            "ACTIVE_DEVICE_GAIN_EXPECTED",
            "passive_contract_exit_2",
        ],
        touchstone_version="2.1",
        notes="Active 2-port LNA signature (|S21|>1, reverse isolation, valid [Noise Data]).",
    )


def _inject_invalid_noise_data(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    if net.n_ports != 2:
        raise ValueError("invalid_noise_data requires a 2-port network.")
    subfault = str(params.get("subfault", "all")).strip().lower()
    if subfault not in ("all", "fmin", "gamma_opt", "rn", "non_monotonic"):
        raise ValueError(
            f"Unsupported subfault {subfault!r}; expected all|fmin|gamma_opt|rn|non_monotonic."
        )
    f_lo = float(net.freq_hz[0]) / 1e9
    f_hi = float(net.freq_hz[-1]) / 1e9
    f_mid = 0.5 * (f_lo + f_hi)
    f_pts = [f_lo, f_mid, f_hi]
    nf_pts = [1.2, 1.4, 1.6]
    gm_pts = [0.25, 0.30, 0.35]
    ga_pts = [30.0, 45.0, 60.0]
    rn_pts = [0.20, 0.22, 0.25]  # normalized to R=50 Ohm

    flags = ["noise_integrity_fail"]
    if subfault in ("all", "fmin"):
        nf_pts[0] = -0.8
        flags.append("fmin_negative")
    if subfault in ("all", "gamma_opt"):
        gm_pts[1] = 1.15
        flags.append("gamma_opt_ge_1")
    if subfault in ("all", "rn"):
        rn_pts[2] = -0.10
        flags.append("rn_non_positive")
    if subfault in ("all", "non_monotonic"):
        f_pts = [f_lo, f_hi, f_mid]
        flags.append("noise_freq_non_monotonic")

    freq_hz = np.array([f * 1e9 for f in f_pts], dtype=np.float64)
    gamma_opt = np.array(
        [m * np.exp(1j * math.radians(a)) for m, a in zip(gm_pts, ga_pts, strict=True)],
        dtype=np.complex128,
    )
    bad_noise = NoiseData(
        freq_hz=freq_hz,
        nfmin_db=np.array(nf_pts, dtype=np.float64),
        gamma_opt=gamma_opt,
        rn_ohm=np.array([r * 50.0 for r in rn_pts], dtype=np.float64),
        z0_ohm=50.0,
    )
    raw_noise_lines = [
        f"{f_pts[i]:.10g} {nf_pts[i]:.8g} {gm_pts[i]:.8g} {ga_pts[i]:.8g} {rn_pts[i]:.8g}"
        for i in range(len(f_pts))
    ]
    out_net = NetworkData(
        freq_hz=net.freq_hz,
        s=net.s.copy(),
        z0=net.z0,
        name=f"{net.name}_bad_noise",
        noise=bad_noise,
    )
    return FaultInjectionResult(
        network=out_net,
        fault_type="invalid_noise_data",
        params={"subfault": subfault},
        seed=int(params["_seed"]),
        expected_flags=flags,
        touchstone_version="2.1",
        raw_noise_lines=raw_noise_lines,
        notes=f"Corrupted [Noise Data] block injected (subfault={subfault}).",
    )


def _inject_undersampling_aliasing(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    stride = int(params.get("stride", 1))
    extra_delay_ps = float(params.get("phase_step_delay_ps", 0.0))
    freqs = net.freq_hz
    s_mod = net.s.copy()
    if stride > 1 and net.n_freqs // stride >= 8:
        freqs = freqs[::stride]
        s_mod = s_mod[::stride]
    df_max = float(np.max(np.diff(freqs))) if freqs.size > 1 else 1e9
    # Guarantee step phase exceeds 60 deg (e.g. target 95 deg per sample) so aliasing triggers.
    target_step_deg = float(params.get("target_step_deg", 95.0))
    if extra_delay_ps <= 0.0:
        tau_s = (target_step_deg / 360.0) / max(df_max, 1.0)
    else:
        tau_s = extra_delay_ps * 1e-12
    phase_rot = np.exp(-1j * 2.0 * math.pi * freqs * tau_s)
    if s_mod.shape[1] >= 2:
        s_mod[:, 1, 0] *= phase_rot
        s_mod[:, 0, 1] *= phase_rot
        # Also place a sharp high-Q notch exactly between two grid points.
        mid_k = max(1, min(freqs.size - 2, freqs.size // 2))
        f_notch = 0.5 * (float(freqs[mid_k]) + float(freqs[mid_k + 1]))
        q_val = float(params.get("notch_q", 350.0))
        notch = 1.0 - 0.85 / (1.0 + 1j * q_val * (freqs / f_notch - f_notch / freqs))
        s_mod[:, 1, 0] *= notch
        s_mod[:, 0, 1] *= notch
    else:
        s_mod[:, 0, 0] *= phase_rot

    out_net = NetworkData(
        freq_hz=freqs,
        s=s_mod,
        z0=net.z0 if net.z0.ndim == 1 else net.z0[:: max(stride, 1)],
        name=f"{net.name}_undersampled",
        noise=net.noise,
    )
    return FaultInjectionResult(
        network=out_net,
        fault_type="undersampling_aliasing",
        params={
            "stride": stride,
            "added_delay_ps": round(tau_s * 1e12, 3),
            "target_step_deg": round(target_step_deg, 2),
        },
        seed=int(params["_seed"]),
        expected_flags=["undersampling_warn_or_fail", "UNDERSAMPLED_HIDDEN_RESONANCE"],
        notes="Phase step > 60 deg/sample aliasing and/or hidden mid-grid notch.",
    )


def _inject_intergrid_non_passive(
    net: NetworkData, params: dict[str, Any], _rng: np.random.Generator
) -> FaultInjectionResult:
    """Inject a narrow resonant gain bump strictly BETWEEN two frequency grid points.

    On every discrete sample f_k, sigma_max(S(f_k)) remains < 1.0 (passing discrete
    grid passivity checks), while the continuous rational model exhibits sigma_max > 1
    between samples and triggers the Hamiltonian pencil imaginary-axis check.
    """
    if net.n_freqs < 11:
        raise ValueError("intergrid_non_passive requires at least 11 frequency points.")
    freqs = net.freq_hz
    s_mod = net.s.copy()
    k_mid = int(params.get("freq_idx", net.n_freqs // 2))
    k_mid = max(2, min(net.n_freqs - 3, k_mid))
    df = float(freqs[k_mid + 1] - freqs[k_mid])
    f_peak = 0.5 * (float(freqs[k_mid]) + float(freqs[k_mid + 1]))
    # Narrow Lorentzian bump whose peak sits strictly at midpoint f_peak.
    bw_hz = float(params.get("bw_hz", 0.30 * df))
    amp = float(params.get("amp", 0.32))
    # First gently attenuate base matrix if close to 1 so discrete grid stays < 1.0.
    sv_base = np.max(np.linalg.svd(s_mod, compute_uv=False), axis=1)
    if float(np.max(sv_base)) > 0.85:
        s_mod = s_mod * (0.82 / float(np.max(sv_base)))

    # Reciprocal Lorentzian bump in S21 & S12 (or S11 for 1-port).
    if net.n_ports >= 2:
        tau_est = 0.0
        s21 = s_mod[:, 1, 0]
        valid = np.abs(s21) > 1e-6
        if int(np.sum(valid)) >= 3:
            d_w = 2.0 * math.pi * np.diff(freqs)
            d_phi = np.angle(s21[1:] * np.conj(s21[:-1]))
            pv = valid[1:] & valid[:-1] & (d_w > 0.0)
            if np.any(pv):
                tau_est = max(0.0, -float(np.median(d_phi[pv] / d_w[pv])))
        phase_carrier = np.exp(-1j * 2.0 * math.pi * freqs * tau_est)
        bump = (amp / (1.0 + 1j * 2.0 * (freqs - f_peak) / bw_hz)) * phase_carrier
        s_mod[:, 1, 0] = s_mod[:, 1, 0] + bump
        s_mod[:, 0, 1] = s_mod[:, 0, 1] + bump
    else:
        bump = amp / (1.0 + 1j * 2.0 * (freqs - f_peak) / bw_hz)
        s_mod[:, 0, 0] = s_mod[:, 0, 0] + bump

    # Guarantee discrete grid stays strictly passive (< 0.995) by scaling only if needed.
    max_grid_sv = float(np.max(np.linalg.svd(s_mod, compute_uv=False)))
    if max_grid_sv >= 0.995:
        scale_down = 0.97 / max_grid_sv
        s_mod = s_mod * scale_down
        amp = amp * scale_down
        max_grid_sv = float(np.max(np.linalg.svd(s_mod, compute_uv=False)))

    out_net = NetworkData(
        freq_hz=freqs,
        s=s_mod,
        z0=net.z0,
        name=f"{net.name}_intergrid_non_passive",
        noise=net.noise,
    )
    # Report nominal analytic midpoint magnitude.
    peak_est = 0.82 + amp if float(np.max(sv_base)) > 0.85 else float(sv_base[k_mid]) + amp
    return FaultInjectionResult(
        network=out_net,
        fault_type="intergrid_non_passive",
        params={
            "peak_freq_hz": float(f_peak),
            "bw_hz": round(bw_hz, 3),
            "amp": round(amp, 6),
            "max_grid_sigma": round(max_grid_sv, 6),
            "est_intergrid_sigma": round(peak_est, 6),
        },
        seed=int(params["_seed"]),
        expected_flags=["intergrid_passivity_fail", "HAMILTONIAN_INTERGRID_VIOLATION"],
        notes="Passive on every discrete sample, non-passive strictly between samples.",
    )


def inject_fault(
    net: NetworkData,
    fault_type: str,
    *,
    seed: int = 42,
    params: dict[str, Any] | None = None,
) -> FaultInjectionResult:
    """Deterministically inject one of 9 physical faults into an in-memory NetworkData."""
    ft = fault_type.strip().lower()
    if ft not in SUPPORTED_FAULTS:
        raise ValueError(
            f"Unsupported fault_type {fault_type!r}. Choose from: {', '.join(SUPPORTED_FAULTS)}"
        )
    merged_params = dict(params or {})
    merged_params["_seed"] = int(seed)
    rng = np.random.default_rng(int(seed))

    handlers = {
        "non_passive": _inject_non_passive,
        "non_causal": _inject_non_causal,
        "fixture_deembed_error": _inject_fixture_deembed_error,
        "reciprocity_break": _inject_reciprocity_break,
        "mixed_mode_ref_mismatch": _inject_mixed_mode_ref_mismatch,
        "active_device_disguise": _inject_active_device_disguise,
        "invalid_noise_data": _inject_invalid_noise_data,
        "undersampling_aliasing": _inject_undersampling_aliasing,
        "intergrid_non_passive": _inject_intergrid_non_passive,
    }
    res = handlers[ft](net, merged_params, rng)
    clean_params = {k: v for k, v in res.params.items() if k != "_seed"}
    return FaultInjectionResult(
        network=res.network,
        fault_type=res.fault_type,
        params=clean_params,
        seed=int(seed),
        expected_flags=res.expected_flags,
        touchstone_version=res.touchstone_version,
        mixed_mode_order=res.mixed_mode_order,
        mixed_mode_ref_ohm=res.mixed_mode_ref_ohm,
        raw_noise_lines=res.raw_noise_lines,
        notes=res.notes,
    )


def inject_fault_file(
    src_path: str | Path,
    fault_type: str,
    out_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    seed: int = 42,
    params: dict[str, Any] | None = None,
    fmt: str = "RI",
    force: bool = False,
) -> dict[str, Any]:
    """Load src_path (read-only), inject fault, write out_path + optional manifest JSON."""
    src = Path(src_path).resolve()
    dst = Path(out_path).resolve()
    if src == dst:
        raise ValueError(f"Refusing to overwrite input source file: {src}")
    if dst.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing output: {dst} (pass force=True).")

    source_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    net = load_touchstone(src)
    res = inject_fault(net, fault_type, seed=seed, params=params)
    write_touchstone_file(
        res.network,
        dst,
        fmt=fmt,
        touchstone_version=res.touchstone_version,
        mixed_mode_order=res.mixed_mode_order,
        mixed_mode_ref_ohm=res.mixed_mode_ref_ohm,
        raw_noise_lines=res.raw_noise_lines,
        comment=f"Synthetic fault={res.fault_type} seed={seed} (source={src.name})",
        force=force,
        source_path=src,
    )
    output_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    manifest = res.to_manifest(
        source_sha256=source_sha,
        output_sha256=output_sha,
        source_path=str(src),
        output_path=str(dst),
    )
    if manifest_path is not None:
        m_dst = Path(manifest_path).resolve()
        if m_dst == src:
            raise ValueError(f"Refusing to overwrite input source file with manifest: {src}")
        m_dst.parent.mkdir(parents=True, exist_ok=True)
        m_dst.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return manifest
