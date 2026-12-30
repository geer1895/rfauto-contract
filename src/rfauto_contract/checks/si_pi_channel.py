"""Read-only SI/PI transient eye-diagram & simplified analytical COM/ERL signoff.

Supports 2-port single-ended and 4-port differential Touchstone networks (.s2p/.s4p)
plus read-only parsing of passive SPICE ``.subckt`` macromodels (both ``LAPLACE``
controlled sources and passive Foster RLGC R/L/C/G networks via exact nodal MNA).
Note: the COM and ERL figures emitted here are simplified analytical approximations
inspired by IEEE 802.3ck/dj (not a full standards-certified COM/ERL simulator).
Never mutates source files and never applies silent passivity enforcement.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from scipy.special import erfinv

from rfauto_contract.checks.forensics import compute_2x2_sigma_max
from rfauto_contract.checks.mask_assertions import compute_mixed_mode_s
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.io.touchstone import load_touchstone

_SPICE_SUFFIXES: dict[str, float] = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}

_Z0_RE = re.compile(r"Z0\s*=\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)", re.IGNORECASE)
_SUBCKT_RE = re.compile(r"^\s*\.subckt\s+(\S+)\s+(.+)$", re.IGNORECASE)
_LAPLACE_RE = re.compile(
    r"^\s*[EG]_s(\d+)(\d+)\s+\S+\s+\S+\s+LAPLACE\s*\{[^}]*\}\s*=\s*\{(.+)\}\s*$",
    re.IGNORECASE,
)


def _parse_spice_number(raw: str) -> float:
    """Parse a SPICE numeric token with optional engineering suffix."""
    tok = raw.strip().lower()
    if tok.endswith("ohm"):
        tok = tok[:-3]
    for suf in sorted(_SPICE_SUFFIXES.keys(), key=len, reverse=True):
        if tok.endswith(suf):
            num_part = tok[: -len(suf)]
            try:
                return float(num_part) * _SPICE_SUFFIXES[suf]
            except ValueError:
                pass
    return float(tok)


def _eval_laplace_ast(
    node: ast.AST, s_arr: npt.NDArray[np.complex128]
) -> npt.NDArray[np.complex128]:
    """Safely evaluate a rational Laplace AST expression over complex frequency array s."""
    if isinstance(node, ast.Expression):
        return _eval_laplace_ast(node.body, s_arr)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return np.full_like(s_arr, complex(float(node.value)))
    if isinstance(node, ast.Name) and node.id.lower() == "s":
        return s_arr
    if isinstance(node, ast.UnaryOp):
        val = _eval_laplace_ast(node.operand, s_arr)
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError(f"Unsupported unary operator in LAPLACE expression: {node.op}")
    if isinstance(node, ast.BinOp):
        left = _eval_laplace_ast(node.left, s_arr)
        right = _eval_laplace_ast(node.right, s_arr)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / np.where(np.abs(right) > 1e-30, right, 1e-30)
        if isinstance(node.op, ast.Pow):
            return np.asarray(left**right, dtype=np.complex128)
        raise ValueError(f"Unsupported binary operator in LAPLACE expression: {node.op}")
    raise ValueError(f"Unsupported syntax node in LAPLACE expression: {type(node).__name__}")


def _eval_laplace_expr(
    expr: str, s_arr: npt.NDArray[np.complex128]
) -> npt.NDArray[np.complex128]:
    cleaned = expr.strip().replace("^", "**")
    tree = ast.parse(cleaned, mode="eval")
    return _eval_laplace_ast(tree, s_arr)


def parse_spice_subckt_to_network(
    subckt_source: str | Path,
    *,
    freq_hz: npt.NDArray[np.float64] | None = None,
    z0_ohm: float | None = None,
) -> NetworkData:
    """Read-only parse of a SPICE ``.subckt`` (LAPLACE or passive Foster RLGC) into NetworkData."""
    if isinstance(subckt_source, Path) or (
        isinstance(subckt_source, str)
        and "\n" not in subckt_source
        and Path(subckt_source).is_file()
    ):
        try:
            text = read_text_auto(Path(subckt_source))
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Failed to decode SPICE .subckt file {subckt_source}: {exc}"
            ) from exc
        src_path: Path | None = Path(subckt_source)
    else:
        text = str(subckt_source)
        src_path = None

    freqs = (
        np.asarray(freq_hz, dtype=np.float64)
        if freq_hz is not None
        else np.linspace(0.0, 20.0e9, 401, dtype=np.float64)
    )
    if freqs.ndim != 1 or freqs.size < 4:
        raise ValueError("freq_hz must be a 1D array with at least 4 points.")

    z0_val = z0_ohm
    if z0_val is None:
        mz = _Z0_RE.search(text)
        z0_val = float(mz.group(1)) if mz else 50.0
    if not math.isfinite(z0_val) or z0_val <= 0.0:
        raise ValueError(f"Invalid reference impedance z0_ohm={z0_val!r}")

    subckt_name = "SPICE_SUBCKT"
    port_nodes: list[str] = []
    ref_node = "0"
    laplace_entries: list[tuple[int, int, str]] = []
    rlgc_entries: list[tuple[str, str, str, float]] = []
    ind_entries: list[tuple[str, str, float]] = []
    vccs_entries: list[tuple[str, str, str, str, float]] = []
    vcvs_entries: list[tuple[str, str, str, str, float]] = []

    # Pre-join SPICE continuation lines starting with '+' onto the previous logical line.
    logical_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("*"):
            continue
        if stripped.startswith("+") and logical_lines:
            logical_lines[-1] = logical_lines[-1] + " " + stripped[1:].strip()
        else:
            logical_lines.append(stripped)

    for line in logical_lines:
        if line.lower().startswith(".ends"):
            continue
        m_sub = _SUBCKT_RE.match(line)
        if m_sub:
            subckt_name = m_sub.group(1)
            toks = m_sub.group(2).split()
            if len(toks) >= 2:
                if toks[-1].lower() in ("ref", "gnd", "0"):
                    port_nodes = toks[:-1]
                    ref_node = toks[-1].lower()
                else:
                    port_nodes = toks
            continue
        if line.startswith("."):
            continue
        m_lap = _LAPLACE_RE.match(line)
        if m_lap:
            r_idx = int(m_lap.group(1))
            c_idx = int(m_lap.group(2))
            laplace_entries.append((r_idx, c_idx, m_lap.group(3)))
            continue
        parts = line.split()
        head = parts[0][0].upper()
        if head in ("R", "C"):
            if len(parts) < 4:
                raise ValueError(f"Malformed SPICE element line: {line!r}")
            val = _parse_spice_number(parts[3])
            rlgc_entries.append((head, parts[1].lower(), parts[2].lower(), val))
        elif head == "L":
            if len(parts) < 4:
                raise ValueError(f"Malformed SPICE element line: {line!r}")
            val = _parse_spice_number(parts[3])
            ind_entries.append((parts[1].lower(), parts[2].lower(), val))
        elif head == "G":
            # Support both 2-terminal conductance (G name n1 n2 val) and
            # 4-terminal linear VCCS (G name n+ n- nc+ nc- gm).
            if len(parts) >= 6:
                gm = _parse_spice_number(parts[5])
                vccs_entries.append(
                    (
                        parts[1].lower(),
                        parts[2].lower(),
                        parts[3].lower(),
                        parts[4].lower(),
                        gm,
                    )
                )
            elif len(parts) == 4:
                val = _parse_spice_number(parts[3])
                rlgc_entries.append(("G", parts[1].lower(), parts[2].lower(), val))
            else:
                raise ValueError(f"Unsupported or unparseable SPICE G source: {line!r}")
        elif head == "E":
            # 4-terminal linear VCVS (E name n+ n- nc+ nc- gain).
            if len(parts) >= 6:
                gain = _parse_spice_number(parts[5])
                vcvs_entries.append(
                    (
                        parts[1].lower(),
                        parts[2].lower(),
                        parts[3].lower(),
                        parts[4].lower(),
                        gain,
                    )
                )
            else:
                raise ValueError(f"Unsupported or unparseable SPICE E source: {line!r}")
        else:
            raise ValueError(f"Unsupported SPICE element syntax in .subckt: {line!r}")

    s_jw = np.asarray(1j * 2.0 * math.pi * freqs, dtype=np.complex128)

    if laplace_entries:
        n_ports = max(
            len(port_nodes),
            max(max(r, c) for r, c, _ in laplace_entries),
        )
        s_mat = np.zeros((freqs.size, n_ports, n_ports), dtype=np.complex128)
        for r_idx, c_idx, expr in laplace_entries:
            s_mat[:, r_idx - 1, c_idx - 1] = _eval_laplace_expr(expr, s_jw)
        return NetworkData(
            freq_hz=freqs,
            s=s_mat,
            z0=np.full(n_ports, z0_val, dtype=np.complex128),
            name=subckt_name,
            source_path=src_path,
        )

    if (rlgc_entries or ind_entries or vccs_entries or vcvs_entries) and port_nodes:
        # Exact complex nodal MNA (with inductor, VCCS G & VCVS E branch stamps so f=0 DC
        # inductors are exact shorts without 1e18 admittance singularities).
        p_low = [p.lower() for p in port_nodes]
        n_ports = len(p_low)
        all_nodes: list[str] = list(p_low)
        node_refs: list[str] = []
        for _, n1, n2, _ in rlgc_entries:
            node_refs.extend((n1, n2))
        for n1, n2, _ in ind_entries:
            node_refs.extend((n1, n2))
        for n_p, n_m, nc_p, nc_m, _ in vccs_entries:
            node_refs.extend((n_p, n_m, nc_p, nc_m))
        for n_p, n_m, nc_p, nc_m, _ in vcvs_entries:
            node_refs.extend((n_p, n_m, nc_p, nc_m))
        for nd in node_refs:
            if nd != ref_node and nd != "0" and nd not in all_nodes:
                all_nodes.append(nd)
        n_nodes = len(all_nodes)
        n_ind = len(ind_entries)
        n_vcvs = len(vcvs_entries)
        n_tot = n_nodes + n_ind + n_vcvs
        node_idx = {nd: i for i, nd in enumerate(all_nodes)}
        y_all = np.zeros((freqs.size, n_tot, n_tot), dtype=np.complex128)

        for kind, n1, n2, val in rlgc_entries:
            if kind == "R":
                y_br = np.full(freqs.size, 1.0 / max(val, 1e-18), dtype=np.complex128)
            elif kind == "G":
                y_br = np.full(freqs.size, val, dtype=np.complex128)
            else:  # C
                y_br = np.asarray(s_jw * val, dtype=np.complex128)
            i1 = node_idx.get(n1)
            i2 = node_idx.get(n2)
            if i1 is not None:
                y_all[:, i1, i1] += y_br
            if i2 is not None:
                y_all[:, i2, i2] += y_br
            if i1 is not None and i2 is not None:
                y_all[:, i1, i2] -= y_br
                y_all[:, i2, i1] -= y_br

        for k_l, (n1, n2, val) in enumerate(ind_entries):
            b_idx = n_nodes + k_l
            i1 = node_idx.get(n1)
            i2 = node_idx.get(n2)
            if i1 is not None:
                y_all[:, i1, b_idx] += 1.0
                y_all[:, b_idx, i1] += 1.0
            if i2 is not None:
                y_all[:, i2, b_idx] -= 1.0
                y_all[:, b_idx, i2] -= 1.0
            y_all[:, b_idx, b_idx] -= s_jw * val

        for n_p, n_m, nc_p, nc_m, gm in vccs_entries:
            ip = node_idx.get(n_p)
            im = node_idx.get(n_m)
            icp = node_idx.get(nc_p)
            icm = node_idx.get(nc_m)
            if ip is not None and icp is not None:
                y_all[:, ip, icp] += gm
            if ip is not None and icm is not None:
                y_all[:, ip, icm] -= gm
            if im is not None and icp is not None:
                y_all[:, im, icp] -= gm
            if im is not None and icm is not None:
                y_all[:, im, icm] += gm

        for k_e, (n_p, n_m, nc_p, nc_m, gain) in enumerate(vcvs_entries):
            b_idx = n_nodes + n_ind + k_e
            ip = node_idx.get(n_p)
            im = node_idx.get(n_m)
            icp = node_idx.get(nc_p)
            icm = node_idx.get(nc_m)
            if ip is not None:
                y_all[:, ip, b_idx] += 1.0
                y_all[:, b_idx, ip] += 1.0
            if im is not None:
                y_all[:, im, b_idx] -= 1.0
                y_all[:, b_idx, im] -= 1.0
            if icp is not None:
                y_all[:, b_idx, icp] -= gain
            if icm is not None:
                y_all[:, b_idx, icm] += gain

        g0 = 1.0 / z0_val
        s_mat = np.zeros((freqs.size, n_ports, n_ports), dtype=np.complex128)
        eye_p = np.eye(n_ports, dtype=np.complex128)
        b_rhs = np.zeros((n_tot, n_ports), dtype=np.complex128)
        b_rhs[:n_ports, :n_ports] = 2.0 * g0 * eye_p
        port_diag = np.arange(n_ports)
        use_terminated_mna = bool(vcvs_entries or ind_entries)
        for k in range(freqs.size):
            if use_terminated_mna:
                # Exact terminated MNA solve handles DC inductors & ideal VCVS directly.
                m_mat = y_all[k].copy()
                m_mat[port_diag, port_diag] += g0
                try:
                    x_sol = np.linalg.solve(m_mat, b_rhs)
                except np.linalg.LinAlgError:
                    x_sol = np.linalg.pinv(m_mat) @ b_rhs
                s_mat[k] = x_sol[:n_ports, :] - eye_p
            else:
                if n_tot > n_ports:
                    y_pp = y_all[k, :n_ports, :n_ports]
                    y_pi = y_all[k, :n_ports, n_ports:]
                    y_ip = y_all[k, n_ports:, :n_ports]
                    y_ii = y_all[k, n_ports:, n_ports:]
                    y_port = y_pp - y_pi @ np.linalg.pinv(y_ii) @ y_ip
                else:
                    y_port = y_all[k]
                z0_y = z0_val * y_port
                s_mat[k] = np.linalg.solve(eye_p + z0_y, eye_p - z0_y)

        return NetworkData(
            freq_hz=freqs,
            s=s_mat,
            z0=np.full(n_ports, z0_val, dtype=np.complex128),
            name=subckt_name,
            source_path=src_path,
        )

    raise ValueError(
        "SPICE .subckt contains neither LAPLACE nor R/L/C/G/E state-space elements."
    )


class SiPiChannelSpec(BaseModel):
    """Strict configuration for SI/PI transient eye-diagram & PAM4 COM/ERL signoff."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bit_rate_gbps: float = Field(default=10.0, gt=0.0)
    modulation: Literal["nrz", "pam4"] = "nrz"
    v_swing_v: float = Field(default=1.0, gt=0.0)
    rise_time_ps: float = Field(default=20.0, ge=0.0)
    ctle_boost_db: float = Field(default=0.0, ge=0.0, le=20.0)
    ctle_presets_db: list[float] | None = None
    tx_ffe_taps: list[float] | None = None
    dfe_taps: int = Field(default=0, ge=0, le=16)
    dfe_max_tap_v: float = Field(default=0.05, ge=0.0)
    eta0_v2_per_ghz: float = Field(default=8.2e-9, ge=0.0)
    der0: float = Field(default=1e-4, gt=0.0, lt=0.1)
    min_eye_height_mv: float = Field(default=100.0, ge=0.0)
    min_eye_width_ui: float = Field(default=0.35, gt=0.0, le=1.0)
    max_il_nyquist_db: float | None = Field(default=None, ge=0.0)
    min_com_snr_db: float = Field(default=6.0, ge=0.0)
    min_com_db: float | None = None
    min_erl_db: float | None = None
    noise_rms_mv: float = Field(default=2.0, ge=0.0)
    differential: bool | None = None
    diff_pairs: list[tuple[int, int]] = Field(default_factory=lambda: [(1, 2), (3, 4)])
    prbs_bits: int = Field(default=255, ge=31, le=2047)
    seed: int = 42
    samples_per_ui: int = Field(default=32, ge=8, le=128)
    # Optional joint EQ optimization & multi-aggressor crosstalk limits
    optimize_eq: bool = False
    ctle_grid_db: list[float] | None = None
    ffe_pre1_grid: list[float] | None = None
    ffe_post1_grid: list[float] | None = None
    dfe_tap_limits_v: list[float] | None = None
    max_icn_total_mv: float | None = Field(default=None, ge=0.0)
    min_icr_nyq_db: float | None = None
    passive: bool = True


def _causal_shift_impulse(
    freqs_hz: npt.NDArray[np.float64],
    h_f: npt.NDArray[np.complex128],
    f_grid: npt.NDArray[np.float64],
    *,
    n_fft: int,
    dt: float,
    rise_time_ps: float,
    f_max_hz: float,
    delay_samples: int,
) -> npt.NDArray[np.float64]:
    """Interpolate H(f), apply Gaussian Tx edge & causal delay shift exp(-j*w*t0), and irfft.

    The causal shift ``t0 = delay_samples * dt`` prevents symmetric Gaussian edge energy at
    ``t < 0`` from wrapping around into the tail of the periodic ``irfft`` window.
    """
    h_re = np.interp(f_grid, freqs_hz, h_f.real, left=float(h_f[0].real), right=0.0)
    h_im = np.interp(f_grid, freqs_hz, h_f.imag, left=0.0, right=0.0)
    if float(freqs_hz[0]) > 0.0:
        lo_m = f_grid < float(freqs_hz[0])
        h_re[lo_m] = float(np.abs(h_f[0])) * math.cos(
            0.0 if float(h_f[0].real) >= 0.0 else math.pi
        )
        h_im[lo_m] = 0.0
    h_im[0] = 0.0
    if rise_time_ps > 0.0:
        sigma_f = 0.35 / max(rise_time_ps * 1e-12, 1e-14)
        g_tx = np.exp(-0.5 * (f_grid / max(sigma_f, 1.0)) ** 2)
    else:
        g_tx = np.ones_like(f_grid)
    taper = np.where(
        f_grid <= f_max_hz,
        1.0,
        np.exp(-0.5 * ((f_grid - f_max_hz) / max(0.15 * f_max_hz, 1.0)) ** 2),
    )
    t0_s = delay_samples * dt
    delay_phasor = np.exp(-1j * 2.0 * math.pi * f_grid * t0_s)
    delay_phasor[0] = 1.0 + 0.0j
    imp = np.fft.irfft((h_re + 1j * h_im) * g_tx * taper * delay_phasor, n=n_fft)
    return np.asarray(imp, dtype=np.float64)


def _ctle_noise_bw_gain(f_nyq_hz: float, boost_db: float) -> float:
    """Compute RMS noise bandwidth gain sqrt(integral_0^{f_nyq} |H_CTLE(f)|^2 df / f_nyq)."""
    if boost_db <= 1e-6:
        return 1.0
    f_nbw = np.linspace(0.0, max(f_nyq_hz, 1.0), 257, dtype=np.float64)
    h_c = _apply_ctle(f_nbw, np.ones_like(f_nbw, dtype=np.complex128), f_nyq_hz, boost_db)
    mean_sq = float(np.trapezoid(np.abs(h_c) ** 2, f_nbw)) / max(float(f_nbw[-1]), 1.0)
    return math.sqrt(max(mean_sq, 1e-12))


def _compute_com_value_db(
    *,
    a_sig_mv: float,
    isi_rms_mv: float,
    rx_psd_mv: float,
    ctle_boost_db: float,
    f_nyq_hz: float,
    eff_noise_mv: float,
    xtalk_rms_mv: float,
    erl_db: float,
    der0: float,
) -> float:
    """Compute simplified analytical COM (dB) with honest noise terms & CTLE NBW scaling."""
    q_der = float(math.sqrt(2.0) * erfinv(max(0.0, min(0.999999, 1.0 - 2.0 * der0))))
    ctle_gain = _ctle_noise_bw_gain(f_nyq_hz, ctle_boost_db)
    refl_mv = a_sig_mv * (10.0 ** (-erl_db / 20.0))
    a_ni = math.sqrt(
        (q_der * isi_rms_mv) ** 2
        + (q_der * rx_psd_mv * ctle_gain) ** 2
        + (q_der * eff_noise_mv * ctle_gain) ** 2
        + (q_der * xtalk_rms_mv) ** 2
        + refl_mv**2
        + 1e-18
    )
    return float(20.0 * math.log10(max(a_sig_mv, 1e-6) / a_ni))


def compute_effective_return_loss_db(
    freqs_hz: npt.NDArray[np.float64],
    s_refl: npt.NDArray[np.complex128],
    *,
    baud_rate_gbaud: float,
    rise_time_ps: float = 10.0,
    der0: float = 1e-4,
    n_ui_gate: int = 60,
    samples_per_ui: int = 32,
) -> float:
    """Simplified analytical IEEE 802.3ck-inspired UI-spaced Effective Return Loss (ERL, dB)."""
    if freqs_hz.size < 4 or baud_rate_gbaud <= 0.0:
        return 0.0
    ui_s = 1.0 / (baud_rate_gbaud * 1e9)
    spu = max(8, samples_per_ui)
    dt = ui_s / spu
    n_fft = 4096
    f_grid = np.asarray(np.fft.rfftfreq(n_fft, d=dt), dtype=np.float64)
    f_max = float(freqs_hz[-1])
    # Causal shift keeps symmetric Gaussian rise strictly away from irfft wrap-around at T.
    delay_samples = min(n_fft // 8, max(4 * spu, int(math.ceil(4.0 * rise_time_ps * 1e-12 / dt))))
    imp = _causal_shift_impulse(
        freqs_hz,
        s_refl,
        f_grid,
        n_fft=n_fft,
        dt=dt,
        rise_time_ps=rise_time_ps,
        f_max_hz=f_max,
        delay_samples=delay_samples,
    )
    step = np.cumsum(imp)
    p_refl = np.abs(step - np.concatenate([np.zeros(spu, dtype=np.float64), step[:-spu]]))
    start_idx = max(0, delay_samples - spu)
    gate_len = min(n_fft // 2 - start_idx, n_ui_gate * spu)
    if gate_len <= spu:
        return 40.0
    win = p_refl[start_idx : start_idx + gate_len]
    # IEEE 802.3ck UI-spaced sampling: pick worst sub-UI phase grid of spacing = 1 UI.
    n_ui = gate_len // spu
    if n_ui < 1:
        return 40.0
    trimmed = win[: n_ui * spu].reshape(n_ui, spu)
    q_factor = max(1.0, float(math.sqrt(2.0) * erfinv(max(0.0, min(0.999999, 1.0 - 2.0 * der0)))))
    worst_rho_eff = 0.0
    for phase_off in range(spu):
        ui_vec = trimmed[:, phase_off]
        pk = float(np.max(ui_vec))
        rms = float(math.sqrt(float(np.mean(ui_vec * ui_vec))))
        # Combine peak and tail-extrapolated UI-spaced RMS energy.
        rho_eff = min(1.0, max(pk, q_factor * rms / math.sqrt(float(max(1, n_ui)))))
        if rho_eff > worst_rho_eff:
            worst_rho_eff = rho_eff
    return float(min(60.0, -20.0 * math.log10(max(worst_rho_eff, 1e-3))))


def _mixed_mode_at_50(
    net: NetworkData, pairs: list[tuple[int, int]]
) -> npt.NDArray[np.complex128]:
    """Mixed-mode S after 50 Ohm power-wave renormalization (M S M^T needs uniform z0)."""
    from rfauto_contract.core.renorm import needs_renormalization, renormalize_network

    if len(pairs) < 2:
        raise ValueError("Differential SDD21 channel extraction requires >= 2 differential pairs.")
    eff = net
    if net.is_finite and needs_renormalization(net.z0_matrix(), 50.0):
        try:
            eff = renormalize_network(net, z_ref=50.0)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"50 Ohm power-wave renormalization failed: {exc}") from exc
    return compute_mixed_mode_s(eff.s, pairs)


def _extract_channel_transfer(
    net: NetworkData, spec: SiPiChannelSpec
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128], float, float | None, str]:
    """Return (H(f), S_refl(f), rl_nyq_db, scd21_nyq_db, mode_label)."""
    is_diff = (net.n_ports >= 4) if spec.differential is None else spec.differential
    f_baud_gbps = spec.bit_rate_gbps * (0.5 if spec.modulation == "pam4" else 1.0)
    f_nyq_hz = 0.5 * f_baud_gbps * 1e9
    idx_nyq = int(np.argmin(np.abs(net.freq_hz - f_nyq_hz)))
    if is_diff and net.n_ports >= 4:
        mm = _mixed_mode_at_50(net, spec.diff_pairs)
        n_pairs = len(spec.diff_pairs)
        h_f = mm[:, 1, 0]  # SDD21
        s_refl = mm[:, 0, 0]  # SDD11
        rl_nyq = float(-20.0 * math.log10(max(abs(complex(s_refl[idx_nyq])), 1e-12)))
        scd_nyq = float(
            20.0 * math.log10(max(abs(complex(mm[idx_nyq, n_pairs + 1, 0])), 1e-12))
        )
        return (
            np.asarray(h_f, dtype=np.complex128),
            np.asarray(s_refl, dtype=np.complex128),
            rl_nyq,
            scd_nyq,
            "differential_sdd21",
        )
    if net.n_ports < 2:
        raise ValueError("SI/PI channel evaluation requires at least 2 ports.")
    from rfauto_contract.core.renorm import needs_renormalization, renormalize_network

    eff_2p = net
    if net.is_finite and needs_renormalization(net.z0_matrix(), 50.0):
        try:
            eff_2p = renormalize_network(net, z_ref=50.0)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"50 Ohm power-wave renormalization failed: {exc}") from exc
    h_f = eff_2p.s[:, 1, 0]
    s_refl = eff_2p.s[:, 0, 0]
    rl_nyq = float(-20.0 * math.log10(max(abs(complex(s_refl[idx_nyq])), 1e-12)))
    return (
        np.asarray(h_f, dtype=np.complex128),
        np.asarray(s_refl, dtype=np.complex128),
        rl_nyq,
        None,
        "single_ended_s21",
    )


def _apply_ctle(
    freqs_hz: npt.NDArray[np.float64],
    h_f: npt.NDArray[np.complex128],
    f_nyq_hz: float,
    boost_db: float,
) -> npt.NDArray[np.complex128]:
    """Apply normalized single-zero/single-pole linear CTLE peaking at Nyquist."""
    if boost_db <= 1e-6:
        return h_f
    g_boost = 10.0 ** (boost_db / 20.0)
    f_p = max(1.2 * f_nyq_hz, 1.0)
    f_z = f_p / g_boost
    jw = 1j * freqs_hz
    h_ctle = (1.0 / g_boost) * (1.0 + jw / f_z) / (1.0 + jw / f_p)
    return np.asarray(h_f * h_ctle, dtype=np.complex128)


def _spice_has_controlled_sources(source: str | Path) -> bool:
    """Return True if a SPICE .subckt source declares 4-terminal G (VCCS) or E (VCVS) sources."""
    if isinstance(source, Path) or (
        isinstance(source, str) and "\n" not in source and Path(source).is_file()
    ):
        try:
            text = read_text_auto(Path(source))
        except (OSError, UnicodeDecodeError):
            return False
    elif isinstance(source, str) and ".subckt" in source.lower():
        text = source
    else:
        return False
    logical_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("*"):
            continue
        if stripped.startswith("+") and logical_lines:
            logical_lines[-1] = logical_lines[-1] + " " + stripped[1:].strip()
        else:
            logical_lines.append(stripped)
    for line in logical_lines:
        if line.startswith("."):
            continue
        parts = line.split()
        if not parts:
            continue
        head = parts[0][0].upper()
        if head == "E" and len(parts) >= 6:
            return True
        if head == "G" and len(parts) >= 6:
            return True
    return False


def _load_channel_network(
    channel: NetworkData | str | Path,
    *,
    freqs_hz: npt.NDArray[np.float64] | None = None,
) -> NetworkData:
    if isinstance(channel, NetworkData):
        return channel
    p = Path(channel) if (isinstance(channel, Path) or "\n" not in str(channel)) else None
    if p is not None and p.suffix.lower() in (".sp", ".subckt", ".cir", ".inc", ".spice"):
        return parse_spice_subckt_to_network(p, freq_hz=freqs_hz)
    if isinstance(channel, str) and ".subckt" in channel.lower():
        return parse_spice_subckt_to_network(channel, freq_hz=freqs_hz)
    return load_touchstone(channel)


def _max_singular_value_network(net: NetworkData) -> float:
    if not net.is_finite:
        return float("nan")
    if net.n_ports == 2:
        sv = compute_2x2_sigma_max(net.s)
        return float(np.max(sv))
    sv_all = np.linalg.svd(net.s, compute_uv=False)
    return float(np.max(sv_all))


def _apply_3tap_ffe(
    pulse: npt.NDArray[np.float64],
    ffe_taps: Sequence[float],
    spu: int,
) -> npt.NDArray[np.float64]:
    """Apply symmetric 3-tap [pre1, main, post1] or causal multi-tap Tx FFE."""
    if len(ffe_taps) <= 1:
        return pulse
    out = np.zeros_like(pulse)
    # Standard 3-tap IEEE 802.3 Tx FFE [c(-1), c(0), c(+1)] has dominant center tap.
    if len(ffe_taps) == 3 and (
        abs(float(ffe_taps[1])) >= abs(float(ffe_taps[0]))
        and abs(float(ffe_taps[1])) >= abs(float(ffe_taps[2]))
    ):
        c_pre, c_main, c_post = float(ffe_taps[0]), float(ffe_taps[1]), float(ffe_taps[2])
        out += c_main * pulse
        if spu < pulse.size:
            out[:-spu] += c_pre * pulse[spu:]
            out[spu:] += c_post * pulse[:-spu]
        return out
    for k_t, tap in enumerate(ffe_taps):
        if k_t == 0:
            out += float(tap) * pulse
        else:
            sh = k_t * spu
            if sh < pulse.size:
                out[sh:] += float(tap) * pulse[:-sh]
    return out


def _dfe_limit_mv_for_tap(cfg: SiPiChannelSpec, tap_idx_1based: int) -> float:
    if cfg.dfe_tap_limits_v and tap_idx_1based - 1 < len(cfg.dfe_tap_limits_v):
        return max(0.0, float(cfg.dfe_tap_limits_v[tap_idx_1based - 1]) * 1000.0)
    return max(0.0, float(cfg.dfe_max_tap_v) * 1000.0)


def evaluate_multi_aggressor_crosstalk(
    fext_channels: Sequence[NetworkData | str | Path] | None = None,
    next_channels: Sequence[NetworkData | str | Path] | None = None,
    *,
    freq_hz: npt.NDArray[np.float64] | None = None,
    bit_rate_gbps: float = 112.0,
    modulation: Literal["nrz", "pam4"] = "pam4",
    v_swing_v: float = 0.8,
    rise_time_ps: float = 10.0,
    ctle_boost_db: float = 0.0,
    thru_nyq_mag_db: float | None = None,
    passivity_tol: float = 1e-4,
    differential: bool | None = None,
    diff_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute IEEE 802.3 uncorrelated power-sum FEXT/NEXT ICN & ICR with passivity guard."""
    fext_list = list(fext_channels or [])
    next_list = list(next_channels or [])
    if not fext_list and not next_list:
        return {
            "hard_violation": False,
            "n_fext": 0,
            "n_next": 0,
            "icn_fext_mv": 0.0,
            "icn_next_mv": 0.0,
            "icn_total_mv": 0.0,
            "ps_fext_nyq_db": None,
            "ps_next_nyq_db": None,
            "ps_xtalk_nyq_db": None,
            "icr_nyq_db": None,
        }

    f_baud_hz = bit_rate_gbps * (0.5 if modulation == "pam4" else 1.0) * 1e9
    f_nyq_hz = 0.5 * f_baud_hz
    half_amp_v = 0.5 * v_swing_v
    sigma_x_sq = ((5.0 / 9.0) if modulation == "pam4" else 1.0) * (half_amp_v**2)
    sigma_f = 0.35 / max(rise_time_ps * 1e-12, 1e-14)
    pairs = diff_pairs if diff_pairs is not None else [(1, 2), (3, 4)]

    def _accumulate(
        items: list[NetworkData | str | Path], label: str
    ) -> tuple[float, float, int, list[str], dict[str, Any] | None]:
        var_sum = 0.0
        ps_nyq_lin = 0.0
        nyq_count = 0
        nyq_warnings: list[str] = []
        for idx, item in enumerate(items):
            net = _load_channel_network(item, freqs_hz=freq_hz)
            sv_max = _max_singular_value_network(net)
            if not math.isfinite(sv_max) or sv_max > 1.0 + passivity_tol:
                return (
                    0.0,
                    0.0,
                    0,
                    [],
                    {
                        "hard_violation": True,
                        "exit_code": 2,
                        "aggressor_kind": label,
                        "aggressor_index": idx,
                        "passivity_sigma_max": None if not math.isfinite(sv_max) else sv_max,
                        "reason": (
                            f"HARD_VIOLATION: {label} aggressor #{idx} violates passivity "
                            f"(sigma_max={sv_max:.6g} > 1+{passivity_tol:g})."
                        ),
                    },
                )
            is_diff = (net.n_ports >= 4) if differential is None else differential
            if is_diff and net.n_ports >= 4:
                mm = _mixed_mode_at_50(net, pairs)
                h_agg = np.asarray(mm[:, 1, 0], dtype=np.complex128)
            else:
                h_agg = np.asarray(net.s[:, 1, 0], dtype=np.complex128)

            f_grid = np.linspace(
                max(float(net.freq_hz[0]), 0.0),
                min(float(net.freq_hz[-1]), f_baud_hz),
                257,
                dtype=np.float64,
            )
            mag_grid = np.interp(f_grid, net.freq_hz, np.abs(h_agg))
            g_tx_sq = (
                np.exp(-((f_grid / max(sigma_f, 1.0)) ** 2))
                if rise_time_ps > 0.0
                else np.ones_like(f_grid)
            )
            # One-sided PSD with factor of 2 and sinc^2(f / f_baud) pulse-shaping envelope.
            sinc_sq = np.sinc(f_grid / max(f_baud_hz, 1.0)) ** 2
            s_tx = (2.0 * sigma_x_sq / max(f_baud_hz, 1.0)) * sinc_sq * g_tx_sq
            h_rx_sq = (
                np.abs(
                    _apply_ctle(
                        f_grid,
                        np.ones_like(f_grid, dtype=np.complex128),
                        f_nyq_hz,
                        ctle_boost_db,
                    )
                )
                ** 2
            )
            var_sum += float(np.trapezoid(s_tx * (mag_grid**2) * h_rx_sq, f_grid))
            if float(net.freq_hz[0]) <= f_nyq_hz <= float(net.freq_hz[-1]):
                mag_nyq = float(np.interp(f_nyq_hz, net.freq_hz, np.abs(h_agg)))
                ps_nyq_lin += mag_nyq * mag_nyq
                nyq_count += 1
            else:
                nyq_warnings.append(
                    f"{label} aggressor #{idx} does not cover f_nyq={f_nyq_hz / 1e9:.4g} GHz "
                    f"(span [{float(net.freq_hz[0]) / 1e9:.4g}, "
                    f"{float(net.freq_hz[-1]) / 1e9:.4g}] GHz); skipped Nyquist sample."
                )
        return var_sum, ps_nyq_lin, nyq_count, nyq_warnings, None

    fext_var, fext_ps_lin, fext_nyq_n, fext_warn, err = _accumulate(fext_list, "FEXT")
    if err is not None:
        return err
    next_var, next_ps_lin, next_nyq_n, next_warn, err = _accumulate(next_list, "NEXT")
    if err is not None:
        return err

    icn_fext_mv = math.sqrt(max(0.0, fext_var)) * 1000.0
    icn_next_mv = math.sqrt(max(0.0, next_var)) * 1000.0
    icn_total_mv = math.sqrt(max(0.0, fext_var + next_var)) * 1000.0
    ps_fext_db = (10.0 * math.log10(max(fext_ps_lin, 1e-30))) if fext_nyq_n > 0 else None
    ps_next_db = (10.0 * math.log10(max(next_ps_lin, 1e-30))) if next_nyq_n > 0 else None
    tot_ps_lin = fext_ps_lin + next_ps_lin
    ps_xtalk_db = (
        (10.0 * math.log10(max(tot_ps_lin, 1e-30)))
        if (fext_nyq_n + next_nyq_n) > 0 and tot_ps_lin > 0.0
        else None
    )
    icr_nyq_db = (
        (thru_nyq_mag_db - ps_xtalk_db)
        if (thru_nyq_mag_db is not None and ps_xtalk_db is not None)
        else None
    )
    out: dict[str, Any] = {
        "hard_violation": False,
        "n_fext": len(fext_list),
        "n_next": len(next_list),
        "icn_fext_mv": round(icn_fext_mv, 6),
        "icn_next_mv": round(icn_next_mv, 6),
        "icn_total_mv": round(icn_total_mv, 6),
        "ps_fext_nyq_db": round(ps_fext_db, 6) if ps_fext_db is not None else None,
        "ps_next_nyq_db": round(ps_next_db, 6) if ps_next_db is not None else None,
        "ps_xtalk_nyq_db": round(ps_xtalk_db, 6) if ps_xtalk_db is not None else None,
        "icr_nyq_db": round(icr_nyq_db, 6) if icr_nyq_db is not None else None,
    }
    all_warnings = [*fext_warn, *next_warn]
    if all_warnings:
        out["warnings"] = all_warnings
    json.dumps(out, allow_nan=False)
    return out


def optimize_channel_equalizer(
    channel: NetworkData | str | Path,
    spec: SiPiChannelSpec | None = None,
    *,
    freqs_hz: npt.NDArray[np.float64] | None = None,
    xtalk_rms_mv: float = 0.0,
    fext_aggressors: Sequence[NetworkData | str | Path] | None = None,
    next_aggressors: Sequence[NetworkData | str | Path] | None = None,
) -> dict[str, Any]:
    """Deterministic joint CTLE + 3-tap Tx-FFE + clamped Rx-DFE equalizer optimizer."""
    cfg = spec if spec is not None else SiPiChannelSpec()
    net = _load_channel_network(channel, freqs_hz=freqs_hz)
    h_raw, s_refl, _, _, _ = _extract_channel_transfer(net, cfg)
    f_baud_gbps = cfg.bit_rate_gbps * (0.5 if cfg.modulation == "pam4" else 1.0)
    f_nyq_hz = 0.5 * f_baud_gbps * 1e9
    f_max_hz = float(net.freq_hz[-1])
    erl_db = compute_effective_return_loss_db(
        net.freq_hz,
        s_refl,
        baud_rate_gbaud=f_baud_gbps,
        rise_time_ps=cfg.rise_time_ps,
        der0=cfg.der0,
        samples_per_ui=cfg.samples_per_ui,
    )
    ui_s = 1.0 / (f_baud_gbps * 1e9)
    spu = cfg.samples_per_ui
    dt = ui_s / spu
    n_fft = 4096
    f_grid = np.asarray(np.fft.rfftfreq(n_fft, d=dt), dtype=np.float64)
    f_in = net.freq_hz
    half_amp_mv = 0.5 * cfg.v_swing_v * 1000.0
    level_scale = (1.0 / 3.0) if cfg.modulation == "pam4" else 1.0
    rx_psd_mv = math.sqrt(cfg.eta0_v2_per_ghz * (f_nyq_hz / 1e9)) * 1000.0
    delay_samples = min(
        n_fft // 8, max(4 * spu, int(math.ceil(4.0 * cfg.rise_time_ps * 1e-12 / dt)))
    )

    def _base_pulse(boost_db: float) -> npt.NDArray[np.float64]:
        h_eq = _apply_ctle(f_in, h_raw, f_nyq_hz, boost_db)
        imp = _causal_shift_impulse(
            f_in,
            h_eq,
            f_grid,
            n_fft=n_fft,
            dt=dt,
            rise_time_ps=cfg.rise_time_ps,
            f_max_hz=f_max_hz,
            delay_samples=delay_samples,
        )
        step = np.cumsum(imp)
        step_del = np.concatenate([np.zeros(spu, dtype=np.float64), step[:-spu]])
        return np.asarray((step - step_del) * half_amp_mv, dtype=np.float64)

    def _score_candidate(
        base_p: npt.NDArray[np.float64],
        ffe: tuple[float, float, float],
        n_dfe: int,
        boost_db: float,
        eff_xtalk_mv: float,
    ) -> tuple[float, float, list[float]]:
        p_eq = _apply_3tap_ffe(base_p, ffe, spu)
        pk = int(np.argmax(np.abs(p_eq[: n_fft // 2])))
        if p_eq[pk] < 0.0:
            p_eq = -p_eq
        main_mv = float(p_eq[pk])
        dfe_used: list[float] = []
        cursors: list[float] = []
        for off in range(-12, 24):
            if off == 0:
                continue
            idx = pk + off * spu
            if idx < 0 or idx >= n_fft // 2:
                continue
            val = float(p_eq[idx])
            if 0 < off <= n_dfe:
                lim_mv = _dfe_limit_mv_for_tap(cfg, off)
                cancel = math.copysign(min(abs(val), lim_mv), val)
                dfe_used.append(round(cancel, 4))
                val -= cancel
            cursors.append(val)
        isi_rms = math.sqrt(sum(c * c for c in cursors))
        isi_worst = sum(abs(c) for c in cursors)
        a_s = level_scale * main_mv
        com_val = _compute_com_value_db(
            a_sig_mv=a_s,
            isi_rms_mv=isi_rms,
            rx_psd_mv=rx_psd_mv,
            ctle_boost_db=boost_db,
            f_nyq_hz=f_nyq_hz,
            eff_noise_mv=cfg.noise_rms_mv,
            xtalk_rms_mv=eff_xtalk_mv,
            erl_db=erl_db,
            der0=cfg.der0,
        )
        pda_eye = max(0.0, 2.0 * (a_s - isi_worst - eff_xtalk_mv))
        return com_val, pda_eye, dfe_used

    has_aggressors = bool(fext_aggressors or next_aggressors)
    raw_nyq_mag_db = float(
        20.0 * math.log10(max(float(np.interp(f_nyq_hz, net.freq_hz, np.abs(h_raw))), 1e-12))
    )

    def _xtalk_for_boost(boost_db: float) -> float:
        if not has_aggressors:
            return xtalk_rms_mv
        xt = evaluate_multi_aggressor_crosstalk(
            fext_aggressors,
            next_aggressors,
            freq_hz=freqs_hz,
            bit_rate_gbps=cfg.bit_rate_gbps,
            modulation=cfg.modulation,
            v_swing_v=cfg.v_swing_v,
            rise_time_ps=cfg.rise_time_ps,
            ctle_boost_db=boost_db,
            thru_nyq_mag_db=raw_nyq_mag_db,
            differential=cfg.differential,
            diff_pairs=cfg.diff_pairs,
        )
        return float(xt["icn_total_mv"])

    ctle_grid = cfg.ctle_grid_db or [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    pre1_grid = cfg.ffe_pre1_grid or [-0.15, -0.10, -0.05, 0.0]
    post1_grid = cfg.ffe_post1_grid or [-0.25, -0.15, -0.08, 0.0]
    n_dfe_opt = cfg.dfe_taps if cfg.dfe_taps > 0 else 0

    base0 = _base_pulse(0.0)
    com_no_eq, eye_no_eq, _ = _score_candidate(
        base0, (0.0, 1.0, 0.0), 0, 0.0, _xtalk_for_boost(0.0)
    )

    best_key = (-1e12, -1e12)
    best_boost = 0.0
    best_ffe: tuple[float, float, float] = (0.0, 1.0, 0.0)
    best_dfe: list[float] = []
    n_eval = 0
    for b_db in ctle_grid:
        bp = _base_pulse(float(b_db))
        xt_b = _xtalk_for_boost(float(b_db))
        for pre1 in pre1_grid:
            for post1 in post1_grid:
                c_main = 1.0 - abs(float(pre1)) - abs(float(post1))
                if c_main <= 0.05:
                    continue
                ffe = (float(pre1), c_main, float(post1))
                com_v, eye_v, dfe_u = _score_candidate(bp, ffe, n_dfe_opt, float(b_db), xt_b)
                n_eval += 1
                key = (com_v, eye_v)
                if key > best_key:
                    best_key = key
                    best_boost = float(b_db)
                    best_ffe = ffe
                    best_dfe = dfe_u

    result: dict[str, Any] = {
        "optimal_ctle_db": round(best_boost, 4),
        "optimal_ffe_taps": [round(t, 6) for t in best_ffe],
        "ffe_l1_norm": round(sum(abs(t) for t in best_ffe), 6),
        "optimal_dfe_taps_mv": best_dfe,
        "com_opt_db": round(best_key[0], 4),
        "com_no_eq_db": round(com_no_eq, 4),
        "eq_gain_com_db": round(best_key[0] - com_no_eq, 4),
        "pda_eye_opt_mv": round(best_key[1], 4),
        "pda_eye_no_eq_mv": round(eye_no_eq, 4),
        "eq_gain_eye_mv": round(best_key[1] - eye_no_eq, 4),
        "n_candidates_evaluated": n_eval,
    }
    json.dumps(result, allow_nan=False)
    return result


def evaluate_si_pi_channel(
    channel: NetworkData | str | Path,
    spec: SiPiChannelSpec | None = None,
    *,
    freqs_hz: npt.NDArray[np.float64] | None = None,
    link_budget_noise_dbm: float | None = None,
    fext_aggressors: Sequence[NetworkData | str | Path] | None = None,
    next_aggressors: Sequence[NetworkData | str | Path] | None = None,
) -> CheckResult:
    """Run deterministic SI/PI transient eye-diagram & channel signoff verification."""
    cfg = spec if spec is not None else SiPiChannelSpec()
    is_active_subckt = (not isinstance(channel, NetworkData)) and _spice_has_controlled_sources(
        channel
    )
    net = _load_channel_network(channel, freqs_hz=freqs_hz)

    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 4:
        return CheckResult(
            rule_id="checks.si_pi.channel",
            category="si_pi",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: channel requires >= 4 finite strictly ascending frequencies.",
        )

    if cfg.passive and not is_active_subckt:
        sv_max = _max_singular_value_network(net)
        pas_tol = 1e-3
        if not math.isfinite(sv_max) or sv_max > 1.0 + pas_tol:
            return CheckResult(
                rule_id="checks.si_pi.channel",
                category="si_pi",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(sv_max, 6) if math.isfinite(sv_max) else None,
                limit=1.0 + pas_tol,
                margin=(1.0 + pas_tol - sv_max) if math.isfinite(sv_max) else None,
                units="sigma_max",
                provenance="Passive channel energy conservation axiom (sigma_max(S) <= 1).",
                message=(
                    f"HARD_VIOLATION: main channel violates passivity "
                    f"(sigma_max={sv_max:.6g} > {1.0 + pas_tol:.4f}); "
                    "refusing silent passivity enforcement."
                ),
                remediation_hint=(
                    "Fix non-passive channel S-parameters or set passive=False for active channels."
                ),
                details={
                    "reason_code": "CHANNEL_NON_PASSIVE",
                    "passivity_sigma_max": round(sv_max, 6) if math.isfinite(sv_max) else None,
                    "passivity_tol": pas_tol,
                },
            )

    f_baud_gbps = cfg.bit_rate_gbps * (0.5 if cfg.modulation == "pam4" else 1.0)
    f_nyq_hz = 0.5 * f_baud_gbps * 1e9
    f_max_hz = float(net.freq_hz[-1])
    if f_nyq_hz > f_max_hz * (1.0 + 1e-9):
        return CheckResult(
            rule_id="checks.si_pi.channel",
            category="si_pi",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: Nyquist frequency {f_nyq_hz / 1e9:.3f} GHz "
                f"({cfg.modulation.upper()} @ {cfg.bit_rate_gbps:g} Gbps) exceeds "
                f"channel f_max={f_max_hz / 1e9:.3f} GHz."
            ),
            details={
                "modulation": cfg.modulation,
                "f_nyq_ghz": f_nyq_hz / 1e9,
                "f_max_ghz": f_max_hz / 1e9,
            },
        )

    try:
        h_raw, s_refl, rl_nyq_db, scd21_nyq_db, mode_label = _extract_channel_transfer(
            net, cfg
        )
    except ValueError as exc:
        return CheckResult(
            rule_id="checks.si_pi.channel",
            category="si_pi",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: channel transfer extraction failed ({exc}).",
        )
    erl_db = compute_effective_return_loss_db(
        net.freq_hz,
        s_refl,
        baud_rate_gbaud=f_baud_gbps,
        rise_time_ps=cfg.rise_time_ps,
        der0=cfg.der0,
        samples_per_ui=cfg.samples_per_ui,
    )

    ui_s = 1.0 / (f_baud_gbps * 1e9)
    dt = ui_s / cfg.samples_per_ui
    n_fft = 4096
    f_grid = np.asarray(np.fft.rfftfreq(n_fft, d=dt), dtype=np.float64)
    f_in = net.freq_hz
    spu = cfg.samples_per_ui
    half_amp_mv = 0.5 * cfg.v_swing_v * 1000.0
    level_scale = (1.0 / 3.0) if cfg.modulation == "pam4" else 1.0

    # Optional Tx FFE normalization
    ffe_taps = list(cfg.tx_ffe_taps) if cfg.tx_ffe_taps else [1.0]
    ffe_norm = sum(abs(t) for t in ffe_taps)
    if ffe_norm > 1.0:
        ffe_taps = [t / ffe_norm for t in ffe_taps]

    # Wave W16: optional multi-aggressor FEXT/NEXT crosstalk evaluation & passivity guard
    raw_nyq_mag_db = float(
        20.0 * math.log10(max(float(np.interp(f_nyq_hz, net.freq_hz, np.abs(h_raw))), 1e-12))
    )
    xtalk_info = evaluate_multi_aggressor_crosstalk(
        fext_aggressors,
        next_aggressors,
        freq_hz=freqs_hz,
        bit_rate_gbps=cfg.bit_rate_gbps,
        modulation=cfg.modulation,
        v_swing_v=cfg.v_swing_v,
        rise_time_ps=cfg.rise_time_ps,
        ctle_boost_db=cfg.ctle_boost_db,
        thru_nyq_mag_db=raw_nyq_mag_db,
        differential=cfg.differential,
        diff_pairs=cfg.diff_pairs,
    )
    if xtalk_info.get("hard_violation"):
        return CheckResult(
            rule_id="checks.si_pi.channel",
            category="si_pi",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=xtalk_info.get("passivity_sigma_max"),
            limit=1.0,
            provenance="Multi-aggressor FEXT/NEXT passivity axiom guard.",
            message=str(xtalk_info["reason"]),
            remediation_hint="Fix non-passive aggressor S-parameters; never clamp passivity.",
            details=xtalk_info,
        )
    xtalk_rms_mv = float(xtalk_info["icn_total_mv"])
    has_xtalk = bool(xtalk_info["n_fext"] or xtalk_info["n_next"])

    eq_opt_info: dict[str, Any] | None = None
    if cfg.optimize_eq:
        eq_opt_info = optimize_channel_equalizer(
            net,
            cfg,
            freqs_hz=freqs_hz,
            xtalk_rms_mv=xtalk_rms_mv,
            fext_aggressors=fext_aggressors,
            next_aggressors=next_aggressors,
        )
        ffe_taps = list(eq_opt_info["optimal_ffe_taps"])

    delay_samples = min(
        n_fft // 8, max(4 * spu, int(math.ceil(4.0 * cfg.rise_time_ps * 1e-12 / dt)))
    )

    def _eval_eq(boost_db: float) -> tuple[
        npt.NDArray[np.complex128], npt.NDArray[np.float64], int, float, list[float], list[float]
    ]:
        h_eq_c = _apply_ctle(net.freq_hz, h_raw, f_nyq_hz, boost_db)
        imp_c = _causal_shift_impulse(
            f_in,
            h_eq_c,
            f_grid,
            n_fft=n_fft,
            dt=dt,
            rise_time_ps=cfg.rise_time_ps,
            f_max_hz=f_max_hz,
            delay_samples=delay_samples,
        )
        step_c = np.cumsum(imp_c)
        step_del = np.concatenate([np.zeros(spu, dtype=np.float64), step_c[:-spu]])
        pulse_c = _apply_3tap_ffe(step_c - step_del, ffe_taps, spu)
        pk_c = int(np.argmax(np.abs(pulse_c[: n_fft // 2])))
        ps_c = pulse_c * half_amp_mv
        if ps_c[pk_c] < 0.0:
            ps_c = -ps_c
        main_c = float(ps_c[pk_c])
        post_c: list[float] = []
        pre_c: list[float] = []
        for off in range(-12, 24):
            if off == 0:
                continue
            idx_c = pk_c + off * spu
            if idx_c < 0 or idx_c >= n_fft // 2:
                continue
            val = float(ps_c[idx_c])
            if off > 0 and off <= cfg.dfe_taps:
                dfe_lim_mv = _dfe_limit_mv_for_tap(cfg, off)
                val = math.copysign(max(0.0, abs(val) - dfe_lim_mv), val)
                post_c.append(val)
            elif off > 0:
                post_c.append(val)
            else:
                pre_c.append(val)
        return h_eq_c, ps_c, pk_c, main_c, pre_c, post_c

    preset_list = (
        [float(eq_opt_info["optimal_ctle_db"])]
        if eq_opt_info is not None
        else [float(p) for p in cfg.ctle_presets_db]
        if cfg.ctle_presets_db
        else [float(cfg.ctle_boost_db)]
    )
    best_com = -1e9
    best_boost = preset_list[0]
    best_tuple = _eval_eq(best_boost)
    eff_noise_mv = cfg.noise_rms_mv
    if link_budget_noise_dbm is not None and math.isfinite(link_budget_noise_dbm):
        p_w = 10.0 ** ((link_budget_noise_dbm - 30.0) / 10.0)
        eff_noise_mv = max(eff_noise_mv, math.sqrt(p_w * 50.0) * 1000.0)
    rx_psd_mv = math.sqrt(cfg.eta0_v2_per_ghz * (f_nyq_hz / 1e9)) * 1000.0
    for b_db in preset_list:
        cand = _eval_eq(b_db)
        _, _, _, m_c, pre_l, post_l = cand
        isi_r = math.sqrt(sum(c * c for c in (*pre_l, *post_l)))
        a_s = level_scale * m_c
        c_val = _compute_com_value_db(
            a_sig_mv=a_s,
            isi_rms_mv=isi_r,
            rx_psd_mv=rx_psd_mv,
            ctle_boost_db=b_db,
            f_nyq_hz=f_nyq_hz,
            eff_noise_mv=eff_noise_mv,
            xtalk_rms_mv=xtalk_rms_mv,
            erl_db=erl_db,
            der0=cfg.der0,
        )
        if c_val > best_com:
            best_com = c_val
            best_boost = b_db
            best_tuple = cand

    h_eq, p_signed, peak_idx, main_cursor_mv, pre_cursors, post_cursors = best_tuple

    # Recompute multi-aggressor crosstalk after CTLE optimization/selection so ICN & COM
    # reflect the actual chosen Rx CTLE filter response.
    if has_xtalk and abs(best_boost - cfg.ctle_boost_db) > 1e-6:
        xtalk_info = evaluate_multi_aggressor_crosstalk(
            fext_aggressors,
            next_aggressors,
            freq_hz=freqs_hz,
            bit_rate_gbps=cfg.bit_rate_gbps,
            modulation=cfg.modulation,
            v_swing_v=cfg.v_swing_v,
            rise_time_ps=cfg.rise_time_ps,
            ctle_boost_db=best_boost,
            thru_nyq_mag_db=raw_nyq_mag_db,
            differential=cfg.differential,
            diff_pairs=cfg.diff_pairs,
        )
        xtalk_rms_mv = float(xtalk_info["icn_total_mv"])
        isi_r_best = math.sqrt(sum(c * c for c in (*pre_cursors, *post_cursors)))
        best_com = _compute_com_value_db(
            a_sig_mv=level_scale * main_cursor_mv,
            isi_rms_mv=isi_r_best,
            rx_psd_mv=rx_psd_mv,
            ctle_boost_db=best_boost,
            f_nyq_hz=f_nyq_hz,
            eff_noise_mv=eff_noise_mv,
            xtalk_rms_mv=xtalk_rms_mv,
            erl_db=erl_db,
            der0=cfg.der0,
        )

    nyq_mag = float(np.interp(f_nyq_hz, net.freq_hz, np.abs(h_eq)))
    nyq_il_db = float(-20.0 * math.log10(max(nyq_mag, 1e-12)))
    cursors = [*pre_cursors, *post_cursors]
    isi_worst_mv = float(sum(abs(c) for c in cursors))
    isi_rms_mv = float(math.sqrt(sum(c * c for c in cursors)))
    a_sig_mv = level_scale * main_cursor_mv
    pda_eye_height_mv = float(max(0.0, 2.0 * (a_sig_mv - isi_worst_mv - xtalk_rms_mv)))
    com_db = float(best_com)

    # Deterministic fixed-seed PRBS eye opening with real symbol-by-symbol DFE feedback.
    rng = np.random.default_rng(cfg.seed)
    thresholds: tuple[float, ...]
    if cfg.modulation == "pam4":
        sym_levels = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=np.float64)
        bits = rng.choice(sym_levels, size=cfg.prbs_bits)
        thresholds = (-2.0 / 3.0 * main_cursor_mv, 0.0, 2.0 / 3.0 * main_cursor_mv)
    else:
        sym_levels = np.array([-1.0, 1.0], dtype=np.float64)
        bits = rng.choice(sym_levels, size=cfg.prbs_bits)
        thresholds = (0.0,)
    tx_up = np.zeros(cfg.prbs_bits * spu, dtype=np.float64)
    tx_up[::spu] = bits
    k_lo = max(0, peak_idx - 2 * spu)
    k_hi = min(n_fft, peak_idx + 12 * spu)
    kernel = p_signed[k_lo:k_hi]
    rx_sig = np.convolve(tx_up, kernel, mode="full")

    # Clamped DFE tap weights derived from post-cursor pulse response.
    dfe_weights_mv: list[float] = []
    for k_tap in range(1, cfg.dfe_taps + 1):
        idx_t = peak_idx + k_tap * spu
        raw_t = float(p_signed[idx_t]) if 0 <= idx_t < n_fft else 0.0
        lim_mv = _dfe_limit_mv_for_tap(cfg, k_tap)
        dfe_weights_mv.append(math.copysign(min(abs(raw_t), lim_mv), raw_t))

    start_sym = 16
    end_sym = cfg.prbs_bits - 8
    center_off = peak_idx - k_lo
    decisions = np.zeros(cfg.prbs_bits, dtype=np.float64)
    eye_rows = []
    for sym in range(cfg.prbs_bits):
        i0 = sym * spu + center_off - spu // 2
        if i0 < 0 or i0 + spu > rx_sig.size:
            continue
        seg = rx_sig[i0 : i0 + spu].copy()
        if dfe_weights_mv:
            fb_mv = 0.0
            for k_tap, w_mv in enumerate(dfe_weights_mv, start=1):
                if sym >= k_tap:
                    fb_mv += w_mv * float(decisions[sym - k_tap])
            seg -= fb_mv
        # Decision-directed slicer at UI center sample
        sample_mid = float(seg[spu // 2])
        if cfg.modulation == "pam4" and len(thresholds) == 3:
            if sample_mid < thresholds[0]:
                decisions[sym] = -1.0
            elif sample_mid < thresholds[1]:
                decisions[sym] = -1.0 / 3.0
            elif sample_mid < thresholds[2]:
                decisions[sym] = 1.0 / 3.0
            else:
                decisions[sym] = 1.0
        else:
            decisions[sym] = 1.0 if sample_mid >= 0.0 else -1.0
        if start_sym <= sym < end_sym:
            eye_rows.append(seg)
    eye_mat = np.asarray(eye_rows, dtype=np.float64)

    openings_per_eye: list[np.ndarray] = []
    for thr in thresholds:
        op_arr = np.zeros(spu, dtype=np.float64)
        for col in range(spu):
            vals = eye_mat[:, col]
            pos = vals[vals > thr]
            neg = vals[vals < thr]
            if pos.size > 0 and neg.size > 0:
                op_arr[col] = max(0.0, float(np.min(pos) - np.max(neg)))
        openings_per_eye.append(op_arr)
    openings = np.min(np.stack(openings_per_eye, axis=0), axis=0)
    eye_heights_mv = [round(float(np.max(arr)), 3) for arr in openings_per_eye]
    best_col = int(np.argmax(openings))
    eye_height_mv = (
        float(max(0.0, openings[best_col] - 2.0 * xtalk_rms_mv))
        if has_xtalk
        else float(openings[best_col])
    )
    open_mask = openings > 0.0
    if open_mask[best_col]:
        lo_c = best_col
        while lo_c > 0 and open_mask[lo_c - 1]:
            lo_c -= 1
        hi_c = best_col
        while hi_c < spu - 1 and open_mask[hi_c + 1]:
            hi_c += 1
        eye_width_ui = float((hi_c - lo_c + 1) / spu)
    else:
        eye_width_ui = 0.0

    denom_mv = math.sqrt(
        isi_rms_mv * isi_rms_mv + eff_noise_mv * eff_noise_mv + xtalk_rms_mv * xtalk_rms_mv + 1e-18
    )
    com_snr_db = float(20.0 * math.log10(max(a_sig_mv, 1e-6) / denom_mv))

    issues: list[str] = []
    if eye_height_mv < cfg.min_eye_height_mv:
        issues.append(f"eye_height={eye_height_mv:.1f} mV < {cfg.min_eye_height_mv:.1f} mV")
    if eye_width_ui < cfg.min_eye_width_ui:
        issues.append(f"eye_width={eye_width_ui:.3f} UI < {cfg.min_eye_width_ui:.3f} UI")
    if com_snr_db < cfg.min_com_snr_db:
        issues.append(f"com_snr={com_snr_db:.2f} dB < {cfg.min_com_snr_db:.2f} dB")
    if cfg.min_com_db is not None and com_db < cfg.min_com_db:
        issues.append(f"com={com_db:.2f} dB < {cfg.min_com_db:.2f} dB")
    if cfg.min_erl_db is not None and erl_db < cfg.min_erl_db:
        issues.append(f"erl={erl_db:.2f} dB < {cfg.min_erl_db:.2f} dB")
    if cfg.max_il_nyquist_db is not None and nyq_il_db > cfg.max_il_nyquist_db:
        issues.append(f"nyquist_il={nyq_il_db:.2f} dB > {cfg.max_il_nyquist_db:.2f} dB")
    if cfg.max_icn_total_mv is not None and xtalk_rms_mv > cfg.max_icn_total_mv:
        issues.append(f"icn_total={xtalk_rms_mv:.3f} mV > {cfg.max_icn_total_mv:.3f} mV")
    if (
        cfg.min_icr_nyq_db is not None
        and xtalk_info["icr_nyq_db"] is not None
        and float(xtalk_info["icr_nyq_db"]) < cfg.min_icr_nyq_db
    ):
        issues.append(
            f"icr_nyq={float(xtalk_info['icr_nyq_db']):.2f} dB < {cfg.min_icr_nyq_db:.2f} dB"
        )

    status = CheckStatus.FAIL if issues else CheckStatus.PASS
    margin_mv = eye_height_mv - cfg.min_eye_height_mv
    details: dict[str, Any] = {
        "schema_version": "1.0",
        "status": status.value,
        "modulation": cfg.modulation,
        "channel_mode": mode_label,
        "bit_rate_gbps": cfg.bit_rate_gbps,
        "baud_rate_gbaud": round(f_baud_gbps, 4),
        "nyquist_ghz": round(f_nyq_hz / 1e9, 4),
        "nyquist_il_db": round(nyq_il_db, 3),
        "rl_nyquist_db": round(rl_nyq_db, 3),
        "erl_db": round(erl_db, 3),
        "com_db": round(com_db, 3),
        "scd21_nyquist_db": round(scd21_nyq_db, 3) if scd21_nyq_db is not None else None,
        "eye_height_mv": round(eye_height_mv, 3),
        "eye_heights_mv": eye_heights_mv,
        "pda_eye_height_mv": round(pda_eye_height_mv, 3),
        "eye_width_ui": round(eye_width_ui, 4),
        "jitter_margin_ui": round(eye_width_ui, 4),
        "main_cursor_mv": round(main_cursor_mv, 3),
        "isi_worst_mv": round(isi_worst_mv, 3),
        "isi_rms_mv": round(isi_rms_mv, 3),
        "noise_rms_mv": round(eff_noise_mv, 3),
        "com_snr_db": round(com_snr_db, 3),
        "ctle_boost_db": cfg.ctle_boost_db,
        "best_ctle_boost_db": round(best_boost, 3),
        "dfe_taps": cfg.dfe_taps,
        "crosstalk_included": has_xtalk,
        "icn_fext_mv": xtalk_info["icn_fext_mv"],
        "icn_next_mv": xtalk_info["icn_next_mv"],
        "icn_total_mv": xtalk_info["icn_total_mv"],
        "ps_fext_nyq_db": xtalk_info["ps_fext_nyq_db"],
        "ps_next_nyq_db": xtalk_info["ps_next_nyq_db"],
        "icr_nyq_db": xtalk_info["icr_nyq_db"],
        "eq_optimization": eq_opt_info,
        "optimal_ctle_db": eq_opt_info["optimal_ctle_db"] if eq_opt_info else None,
        "optimal_ffe_taps": eq_opt_info["optimal_ffe_taps"] if eq_opt_info else None,
        "optimal_dfe_taps_mv": eq_opt_info["optimal_dfe_taps_mv"] if eq_opt_info else None,
        "eq_gain_com_db": eq_opt_info["eq_gain_com_db"] if eq_opt_info else None,
        "eq_gain_eye_mv": eq_opt_info["eq_gain_eye_mv"] if eq_opt_info else None,
        "prbs_bits": cfg.prbs_bits,
        "seed": cfg.seed,
        "derived": True,
        "approximation": "simplified_analytical_com_erl",
    }
    json.dumps(details, allow_nan=False)
    return CheckResult(
        rule_id="checks.si_pi.channel",
        category="si_pi",
        tier=VerdictTier.SPEC_ASSERTION,
        status=status,
        measured=round(eye_height_mv, 3),
        limit=cfg.min_eye_height_mv,
        margin=round(margin_mv, 3),
        units="mV",
        provenance=(
            "SI/PI causal pulse response + simplified analytical COM/ERL approximation "
            "+ PRBS eye signoff."
        ),
        message=(
            f"SI/PI {mode_label} {cfg.modulation.upper()} @ {cfg.bit_rate_gbps:g} Gbps: "
            f"eye={eye_height_mv:.1f} mV / {eye_width_ui:.2f} UI, "
            f"COM={com_db:.2f} dB, ERL={erl_db:.2f} dB, "
            f"IL@Nyq={nyq_il_db:.2f} dB, COM-SNR={com_snr_db:.2f} dB."
            + (f" Violations: {'; '.join(issues)}." if issues else "")
        ),
        remediation_hint=(
            "Tune Tx FFE / Rx CTLE / DFE, reduce insertion loss, or improve return loss."
            if issues
            else None
        ),
        details=details,
    )
