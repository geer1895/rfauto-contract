"""Read-only SI/PI transient eye-diagram & channel signoff contract.

Supports 2-port single-ended and 4-port differential Touchstone networks (.s2p/.s4p)
plus read-only parsing of passive SPICE ``.subckt`` macromodels (both ``LAPLACE``
controlled sources and passive Foster RLGC R/L/C/G networks via exact nodal MNA).
Never mutates source files and never applies silent passivity enforcement.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from rfauto_contract.checks.mask_assertions import compute_mixed_mode_s
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData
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
        text = Path(subckt_source).read_text(encoding="utf-8")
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

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("*") or line.lower().startswith(".ends"):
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
        m_lap = _LAPLACE_RE.match(line)
        if m_lap:
            r_idx = int(m_lap.group(1))
            c_idx = int(m_lap.group(2))
            laplace_entries.append((r_idx, c_idx, m_lap.group(3)))
            continue
        parts = line.split()
        if len(parts) >= 4 and parts[0][0].upper() in ("R", "L", "C", "G"):
            kind = parts[0][0].upper()
            n1 = parts[1].lower()
            n2 = parts[2].lower()
            try:
                val = _parse_spice_number(parts[3])
            except ValueError:
                continue
            rlgc_entries.append((kind, n1, n2, val))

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

    if rlgc_entries and port_nodes:
        # Exact complex nodal MNA + Kron reduction to port admittance Y_port(jw).
        p_low = [p.lower() for p in port_nodes]
        n_ports = len(p_low)
        all_nodes: list[str] = list(p_low)
        for _, n1, n2, _ in rlgc_entries:
            for nd in (n1, n2):
                if nd != ref_node and nd != "0" and nd not in all_nodes:
                    all_nodes.append(nd)
        n_tot = len(all_nodes)
        node_idx = {nd: i for i, nd in enumerate(all_nodes)}
        y_all = np.zeros((freqs.size, n_tot, n_tot), dtype=np.complex128)

        for kind, n1, n2, val in rlgc_entries:
            if kind == "R":
                y_br = np.full(freqs.size, 1.0 / max(val, 1e-18), dtype=np.complex128)
            elif kind == "G":
                y_br = np.full(freqs.size, val, dtype=np.complex128)
            elif kind == "C":
                y_br = np.asarray(s_jw * val, dtype=np.complex128)
            else:  # L
                den_l = s_jw * val
                y_br = np.asarray(
                    1.0 / np.where(np.abs(den_l) > 1e-18, den_l, 1e-18),
                    dtype=np.complex128,
                )
            i1 = node_idx.get(n1)
            i2 = node_idx.get(n2)
            if i1 is not None:
                y_all[:, i1, i1] += y_br
            if i2 is not None:
                y_all[:, i2, i2] += y_br
            if i1 is not None and i2 is not None:
                y_all[:, i1, i2] -= y_br
                y_all[:, i2, i1] -= y_br

        eye_p = np.eye(n_ports, dtype=np.complex128)
        s_mat = np.zeros((freqs.size, n_ports, n_ports), dtype=np.complex128)
        for k in range(freqs.size):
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

    raise ValueError("SPICE .subckt contains neither LAPLACE nor passive Foster RLGC elements.")


class SiPiChannelSpec(BaseModel):
    """Strict configuration for SI/PI transient eye-diagram & channel signoff."""

    model_config = ConfigDict(extra="forbid")

    bit_rate_gbps: float = Field(default=10.0, gt=0.0)
    v_swing_v: float = Field(default=1.0, gt=0.0)
    rise_time_ps: float = Field(default=20.0, ge=0.0)
    ctle_boost_db: float = Field(default=0.0, ge=0.0, le=20.0)
    min_eye_height_mv: float = Field(default=100.0, ge=0.0)
    min_eye_width_ui: float = Field(default=0.35, gt=0.0, le=1.0)
    max_il_nyquist_db: float | None = Field(default=None, ge=0.0)
    min_com_snr_db: float = Field(default=6.0, ge=0.0)
    noise_rms_mv: float = Field(default=2.0, ge=0.0)
    differential: bool | None = None
    diff_pairs: list[tuple[int, int]] = Field(default_factory=lambda: [(1, 2), (3, 4)])
    prbs_bits: int = Field(default=255, ge=31, le=2047)
    seed: int = 42
    samples_per_ui: int = Field(default=32, ge=8, le=128)


def _extract_channel_transfer(
    net: NetworkData, spec: SiPiChannelSpec
) -> tuple[npt.NDArray[np.complex128], float, float | None, str]:
    """Return (H(f), rl_nyq_db, scd21_nyq_db, mode_label)."""
    is_diff = (net.n_ports >= 4) if spec.differential is None else spec.differential
    f_nyq_hz = 0.5 * spec.bit_rate_gbps * 1e9
    idx_nyq = int(np.argmin(np.abs(net.freq_hz - f_nyq_hz)))
    if is_diff and net.n_ports >= 4:
        mm = compute_mixed_mode_s(net.s, spec.diff_pairs)
        h_f = mm[:, 1, 0]  # SDD21
        rl_nyq = float(-20.0 * math.log10(max(abs(complex(mm[idx_nyq, 0, 0])), 1e-12)))
        scd_nyq = float(20.0 * math.log10(max(abs(complex(mm[idx_nyq, 2, 0])), 1e-12)))
        return np.asarray(h_f, dtype=np.complex128), rl_nyq, scd_nyq, "differential_sdd21"
    if net.n_ports < 2:
        raise ValueError("SI/PI channel evaluation requires at least 2 ports.")
    h_f = net.s[:, 1, 0]
    rl_nyq = float(-20.0 * math.log10(max(abs(complex(net.s[idx_nyq, 0, 0])), 1e-12)))
    return np.asarray(h_f, dtype=np.complex128), rl_nyq, None, "single_ended_s21"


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


def evaluate_si_pi_channel(
    channel: NetworkData | str | Path,
    spec: SiPiChannelSpec | None = None,
    *,
    freqs_hz: npt.NDArray[np.float64] | None = None,
    link_budget_noise_dbm: float | None = None,
) -> CheckResult:
    """Run deterministic SI/PI transient eye-diagram & channel signoff verification."""
    cfg = spec if spec is not None else SiPiChannelSpec()
    if isinstance(channel, NetworkData):
        net = channel
    else:
        p = Path(channel) if (isinstance(channel, Path) or "\n" not in str(channel)) else None
        if p is not None and p.suffix.lower() in (".sp", ".subckt", ".cir", ".inc", ".spice"):
            net = parse_spice_subckt_to_network(p, freq_hz=freqs_hz)
        elif isinstance(channel, str) and ".subckt" in channel.lower():
            net = parse_spice_subckt_to_network(channel, freq_hz=freqs_hz)
        else:
            net = load_touchstone(channel)

    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 4:
        return CheckResult(
            rule_id="checks.si_pi.channel",
            category="si_pi",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: channel requires >= 4 finite strictly ascending frequencies.",
        )

    f_nyq_hz = 0.5 * cfg.bit_rate_gbps * 1e9
    f_max_hz = float(net.freq_hz[-1])
    if f_nyq_hz > f_max_hz * (1.0 + 1e-9):
        return CheckResult(
            rule_id="checks.si_pi.channel",
            category="si_pi",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: Nyquist frequency {f_nyq_hz / 1e9:.3f} GHz exceeds "
                f"channel f_max={f_max_hz / 1e9:.3f} GHz."
            ),
            details={"f_nyq_ghz": f_nyq_hz / 1e9, "f_max_ghz": f_max_hz / 1e9},
        )

    h_raw, rl_nyq_db, scd21_nyq_db, mode_label = _extract_channel_transfer(net, cfg)
    h_eq = _apply_ctle(net.freq_hz, h_raw, f_nyq_hz, cfg.ctle_boost_db)

    nyq_mag = float(np.interp(f_nyq_hz, net.freq_hz, np.abs(h_eq)))
    nyq_il_db = float(-20.0 * math.log10(max(nyq_mag, 1e-12)))

    # Uniform time/frequency grid matched to samples_per_ui
    ui_s = 1.0 / (cfg.bit_rate_gbps * 1e9)
    dt = ui_s / cfg.samples_per_ui
    n_fft = 4096
    f_grid = np.fft.rfftfreq(n_fft, d=dt)
    f_in = net.freq_hz

    h_re = np.interp(f_grid, f_in, h_eq.real, left=float(h_eq[0].real), right=0.0)
    h_im = np.interp(f_grid, f_in, h_eq.imag, left=0.0, right=0.0)
    # Extrapolate DC real value cleanly; force zero imaginary at DC.
    if float(f_in[0]) > 0.0:
        lo_m = f_grid < float(f_in[0])
        h_re[lo_m] = float(np.abs(h_eq[0])) * np.cos(0.0 if h_eq[0].real >= 0 else math.pi)
        h_im[lo_m] = 0.0
    h_im[0] = 0.0

    # Gaussian tx edge filter matching rise_time_ps (20%-80% ~= 0.2563/f_bw) + smooth stopband
    if cfg.rise_time_ps > 0.0:
        tr_s = cfg.rise_time_ps * 1e-12
        sigma_f = 0.35 / max(tr_s, 1e-14)
        g_tx = np.exp(-0.5 * (f_grid / max(sigma_f, 1.0)) ** 2)
    else:
        g_tx = np.ones_like(f_grid)
    # Smoothly roll off beyond channel f_max
    taper = np.where(
        f_grid <= f_max_hz,
        1.0,
        np.exp(-0.5 * ((f_grid - f_max_hz) / max(0.15 * f_max_hz, 1.0)) ** 2),
    )
    h_u = (h_re + 1j * h_im) * g_tx * taper

    # Compute causal impulse & non-wrapping single-bit pulse response p(t) = s(t) - s(t - T_UI)
    imp = np.fft.irfft(h_u, n=n_fft)
    step = np.cumsum(imp)
    spu = cfg.samples_per_ui
    step_delayed = np.concatenate([np.zeros(spu, dtype=np.float64), step[:-spu]])
    pulse = step - step_delayed
    peak_idx = int(np.argmax(np.abs(pulse[: n_fft // 2])))
    # Optimal UI sampling phase maximizes main cursor
    half_amp_mv = 0.5 * cfg.v_swing_v * 1000.0
    p_signed = pulse * half_amp_mv
    if p_signed[peak_idx] < 0.0:
        p_signed = -p_signed

    # Extract UI-spaced cursors around peak_idx for Peak Distortion Analysis (PDA)
    cursor_offsets = range(-12, 24)
    cursors: list[float] = []
    main_cursor_mv = 0.0
    for off in cursor_offsets:
        idx = peak_idx + off * spu
        if idx < 0 or idx >= n_fft // 2:
            continue
        val = float(p_signed[idx])
        if off == 0:
            main_cursor_mv = val
        else:
            cursors.append(val)
    isi_worst_mv = float(sum(abs(c) for c in cursors))
    isi_rms_mv = float(math.sqrt(sum(c * c for c in cursors)))
    pda_eye_height_mv = float(max(0.0, 2.0 * (main_cursor_mv - isi_worst_mv)))

    # Deterministic fixed-seed PRBS eye opening
    rng = np.random.default_rng(cfg.seed)
    bits = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=cfg.prbs_bits)
    tx_up = np.zeros(cfg.prbs_bits * cfg.samples_per_ui, dtype=np.float64)
    tx_up[:: cfg.samples_per_ui] = bits
    # Convolve with truncated causal pulse kernel covering peak_idx
    k_lo = max(0, peak_idx - 2 * cfg.samples_per_ui)
    k_hi = min(n_fft, peak_idx + 12 * cfg.samples_per_ui)
    kernel = p_signed[k_lo:k_hi]
    rx_sig = np.convolve(tx_up, kernel, mode="full")
    # Discard warmup symbols and fold onto 1-UI eye grid
    start_sym = 16
    end_sym = cfg.prbs_bits - 8
    center_off = peak_idx - k_lo
    eye_rows = []
    for sym in range(start_sym, end_sym):
        i0 = sym * spu + center_off - spu // 2
        if i0 >= 0 and i0 + spu <= rx_sig.size:
            eye_rows.append(rx_sig[i0 : i0 + spu])
    eye_mat = np.asarray(eye_rows, dtype=np.float64)

    openings = np.zeros(spu, dtype=np.float64)
    for col in range(spu):
        vals = eye_mat[:, col]
        pos = vals[vals > 0.0]
        neg = vals[vals < 0.0]
        if pos.size > 0 and neg.size > 0:
            openings[col] = max(0.0, float(np.min(pos) - np.max(neg)))
    best_col = int(np.argmax(openings))
    eye_height_mv = float(openings[best_col])
    # Eye width = contiguous fraction of UI with opening > 0 around best_col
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

    # Noise term (optional linkage from link budget MDS/noise floor in dBm at 50 Ohm)
    eff_noise_mv = cfg.noise_rms_mv
    if link_budget_noise_dbm is not None and math.isfinite(link_budget_noise_dbm):
        p_w = 10.0 ** ((link_budget_noise_dbm - 30.0) / 10.0)
        eff_noise_mv = max(eff_noise_mv, math.sqrt(p_w * 50.0) * 1000.0)

    denom_mv = math.sqrt(isi_rms_mv * isi_rms_mv + eff_noise_mv * eff_noise_mv + 1e-18)
    com_snr_db = float(20.0 * math.log10(max(main_cursor_mv, 1e-6) / denom_mv))

    issues: list[str] = []
    if eye_height_mv < cfg.min_eye_height_mv:
        issues.append(f"eye_height={eye_height_mv:.1f} mV < {cfg.min_eye_height_mv:.1f} mV")
    if eye_width_ui < cfg.min_eye_width_ui:
        issues.append(f"eye_width={eye_width_ui:.3f} UI < {cfg.min_eye_width_ui:.3f} UI")
    if com_snr_db < cfg.min_com_snr_db:
        issues.append(f"com_snr={com_snr_db:.2f} dB < {cfg.min_com_snr_db:.2f} dB")
    if cfg.max_il_nyquist_db is not None and nyq_il_db > cfg.max_il_nyquist_db:
        issues.append(f"nyquist_il={nyq_il_db:.2f} dB > {cfg.max_il_nyquist_db:.2f} dB")

    status = CheckStatus.FAIL if issues else CheckStatus.PASS
    margin_mv = eye_height_mv - cfg.min_eye_height_mv
    details: dict[str, Any] = {
        "channel_mode": mode_label,
        "bit_rate_gbps": cfg.bit_rate_gbps,
        "nyquist_ghz": round(f_nyq_hz / 1e9, 4),
        "nyquist_il_db": round(nyq_il_db, 3),
        "rl_nyquist_db": round(rl_nyq_db, 3),
        "scd21_nyquist_db": round(scd21_nyq_db, 3) if scd21_nyq_db is not None else None,
        "eye_height_mv": round(eye_height_mv, 3),
        "pda_eye_height_mv": round(pda_eye_height_mv, 3),
        "eye_width_ui": round(eye_width_ui, 4),
        "jitter_margin_ui": round(eye_width_ui, 4),
        "main_cursor_mv": round(main_cursor_mv, 3),
        "isi_worst_mv": round(isi_worst_mv, 3),
        "isi_rms_mv": round(isi_rms_mv, 3),
        "noise_rms_mv": round(eff_noise_mv, 3),
        "com_snr_db": round(com_snr_db, 3),
        "ctle_boost_db": cfg.ctle_boost_db,
        "prbs_bits": cfg.prbs_bits,
        "seed": cfg.seed,
        "derived": True,
    }
    return CheckResult(
        rule_id="checks.si_pi.channel",
        category="si_pi",
        tier=VerdictTier.SPEC_ASSERTION,
        status=status,
        measured=round(eye_height_mv, 3),
        limit=cfg.min_eye_height_mv,
        margin=round(margin_mv, 3),
        units="mV",
        provenance="SI/PI causal pulse response + PDA + deterministic PRBS eye signoff.",
        message=(
            f"SI/PI {mode_label} @ {cfg.bit_rate_gbps:g} Gbps: "
            f"eye={eye_height_mv:.1f} mV / {eye_width_ui:.2f} UI, "
            f"IL@Nyq={nyq_il_db:.2f} dB, COM-SNR={com_snr_db:.2f} dB."
            + (f" Violations: {'; '.join(issues)}." if issues else "")
        ),
        remediation_hint=(
            "Enable CTLE boost, shorten trace/via loss, or improve channel return loss."
            if issues
            else None
        ),
        details=details,
    )
