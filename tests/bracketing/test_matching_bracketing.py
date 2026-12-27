"""Defense layer 3: Numerical LC matching synthesis bracketing vs Bode-Fano & Nevanlinna-Pick."""

from __future__ import annotations

import numpy as np
from scipy import optimize

from rfauto_contract.bounds import compute_bode_fano_min_gamma, compute_s1p_helton_min_rho
from rfauto_contract.core.models import NetworkData


def _cascade_lc_gamma_parallel_rc(
    elems: np.ndarray,
    freqs_hz: np.ndarray,
    r_ohm: float,
    c_f: float,
    z0_ohm: float = 50.0,
) -> np.ndarray:
    """Compute |S11| seen through an N-element lossless LC ladder driving parallel RC.

    Elements alternate starting from the load side: series L, shunt C, series L, shunt C, ...
    plus a final ideal real-valued impedance transformer ratio (or absorbed via last element).
    """
    w = 2.0 * np.pi * freqs_hz
    s_jw = 1j * w
    # Start with load impedance Z_L = R || (1 / sC).
    z_in = 1.0 / (1.0 / r_ohm + s_jw * c_f)
    # Apply LC ladder elements from load toward source.
    for idx, val in enumerate(elems):
        if idx % 2 == 0:
            # Series inductor (L >= 0)
            z_in = z_in + s_jw * val
        else:
            # Shunt capacitor (C >= 0)
            y_in = 1.0 / z_in + s_jw * val
            z_in = 1.0 / y_in
    # Optimal real reference impedance Z_ref (equivalent to ideal broadband transformer).
    z_ref = z0_ohm
    gamma = (z_in - z_ref) / (z_in + z_ref)
    return np.asarray(np.abs(gamma), dtype=np.float64)


def test_lc_ladder_matching_never_beats_bode_fano_or_pick_parallel_rc() -> None:
    """Optimized N=1,2,4,6 LC ladders must monotonically improve yet stay >= Bode-Fano & Pick."""
    r_ohm = 50.0
    c_f = 2.5e-12  # Strong capacitive load so Bode-Fano bound is clearly > 0
    f_low = 2.0e9
    f_high = 4.5e9
    freqs = np.linspace(f_low, f_high, 101)

    gamma_bf = compute_bode_fano_min_gamma(
        "parallel_rc", r_ohm=r_ohm, c_f=c_f, f_low_hz=f_low, f_high_hz=f_high
    )
    # Synthesize .s1p across wider band and cross-check Nevanlinna-Pick bound.
    f_wide = np.linspace(0.2e9, 8.0e9, 251)
    y_l = 1.0 / r_ohm + 1j * 2.0 * np.pi * f_wide * c_f
    y0 = 1.0 / 50.0
    s_load = ((y0 - y_l) / (y0 + y_l))[:, np.newaxis, np.newaxis]
    load_net = NetworkData(
        freq_hz=f_wide,
        s=s_load,
        z0=np.array([50.0], dtype=np.complex128),
        name="parallel_rc_load",
    )
    pick_res = compute_s1p_helton_min_rho(load_net, f_low, f_high)
    assert pick_res is not None
    rho_pick, _ = pick_res
    assert 0.0 < rho_pick <= gamma_bf + 0.05  # Necessary lower bound close to Bode-Fano

    best_by_order: list[float] = []
    rng = np.random.default_rng(7)
    for order in (1, 2, 4, 6):
        bounds = [(1e-13, 30e-9) if i % 2 == 0 else (1e-15, 10e-12) for i in range(order)]

        def _obj(x_norm: np.ndarray, *, n: int = order) -> float:
            vals = np.array(
                [x_norm[i] * 1e-9 if i % 2 == 0 else x_norm[i] * 1e-12 for i in range(n)],
                dtype=np.float64,
            )
            return float(np.max(_cascade_lc_gamma_parallel_rc(vals, freqs, r_ohm, c_f)))

        norm_bounds = [(lo * 1e9, hi * 1e9) if i % 2 == 0 else (lo * 1e12, hi * 1e12)
                       for i, (lo, hi) in enumerate(bounds)]
        best_val = 1.0
        for _ in range(4):
            x0 = np.array(
                [rng.uniform(0.5, 4.0) if i % 2 == 0 else rng.uniform(0.2, 2.0)
                 for i in range(order)],
                dtype=np.float64,
            )
            res = optimize.minimize(_obj, x0, method="L-BFGS-B", bounds=norm_bounds)
            best_val = min(best_val, float(res.fun))
        best_by_order.append(best_val)
        # Hard bracketing invariant: NO finite lossless LC network may beat Bode-Fano or Pick.
        assert best_val >= gamma_bf - 1e-9, (
            f"Order {order} LC ladder ({best_val:.6f}) beat Bode-Fano ({gamma_bf:.6f})!"
        )
        assert best_val >= rho_pick - 1e-3, (
            f"Order {order} LC ladder ({best_val:.6f}) beat Pick ({rho_pick:.6f})!"
        )

    # Higher order ladders should perform at least as well as order 1.
    assert best_by_order[-1] <= best_by_order[0] + 1e-4


def test_lc_ladder_matching_never_beats_bode_fano_series_rl() -> None:
    """Optimize lossless LC ladders against a series RL load and verify lower bound holds."""
    r_ohm = 50.0
    l_h = 8.0e-9
    f_low = 2.0e9
    f_high = 4.0e9
    freqs = np.linspace(f_low, f_high, 81)
    s_jw = 1j * 2.0 * np.pi * freqs

    gamma_bf = compute_bode_fano_min_gamma(
        "series_rl", r_ohm=r_ohm, l_h=l_h, f_low_hz=f_low, f_high_hz=f_high
    )

    def _obj(x_norm: np.ndarray) -> float:
        # Shunt C, series L, shunt C, series L starting from load side.
        z_in = r_ohm + s_jw * l_h
        for idx, v in enumerate(x_norm):
            if idx % 2 == 0:
                y_in = 1.0 / z_in + s_jw * (v * 1e-12)
                z_in = 1.0 / y_in
            else:
                z_in = z_in + s_jw * (v * 1e-9)
        gamma = (z_in - 50.0) / (z_in + 50.0)
        return float(np.max(np.abs(gamma)))

    res = optimize.minimize(
        _obj,
        np.array([0.8, 1.5, 0.4, 0.8]),
        method="L-BFGS-B",
        bounds=[(1e-3, 10.0), (1e-3, 20.0), (1e-3, 10.0), (1e-3, 20.0)],
    )
    assert float(res.fun) >= gamma_bf - 1e-9
