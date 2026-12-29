"""Single-file inspection, cross-solver diff, L-match synthesis & offline export routes."""

from __future__ import annotations

from typing import Any

import numpy as np

from rfauto_contract.checks.arbitration import _build_symmetric_overlap_grid, arbitrate_solvers
from rfauto_contract.core.models import ContractReport
from rfauto_contract.core.ports import detect_input_port, select_dominant_transmission_pair
from rfauto_contract.core.units import parse_bool
from rfauto_contract.engine.cache import hash_file_sha256
from rfauto_contract.engine.runner import diff_networks
from rfauto_contract.io.touchstone import TouchstoneLoadError
from rfauto_contract.reporters.charts import extract_interactive_chart_data
from rfauto_contract.reporters.html_singlefile import SingleFileHtmlReporter
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.matching import synthesize_l_match
from rfauto_contract.web.routes.common import DIAG_CACHE, json_resp, load_net_from_payload


def _compute_pair_metrics(base_net: Any, cand_net: Any) -> list[dict[str, Any]]:
    if (
        base_net.n_ports != cand_net.n_ports
        or not base_net.is_finite
        or not cand_net.is_finite
        or not base_net.is_freq_strictly_ascending
        or not cand_net.is_freq_strictly_ascending
    ):
        return []
    f_lo = max(float(base_net.freq_hz[0]), float(cand_net.freq_hz[0]))
    f_hi = min(float(base_net.freq_hz[-1]), float(cand_net.freq_hz[-1]))
    if f_lo >= f_hi:
        return []
    grid, _, _ = _build_symmetric_overlap_grid(base_net.freq_hz, cand_net.freq_hz, f_lo, f_hi)
    pairs: list[tuple[int, int]] = [(0, 0)]
    if base_net.n_ports == 2:
        pairs = [(0, 0), (1, 0), (0, 1), (1, 1)]
    elif base_net.n_ports >= 3:
        p_in = detect_input_port(base_net)
        dom_out, dom_in = select_dominant_transmission_pair(base_net, p_in)
        seen: set[tuple[int, int]] = set()
        ordered_pairs: list[tuple[int, int]] = []
        for k in range(base_net.n_ports):
            for cand_pair in ((k, k), (k, p_in), (p_in, k)):
                if cand_pair not in seen:
                    seen.add(cand_pair)
                    ordered_pairs.append(cand_pair)
        if (dom_out, dom_in) not in seen:
            ordered_pairs.append((dom_out, dom_in))
        pairs = ordered_pairs
    out: list[dict[str, Any]] = []
    for pi, pj in pairs:
        sb = base_net.s[:, pi, pj]
        sc = cand_net.s[:, pi, pj]
        cb = np.interp(grid, base_net.freq_hz, sb.real) + 1j * np.interp(
            grid, base_net.freq_hz, sb.imag
        )
        cc = np.interp(grid, cand_net.freq_hz, sc.real) + 1j * np.interp(
            grid, cand_net.freq_hz, sc.imag
        )
        db_diff = 20.0 * np.log10(np.maximum(np.abs(cc), 1e-12)) - 20.0 * np.log10(
            np.maximum(np.abs(cb), 1e-12)
        )
        ph_diff = np.abs(np.rad2deg(np.angle(cc * np.conj(cb))))
        out.append(
            {
                "pair": f"S{pi + 1}{pj + 1}",
                "max_mag_diff_db": round(float(np.max(np.abs(db_diff))), 3),
                "rms_mag_diff_db": round(float(np.sqrt(np.mean(db_diff**2))), 3),
                "max_phase_diff_deg": round(float(np.max(ph_diff)), 2),
            }
        )
    return out


def _compute_residual_trace(base_net: Any, cand_net: Any) -> dict[str, Any] | None:
    if (
        base_net.n_ports != cand_net.n_ports
        or not base_net.is_finite
        or not cand_net.is_finite
        or not base_net.is_freq_strictly_ascending
        or not cand_net.is_freq_strictly_ascending
    ):
        return None
    f_lo = max(float(base_net.freq_hz[0]), float(cand_net.freq_hz[0]))
    f_hi = min(float(base_net.freq_hz[-1]), float(cand_net.freq_hz[-1]))
    if f_lo >= f_hi:
        return None
    grid, _, _ = _build_symmetric_overlap_grid(base_net.freq_hz, cand_net.freq_hz, f_lo, f_hi)
    if grid.size > 200:
        idx = np.linspace(0, grid.size - 1, 200, dtype=int)
        grid = grid[idx]
    if base_net.n_ports >= 2:
        p_in = detect_input_port(base_net)
        pi, pj = select_dominant_transmission_pair(base_net, p_in)
    else:
        pi, pj = 0, 0
    sb_re = np.interp(grid, base_net.freq_hz, base_net.s[:, pi, pj].real)
    sb_im = np.interp(grid, base_net.freq_hz, base_net.s[:, pi, pj].imag)
    sc_re = np.interp(grid, cand_net.freq_hz, cand_net.s[:, pi, pj].real)
    sc_im = np.interp(grid, cand_net.freq_hz, cand_net.s[:, pi, pj].imag)
    mb = 20.0 * np.log10(np.maximum(np.hypot(sb_re, sb_im), 1e-15))
    mc = 20.0 * np.log10(np.maximum(np.hypot(sc_re, sc_im), 1e-15))
    return {
        "pair": f"S{pi + 1}{pj + 1}",
        "freq_ghz": [round(float(x / 1e9), 5) for x in grid],
        "delta_db": [round(float(d), 3) for d in (mc - mb)],
    }


def handle_post_inspect_route(
    path: str, payload: dict[str, Any], ds_svc: DatasetCatalogService
) -> tuple[int, str, bytes] | None:
    if path == "/api/diagnose":
        origin = str(payload.get("origin") or "em_simulation")
        try:
            use_cache = parse_bool(payload.get("use_cache", True), default=True)
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        try:
            net = load_net_from_payload(payload, ds_svc)
            if net is None:
                return json_resp(400, {"error": "Provide 'dataset' or ('filename', 'content')."})
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            return json_resp(404, {"error": str(exc)})
        except TouchstoneLoadError as exc:
            return json_resp(422, {"error": str(exc)})
        rep: ContractReport | None = None
        cache_key: str | None = None
        if use_cache and payload.get("dataset"):
            ds_name = str(payload["dataset"])
            if not ds_name.startswith("__builtin_"):
                ds_path = ds_svc.resolve_dataset_file(ds_name)
                cache_key = DIAG_CACHE.make_key(
                    hash_file_sha256(ds_path), {"op": "diagnose", "origin": origin}
                )
                hit = DIAG_CACHE.get(cache_key)
                if hit is not None:
                    rep = ContractReport.model_validate(hit)
        if rep is None:
            try:
                rep = diagnose_network(net, origin=origin)
            except ValueError as exc:
                return json_resp(400, {"error": str(exc)})
            if cache_key is not None:
                DIAG_CACHE.put(cache_key, rep.model_dump(mode="json"))
        return json_resp(
            200,
            {
                "report": rep.model_dump(mode="json"),
                "charts": extract_interactive_chart_data(net),
            },
        )

    if path == "/api/diff":
        base_spec = payload.get("base")
        cand_spec = payload.get("candidate")
        if not isinstance(base_spec, dict) or not isinstance(cand_spec, dict):
            return json_resp(400, {"error": "Provide object fields 'base' and 'candidate'."})
        try:
            base_net = load_net_from_payload(base_spec, ds_svc)
            cand_net = load_net_from_payload(cand_spec, ds_svc)
            if base_net is None or cand_net is None:
                return json_resp(400, {"error": "Both 'base' and 'candidate' need data."})
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            return json_resp(404, {"error": str(exc)})
        except TouchstoneLoadError as exc:
            return json_resp(422, {"error": str(exc)})
        diff_out = diff_networks(base_net, cand_net, None)
        arb_out = None
        try:
            do_arbitrate = parse_bool(payload.get("arbitrate", True), default=True)
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        if do_arbitrate:
            arb_out = arbitrate_solvers(base_net, cand_net).model_dump(mode="json")
        pair_metrics = _compute_pair_metrics(base_net, cand_net)
        worst_pair = (
            max(pair_metrics, key=lambda x: x["max_mag_diff_db"])["pair"] if pair_metrics else None
        )
        return json_resp(
            200,
            {
                "diff": diff_out,
                "arbitration": arb_out,
                "base_charts": extract_interactive_chart_data(base_net),
                "cand_charts": extract_interactive_chart_data(cand_net),
                "residual": _compute_residual_trace(base_net, cand_net),
                "pair_metrics": pair_metrics,
                "worst_pair": worst_pair,
            },
        )

    if path == "/api/lmatch":
        try:
            net = load_net_from_payload(payload, ds_svc)
            if net is None:
                return json_resp(400, {"error": "Provide 'dataset' or ('filename', 'content')."})
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            return json_resp(404, {"error": str(exc)})
        except TouchstoneLoadError as exc:
            return json_resp(422, {"error": str(exc)})
        try:
            raw_freq = payload.get("freq_ghz")
            freq_hz = float(raw_freq) * 1e9 if raw_freq is not None and raw_freq != "" else None
            raw_z0 = payload.get("z0_ohm")
            raw_port = payload.get("port")
            z0 = float(raw_z0) if raw_z0 is not None else 50.0
            port = int(raw_port) if raw_port is not None else 1
            if freq_hz is not None and (not np.isfinite(freq_hz) or freq_hz <= 0.0):
                raise ValueError("freq_ghz must be positive and finite.")
            if not np.isfinite(z0) or z0 <= 0.0:
                raise ValueError("z0_ohm must be positive and finite.")
            if port < 1:
                raise ValueError("port must be >= 1.")
        except (TypeError, ValueError) as exc:
            return json_resp(422, {"error": str(exc)})
        return json_resp(200, synthesize_l_match(net, freq_hz=freq_hz, z0_ohm=z0, port=port))

    if path == "/api/export":
        fmt = str(payload.get("format") or "html").lower()
        origin = str(payload.get("origin") or "em_simulation")
        try:
            net = load_net_from_payload(payload, ds_svc)
            if net is None:
                return json_resp(400, {"error": "Provide 'dataset' or ('filename', 'content')."})
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            return json_resp(404, {"error": str(exc)})
        except TouchstoneLoadError as exc:
            return json_resp(422, {"error": str(exc)})
        if fmt == "yaml":
            import re

            import yaml

            raw_base = net.name or "rfauto"
            stem = re.sub(r"\.(s\d+p|ts|cti|mdf)$", "", raw_base, flags=re.IGNORECASE) or "rfauto"
            f_finite = net.freq_hz[np.isfinite(net.freq_hz)]
            if f_finite.size >= 1:
                f_lo = float(np.min(f_finite)) / 1e9
                f_hi = float(np.max(f_finite)) / 1e9
            else:
                f_lo, f_hi = 1.0, 2.0
            if f_hi <= f_lo:
                f_hi = f_lo * 1.0001 if f_lo > 0.0 else 1e-6
            p_in = detect_input_port(net) if net.n_ports >= 3 else 0
            match_p = p_in + 1
            starter = {
                "schema_version": "0.1",
                "name": f"Bootstrapped: {stem}",
                "device": {
                    "passive": True,
                    "reciprocal": net.n_ports >= 2,
                    "num_ports": net.n_ports,
                },
                "artifacts": {"nominal": f"./{stem}.s{net.n_ports}p"},
                "specs": [
                    {
                        "id": f"s{match_p}{match_p}_match",
                        "metric": "s_db",
                        "port_out": match_p,
                        "port_in": match_p,
                        "band": [f"{f_lo:.10g} GHz", f"{f_hi:.10g} GHz"],
                        "op": "<=",
                        "limit": "-10 dB",
                    }
                ],
                "forensics": {
                    "check_passivity": True,
                    "check_reciprocity": net.n_ports >= 2,
                    "check_causality": True,
                    "causality_mode": "warn",
                },
            }
            return json_resp(
                200,
                {
                    "format": "yaml",
                    "filename": f"{stem}.rfauto-contract.yaml",
                    "content": yaml.safe_dump(starter, sort_keys=False, allow_unicode=True),
                },
            )
        try:
            rep = diagnose_network(net, origin=origin)
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        html_txt = SingleFileHtmlReporter().render(rep, nominal=net)
        return json_resp(
            200,
            {
                "format": "html",
                "filename": f"{net.name or 'rfauto'}_xray.html",
                "content": html_txt,
            },
        )

    return None
