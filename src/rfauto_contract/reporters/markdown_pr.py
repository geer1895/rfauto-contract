"""GitHub PR-friendly 4-layer Markdown reporter for ContractReport and S-parameter diffs."""

from __future__ import annotations

from typing import Any

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractReport


def _fmt(val: float | None, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "-"
    spec = f"{val:+.4g}" if signed else f"{val:.4g}"
    return f"{spec}{suffix}"


class MarkdownPRReporter:
    """Render ContractReport as a 4-layer GitHub PR comment card."""

    format_name = "markdown"

    def render(self, report: ContractReport) -> str:
        bounds = [r for r in report.results if r.category == "bound"]
        forensics = [r for r in report.results if r.category == "forensics"]
        specs = [r for r in report.results if r.category == "spec"]
        arbs = [r for r in report.results if r.category == "arbitration"]

        b_ok = all(r.status != CheckStatus.FAIL for r in bounds)
        f_pass = sum(1 for r in forensics if r.status == CheckStatus.PASS)
        s_pass = sum(1 for r in specs if r.status == CheckStatus.PASS)
        badge = "PASS" if report.exit_code == 0 else "FAIL"
        banner_parts = [
            f"RF-Contract Gate: **{badge}** (`{report.overall_status.value}`, "
            f"exit `{report.exit_code}`)",
            f"Bounds: `{'FEASIBLE' if b_ok else 'VIOLATED'}`",
            f"Forensics: `{f_pass}/{len(forensics)} PASS`",
        ]
        if specs:
            banner_parts.append(f"Masks: `{s_pass}/{len(specs)} PASS`")
        if report.corner_yield is not None:
            banner_parts.append(f"Corner Yield: `{report.corner_yield * 100:.1f}%`")
        if arbs:
            banner_parts.append(
                f"Cross-Solver: `{arbs[0].details.get('diagnostic_code', arbs[0].status.value)}`"
            )

        lines = [
            f"## {report.contract_name}",
            "",
            " | ".join(banner_parts),
        ]
        if report.task_id:
            lines.append(f"- **Task ID**: `{report.task_id}`")
        if report.contract_sha256:
            lines.append(f"- **Contract SHA-256**: `{report.contract_sha256[:16]}...`")

        # Main table sorted with worst/failing margins first.
        ordered = sorted(
            [r for r in report.results if r.category in ("bound", "spec", "corners")],
            key=lambda r: (
                0 if r.status == CheckStatus.FAIL else (1 if r.status == CheckStatus.WARN else 2),
                r.margin if r.margin is not None else 1e9,
            ),
        )
        if ordered:
            lines.extend(
                [
                    "",
                    "| Rule ID | Tier | Status | Measured | Limit | Margin | Worst Freq | Notes |",
                    "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for r in ordered:
                u = f" {r.units}" if r.units else ""
                freq = f"{r.worst_freq_hz / 1e9:.4g} GHz" if r.worst_freq_hz is not None else "-"
                note = r.message.replace("|", "\\|")
                lines.append(
                    f"| `{r.rule_id}` | `{r.tier.value}` | **{r.status.value}** "
                    f"| {_fmt(r.measured, u)} | {_fmt(r.limit, u)} "
                    f"| {_fmt(r.margin, '', signed=True)} | {freq} | {note} |"
                )

        # Collapsible forensics & cross-solver arbitration panel.
        extra = forensics + arbs
        if extra:
            lines.extend(
                [
                    "",
                    "<details>",
                    "<summary>Forensics & Cross-Solver Arbitration Details</summary>",
                    "",
                    "| Check ID | Status | Measured | Limit | Worst Freq | Notes |",
                    "| :--- | :--- | ---: | ---: | ---: | :--- |",
                ]
            )
            for r in extra:
                u = f" {r.units}" if r.units else ""
                freq = f"{r.worst_freq_hz / 1e9:.4g} GHz" if r.worst_freq_hz is not None else "-"
                note = r.message.replace("|", "\\|")
                lines.append(
                    f"| `{r.rule_id}` | **{r.status.value}** "
                    f"| {_fmt(r.measured, u)} | {_fmt(r.limit, u)} | {freq} | {note} |"
                )
            lines.extend(["", "</details>"])

        hints = [r for r in report.results if r.remediation_hint]
        if hints:
            lines.extend(["", "### Remediation Hints"])
            for r in hints:
                lines.append(f"- **`{r.rule_id}`**: {r.remediation_hint}")

        return "\n".join(lines) + "\n"


def render_diff_markdown(diff: dict[str, Any]) -> str:
    """Render a semantic diff dictionary produced by diff_networks() as PR Markdown."""
    badge_map = {
        "REGRESSED": "REGRESSED",
        "DISAGREE": "DISAGREE",
        "AGREE_FAIL": "AGREE_FAIL",
        "AGREE_PASS": "AGREE_PASS",
        "DIVERGED": "DIVERGED",
        "DIVERGED_NO_CONTRACT": "DIVERGED (no contract)",
        "ALIGNED_NO_CONTRACT": "ALIGNED (no contract)",
        "OUT_OF_SCOPE": "OUT_OF_SCOPE",
        "OK": "OK",
    }
    raw_status = str(diff.get("diff_status") or "")
    status_tag = badge_map.get(
        raw_status, "REGRESSED" if diff.get("any_regression") else "OK"
    )
    arb_status = diff.get("arbitration_status")
    diag_code = diff.get("diagnostic_code")
    arb_text = f"`{arb_status}` (`{diag_code}`)" if arb_status and diag_code else (
        f"`{arb_status or diag_code or 'N/A'}`"
    )
    lines = [
        f"## rf-contract S-Parameter Diff — **{status_tag}**",
        "",
        f"- **Base**: `{diff.get('base')}`",
        f"- **Candidate**: `{diff.get('candidate')}`",
        f"- **Arbitration**: {arb_text}",
        f"- **Bidirectional status**: `{diff.get('bidirectional_status', 'N/A')}`",
        f"- **Diverged**: `{diff.get('diverged', False)}`",
        f"- **Max |ΔS|**: `{_fmt(diff.get('overlap_max_mag_diff_db'), ' dB')}`",
        f"- **Mean |ΔS|**: `{_fmt(diff.get('overlap_mean_mag_diff_db'), ' dB')}`",
        f"- **Complex rel err**: `{_fmt(diff.get('overlap_complex_rel_err'))}`",
        f"- **Center freq shift**: "
        f"`{_fmt((diff.get('center_freq_shift_hz') or 0.0) / 1e6, ' MHz')}`",
        f"- **Z0 mismatch**: `{diff.get('z0_mismatch', False)}`",
        f"- **Any regression**: `{diff.get('any_regression', False)}`",
        f"- **Any disagreement**: `{diff.get('any_disagreement', False)}`",
    ]
    if diff.get("worst_mag_diff_pair"):
        lines.append(f"- **Worst pair (|ΔS|)**: `{diff['worst_mag_diff_pair']}`")
    if diff.get("port_permutation_suspected") and diff.get("suggested_port_map"):
        pmap_s = ",".join(str(p) for p in diff["suggested_port_map"])
        lines.append(
            f"- **Port permutation suspected**: use `--port-map {pmap_s}` or `--auto-align-ports`"
        )
    if diff.get("port_alignment_applied"):
        lines.append(f"- **Port alignment applied**: `{diff['port_alignment_applied']}`")
    if diff.get("suggested_deembed_delay_ps") is not None:
        lines.append(
            f"- **Suggested de-embed delay**: `{diff['suggested_deembed_delay_ps']:+.3f} ps`"
        )
    if diff.get("deembed_guidance"):
        lines.append(f"- **De-embed guidance**: {diff['deembed_guidance']}")
    pfm = diff.get("pass_fail_matrix")
    if isinstance(pfm, dict) and pfm.get("evaluated_points", 0) > 0:
        lines.extend(
            [
                "",
                "### Pass/Fail Disagreement Matrix",
                "",
                "| Cell | Points | Share |",
                "| :--- | ---: | ---: |",
                f"| Both Pass | `{pfm['both_pass']}` | `{pfm['both_pass_frac'] * 100:.1f}%` |",
                f"| Both Fail | `{pfm['both_fail']}` | `{pfm['both_fail_frac'] * 100:.1f}%` |",
                f"| Only Base Pass | `{pfm['only_base_pass']}` "
                f"| `{pfm['only_base_pass_frac'] * 100:.1f}%` |",
                f"| Only Candidate Pass | `{pfm['only_candidate_pass']}` "
                f"| `{pfm['only_candidate_pass_frac'] * 100:.1f}%` |",
            ]
        )
        if pfm.get("worst_port_pair"):
            wf_hz = pfm.get("worst_disagreement_freq_hz")
            wf_txt = f" @ `{wf_hz / 1e9:.4g} GHz`" if wf_hz is not None else ""
            lines.append(
                f"- **Worst disagreement**: `{pfm['worst_port_pair']}`{wf_txt}"
            )
        bands = pfm.get("disagreement_bands_ghz") or []
        if bands:
            b_str = ", ".join(
                f"[{b['f_start_ghz']:.4g}, {b['f_end_ghz']:.4g}] GHz ({b['points']} pts)"
                for b in bands
            )
            lines.append(f"- **Disagreement bands**: {b_str}")
    deltas = sorted(
        list(diff.get("spec_deltas") or []),
        key=lambda d: d["margin_delta"] if d.get("margin_delta") is not None else 1e9,
    )
    if deltas:
        lines.extend(
            [
                "",
                "| Spec ID | Base | Candidate | Base Margin | Candidate Margin | Δ Margin |",
                "| :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for d in deltas:
            u = f" {d['units']}" if d.get("units") else ""
            lines.append(
                f"| `{d['rule_id']}` | `{d['base_status']}` | `{d['candidate_status']}` "
                f"| {_fmt(d.get('base_margin'), u, signed=True)} "
                f"| {_fmt(d.get('candidate_margin'), u, signed=True)} "
                f"| {_fmt(d.get('margin_delta'), u, signed=True)} |"
            )
    return "\n".join(lines) + "\n"


def diff_reports(
    base: ContractReport | dict[str, Any],
    head: ContractReport | dict[str, Any],
) -> dict[str, Any]:
    """Compare two ContractReport dicts/models and surface margin & yield regressions."""
    b_dict = base.model_dump(mode="json") if isinstance(base, ContractReport) else dict(base)
    h_dict = head.model_dump(mode="json") if isinstance(head, ContractReport) else dict(head)

    b_map = {str(r["rule_id"]): r for r in (b_dict.get("results") or [])}
    h_map = {str(r["rule_id"]): r for r in (h_dict.get("results") or [])}
    all_ids = sorted(set(b_map) | set(h_map))

    rule_deltas: list[dict[str, Any]] = []
    any_regression = False
    for rid in all_ids:
        br = b_map.get(rid)
        hr = h_map.get(rid)
        b_status = str(br["status"]) if br else "MISSING"
        h_status = str(hr["status"]) if hr else "MISSING"
        b_m = br.get("margin") if br else None
        h_m = hr.get("margin") if hr else None
        delta_m = (float(h_m) - float(b_m)) if (b_m is not None and h_m is not None) else None
        regressed = (
            (b_status == "PASS" and h_status in ("FAIL", "ERROR"))
            or (delta_m is not None and delta_m < -0.5)
        )
        if regressed:
            any_regression = True
        rule_deltas.append(
            {
                "rule_id": rid,
                "base_status": b_status,
                "head_status": h_status,
                "base_margin": b_m,
                "head_margin": h_m,
                "margin_delta": delta_m,
                "worst_freq_hz": hr.get("worst_freq_hz") if hr else None,
                "regressed": regressed,
            }
        )

    rule_deltas.sort(
        key=lambda d: (
            0 if d["regressed"] else 1,
            d["margin_delta"] if d["margin_delta"] is not None else 1e9,
        )
    )
    b_yield = b_dict.get("corner_yield")
    h_yield = h_dict.get("corner_yield")
    yield_delta = (
        (float(h_yield) - float(b_yield))
        if (b_yield is not None and h_yield is not None)
        else None
    )
    if yield_delta is not None and yield_delta < -1e-6:
        any_regression = True
    if b_dict.get("exit_code", 0) == 0 and h_dict.get("exit_code", 0) != 0:
        any_regression = True

    return {
        "contract_name": h_dict.get("contract_name") or b_dict.get("contract_name") or "",
        "base_status": b_dict.get("overall_status"),
        "head_status": h_dict.get("overall_status"),
        "base_exit_code": b_dict.get("exit_code"),
        "head_exit_code": h_dict.get("exit_code"),
        "base_yield": b_yield,
        "head_yield": h_yield,
        "yield_delta": yield_delta,
        "base_forensics_clean": b_dict.get("forensics_clean"),
        "head_forensics_clean": h_dict.get("forensics_clean"),
        "any_regression": any_regression,
        "rule_deltas": rule_deltas,
    }


def render_report_diff_markdown(diff: dict[str, Any]) -> str:
    """Render a 4-layer GitHub PR regression card comparing two ContractReport objects."""
    tag = "REGRESSED" if diff.get("any_regression") else "OK"
    banner = [
        f"RF-Contract PR Gate: **{tag}**",
        f"Status: `{diff.get('base_status')} -> {diff.get('head_status')}`",
        f"Forensics: `{diff.get('base_forensics_clean')} -> {diff.get('head_forensics_clean')}`",
    ]
    if diff.get("base_yield") is not None or diff.get("head_yield") is not None:
        by = f"{diff['base_yield']*100:.1f}%" if diff.get("base_yield") is not None else "N/A"
        hy = f"{diff['head_yield']*100:.1f}%" if diff.get("head_yield") is not None else "N/A"
        banner.append(f"Corner Yield: `{by} -> {hy}`")

    lines = [
        f"## {diff.get('contract_name', 'Contract')} — Report Diff",
        "",
        " | ".join(banner),
        "",
        "| Rule ID | Base | Head | Base Margin | Head Margin | Δ Margin | Worst Freq |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for d in diff.get("rule_deltas") or []:
        mark = "⚠️ " if d.get("regressed") else ""
        wf = f"{d['worst_freq_hz']/1e9:.4g} GHz" if d.get("worst_freq_hz") is not None else "-"
        lines.append(
            f"| {mark}`{d['rule_id']}` | `{d['base_status']}` | `{d['head_status']}` "
            f"| {_fmt(d.get('base_margin'), '', signed=True)} "
            f"| {_fmt(d.get('head_margin'), '', signed=True)} "
            f"| {_fmt(d.get('margin_delta'), '', signed=True)} | {wf} |"
        )
    return "\n".join(lines) + "\n"
