"""Single-source rfauto family design tokens: strictly TWO canonical styles.

- ``dark``  : Bench Dark (default — 1:1 with rfauto family tokens.css)
- ``paper`` : Lab Paper (light daylight/print view — 1:1 with rfauto Light)
"""

from __future__ import annotations

import json

_LIGHT_TOKENS: dict[str, str] = {
    "color_scheme": "light",
    "canvas": "#F1F3F6",
    "surface": "#FFFFFF",
    "raised": "#F5F7FA",
    "overlay": "#FFFFFF",
    "plot": "#FFFFFF",
    "substrate": "#E6F0EA",
    "track": "#E3E8EF",
    "border": "#DFE5EC",
    "border_strong": "#C2CCD8",
    "bezel": "#D4DCE6",
    "bezel_active": "#1565D8",
    "grid": "#EDF1F5",
    "grid_major": "#DCE3EB",
    "grid_css": "#EDF1F5",
    "grid_major_css": "#DCE3EB",
    "t1": "#0F141B",
    "t2": "#48546A",
    "t3": "#5E6B79",
    "copper": "#9A5019",
    "copper_dim": "#CFA27C",
    "copper_soft": "rgba(154, 80, 25, 0.08)",
    "copper_line": "rgba(154, 80, 25, 0.30)",
    "int": "#1565D8",
    "int_soft": "rgba(21, 101, 216, 0.08)",
    "int_line": "rgba(21, 101, 216, 0.30)",
    "int_ink": "#FFFFFF",
    "pass": "#0B6E46",
    "pass_soft": "rgba(11, 110, 70, 0.08)",
    "pass_line": "rgba(11, 110, 70, 0.30)",
    "fail": "#C62839",
    "fail_soft": "rgba(198, 40, 57, 0.08)",
    "fail_line": "rgba(198, 40, 57, 0.30)",
    "partial": "#8A5A00",
    "partial_soft": "rgba(138, 90, 0, 0.08)",
    "partial_line": "rgba(138, 90, 0, 0.30)",
    "undec": "#5F47C4",
    "undec_soft": "rgba(95, 71, 196, 0.08)",
    "undec_line": "rgba(95, 71, 196, 0.30)",
    "led_ok": "#0B6E46",
    "led_warn": "#8A5A00",
    "led_fail": "#C62839",
    "led_idle": "#6B7888",
    "s11": "#8A7600",
    "s22": "#D25A00",
    "s33": "#AD4F88",
    "s21": "#1B82C2",
    "s12": "#006DAA",
    "s31": "#007C5C",
    "s32": "#006DAA",
    "ref": "#4C5665",
    "noise": "#8F4B87",
    "scrim": "#1B2430",
    "shadow": "0 1px 2px rgba(16, 24, 40, 0.06), 0 12px 32px rgba(16, 24, 40, 0.16)",
    "head_bg": "#FFFFFF",
}

FAMILY_THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "color_scheme": "dark",
        "canvas": "#0B0F16",
        "surface": "#121924",
        "raised": "#1A2331",
        "overlay": "#222D3E",
        "plot": "#070A10",
        "substrate": "#0F2019",
        "track": "#1D2736",
        "border": "#232E3E",
        "border_strong": "#34435A",
        "bezel": "#2B384B",
        "bezel_active": "#4D9DFF",
        "grid": "#141C28",
        "grid_major": "#1D2736",
        "grid_css": "#141C28",
        "grid_major_css": "#1D2736",
        "t1": "#EEF3F9",
        "t2": "#A9B6C8",
        "t3": "#8C9BB1",
        "copper": "#F0A868",
        "copper_dim": "#8A5A36",
        "copper_soft": "rgba(240, 168, 104, 0.10)",
        "copper_line": "rgba(240, 168, 104, 0.34)",
        "int": "#4D9DFF",
        "int_soft": "rgba(77, 157, 255, 0.12)",
        "int_line": "rgba(77, 157, 255, 0.36)",
        "int_ink": "#0B0F16",
        "pass": "#3DD68C",
        "pass_soft": "rgba(61, 214, 140, 0.08)",
        "pass_line": "rgba(61, 214, 140, 0.34)",
        "fail": "#FF6B7A",
        "fail_soft": "rgba(255, 107, 122, 0.08)",
        "fail_line": "rgba(255, 107, 122, 0.34)",
        "partial": "#F5B942",
        "partial_soft": "rgba(245, 185, 66, 0.08)",
        "partial_line": "rgba(245, 185, 66, 0.34)",
        "undec": "#A99CFA",
        "undec_soft": "rgba(169, 156, 250, 0.08)",
        "undec_line": "rgba(169, 156, 250, 0.34)",
        "led_ok": "#3DD68C",
        "led_warn": "#F5B942",
        "led_fail": "#FF6B7A",
        "led_idle": "#7A8AA0",
        "s11": "#F7E54A",
        "s22": "#FF8A4C",
        "s33": "#EA93CB",
        "s21": "#5CBCF5",
        "s12": "#7BA6FF",
        "s31": "#27D3A6",
        "s32": "#7BA6FF",
        "ref": "#B4BFCE",
        "noise": "#EA93CB",
        "scrim": "#04070B",
        "shadow": "0 1px 2px rgba(0, 0, 0, 0.40), 0 12px 32px rgba(0, 0, 0, 0.55)",
        "head_bg": "#121924",
    },
    "paper": dict(_LIGHT_TOKENS),
}

CHART_PALETTES: dict[str, dict[str, str]] = {
    name: {
        "plotBg": t["plot"],
        "s11": t["s11"],
        "s22": t["s22"],
        "s21": t["s21"],
        "s12": t["s12"],
        "s31": t["s31"],
        "ref": t["ref"],
        "noise": t["noise"],
        "grid": t["grid_major"],
        "axis": t["t3"],
        "edge": t["t2"],
        "copper": t["copper"],
        "fail": t["fail"],
        "pass": t["pass"],
    }
    for name, t in FAMILY_THEMES.items()
}


def render_theme_css(*, brace_escape: bool = False) -> str:
    """Emit CSS custom property blocks for the two canonical themes (dark & light/paper)."""
    lb = "{{" if brace_escape else "{"
    rb = "}}" if brace_escape else "}"
    blocks: list[str] = []
    for name, tokens in FAMILY_THEMES.items():
        selector = (
            ':root, [data-theme="dark"]'
            if name == "dark"
            else '[data-theme="light"], [data-theme="paper"]'
        )
        lines = [f"  {selector} {lb}"]
        for key, val in tokens.items():
            css_key = key.replace("_", "-")
            lines.append(f"    --{css_key}: {val};")
        lines.append(f"  {rb}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def chart_palettes_json() -> str:
    """Serialize synchronized plot instrument palettes as compact JSON."""
    return json.dumps(CHART_PALETTES, separators=(",", ":"))
