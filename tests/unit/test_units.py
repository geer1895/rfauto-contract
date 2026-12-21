"""Comprehensive unit tests for rfauto_contract.core.units."""

from __future__ import annotations

import math

import pytest

from rfauto_contract.core.units import (
    db_to_linear_mag,
    db_to_linear_power,
    linear_mag_to_db,
    linear_power_to_db,
    parse_angle_deg,
    parse_band_hz,
    parse_capacitance_f,
    parse_db,
    parse_db_or_scalar,
    parse_dimensionless,
    parse_frequency_hz,
    parse_impedance_ohm,
    parse_inductance_h,
    parse_length_m,
    parse_time_s,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (1e9, 1e9),
        (500, 500.0),
        ("100 Hz", 100.0),
        ("2.4 ghz", 2.4e9),
        ("3.5 GHz", 3.5e9),
        ("450 MHz", 4.5e8),
        ("12.5kHz", 12.5e3),
        ("0.1 THz", 1e11),
        ("1.2e3 MHz", 1.2e9),
        ("  .5 GHz  ", 5e8),
    ],
)
def test_parse_frequency_hz(raw: str | float | int, expected: float) -> None:
    assert math.isclose(parse_frequency_hz(raw), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0.05, 0.05),
        ("1.2 m", 1.2),
        ("2.5 cm", 0.025),
        ("15 mm", 0.015),
        ("20 um", 20e-6),
        ("20 μm", 20e-6),  # U+03BC
        ("20 µm", 20e-6),  # U+00B5
        ("250 nm", 250e-9),
        ("10 mil", 254e-6),
        ("1 in", 0.0254),
    ],
)
def test_parse_length_m(raw: str | float | int, expected: float) -> None:
    assert math.isclose(parse_length_m(raw), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2 s", 2.0),
        ("5 ms", 5e-3),
        ("10 us", 10e-6),
        ("10 μs", 10e-6),
        ("10 µs", 10e-6),
        ("1.5 ns", 1.5e-9),
        ("-0.25 ns", -0.25e-9),
        ("300 ps", 300e-12),
        ("50 fs", 50e-15),
    ],
)
def test_parse_time_s(raw: str | float | int, expected: float) -> None:
    assert math.isclose(parse_time_s(raw), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (50, 50.0),
        ("50 Ohm", 50.0),
        ("37 Ω", 37.0),  # U+03A9
        ("37 Ω", 37.0),  # U+2126
        ("75 ohms", 75.0),
        ("1.5 mOhm", 1.5e-3),
        ("1.5 mΩ", 1.5e-3),
        ("1.5 mΩ", 1.5e-3),
        ("2.2 kOhm", 2.2e3),
        ("2.2 KΩ", 2.2e3),
        ("10 MOhm", 10e6),
        ("10 MΩ", 10e6),
        ("10 MΩ", 10e6),
        ("1 GOhm", 1e9),
        ("1 GΩ", 1e9),
    ],
)
def test_parse_impedance_ohm(raw: str | float | int, expected: float) -> None:
    assert math.isclose(parse_impedance_ohm(raw), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (1e-12, 1e-12),
        ("1 F", 1.0),
        ("2.2 mF", 2.2e-3),
        ("4.7 uF", 4.7e-6),
        ("4.7 μF", 4.7e-6),
        ("4.7 µF", 4.7e-6),
        ("100 nF", 100e-9),
        ("10 pF", 10e-12),
        ("50 fF", 50e-15),
        ("3 aF", 3e-18),
    ],
)
def test_parse_capacitance_f(raw: str | float | int, expected: float) -> None:
    assert math.isclose(parse_capacitance_f(raw), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (1e-9, 1e-9),
        ("1 H", 1.0),
        ("5 mH", 5e-3),
        ("10 uH", 10e-6),
        ("10 μH", 10e-6),
        ("10 µH", 10e-6),
        ("2.2 nH", 2.2e-9),
        ("150 pH", 150e-12),
        ("20 fH", 20e-15),
    ],
)
def test_parse_inductance_h(raw: str | float | int, expected: float) -> None:
    assert math.isclose(parse_inductance_h(raw), expected, rel_tol=1e-12)


def test_parse_db_dimensionless_angle_and_band() -> None:
    assert math.isclose(parse_db("-15.0 dB"), -15.0)
    assert math.isclose(parse_db("-1.8 db"), -1.8)
    assert math.isclose(parse_db(3.0), 3.0)
    assert math.isclose(parse_dimensionless("0.85"), 0.85)
    assert math.isclose(parse_dimensionless("85%"), 0.85)
    assert math.isclose(parse_angle_deg("90 deg"), 90.0)
    assert math.isclose(parse_angle_deg("45°"), 45.0)
    assert math.isclose(parse_angle_deg(f"{math.pi} rad"), 180.0, rel_tol=1e-12)
    assert parse_db_or_scalar("1.05") == (1.05, "")
    assert parse_db_or_scalar("-15.0 dB") == (-15.0, "dB")

    f_low, f_high = parse_band_hz(("3.4 GHz", "3600 MHz"))
    assert math.isclose(f_low, 3.4e9)
    assert math.isclose(f_high, 3.6e9)


def test_db_linear_roundtrips() -> None:
    assert math.isclose(db_to_linear_mag(0.0), 1.0)
    assert math.isclose(db_to_linear_mag(-20.0), 0.1)
    assert math.isclose(linear_mag_to_db(db_to_linear_mag(-13.7)), -13.7, rel_tol=1e-12)

    assert math.isclose(db_to_linear_power(0.0), 1.0)
    assert math.isclose(db_to_linear_power(10.0), 10.0)
    assert math.isclose(linear_power_to_db(db_to_linear_power(6.3)), 6.3, rel_tol=1e-12)


@pytest.mark.parametrize("bad", [True, False, float("nan"), float("inf"), float("-inf"), "abc"])
def test_rejects_bool_nonfinite_and_garbage(bad: object) -> None:
    with pytest.raises(ValueError):
        parse_frequency_hz(bad)  # type: ignore[arg-type]


def test_rejects_wrong_units_and_invalid_ranges() -> None:
    with pytest.raises(ValueError):
        parse_frequency_hz("10 mm")
    with pytest.raises(ValueError):
        parse_length_m("10 GHz")
    with pytest.raises(ValueError):
        parse_time_s("10 Ohm")
    with pytest.raises(ValueError):
        parse_impedance_ohm("10 GHz")
    with pytest.raises(ValueError):
        parse_capacitance_f("10 nH")
    with pytest.raises(ValueError):
        parse_inductance_h("10 pF")
    with pytest.raises(ValueError):
        parse_db("10 dBm")
    with pytest.raises(ValueError):
        parse_db("10 Ohm")
    with pytest.raises(ValueError):
        parse_dimensionless("10 dB")
    with pytest.raises(ValueError):
        parse_angle_deg("10 GHz")
    with pytest.raises(ValueError):
        parse_band_hz(("3.6 GHz", "3.4 GHz"))
    with pytest.raises(ValueError):
        parse_band_hz(("3.5 GHz", "3.5 GHz"))
    with pytest.raises(ValueError):
        parse_band_hz(("-1 GHz", "1 GHz"))
    with pytest.raises(ValueError):
        linear_mag_to_db(0.0)
    with pytest.raises(ValueError):
        linear_mag_to_db(-0.5)
    with pytest.raises(ValueError):
        linear_power_to_db(0.0)
    with pytest.raises(ValueError):
        db_to_linear_mag(float("nan"))
    with pytest.raises(ValueError):
        db_to_linear_power(float("inf"))
    with pytest.raises(ValueError):
        db_to_linear_mag(True)  # type: ignore[arg-type]
