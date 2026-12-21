"""Core enumerations defining verdict tiers, check statuses, and device categories."""

from __future__ import annotations

from enum import StrEnum


class VerdictTier(StrEnum):
    """Three-tier physical adjudication hierarchy."""

    HARD_VIOLATION = "HARD_VIOLATION"
    CONDITIONAL_BOUND = "CONDITIONAL_BOUND"
    MODEL_BENCHMARK = "MODEL_BENCHMARK"
    SPEC_ASSERTION = "SPEC_ASSERTION"


class CheckStatus(StrEnum):
    """Outcome status of an individual contract rule or physical bound."""

    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"


class DeviceTopology(StrEnum):
    """High-level RF/microwave device classification for rule routing."""

    FILTER = "filter"
    ANTENNA = "antenna"
    MATCHING = "matching"
    COUPLER = "coupler"
    DIVIDER = "divider"
    LNA = "lna"
    PA = "pa"
    INTERCONNECT = "interconnect"
    GENERIC = "generic"


class BenchmarkTier(StrEnum):
    """Anti-contamination RF benchmark tiers."""

    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class ComparisonOp(StrEnum):
    """Supported scalar comparison operators for declarative spec masks."""

    LE = "<="
    GE = ">="
    LT = "<"
    GT = ">"
