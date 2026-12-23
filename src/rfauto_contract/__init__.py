"""rfauto-contract: Standalone RF physical contract & bounds oracle for the rfauto family."""

__version__ = "3.0.0rc1"

from rfauto_contract.core.enums import CheckStatus, DeviceTopology, VerdictTier  # noqa: E402
from rfauto_contract.core.models import (  # noqa: E402
    CheckResult,
    ContractReport,
    ContractSpec,
    NetworkData,
    NoiseData,
)
from rfauto_contract.dsl import Contract  # noqa: E402

__all__ = [
    "CheckResult",
    "CheckStatus",
    "Contract",
    "ContractReport",
    "ContractSpec",
    "DeviceTopology",
    "NetworkData",
    "NoiseData",
    "VerdictTier",
    "__version__",
]
