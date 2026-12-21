"""Zero-coupling plugin adapters for mounting rfauto-contract into the rfauto host."""

from rfauto_contract.plugins.rfauto import (
    RfAutoBoundCalculator,
    RfAutoContractCandidateGate,
    RfAutoContractExporter,
    RfAutoContractHook,
    RfAutoContractOperation,
    network_from_rfauto,
    rfauto_contract_exporter,
    rfauto_contract_gate,
    rfauto_contract_hook,
)

__all__ = [
    "RfAutoBoundCalculator",
    "RfAutoContractCandidateGate",
    "RfAutoContractExporter",
    "RfAutoContractHook",
    "RfAutoContractOperation",
    "network_from_rfauto",
    "rfauto_contract_exporter",
    "rfauto_contract_gate",
    "rfauto_contract_hook",
]
