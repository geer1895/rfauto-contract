"""Thin re-export facade for symmetrical zh/en i18n bundle."""

from __future__ import annotations

import json

from rfauto_contract.web.i18n_data.rules_i18n import RULE_FORMS, RULE_LABELS
from rfauto_contract.web.i18n_data.ui_strings import CHECK_LABELS, GLOSSARY, I18N, RCA_LABELS

__all__ = [
    "CHECK_LABELS",
    "GLOSSARY",
    "I18N",
    "RCA_LABELS",
    "RULE_FORMS",
    "RULE_LABELS",
    "i18n_bundle_json",
]


def i18n_bundle_json() -> str:
    """Serialize all UI translations, check/rule/RCA labels, glossary, and form specs as JSON."""
    payload = {
        "i18n": I18N,
        "checkLabels": CHECK_LABELS,
        "rcaLabels": RCA_LABELS,
        "glossary": GLOSSARY,
        "ruleLabels": RULE_LABELS,
        "ruleForms": RULE_FORMS,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
