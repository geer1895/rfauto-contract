"""JUnit XML reporter for CI integration (GitHub Actions, GitLab CI, Jenkins)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractReport


class JUnitXmlReporter:
    """Render ContractReport as standard JUnit XML."""

    format_name = "junit"

    def render(self, report: ContractReport) -> str:
        tests = len(report.results)
        failures = sum(1 for r in report.results if r.status == CheckStatus.FAIL)
        errors = sum(1 for r in report.results if r.status == CheckStatus.ERROR)
        skipped = sum(
            1 for r in report.results if r.status in (CheckStatus.OUT_OF_SCOPE, CheckStatus.SKIPPED)
        )

        suite = ET.Element(
            "testsuite",
            attrib={
                "name": report.contract_name,
                "tests": str(tests),
                "failures": str(failures),
                "errors": str(errors),
                "skipped": str(skipped),
            },
        )
        for r in report.results:
            tc = ET.SubElement(
                suite,
                "testcase",
                attrib={"classname": f"rfauto_contract.{r.category}", "name": r.rule_id},
            )
            if r.status == CheckStatus.FAIL:
                fail = ET.SubElement(
                    tc, "failure", attrib={"type": r.tier.value, "message": r.message}
                )
                if r.remediation_hint:
                    fail.text = r.remediation_hint
            elif r.status == CheckStatus.ERROR:
                err = ET.SubElement(
                    tc, "error", attrib={"type": r.tier.value, "message": r.message}
                )
                if r.remediation_hint:
                    err.text = r.remediation_hint
            elif r.status in (CheckStatus.OUT_OF_SCOPE, CheckStatus.SKIPPED):
                ET.SubElement(tc, "skipped", attrib={"message": r.message})

        return ET.tostring(suite, encoding="unicode", xml_declaration=True) + "\n"
