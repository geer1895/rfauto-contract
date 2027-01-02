# GitHub Action (`rfauto-contract`)

The repository-root composite action [`action.yml`](../action.yml) runs `rfauto-contract` in CI with zero solver dependencies and strictly **GitHub-only** installation (never PyPI).

It supports four modes:

| Mode | Purpose | Summary Output | Optional Artifacts |
| :--- | :--- | :--- | :--- |
| `check` | Full contract check (bounds, forensics, masks, corners, arbitration) | `$GITHUB_STEP_SUMMARY` (`report.md`) | `report.sarif`, `report.html`, `junit.xml` |
| `diagnose` | Zero-YAML Touchstone / CITIfile / MDIF X-Ray triage | `$GITHUB_STEP_SUMMARY` | `diagnose.json`, `diagnose.html` |
| `diff` | Semantic diff & port-delay arbitration between two `.sNp` files | `$GITHUB_STEP_SUMMARY` (Markdown diff) | — |
| `budget` | Cascaded RF link budget (Gain/NF/IIP3/SFDR/MDS/EVM/ADC) | `$GITHUB_STEP_SUMMARY` (budget table) | `budget.html` |

## Exit Codes

- `0`: `PASS` (or honest `OUT_OF_SCOPE` / Tier-3 `WARN`)
- `1`: `FAIL` (spec mask, yield, or Tier-2 bound violation)
- `2`: `HARD_VIOLATION` (Tier-1 physics axiom violation or tamper-lock mismatch)
- `3`: Schema, I/O, or CLI input error

## Copy-Paste PR Workflow (GitHub-Only Install)

```yaml
name: RF Contract Gate

on:
  pull_request:

jobs:
  verify-rf:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      security-events: write
    steps:
      - uses: actions/checkout@v4

      - name: Check RF Device Contract
        uses: geer1895/rfauto-contract@v1.10.1
        with:
          mode: check
          target: rf-contract.yaml
          out-dir: rf_reports
          version: v1.10.1
          install-method: git
          upload-sarif: "true"

      - name: Evaluate RX Cascaded Link Budget
        uses: geer1895/rfauto-contract@v1.10.1
        with:
          mode: budget
          target: rx-link-budget.yaml
          out-dir: rf_reports
          install-method: skip

      - name: Upload Offline HTML Reports
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: rf-reports
          path: rf_reports/
```

## Installing from a GitHub Release Wheel

To avoid cloning via git during CI, pass a GitHub Release `.whl` URL:

```yaml
- uses: geer1895/rfauto-contract@v1.10.1
  with:
    mode: check
    target: rf-contract.yaml
    install-method: wheel
    wheel-url: https://github.com/geer1895/rfauto-contract/releases/download/v1.10.1/rfauto_contract-1.10.1-py3-none-any.whl
```

> Never use a directory named `contract/` for `out-dir`. Use `rf_reports/`.
> For PR regression diffs with SARIF 2.1.0 upload, see also [`.github/actions/rfauto-contract-gate/action.yml`](../.github/actions/rfauto-contract-gate/action.yml).
