# `rules_rfcontract` (Bazel, `v2.0.0`)

Install `rfauto-contract` from GitHub Release wheels or source checkout (strictly no PyPI):

```bash
python -m pip install "rfauto-contract @ git+https://github.com/geer1895/rfauto-contract.git@v2.0.0"
```

Exit codes `0` (PASS/OOS/WARN), `1` (FAIL), `2` (HARD_VIOLATION), and `3` (schema/IO error) are preserved verbatim by `rf_contract_test`.
