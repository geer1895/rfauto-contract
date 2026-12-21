# Contributing to `rfauto-contract`

Thank you for contributing. `rfauto-contract` aims to be a neutral, zero-coupling, mathematically honest RF/microwave verification tool.

## Development Setup

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
rfauto-contract self-test
```

## Non-Negotiable Architecture Rules

1. **Zero solver execution & zero LLM SDK hard dependencies**: never call EM/circuit simulators or require API keys in core packages.
2. **Zero `rfauto` imports in `src/rfauto_contract/`**: integration with the `rfauto` host happens strictly through structural duck-typing and `entry_points` (`plugins/rfauto.py`).
3. **Assumptions-as-Code & honest abstention**: if a physical theorem's preconditions or measurement bandwidth are missing, return `OUT_OF_SCOPE` rather than guessing.
4. **Zero-CDN offline UI**: static files under `src/rfauto_contract/web/static/` and `reporters/html_singlefile.py` must contain zero `http://` / `https://` URLs and stick strictly to the two canonical themes (`Bench Dark` and `Lab Paper`).
5. **Symmetrical bilingual UI (`zh`/`en`)**: every key added to `web/i18n_data/ui_strings.py` must provide both non-empty `zh` and `en` values with no `<` / `>` HTML tags.

## Adding or Modifying a Physical Bound Rule

Every rule in `src/rfauto_contract/bounds/` must follow the 4-layer verification discipline:

1. **Symbolic check** (SymPy dimensional/algebraic consistency);
2. **Asymptotic / conservation limits** (limiting cases & lossless energy checks);
3. **Numerical bracketing** (compared against direct network/circuit optimization where applicable);
4. **Corpus cases** (`PASS`, `FAIL`, and `OUT_OF_SCOPE` guard assertions + preset in `services/presets.py` + bilingual label & form in `web/i18n_data/rules_i18n.py`).

## Verification Gates Before Opening a Pull Request

```bash
ruff check src tests datasets/build_physics_corpus.py
mypy src
pytest -q
rfauto-contract self-test
```

If you edit files under `src/rfauto_contract/web/static/`, also verify JS syntax (`node --check src/rfauto_contract/web/static/*.js`) and check `tests/integration/test_fullstack_contracts_and_audit.py` passes (0 undefined CSS classes, 0 missing HTML IDs, 0 missing i18n keys).

## License

By submitting a pull request, you agree that your contributions will be licensed under the **Apache License 2.0**.
