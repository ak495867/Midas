# Contributing to Midas

Midas is intended for transparent market-impact research. Contributions should preserve explicit data contracts, chronological leakage controls, reproducible model artifacts, and uncertainty diagnostics.

## Development setup

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[all]'
```

## Checks

```bash
pytest
ruff check .
mypy src/midas
```

## Pull requests

Pull requests should include tests for new behavior and should explain any change to target definitions, feature semantics, calibration behavior, or serialization format. Public APIs should remain typed and documented. New code should not contain source comments; explanatory material belongs in documentation and docstrings are reserved for public interfaces where they materially improve discoverability.

## Research changes

Model changes should report the affected data regime, horizon definitions, normalization basis, calibration method, and expected failure modes. Synthetic data is suitable for unit tests, but empirical claims should be evaluated on a documented dataset with a chronological holdout.
