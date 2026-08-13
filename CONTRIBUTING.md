# Contributing

Contributions that improve reproducibility, documentation, dataset adapters,
or MDP support are welcome.

1. Open an issue describing a bug or proposed change.
2. Create a focused branch and avoid committing datasets, checkpoints,
   generated results, credentials, or machine-specific paths.
3. Install the development dependencies with `pip install -e ".[train,eval,dev]"`.
4. Run `python -m compileall -q llava` and `ruff check llava *.py` before
   submitting a pull request.

By contributing, you agree that your contribution is licensed under the
Apache License 2.0. Contributions involving third-party data must document the
source and applicable license.
