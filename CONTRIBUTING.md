# Contributing to outletwise

Bug reports, questions, fixes, new tests or estimators and new checks are all welcome.

## Reporting a bug

Open an issue with:

- the versions of outletwise, Python and its dependencies:
  `python -c "import sys, numpy, pandas, scipy, sklearn, outletwise; print(outletwise.__version__, numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__, sys.version)"`;
- a small example that shows the problem: the counts (a few clusters are enough) and the call, as Python;
- what you expected and what you got, with the full error message if there is one.

For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Proposing a change

For anything larger than a small fix, such as a new test, estimator or check, open an issue first so that the
design can be agreed before the work starts.

## Setting up

```bash
git clone https://github.com/DS4AI-UPB/outletwise
cd outletwise
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
```

outletwise needs Python 3.11 or later. The test suite also runs the examples in the docstrings.

## Pull requests

- Keep each pull request to one topic, and say what it changes and why.
- Add or update tests. A new test or estimator is checked against a published example, a known distribution
  or a simulation with a known answer.
- Keep the core dependent on NumPy, pandas, SciPy and scikit-learn only. matplotlib stays in the `plot` extra
  and is imported where it is used.
- Follow the style of the surrounding code: lines of at most 120 characters, docstrings with an example where
  it helps, and error messages defined in `src/outletwise/errors.py` that say what went wrong and how to fix it.
- Update the README when users will see the change.
- Every pull request runs the checks in `.github/workflows/ci.yml`, and all of them must pass before it is
  merged: `ruff check`, the test suite on Linux, Windows and macOS for Python 3.11 to 3.14 and with the oldest
  dependency versions `pyproject.toml` allows, the package build with an install without matplotlib, and the
  quick start example. A new push to the pull request runs them again.

## For maintainers

- The branch protection for `main` is in `.github/main-branch-ruleset.json`: import it once from the repository's
  Settings → Rules → Rulesets → New ruleset → Import a ruleset. It requires a pull request with one approval and
  the `all checks` job of the CI workflow, and lets administrators bypass it.
- A release: bump the version in `pyproject.toml`, `src/outletwise/version.py` and `CITATION.cff` (the CI checks
  that they agree), then publish a GitHub release; `.github/workflows/publish.yml` uploads the package to PyPI
  (it needs the `pypi` and `testpypi` environments and PyPI trusted publishing to be set up once).

## Code of conduct

Everyone who takes part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).
