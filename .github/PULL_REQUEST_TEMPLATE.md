<!-- Thank you for contributing. Keep the pull request to one topic; see CONTRIBUTING.md. -->

## What this changes, and why

<!-- A few sentences. Link the issue it closes, if there is one: "Closes #12". -->

## Checklist

- [ ] Tests added or updated: a new test or estimator is checked against a published example, a known
      distribution or a simulation with a known answer
- [ ] `python -m pytest` and `ruff check .` pass locally
- [ ] The core still depends on NumPy, pandas, SciPy and scikit-learn only; matplotlib stays in the `plot`
      extra and is imported where it is used
- [ ] README and docstrings updated when users will see the change
