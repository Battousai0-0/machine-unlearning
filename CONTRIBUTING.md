# Contributing

## Rules

- No direct pushes to `main`. Every change goes through a pull request (PR).
- Every PR is for one issue. One branch per issue, named `<yourname>/<task>`.
- A PR is merged only after all CI checks pass and Rafiqul approves it.
- Don't commit datasets or model weights.

## What every PR must pass

CI runs these on every PR. If one fails, the PR cannot be merged.

| Check | What it means | How to fix |
|---|---|---|
| PR links an issue | The PR description has a line like `Closes #6` | Edit the PR description |
| Lint | No code errors like unused imports or wrong names | `ruff check . --fix`, then fix the rest by hand |
| Format | Code follows one style (line length, blank lines, spacing) | `ruff format .` |
| Tests | All tests in `tests/` pass | `pytest -q`, then fix the failing part |

Run all of them on your computer before you push:

```bash
ruff format .
ruff check .
pytest -q
```

## What your tests must check

Tests must check that the result is right, not only that the code runs. A test that only uses very easy cases can pass even when the code is wrong.

Add your own tests in `tests/test_<your file>.py`. These checks in `tests/test_results.py` also run on your code by themselves:

| Part | Must pass |
|---|---|
| MIA (`mia.py`) | Score above 65% on losses like a model that remembers, and between 45% and 55% when both sets have the same losses |
| Accuracy (`metrics.py`) | Gives the exact percent of correct predictions |
| Every unlearning method | Registered with a name from `config.METHODS`; returns the model with the same output shape; retain accuracy drops by at most 15 points; forget accuracy does not go up; same seed gives the same result |

A check is skipped until its part is written. Don't change these limits on your own. Talk to the team first.

## Workflow

Replace `<yourname>/<task>` with your own name and task (without the `< >`).

```bash
git clone https://github.com/rafiqulexe/machine-unlearning.git   # first time only

git switch main && git pull              # start from the latest main
git switch -c <yourname>/<task>          # new branch for your task
# write code and tests, then run the three checks above
git add . && git commit -m "Describe your change"
git push -u origin <yourname>/<task>
```

Then on GitHub:

1. Open a PR into `main` (**Compare & pull request**). Fill in the template: what changed, how you tested it, and `Closes #<issue>`.
2. Wait for CI. If it fails, fix on the same branch and push again.
3. Rafiqul reviews. Push fixes if changes are requested.
4. Once approved and green, merge and delete the branch.

If `main` moves ahead while you work, run `git merge main` on your branch before pushing.
