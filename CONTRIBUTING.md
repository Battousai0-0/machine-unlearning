# Contributing

## Rules

- No direct pushes to `main`. Every change goes through a pull request.
- A PR is merged only after CI (`test`) passes and Rafiqul approves it.
- One branch per task, named `<yourname>/<task>`.
- Don't commit datasets or model weights.

## Workflow

Replace `<yourname>/<task>` with your own name and task (without the `< >`).

```bash
git clone https://github.com/rafiqulexe/machine-unlearning.git   # first time only

git switch main && git pull              # start from the latest main
git switch -c <yourname>/<task>          # new branch for your task
git add . && git commit -m "Describe your change"
git push -u origin <yourname>/<task>
```

Then on GitHub:

1. Open a PR into `main` (**Compare & pull request**).
2. Wait for CI. If it fails, fix on the same branch and push again.
3. Rafiqul reviews. Push fixes if changes are requested.
4. Once approved and green, merge and delete the branch.

If `main` moves ahead while you work, run `git merge main` on your branch before pushing.
