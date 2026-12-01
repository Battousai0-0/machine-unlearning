# Roadmap

Who does what, in which order, and by when. Final submission: **15 December 2026**.

## Team

| Member | Owns | Branch prefix |
|---|---|---|
| Md. Rafiqul Islam (lead) | Setup, training, GPU runs, ViT, report | `rafiq/` |
| Musaddikul Islam Saad | MIA, fine-tuning, random labels, sweep script, plots | `saad/` |
| MD. Mohiminul Islam | Metrics, gradient ascent, SCRUB, SISA, demo | `mohiminul/` |

## At a glance

| Phase | Work | Dates | Status |
|---|---|---|---|
| 0. Setup | Repo, config, run script, CI | 1–2 Dec | Done |
| 1. Data and model | Data splits, ResNet-18, ViT-small, training loop | 3–5 Dec | Done |
| 2. Methods and base models | Methods, metrics, MIA, sweep script; train original and retrained models | 6–9 Dec | In progress |
| 3. Experiments | All 36 runs, tables and plots | 10–12 Dec | Not started |
| 4. ViT (optional) | Repeat the key runs on ViT-small | 12–13 Dec | Not started |
| 5. Deliverables | Report, slides, demo, practice | 13–14 Dec | Not started |
| Submit | Final submission | 15 Dec | |

## How we work

- Every piece of work has an issue. Each issue gets its own branch, `<name>/<task>`, and a pull request into `main`. See [CONTRIBUTING.md](CONTRIBUTING.md).
- Write `Closes #<issue>` in the PR description, so the issue closes when the PR is merged.
- A PR is merged only after CI passes and Rafiqul approves it.
- After a merge, everyone updates their copy: `git switch main && git pull`.
- Model checkpoints (`*.pt`) and the dataset never go in Git. Checkpoints are shared through Google Drive.
- Run results (one small JSON file per run in `results/runs/`) do go in Git.
- Before opening a PR, run `ruff format .`, `ruff check .` and `pytest -q`. The full list of checks is in [CONTRIBUTING.md](CONTRIBUTING.md).

## Issue labels and types

| | Meaning |
|---|---|
| `ready` label | Can start now |
| `waiting` label | Waiting on another issue. Switch it to `ready` when that issue is closed. |
| Type **Feature** | New code |
| Type **Task** | Work that is not new code: training, running experiments, documents, the report |

Issue titles start with the step number, e.g. `8: Write accuracy metric`, so the order of work is clear. The step number is not the GitHub issue number.

Each issue has a **Dependencies** section ("Depends on" and "Blocks"). Hard dependencies are also set as **Blocked by** links on GitHub.

## Dependencies

| Step | Work | Owner | Depends on | Blocks |
|---|---|---|---|---|
| [7](https://github.com/rafiqulexe/machine-unlearning/issues/20) | Training loop | Rafiqul | nothing | Steps 10, 14, 16, 19 |
| [8](https://github.com/rafiqulexe/machine-unlearning/issues/9) | Accuracy metric | Mohiminul | nothing | Steps 17, 20 |
| [9](https://github.com/rafiqulexe/machine-unlearning/issues/6) | MIA | Saad | nothing | Step 17 |
| [10](https://github.com/rafiqulexe/machine-unlearning/issues/7) | Fine-tuning | Saad | Step 7 | Step 17 |
| [11](https://github.com/rafiqulexe/machine-unlearning/issues/8) | Random labels | Saad | nothing | Step 17 |
| [12](https://github.com/rafiqulexe/machine-unlearning/issues/10) | Gradient ascent | Mohiminul | nothing | Step 17 |
| [13](https://github.com/rafiqulexe/machine-unlearning/issues/11) | SCRUB | Mohiminul | nothing | Step 17 |
| [14](https://github.com/rafiqulexe/machine-unlearning/issues/21) | SISA | Mohiminul | Step 7 | Step 17 |
| [15](https://github.com/rafiqulexe/machine-unlearning/issues/26) | Sweep script | Saad | nothing (a full run needs Steps 8, 9) | Step 17 |
| [16](https://github.com/rafiqulexe/machine-unlearning/issues/22) | Train base models on GPU | Rafiqul | Step 7 | Steps 17, 20 |
| [17](https://github.com/rafiqulexe/machine-unlearning/issues/23) | Run all 36 experiments | Rafiqul | Steps 8–16 | Steps 18, 21 |
| [18](https://github.com/rafiqulexe/machine-unlearning/issues/27) | Tables and plots | Saad | nothing (final tables need Step 17) | Step 21 |
| [19](https://github.com/rafiqulexe/machine-unlearning/issues/24) | ViT settings (optional) | Rafiqul | Step 7 | nothing |
| [20](https://github.com/rafiqulexe/machine-unlearning/issues/28) | Demo notebook | Mohiminul | Steps 8, 16 | nothing |
| [21](https://github.com/rafiqulexe/machine-unlearning/issues/25) | Final report | Rafiqul | Steps 17, 18 | nothing |

The methods (Steps 10–14) can be written and tested on small, untrained models. Checking that they really forget needs the trained models from Step 16.

**What unblocks the others, in order:**

1. Step 7 (training loop) is merged. This unblocked fine-tuning, SISA and GPU training.
2. Merge Step 8 (metrics) and Step 9 (MIA) early. Every run needs them.
3. Train the base models (Step 16) by 7 December, so the methods can be checked on real models before 9 December.

---

## Phase 0: Setup (1–2 Dec) — done

- [x] Contributing guide ([Step 1](https://github.com/rafiqulexe/machine-unlearning/issues/14))
- [x] Project skeleton, config and run script ([Step 2](https://github.com/rafiqulexe/machine-unlearning/issues/15))
- [x] Project documents and diagrams ([Step 5](https://github.com/rafiqulexe/machine-unlearning/issues/18))
- [x] Roadmap ([Step 6](https://github.com/rafiqulexe/machine-unlearning/issues/19))

## Phase 1: Data and model (3–5 Dec) — done

- [x] Data splits for both tasks (class: all 5,000 "cat" images; random: 500 images, fixed by seed) ([Step 3](https://github.com/rafiqulexe/machine-unlearning/issues/16))
- [x] ResNet-18 and ViT-small for 32×32 images ([Step 4](https://github.com/rafiqulexe/machine-unlearning/issues/17))
- [x] Rafiqul: training loop and checkpoints, checked on real CIFAR-10 ([Step 7](https://github.com/rafiqulexe/machine-unlearning/issues/20))

## Phase 2: Methods and base models (6–9 Dec)

**Saad**

- [ ] MIA. It must score clearly above 50 on the original model before it is used to judge anything. ([Step 9](https://github.com/rafiqulexe/machine-unlearning/issues/6))
- [ ] Fine-tuning method ([Step 10](https://github.com/rafiqulexe/machine-unlearning/issues/7))
- [ ] Random labels method ([Step 11](https://github.com/rafiqulexe/machine-unlearning/issues/8))
- [ ] Sweep script: one command that runs every method × both tasks × 3 seeds ([Step 15](https://github.com/rafiqulexe/machine-unlearning/issues/26))

**Mohiminul**

- [ ] Accuracy metric ([Step 8](https://github.com/rafiqulexe/machine-unlearning/issues/9))
- [ ] Gradient ascent method ([Step 12](https://github.com/rafiqulexe/machine-unlearning/issues/10))
- [ ] SCRUB method ([Step 13](https://github.com/rafiqulexe/machine-unlearning/issues/11))
- [ ] SISA method ([Step 14](https://github.com/rafiqulexe/machine-unlearning/issues/21))

**Rafiqul**

- [ ] Train the original and retrained ResNet-18 models on the GPU (2 tasks × 3 seeds), target ≥ 90% test accuracy. Upload the checkpoints to Drive. ([Step 16](https://github.com/rafiqulexe/machine-unlearning/issues/22))

## Phase 3: Experiments (10–12 Dec)

- [ ] Rafiqul: run all 36 experiments on the GPU and commit the JSON files ([Step 17](https://github.com/rafiqulexe/machine-unlearning/issues/23))
- [ ] Saad: tables (mean ± std) and plots made from `results/runs/` ([Step 18](https://github.com/rafiqulexe/machine-unlearning/issues/27))

**Done when:** one command gives all results, and the tables and plots are made from them.

## Phase 4: ViT-small (12–13 Dec, optional)

- [ ] Rafiqul: training settings for ViT (AdamW) and its base models ([Step 19](https://github.com/rafiqulexe/machine-unlearning/issues/24))
- [ ] Mohiminul: run the two best methods on ViT-small
- [ ] Saad: add the ViT results to the tables

Skip this phase if time is short. The main results do not depend on it.

## Phase 5: Deliverables (13–14 Dec)

- [ ] Rafiqul: final report ([Step 21](https://github.com/rafiqulexe/machine-unlearning/issues/25))
- [ ] Mohiminul: demo notebook (forget one class, then show accuracy and MIA before and after) ([Step 20](https://github.com/rafiqulexe/machine-unlearning/issues/28))
- [ ] All: slides, each person presents their own part
- [ ] All: one full practice run

**Done when:** everything is on `main` and ready to submit on 15 December.
