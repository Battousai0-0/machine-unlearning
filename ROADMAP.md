# Roadmap

Who does what, in which order, and by when. Final submission: **15 December 2026**.

## Team

| Member | Owns | Branch prefix |
|---|---|---|
| Md. Rafiqul Islam (lead) | Setup, training, SISA, all GPU runs, report | `rafiq/` |
| Musaddikul Islam Saad | Data, fine-tuning, random labels, MIA, plots | `saad/` |
| MD. Mohiminul Islam | Models, gradient ascent, SCRUB, metrics, demo | `mohiminul/` |

## At a glance

| Phase | Work | Dates | Status |
|---|---|---|---|
| 0. Setup | Repo, config, run script, CI | 1–2 Dec | Done |
| 1. Data and model | Data splits, ResNet-18, ViT-small, training loop | 3–5 Dec | In progress |
| 2. Methods and base models | Methods, metrics, MIA; train original and retrained models | 6–9 Dec | Not started |
| 3. Experiments | All 36 runs, tables and plots | 10–12 Dec | Not started |
| 4. ViT (optional) | Repeat the key runs on ViT-small | 12–13 Dec | Not started |
| 5. Deliverables | Report, slides, demo, practice | 13–14 Dec | Not started |
| Submit | Final submission | 15 Dec | |

## How we work

- Each task gets its own branch, `<name>/<task>`, and a pull request into `main`. See [CONTRIBUTING.md](CONTRIBUTING.md).
- A PR is merged only after CI passes and Rafiqul approves it.
- After a merge, everyone updates their copy: `git switch main && git pull`.
- Model checkpoints (`*.pt`) and the dataset never go in Git. Checkpoints are shared through Google Drive.
- Run results (one small JSON file per run in `results/runs/`) do go in Git.
- Before opening a PR, run `pytest -q` and `ruff check .` locally.

## Shared interfaces

Everyone builds against these. Change one only after talking to the team.

| File | Function | What it does |
|---|---|---|
| `unlearn/data.py` | `get_loaders(cfg)` | Builds the `train`, `forget`, `retain` and `test` loaders (plus eval versions without augmentation) |
| `unlearn/models/` | `get_model(name)` | Returns `resnet18` or `vit_small` for CIFAR-10 |
| `unlearn/train.py` | `train_model(...)`, `load_or_train(kind, ...)` | Trains a model; loads the original or retrained checkpoint, or trains it if missing |
| `unlearn/methods/<method>.py` | `unlearn(model, loaders, cfg, device)` | Returns the unlearned model |
| `unlearn/metrics.py` | `accuracy(model, loader, device)` | Accuracy from 0 to 100 |
| `unlearn/mia.py` | `mia_score(model, forget_loader, test_loader, device)` | MIA score from 0 to 100 (about 50 is the goal) |
| `unlearn/runner.py` | `python -m unlearn.runner --set ...` | Runs one experiment and saves its JSON |

---

## Phase 0: Setup (1–2 Dec) — done

- [x] Rafiqul: repo, CI, contributing guide
- [x] Rafiqul: project skeleton, config and run script
- [x] Rafiqul: project documents in `docs/`

## Phase 1: Data and model (3–5 Dec)

- [x] Data splits for both tasks (class: all 5,000 "cat" images; random: 500 images, fixed by seed)
- [x] ResNet-18 and ViT-small for 32×32 images
- [ ] Rafiqul `rafiq/train`: training loop and checkpoints
- [ ] Rafiqul: quick check on real CIFAR-10 with `configs/small_test.yaml`

## Phase 2: Methods and base models (6–9 Dec)

Code can be written and tested on small, untrained models. Real forgetting is checked once the base models are trained.

**Saad**

- [ ] `saad/mia`: `mia_score()`. It must score clearly above 50 on the original model before it is used to judge anything. ([#6](https://github.com/rafiqulexe/machine-unlearning/issues/6))
- [ ] `saad/finetune`: fine-tuning method ([#7](https://github.com/rafiqulexe/machine-unlearning/issues/7))
- [ ] `saad/random-labels`: random labels method ([#8](https://github.com/rafiqulexe/machine-unlearning/issues/8))

**Mohiminul**

- [ ] `mohiminul/metrics`: `accuracy()` ([#9](https://github.com/rafiqulexe/machine-unlearning/issues/9))
- [ ] `mohiminul/grad-ascent`: gradient ascent method ([#10](https://github.com/rafiqulexe/machine-unlearning/issues/10))
- [ ] `mohiminul/scrub`: SCRUB method ([#11](https://github.com/rafiqulexe/machine-unlearning/issues/11))

**Rafiqul**

- [ ] `rafiq/sisa`: SISA with shards, using `train_model()`
- [ ] GPU: train the original and retrained ResNet-18 models (2 tasks × 3 seeds), target ≥ 90% test accuracy. Upload the checkpoints to Drive.

**Merge order:** `metrics` and `mia` first, because every run needs them. The methods can merge in any order.

## Phase 3: Experiments (10–12 Dec)

- [ ] Rafiqul `rafiq/sweep`: one command that runs every method × both tasks × 3 seeds
- [ ] Rafiqul: run all 36 runs on the GPU and commit the JSON files
- [ ] Saad `saad/plots`: tables (mean ± std) and plots made from `results/runs/`

**Done when:** one command gives all results, and the tables and plots are made from them.

## Phase 4: ViT-small (12–13 Dec, optional)

- [ ] Rafiqul: training settings for ViT (AdamW) and its base models
- [ ] Mohiminul: run the two best methods on ViT-small
- [ ] Saad: add the ViT results to the tables

Skip this phase if time is short. The main results do not depend on it.

## Phase 5: Deliverables (13–14 Dec)

- [ ] Rafiqul `rafiq/report`: final report
- [ ] Mohiminul `mohiminul/demo`: demo notebook (forget one class, then show accuracy and MIA before and after)
- [ ] All: slides, each person presents their own part
- [ ] All: one full practice run

**Done when:** everything is on `main` and ready to submit on 15 December.
