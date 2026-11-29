# Teaching AI to Forget: Machine Unlearning in Deep Neural Networks

CSE445 (Machine Learning) group project.

## Goal

Make a trained model forget specific data without retraining it from scratch, and check how well it really forgets.

## Plan

- **Model and data:** ResNet-18 on CIFAR-10, using PyTorch (full runs on a local RTX 4070 GPU, small tests on CPU or Colab)
- **Unlearning methods:** fine-tuning, gradient ascent, random labels, SCRUB, SISA
- **Baseline:** retraining from scratch without the forgotten data
- **Tasks:**
  1. Forget one whole class
  2. Forget a random 1% of the training images
- **Metrics:** forget accuracy, retain accuracy, test accuracy, membership inference attack (MIA), run time
- **Optional:** repeat on a small Vision Transformer (ViT)

## Team

| Member | Role |
|---|---|
| Rafiqul Islam (lead) | Coordination and report |
| TBD | Data and baseline training |
| TBD | Unlearning methods |
| TBD | Evaluation, MIA, plots and demo |

## How we work

- Everyone works on their own branch (`name/topic`, e.g. `rafiq/readme`).
- No direct pushes to `main`. All changes go in through a pull request.
- A pull request can be merged only after CI passes and the owner approves.

Step-by-step guide: [CONTRIBUTING.md](CONTRIBUTING.md)

## Project layout

```
configs/            run settings (default.yaml = full run, small_test.yaml = quick check)
unlearn/
  config.py         RunConfig: model, task, method, seed and training settings
  runner.py         runs one experiment from start to end
  data.py           CIFAR-10 and forget / retain / test splits
  models/           ResNet-18 and ViT-small
  train.py          shared training loop and checkpoints
  methods/          one file per unlearning method
  metrics.py        accuracy
  mia.py            membership inference attack
  utils.py          seed, device, timer, JSON helpers
results/runs/       one JSON file per finished run
tests/              pytest tests (run by CI)
```

## Quick start

```bash
pip install -r requirements.txt
python -m unlearn.runner --config configs/small_test.yaml               # quick check
python -m unlearn.runner --set method=scrub task=random seed=1          # one full run
python -m unlearn.runner --set method=scrub --dry-run                   # only print the config
pytest -q                                                               # run the tests
```

## Status

The project skeleton is ready. Parts that are not written yet raise `NotImplementedError` with their name.
