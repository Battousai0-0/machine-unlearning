# Teaching AI to Forget: Machine Unlearning in Deep Neural Networks

CSE445 (Machine Learning) group project.

## Goal

Make a trained model forget specific data without retraining it from scratch, and check how well it really forgets.

## Plan

- **Model and data:** ResNet-18 on CIFAR-10, using PyTorch on Google Colab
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

## Status

Work in progress. Code structure will be added after the design is finalized.
