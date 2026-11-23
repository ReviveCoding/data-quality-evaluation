# Data Quality & Evaluation v2

How should a limited review budget be spent on noisy labels, and how should a classifier learn from images with more than one plausible label? This project compares review policies at a fixed 5% reference-review budget and 10% second-model budget, and measures the downstream effect on image classification.

## Audited interim results

| Experiment | Comparison | Result |
| --- | --- | --- |
| CIFAR-10.1 v6, 2,000 images | ResNet-18 trained on uncertainty-curated vs. original labels | 69.20% vs. 61.90% accuracy, 146 additional correct predictions, one training seed |
| CIFAR-100, 9,988 eligible images | Adaptive candidate sets vs. dropping the loss on the same images | 4,733 vs. 4,594 correct, +1.39 percentage points, paired 95% interval [+0.48, +2.30], first of six planned pairs |
| CIFAR-10N / CIFAR-100N | Uncertainty vs. random second-model allocation at equal budgets | +3.82 / +1.03 net label corrections per 1,000 images, averaged over three audit seeds |
| xLAM and APIGen-MT, 600 controlled cases | Logistic repair policy vs. context-and-execution rules | 535 vs. 513 correct final outcomes across 12 tool families |

Net corrections subtract damage to initially correct labels. Learned expected-gain routing yielded fewer net corrections than uncertainty routing on both CIFAR-N datasets. The classifier accuracy gain above uses uncertainty-based curation. Tool-call results depend on the mix of families.

## Replay the release results

From the repository root, run the following with Python 3.9 or later. The replay requires only the standard library and works offline.

```sh
python replay/verify.py
```

The two replay CSVs contain one reference label and two top-1 predictions per image, exported from the archived logits. The script also totals the original tool-case outcomes and checks the reported budget-matched contrasts.

## Release scope

The v23 archive was captured on November 22, 2026 at 10:23 p.m. US Eastern. It contains eight of 100 original fits and two of 42 follow-up fits. ImageNet ReaL evaluation was pending. Training after that cutoff is tracked separately. The English interim report is attached to the GitHub prerelease.

The repository contains the experiment source under `audit/` and `dqv2/`, selected original tables under `dqv2/results/`, and study designs under `deliverables/`. The full training procedure uses additional archived predictions, inputs and caches. The original archive and instructions are linked below.

- [Full v23 experiment archive, owner access](https://chatgpt.com/library?file_id=libfile_fde3_f-deb7de1c0b9081918df8bb5a3d58219c_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal). Archive SHA-256: `1fdbddbb4b6e277b01194fc8391170dbf5db08431da97463c0c6ae67c5274762`
- [Original reproduction procedure](dqv2/REPRODUCE.md)
- [Frozen experiment status](dqv2/results/execution_status.json)
