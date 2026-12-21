# CSQP-V2 Modal Breakthrough Updates (Mar 2026)

This document summarizes the upgrades added to `csqp_v2.modal` during the March 2026 optimization cycle.

## 1) Core Training Upgrades

Files:
- `csqp_v2/modal/alignment.py`
- `csqp_v2/modal/modal_trainer.py`
- `csqp_v2/modal/train_modal.py`

What was added:
- Symmetric InfoNCE objective (bidirectional contrastive term).
- Hard-negative margin penalty.
- Type-aware hard negatives (`int` vs `bool`) via `type_hard_negative_weight`.
- Pair-specific loss weighting (`lambda_ti`, `lambda_ip`, `lambda_tp`).
- Type-balanced mini-batching with configurable ratios and minimums.
- Generated-task curriculum controls (`generated_ratio_start`, `generated_ratio_end`).

Why:
- Improve domain robustness and reduce integer collapse.
- Prevent generated tasks from overwhelming gold-task signal.

## 2) Retrieval and Reranking Upgrades

File:
- `csqp_v2/modal/retrieval.py`

What was added:
- Two-stage retrieval (`cross_modal_retrieve_two_stage`):
  - Stage 1: coarse candidate fetch.
  - Stage 2: fusion rerank using primary score + text/IO/program evidence.
- Type-consistency prior in reranking.
- MMR-style diversity penalty for near-duplicate suppression.
- Confidence-gated fusion using stage-1 margin:
  - High confidence: trust primary more.
  - Low confidence: increase multimodal evidence influence.

Why:
- Improve candidate quality at top-k.
- Reduce ranking instability and duplicate-heavy outputs.

## 3) Evaluation and Robustness Upgrades

File:
- `csqp_v2/modal/eval_modal.py`

What was added:
- Gold-only evaluation view (excluding generated-memory dilution).
- Per-domain metrics (integer/boolean) for both global and gold-only memory.
- Deterministic seeding support (`--seed`).
- Rerank auto-tuning (`--auto-tune-rerank`) with optional per-type tuning.
- Bounded diversity auto-tune range (`--min-rerank-diversity`, `--max-rerank-diversity`).
- Confidence-gating controls.
- Profile presets:
  - `--profile balanced`
  - `--profile boolean-io`
  - `--profile none`
- Multi-scorecard execution in one run:
  - `--scorecard-profiles balanced,boolean-io`

Why:
- Compare settings consistently.
- Select robust defaults by mean/std, not single-seed wins.

## 4) Robust Benchmark Outputs

Folders:
- `results/ablations/`
- `results/seeds/`
- `results/seeds_robust/`

Summary file:
- `results/seeds_robust/summary.csv`

What this gives:
- Seed-averaged ON/OFF comparisons.
- Mean and variance tracking for key metrics.

## 5) Recommended Default Command (Balanced Profile)

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 120 --k 5 \
  --generated-tasks 1000 --generated-depth 4 \
  --output-json results/modal_eval_v2_balanced_default.json \
  --lambda-paired 1.0 --lambda-contrastive 0.7 \
  --lambda-ti 1.0 --lambda-ip 1.8 --lambda-tp 1.0 \
  --temperature 0.06 \
  --hard-negative-weight 0.30 --type-hard-negative-weight 0.35 \
  --hard-negative-k 4 --hard-negative-margin 0.08 \
  --generated-ratio-start 0.10 --generated-ratio-end 0.45 \
  --bool-batch-ratio 0.45 --min-bool-per-batch 3 --min-int-per-batch 3 \
  --warmup-epochs 12 --batch-size 16 --lr 0.001 \
  --coarse-k 96 \
  --profile balanced
```

## 6) Recommended Dual-Scorecard Command

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 120 --k 5 \
  --generated-tasks 1000 --generated-depth 4 \
  --output-json results/modal_eval_v2_scorecards.json \
  --lambda-paired 1.0 --lambda-contrastive 0.7 \
  --lambda-ti 1.0 --lambda-ip 1.8 --lambda-tp 1.0 \
  --temperature 0.06 \
  --hard-negative-weight 0.30 --type-hard-negative-weight 0.35 \
  --hard-negative-k 4 --hard-negative-margin 0.08 \
  --generated-ratio-start 0.10 --generated-ratio-end 0.45 \
  --bool-batch-ratio 0.45 --min-bool-per-batch 3 --min-int-per-batch 3 \
  --warmup-epochs 12 --batch-size 16 --lr 0.001 \
  --coarse-k 96 \
  --scorecard-profiles balanced,boolean-io
```

## 7) Next Step Toward Breakthrough

Move optimization target from embedding proxies to search outcomes:
- Track and optimize `solve@budget`, `nodes_to_first_solution`, and verifier-approved success.
- Train reranker/proposal score directly from symbolic search outcomes.
