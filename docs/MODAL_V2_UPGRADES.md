# CSQP-V2 Modal System Upgrades

## Why This Exists
This document tracks the major modal-system upgrades added during the current optimization cycle, including retrieval/reranking changes, robustness features, profile support, and benchmarking workflows.

## Core Upgrades Added

### 1) Type-Aware Training
Implemented in:
- `csqp_v2/modal/alignment.py`
- `csqp_v2/modal/modal_trainer.py`
- `csqp_v2/modal/train_modal.py`

What was added:
- Symmetric contrastive loss (both directions).
- Hard-negative margin loss.
- Type-aware hard negatives (integer-vs-integer and boolean-vs-boolean pressure).
- Type-balanced mini-batching controls:
  - `--bool-batch-ratio`
  - `--min-bool-per-batch`
  - `--min-int-per-batch`
  - `--disable-type-balance`

Why:
- Prevent class/domain imbalance from collapsing integer performance.
- Improve discriminative pressure inside each domain.

---

### 2) Two-Stage Retrieval + Fusion Reranking
Implemented in:
- `csqp_v2/modal/retrieval.py`
- `csqp_v2/modal/eval_modal.py`

What was added:
- Stage-1 coarse retrieval (`coarse_k`).
- Stage-2 fusion rerank combining:
  - primary coarse score
  - text evidence
  - IO evidence
  - optional program evidence
  - type-consistency bonus
- Optional MMR-style diversity penalty to reduce near-duplicate top-k collapse.

Main flags:
- `--coarse-k`
- `--rerank-primary-weight`
- `--rerank-text-weight`
- `--rerank-io-weight`
- `--rerank-program-weight`
- `--rerank-type-bonus`
- `--rerank-diversity-penalty`
- `--disable-two-stage-rerank`

---

### 3) Robust Reranking Controls
Implemented in:
- `csqp_v2/modal/eval_modal.py`
- `csqp_v2/modal/retrieval.py`

What was added:
- Confidence-gated reranking:
  - adapt primary-vs-evidence fusion based on stage-1 top1-top2 margin.
- Bounded diversity floor/ceiling during tuning:
  - avoids diversity collapsing to 0.0.
- Auto-tune rerank weights on train set.
- Optional per-type auto-tuning (separate int and bool packs).

Main flags:
- `--auto-tune-rerank`
- `--auto-tune-max-tasks`
- `--disable-auto-tune-by-type`
- `--rerank-confidence-gating`
- `--rerank-margin-low`
- `--rerank-margin-high`
- `--rerank-primary-gain`
- `--min-rerank-diversity`
- `--max-rerank-diversity`

---

### 4) Gold-Only and Domain Diagnostics
Implemented in:
- `csqp_v2/modal/eval_modal.py`

What was added:
- Gold-only retrieval metrics (memory excludes generated tasks).
- Per-domain retrieval metrics (integer, boolean), including gold-only versions.

Why:
- Prevent generated-memory dilution from hiding true progress.
- Isolate integer bottlenecks explicitly.

---

### 5) Deterministic Evaluation Support
Implemented in:
- `csqp_v2/modal/eval_modal.py`

What was added:
- Global seed plumbing for deterministic runs:
  - `--seed`
  - `--generated-seed`

---

### 6) Profile/Scorecard Support
Implemented in:
- `csqp_v2/modal/eval_modal.py`

What was added:
- Profile-based evaluation mode for fast side-by-side scorecards.
- Example smoke usage:

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 1 --k 3 --generated-tasks 20 --generated-depth 3 \
  --output-json results/modal_eval_profile_smoke.json \
  --profile balanced --scorecard-profiles balanced,boolean-io --seed 123
```

Expected behavior:
- Both scorecards run and print independently.
- One JSON output contains profile-aware metrics.

---

### 7) Search-Outcome Probe (New Phase)
Implemented in:
- `csqp_v2/modal/eval_modal.py`

What was added:
- Optional solve-outcome probe that evaluates retrieval quality by downstream synthesis outcomes, not just embedding recall.
- Uses retrieved support programs as bridge guidance on held-out gold test tasks.
- Reports solve-oriented metrics in `metrics["search_probe"]`:
  - `solve_rate_base` and `solve_rate_guided`
  - `solve_rate_delta`
  - `guided_phase_solve_rate`
  - `mean_base_expansions` / `mean_guided_expansions`
  - `mean_speedup`
  - per-task details and retrieved support task names

Why:
- Moves optimization target toward breakthrough criteria (`solve@budget`) instead of only proxy alignment metrics.

Main flags:
- `--run-search-probe`
- `--search-probe-max-tasks`
- `--search-probe-topn-exprs`
- `--search-probe-query-mode`
- `--search-probe-max-size`
- `--search-probe-beam-k`
- `--search-probe-time-budget`
- `--search-probe-guided-budget-fraction`
- `--search-probe-seed`

---

### 8) Probe-Driven Profile Auto-Selection (New Phase)
Implemented in:
- `csqp_v2/modal/eval_modal.py`

What was added:
- Optional automatic profile selection based on search-probe outcomes.
- Evaluates candidate profiles and selects the best by a solve-oriented score.
- Writes explicit selection metadata to JSON under `profile_selection`:
  - `method`
  - `selected_profile`
  - `candidate_scores`
  - `requires_search_probe`

Selection behavior:
- Primary signal: `search_probe.solve_rate_guided`
- Secondary signals: `solve_rate_delta`, `guided_phase_solve_rate`, and a capped speedup term
- Fallback scoring uses retrieval metrics if probe metrics are unavailable

Main flags:
- `--auto-select-profile-by-probe`
- `--profile-candidates`

Example:

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 25 --k 5 --generated-tasks 500 --generated-depth 4 \
  --seed 123 --generated-seed 123 \
  --auto-select-profile-by-probe \
  --profile-candidates balanced,boolean-io \
  --run-search-probe --search-probe-max-tasks 14 \
  --search-probe-topn-exprs 5 --search-probe-query-mode both \
  --search-probe-time-budget 5.0 --search-probe-max-size 12 \
  --output-json results/modal_eval_auto_profile_seed123.json
```

---

### 9) Two-Pass Auto-Selection + Final Eval (New Phase)
Implemented in:
- `csqp_v2/modal/eval_modal.py`

What was added:
- Two-pass mode for profile automation:
  - Pass 1: evaluate profile candidates with probe scoring and select best profile.
  - Pass 2: run a final evaluation using only the selected profile.
- Selection-pass and final-pass metadata are persisted in JSON:
  - `profile_selection.method = search_probe_auto_select_two_pass`
  - `selection_scorecards` (pass-1 metrics)
  - `final_pass` (selected profile + whether probe was kept in final pass)

Main flags:
- `--auto-select-two-pass`
- `--two-pass-keep-search-probe`
- `--selection-probe-max-tasks`
- `--selection-probe-time-budget`

Example:

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 25 --k 5 --generated-tasks 500 --generated-depth 4 \
  --seed 123 --generated-seed 123 \
  --auto-select-profile-by-probe --auto-select-two-pass \
  --profile-candidates balanced,boolean-io \
  --selection-probe-max-tasks 10 --selection-probe-time-budget 2.5 \
  --run-search-probe --search-probe-max-tasks 14 \
  --search-probe-topn-exprs 5 --search-probe-query-mode both \
  --search-probe-time-budget 5.0 --search-probe-max-size 12 \
  --output-json results/modal_eval_two_pass_seed123.json
```

---

### 10) Hard-Task Replay From Probe Failures (New Phase)
Implemented in:
- `csqp_v2/modal/eval_modal.py`
- `csqp_v2/modal/train_modal.py`

What was added:
- Training can now replay unsolved probe tasks from a prior result JSON.
- The loader scans `search_probe.per_task` in root, `scorecards`, and `selection_scorecards`.
- Any task with `guided_found = false` is upweighted in the next training run.
- Replay metadata is persisted under `hard_replay` in output JSON.

Main flags:
- `--replay-from-json`
- `--replay-factor`
- `--disable-replay-proxy-on-miss`
- `--replay-proxy-max-extra-ratio`
- `--replay-proxy-int-threshold`
- `--replay-proxy-bool-threshold`

Default behavior:
- If a replay task is not present in train split, the system applies type-level proxy replay
  (boolean or integer train entries) so replay still changes training dynamics.
- Proxy replay is now capped by `replay_proxy_max_extra_ratio` and can be gated by prior
  run quality thresholds for integer and boolean domains.

Example:

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 25 --k 5 --generated-tasks 1000 --generated-depth 5 \
  --seed 123 --generated-seed 123 \
  --replay-from-json results/modal_eval_two_pass_medium_seed123.json \
  --replay-factor 3 \
  --auto-select-profile-by-probe --auto-select-two-pass \
  --profile-candidates balanced,boolean-io \
  --selection-probe-max-tasks 10 --selection-probe-time-budget 2.5 \
  --run-search-probe --search-probe-max-tasks 14 \
  --search-probe-topn-exprs 5 --search-probe-query-mode both \
  --search-probe-time-budget 5.0 --search-probe-max-size 12 \
  --output-json results/modal_eval_two_pass_medium_replay_seed123.json
```

## Benchmark Artifacts Produced

- Ablation set:
  - `results/ablations/*.json`
- Seeded comparison:
  - `results/seeds/on_seed*.json`
  - `results/seeds/off_seed*.json`
- Robust 5-seed comparison:
  - `results/seeds_robust/on_seed*.json`
  - `results/seeds_robust/off_seed*.json`
  - `results/seeds_robust/summary.csv`

## Reading the Smoke Run You Just Executed
Your run used:
- `epochs=1`
- profile scorecards (`balanced`, `boolean-io`)

Interpretation:
- This validates profile routing and metric plumbing.
- It does NOT validate final model quality.
- At 1 epoch, cross-modal geometry can still be near-untrained or unstable.

## Recommended Operational Modes

### Balanced (default)
Use when optimizing overall performance and integer recovery stability.

### Boolean-IO profile
Use when prioritizing IO-heavy boolean behavior.

## Practical Next Step
Run a medium-length profile benchmark (not smoke) and compare both profiles under identical seeds:

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 25 --k 5 --generated-tasks 500 --generated-depth 4 \
  --seed 123 --generated-seed 123 \
  --profile balanced --scorecard-profiles balanced,boolean-io \
  --auto-tune-rerank --rerank-confidence-gating \
  --min-rerank-diversity 0.06 --max-rerank-diversity 0.16 \
  --output-json results/modal_eval_profile_medium_seed123.json
```

If profile deltas are small or unstable, move to 5-seed mean/std before changing architecture again.

Then run the new solve-outcome phase on the same checkpoint configuration:

```powershell
python -m csqp_v2.modal.eval_modal \
  --epochs 25 --k 5 --generated-tasks 500 --generated-depth 4 \
  --seed 123 --generated-seed 123 \
  --profile balanced --scorecard-profiles balanced,boolean-io \
  --auto-tune-rerank --rerank-confidence-gating \
  --min-rerank-diversity 0.06 --max-rerank-diversity 0.16 \
  --run-search-probe --search-probe-max-tasks 14 \
  --search-probe-topn-exprs 5 --search-probe-query-mode both \
  --search-probe-time-budget 5.0 --search-probe-max-size 12 \
  --output-json results/modal_eval_profile_medium_with_probe_seed123.json
```
