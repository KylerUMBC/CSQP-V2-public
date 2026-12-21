# CSQP-V2

**Compositional Synthesis via Quotiented Programs — Version 2**

CSQP-V2 implements the full CSQP architecture for program synthesis, building on V1's verified symbolic substrate with major additions: weave DAGs with typed interfaces, multi-resolution anchor lattices, structural quotienting with parametric macro discovery, a learned bridge (enc\_sym/dec\_sym) with compositional consistency, sheaf-theoretic drift detection, and cross-modal alignment.

## Architecture

```
csqp_v2/
  kernel/     Verified symbolic kernel — AST nodes, rewrite rules, semantics, verifier
  hdc/        Hyperdimensional computing — bipolar vectors, anchors, program encoding
  weave/      Weave DAGs — typed interfaces, composition, canonical summaries
  anchor/     Program anchor lattice — multi-resolution bucketization, neighborhoods
  search/     Synthesis engine — enumerator, harmony, structural quotienting, schemas,
              learned proposal network (P_θ)
  bridge/     Learned bridge — enc_sym/dec_sym, cycle-consistency, L_comp,
              semantic promotion map
  loop/       Expand-Contract-Promote orchestrator with drift detection
  sheaf/      Sheaf-theoretic drift — stalks, restriction maps, persistent homology,
              tangent/normal decomposition, optimal transport
  modal/      Cross-modal alignment — text/IO/program encoders, retrieval
  tasks/      Task definitions — integer, boolean, differential equation domains
  lang/       Corpus, templates, template library
  pipeline/   End-to-end pipeline — ingest, encode, index, induce, retrieve, evaluate
benchmarks/   V1 vs V2 performance comparisons
tests/        Test suite
```

## Key Improvements over V1

| Metric | V1 | V2 Target |
|--------|-----|-----------|
| Parametric macros discovered | **0** | ≥ 3 |
| OEQ speedup | 2.4x | ≥ 2.4x |
| Bridge speedup | 6.62x mean / 99x peak | ≥ 6.62x |
| Macro compounding | 81.7% | ≥ 81.7% |
| Compositional consistency (L\_comp) | N/A | Monotonically decreasing |
| Cross-modal retrieval (text→prog) | N/A | Top-5 recall ≥ 0.6 |

## Cross-Modal Alignment

The `modal/` package trains three modality-specific encoders to map task descriptions (text), input-output examples (IO), and program structures into a shared 256-dimensional thread space.

### Training

```bash
# Train all encoders (integer + boolean tasks, 100 epochs)
python -m csqp_v2.modal.train_modal --epochs 100

# Integer tasks only, save checkpoint
python -m csqp_v2.modal.train_modal --epochs 100 --no-bool --save checkpoints/modal.pt

# Export loss curve to JSON
python -m csqp_v2.modal.train_modal --epochs 100 --output-json results/losses.json
```

### Evaluation

```bash
# Train fresh and evaluate (default)
python -m csqp_v2.modal.eval_modal --epochs 100 --k 5

# Evaluate from checkpoint
python -m csqp_v2.modal.eval_modal --checkpoint checkpoints/modal.pt --k 5

# Save metrics
python -m csqp_v2.modal.eval_modal --epochs 100 --output-json results/modal_eval.json
```

### Baseline Results (100 epochs, 28 train / 34 test tasks)

| Metric | Train | Test |
|--------|-------|------|
| Text→Prog Recall@5 | 0.929 | 0.118 |
| IO→Prog Recall@5 | 0.964 | 0.147 |

| Cross-Modal Cosine | Mean |
|----|------|
| Text ↔ IO | 0.384 |
| IO ↔ Prog | 0.542 |
| Text ↔ Prog | 0.509 |

Per-domain test recall (IO→Prog):

| Domain | Text Recall@5 | IO Recall@5 |
|--------|---------------|-------------|
| Integer (20 test) | 0.105 | 0.053 |
| Boolean (14 test) | 0.143 | 0.286 |

The train/test gap is expected with 28 training tasks. Test recall improves as the corpus grows — run the ECP loop to discover solutions, then retrain via `augment_corpus_from_history()`.

### Visualization

See `notebooks/cross_modal_analysis.ipynb` for interactive plots:
- Loss curves
- PCA / t-SNE embedding projections (by modality and domain)
- Cross-modal similarity heatmaps
- Cosine distribution histograms
- Recall@K sweep curves

```bash
pip install matplotlib scikit-learn jupyter
jupyter notebook notebooks/cross_modal_analysis.ipynb
```

## Setup

```bash
# Create and activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Requirements

- Python 3.13+
- PyTorch
- NumPy, SciPy, SymPy
- See `requirements.txt` for full list

## Design Document

The implementation follows the CSQP-Update3 design document, mapping sections to implementation phases:

| Design Doc Section | Implementation |
|---|---|
| §3.1 Symbolic Kernel and Weaves | `kernel/`, `weave/` |
| §3.2–3.3 Thread Space, Anchors | `anchor/` |
| §3.4–3.5 Bridge, Promotion Map | `bridge/` |
| §3.6 Multi-Modal Inputs | `modal/` |
| §4.1–4.5 Compositional Alignment | `weave/`, `bridge/` |
| §5.1–5.6 ECP Loop | `search/`, `loop/` |
| §6 Sheaf-Theoretic Semantics | `sheaf/` |

## License & Third-Party Notices

- **Original project code, documentation, and notebooks:** PolyForm Noncommercial License 1.0.0 (`PolyForm-Noncommercial-1.0.0`) — see [LICENSE](LICENSE) and [NOTICE](NOTICE). This applies only to original project material that the licensor has the right to license (including shared lineage from `CSQP-V1`) and does not revoke or alter any prior license grants.
- **Third-party dependencies:** External Python packages listed in `requirements.txt` and above remain under their own respective licenses.
- **External SimpleWiki data (not bundled):** Simple Wikipedia dumps used optionally with `csqp_v2/pipeline/` are separately licensed by Wikimedia under CC BY-SA 4.0 and GFDL.
