"""
modal — Cross-Modal Alignment for CSQP V2
==========================================

Modality-specific encoders that map natural language task descriptions,
input-output examples, and program structures into a shared thread space
(ℝ^embed_dim) with alignment losses.

Implements §3.6 of the CSQP design doc.

Public API
----------
Encoders:
    TextEncoder  — NL descriptions → thread space  (GRU-based)
    IOEncoder    — I/O example pairs → thread space (DeepSets-based)

Alignment:
    CrossModalAligner — paired + contrastive losses across modalities

Training:
    AnnotatedTask       — multi-modal task record
    ModalTrainer        — end-to-end alignment training loop
    ModalTrainingConfig — hyperparameters
    ModalTrainingResult — training outcome
    collect_annotations — build training corpus from task registry
    generate_description — NL description from task name
    augment_descriptions — paraphrase augmentation

Retrieval:
    Modality          — enum: TEXT / IO / PROGRAM
    MemoryEntry       — single item in cross-modal memory
    CrossModalMemory  — in-memory embedding store with cosine retrieval
    cross_modal_retrieve — query in any modality → k-nearest items
    build_memory      — populate memory from AnnotatedTask list

Gold Solutions & Corpus:
    expr_to_summary       — Expr → canonical weave summary string
    bool_io_to_int_io     — convert boolean IO tuples to integer pairs
    build_gold_summaries  — all 57 tasks → summary strings
    build_full_corpus     — combined int + bool annotated corpus
    build_int_corpus      — integer task corpus with train/test split
    build_bool_corpus     — boolean task corpus with train/test split
    augment_corpus_from_history — ECP loop retrain hook

Task Generation:
    generate_int_tasks        — random expression sampling → AnnotatedTask list
    estimate_unique_behaviors — estimate unique programs at a given depth
"""

from .text_encoder import TextEncoder
from .io_encoder import IOEncoder
from .alignment import CrossModalAligner
from .modal_trainer import (
    AnnotatedTask,
    ModalTrainer,
    ModalTrainingConfig,
    ModalTrainingResult,
    collect_annotations,
    generate_description,
    augment_descriptions,
)
from .retrieval import (
    Modality,
    MemoryEntry,
    CrossModalMemory,
    cross_modal_retrieve,
    build_memory,
)
from .gold_solutions import (
    expr_to_summary,
    bool_io_to_int_io,
    build_gold_summaries,
    build_full_corpus,
    build_int_corpus,
    build_bool_corpus,
    augment_corpus_from_history,
)
from .task_generator import generate_int_tasks, estimate_unique_behaviors

__all__ = [
    # Encoders
    "TextEncoder",
    "IOEncoder",
    # Alignment
    "CrossModalAligner",
    # Training
    "AnnotatedTask",
    "ModalTrainer",
    "ModalTrainingConfig",
    "ModalTrainingResult",
    "collect_annotations",
    "generate_description",
    "augment_descriptions",
    # Retrieval
    "Modality",
    "MemoryEntry",
    "CrossModalMemory",
    "cross_modal_retrieve",
    "build_memory",
    # Gold solutions & corpus
    "expr_to_summary",
    "bool_io_to_int_io",
    "build_gold_summaries",
    "build_full_corpus",
    "build_int_corpus",
    "build_bool_corpus",
    "augment_corpus_from_history",
    # Task generation
    "generate_int_tasks",
    "estimate_unique_behaviors",
]
