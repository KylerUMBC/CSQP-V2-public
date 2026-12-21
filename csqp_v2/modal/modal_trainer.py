"""
modal_trainer.py
----------------
Training loop for cross-modal alignment.

Manages the training corpus, annotation collection, and end-to-end
training of text/IO/program encoders with alignment losses.

Training data comes from:
    - V1's toy tasks: programmatic names → templated NL descriptions
    - IO pairs from task definitions
    - Solution programs from ECP loop history

Corresponds to §3.6 of the design doc.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
import torch.optim as optim

from .alignment import CrossModalAligner
from .text_encoder import TextEncoder
from .io_encoder import IOEncoder
from ..tasks.bool_tasks import BOOL_TASKS

if TYPE_CHECKING:
    from ..bridge.enc_sym import EncSym
    from ..anchor.program_lattice import ProgramAnchorLattice


# ---------------------------------------------------------------------------
#  Annotated task
# ---------------------------------------------------------------------------

@dataclass
class AnnotatedTask:
    """A task with multi-modal annotations for cross-modal training."""
    name: str
    description: str
    io_pairs: List[Tuple[int, int]]
    solution_summaries: List[str] = field(default_factory=list)
    is_gold: bool = False


# ---------------------------------------------------------------------------
#  NL description templates
# ---------------------------------------------------------------------------

# Templates keyed by task name → human-readable description.
# Covers the 27 toy_tasks + 30 bool_tasks naming conventions.
_DESCRIPTION_TEMPLATES: Dict[str, str] = {
    "zero": "compute zero regardless of input",
    "identity": "return the input unchanged",
    "double": "compute double of x",
    "square": "compute the square of x",
    "successor": "compute x plus one",
    "predecessor": "compute x minus one",
    "triple": "compute triple of x",
    "negate": "compute the negation of x",
    "cube": "compute the cube of x",
    "square_plus_one": "compute x squared plus one",
    "three_x_squared": "compute three times x squared",
    "cond_negate": "negate x if x is nonzero else return zero",
    "abs_val": "compute the absolute value of x",
    "quartic": "compute x to the fourth power",
    "square_minus_one": "compute x squared minus one",
    "x_squared_plus_x": "compute x squared plus x",
    "two_x_squared": "compute two times x squared",
    "x_cubed_minus_x": "compute x cubed minus x",
}

# Augmentation synonyms for paraphrasing
_PARAPHRASE_PREFIXES = [
    "compute",
    "return",
    "calculate",
    "find",
    "output",
    "evaluate",
    "determine",
]

# Structural templates: {verb} is the stripped leading verb, {rest} is the remainder
_STRUCTURAL_TEMPLATES = [
    "given x, {verb} {rest}",
    "a function that {verb}s {rest}",
    "the task: {verb} {rest}",
    "for any input x, {verb} {rest}",
    "map x to {rest}",
]


def generate_description(task_name: str) -> str:
    """Generate an NL description from a task name.

    Falls back to humanising the snake_case name if no template exists.
    """
    if task_name in _DESCRIPTION_TEMPLATES:
        return _DESCRIPTION_TEMPLATES[task_name]
    # Fallback: "compute <humanised name>"
    human = task_name.replace("_", " ")
    return f"compute {human}"


def augment_descriptions(base: str, n: int = 3) -> List[str]:
    """Generate paraphrases of a base description.

    Combines prefix-swapping and structural templates for lexical variety.
    """
    descriptions = [base]
    # Strip leading verb
    rest = base
    verb = "compute"
    for prefix in _PARAPHRASE_PREFIXES:
        if rest.lower().startswith(prefix):
            verb = prefix
            rest = rest[len(prefix):].strip()
            break

    # Prefix-swap variants
    for prefix in _PARAPHRASE_PREFIXES:
        variant = f"{prefix} {rest}"
        if variant != base and variant not in descriptions:
            descriptions.append(variant)
        if len(descriptions) >= n:
            return descriptions[:n]

    # Structural template variants
    for tmpl in _STRUCTURAL_TEMPLATES:
        variant = tmpl.format(verb=verb, rest=rest)
        if variant not in descriptions:
            descriptions.append(variant)
        if len(descriptions) >= n:
            return descriptions[:n]

    return descriptions[:n]


# ---------------------------------------------------------------------------
#  Annotation collection
# ---------------------------------------------------------------------------

def collect_annotations(
    tasks: Dict[str, List[Tuple[int, int]]],
    history_summaries: Optional[Dict[str, List[str]]] = None,
) -> List[AnnotatedTask]:
    """Build annotated tasks from a task registry and optional history.

    Args:
        tasks: Mapping of task_name → IO pairs (e.g. from toy_tasks.TASKS).
        history_summaries: Optional mapping task_name → list of solution
            summary strings discovered by the ECP loop.

    Returns:
        List of AnnotatedTask objects ready for training.
    """
    annotations: List[AnnotatedTask] = []
    for name, io_pairs in tasks.items():
        desc = generate_description(name)
        solutions = (history_summaries or {}).get(name, [])
        annotations.append(AnnotatedTask(
            name=name,
            description=desc,
            io_pairs=io_pairs,
            solution_summaries=solutions,
        ))
    return annotations


# ---------------------------------------------------------------------------
#  Training config / result
# ---------------------------------------------------------------------------

@dataclass
class ModalTrainingConfig:
    """Hyperparameters for cross-modal alignment training."""
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 16
    lambda_paired: float = 1.0
    lambda_contrastive: float = 0.5
    lambda_ti: float = 1.0
    lambda_ip: float = 1.4
    lambda_tp: float = 1.0
    temperature: float = 0.07
    hard_negative_weight: float = 0.2
    type_hard_negative_weight: float = 0.25
    hard_negative_k: int = 3
    hard_negative_margin: float = 0.05
    generated_ratio_start: float = 0.25
    generated_ratio_end: float = 1.0
    type_balance_enabled: bool = True
    bool_batch_ratio: float = 0.5
    min_bool_per_batch: int = 2
    min_int_per_batch: int = 2
    warmup_epochs: int = 10  # linear LR warmup before cosine annealing
    lambda_comp: float = 0.3
    comp_batch_size: int = 16  # pairs sampled per step for L_comp
    use_projection: bool = True


@dataclass
class ModalTrainingResult:
    """Training outcome."""
    losses: List[float] = field(default_factory=list)
    epochs_trained: int = 0


# ---------------------------------------------------------------------------
#  Trainer
# ---------------------------------------------------------------------------

class ModalTrainer:
    """End-to-end trainer for cross-modal alignment.

    Wraps TextEncoder, IOEncoder, and the bridge's EncSym in a
    CrossModalAligner and runs the alignment loss over annotated tasks.
    """

    def __init__(
        self,
        text_enc: TextEncoder,
        io_enc: IOEncoder,
        prog_enc: "EncSym",
        config: Optional[ModalTrainingConfig] = None,
        comp_pairs: Optional[List[Tuple[str, str, str]]] = None,
        comp_op: Optional[object] = None,
    ) -> None:
        self.text_enc = text_enc
        self.io_enc = io_enc
        self.prog_enc = prog_enc
        self.config = config or ModalTrainingConfig()
        self.comp_pairs = comp_pairs or []
        self.comp_op = comp_op
        self.aligner = CrossModalAligner(
            text_enc,
            io_enc,
            prog_enc,
            temperature=self.config.temperature,
            hard_negative_weight=self.config.hard_negative_weight,
            type_hard_negative_weight=self.config.type_hard_negative_weight,
            hard_negative_k=self.config.hard_negative_k,
            hard_negative_margin=self.config.hard_negative_margin,
            use_projection=self.config.use_projection,
        )
        self._bool_names = set(BOOL_TASKS.keys())

    def _task_type(self, task: AnnotatedTask) -> str:
        if task.name in self._bool_names:
            return "bool"
        return "int"

    def _make_type_balanced_batches(
        self,
        representatives: List[AnnotatedTask],
        batch_size: int,
    ) -> List[List[AnnotatedTask]]:
        bool_tasks = [t for t in representatives if self._task_type(t) == "bool"]
        int_tasks = [t for t in representatives if self._task_type(t) == "int"]

        random.shuffle(bool_tasks)
        random.shuffle(int_tasks)

        if not self.config.type_balance_enabled or not bool_tasks or not int_tasks:
            merged = list(representatives)
            random.shuffle(merged)
            return [merged[i : i + batch_size] for i in range(0, len(merged), batch_size)]

        target_bool = int(round(batch_size * self.config.bool_batch_ratio))
        target_bool = max(self.config.min_bool_per_batch, target_bool)
        target_bool = min(batch_size - self.config.min_int_per_batch, target_bool)
        target_bool = max(0, min(batch_size, target_bool))

        target_int = batch_size - target_bool
        if target_int <= 0:
            target_int = min(batch_size, max(1, self.config.min_int_per_batch))
            target_bool = batch_size - target_int

        batches: List[List[AnnotatedTask]] = []
        i_bool = 0
        i_int = 0

        while i_bool < len(bool_tasks) or i_int < len(int_tasks):
            batch: List[AnnotatedTask] = []
            take_bool = min(target_bool, len(bool_tasks) - i_bool)
            take_int = min(target_int, len(int_tasks) - i_int)

            if take_bool > 0:
                batch.extend(bool_tasks[i_bool : i_bool + take_bool])
                i_bool += take_bool
            if take_int > 0:
                batch.extend(int_tasks[i_int : i_int + take_int])
                i_int += take_int

            # Backfill from whichever pool still has examples.
            while len(batch) < batch_size and i_bool < len(bool_tasks):
                batch.append(bool_tasks[i_bool])
                i_bool += 1
            while len(batch) < batch_size and i_int < len(int_tasks):
                batch.append(int_tasks[i_int])
                i_int += 1

            if batch:
                random.shuffle(batch)
                batches.append(batch)

        return batches

    def _make_batches(
        self,
        corpus: List[AnnotatedTask],
        batch_size: int,
        generated_ratio: float,
    ) -> List[List[AnnotatedTask]]:
        """Build mini-batches with at most one entry per task name.

        Groups augmented entries by task name and picks one representative
        per task at random.  This prevents the contrastive loss from seeing
        two paraphrases of the same task as negatives — they are positives
        and pushing them apart would be incorrect.

        Called once per epoch so the chosen paraphrase rotates over time.
        """
        # Group valid entries (those with solution summaries) by task name
        groups: Dict[str, List[AnnotatedTask]] = defaultdict(list)
        for t in corpus:
            if t.solution_summaries:
                groups[t.name].append(t)

        # One representative per task, chosen randomly this epoch
        representatives = [random.choice(entries) for entries in groups.values()]

        # Generated tasks are useful for breadth, but when they dominate,
        # retrieval quality on gold tasks can regress. Keep a curriculum cap.
        generated = [t for t in representatives if t.name.startswith("gen_")]
        gold = [t for t in representatives if not t.name.startswith("gen_")]
        if gold and generated:
            max_generated = max(1, int(round(len(gold) * max(0.0, generated_ratio))))
            if len(generated) > max_generated:
                generated = random.sample(generated, k=max_generated)
            representatives = gold + generated

        return self._make_type_balanced_batches(representatives, batch_size)

    def train(
        self,
        corpus: List[AnnotatedTask],
    ) -> ModalTrainingResult:
        """Train the modal encoders on the given corpus.

        **Note**: ``prog_enc`` (EncSym) gradients flow through the
        alignment loss, so its weights are updated here.  If the bridge
        trainer also updates EncSym, call the bridge trainer *first*
        and this trainer *second* so the alignment signal is the last
        to touch the shared encoder.

        Returns:
            ModalTrainingResult with per-epoch losses.
        """
        cfg = self.config
        result = ModalTrainingResult()

        # Collect optimisable parameters from the two modal-only encoders
        # plus prog_enc (shared with bridge).
        params = (
            list(self.text_enc.parameters())
            + list(self.io_enc.parameters())
            + list(self.prog_enc.parameters())
        )
        if self.aligner.proj_text is not None:
            params = (params
                + list(self.aligner.proj_text.parameters())
                + list(self.aligner.proj_io.parameters())
                + list(self.aligner.proj_prog.parameters()))
        if self.comp_op is not None:
            params = params + list(self.comp_op.parameters())
        optimizer = optim.Adam(params, lr=cfg.lr)
        # Warmup then cosine: LR ramps from 1% → 100% over warmup_epochs,
        # then decays via cosine annealing for the remaining epochs.
        warmup = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=max(cfg.warmup_epochs, 1),
        )
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(cfg.epochs - cfg.warmup_epochs, 1),
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[cfg.warmup_epochs],
        )

        # Validate corpus has usable entries before starting
        if not any(t.solution_summaries for t in corpus):
            return result

        self.text_enc.train()
        self.io_enc.train()
        self.prog_enc.train()

        for epoch in range(cfg.epochs):
            if cfg.epochs <= 1:
                generated_ratio = cfg.generated_ratio_end
            else:
                alpha = epoch / max(cfg.epochs - 1, 1)
                generated_ratio = (
                    cfg.generated_ratio_start
                    + alpha * (cfg.generated_ratio_end - cfg.generated_ratio_start)
                )

            # Re-shuffle and re-sample each epoch so augmented paraphrases
            # rotate and the contrastive loss sees fresh negatives.
            batches = self._make_batches(corpus, cfg.batch_size, generated_ratio)
            epoch_loss = 0.0
            n_batches = 0
            for batch in batches:
                descriptions = [t.description for t in batch]
                io_batch = [t.io_pairs for t in batch]
                # Pick the first solution summary per task
                prog_summaries = [t.solution_summaries[0] for t in batch]
                task_types = [self._task_type(t) for t in batch]

                optimizer.zero_grad()
                loss = self.aligner.loss(
                    descriptions,
                    io_batch,
                    prog_summaries,
                    task_types=task_types,
                    lambda_paired=cfg.lambda_paired,
                    lambda_contrastive=cfg.lambda_contrastive,
                    lambda_ti=cfg.lambda_ti,
                    lambda_ip=cfg.lambda_ip,
                    lambda_tp=cfg.lambda_tp,
                )
                if self.comp_pairs and self.comp_op is not None and cfg.lambda_comp > 0.0:
                    from ..bridge.comp_loss import compositional_consistency_loss
                    import random as _random
                    sample = _random.sample(self.comp_pairs, min(cfg.comp_batch_size, len(self.comp_pairs)))
                    sg1 = [t[0] for t in sample]
                    sg2 = [t[1] for t in sample]
                    sc = [t[2] for t in sample]
                    loss = loss + cfg.lambda_comp * compositional_consistency_loss(
                        self.prog_enc, self.comp_op, sg1, sg2, sc
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg = epoch_loss / max(n_batches, 1)
            result.losses.append(avg)
            scheduler.step()

        result.epochs_trained = cfg.epochs
        return result
