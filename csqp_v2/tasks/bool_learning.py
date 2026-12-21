"""
bool_learning.py
----------------
Cumulative learning experiment for boolean circuit synthesis.

Demonstrates that CSQP improves over time: each solved task enriches a
ProgramMemory, and later tasks are solved faster because the memory
provides structural hints.

Three synthesis strategies run in parallel:
  1. **Baseline** (sig-first, no memory) — independent, no learning
  2. **Memory-guided** (sig-first + ProgramMemory hints) — cumulative
  3. **CEGIS + Memory** (CEGIS with memory-seeded candidates) — cumulative

The experiment also auto-discovers macros from the memory: when enough
programs accumulate, common subexpression patterns emerge from the HDC
clusters and get promoted to reusable macros.

Public API
~~~~~~~~~~
    run_learning_experiment(tasks, task_order, max_size) → LearningResult
    auto_discover_bool_macros(memory) → list of BoolMacro
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kernel.ast_nodes import Expr, pretty
from ..hdc.vectors import sim
from ..hdc.program_vec import encode_structure
from ..bridge.program_memory import (
    ProgramMemory, BoolGuidance, extract_reusable_subexprs,
)

from .bool_tasks import BoolTask, VAR_NAMES, num_vars, BOOL_TASKS
from .bool_synth import (
    BoolSynthResult,
    synthesize_bool,
    synthesize_bool_naive,
    synthesize_bool_seeded,
    verify_bool,
    _bool_eval_vec,
)
from .bool_cegis import synthesize_bool_cegis, BoolCEGISResult


# ---------------------------------------------------------------------------
# Per-task result
# ---------------------------------------------------------------------------

@dataclass
class TaskResult:
    """Result for a single task across all strategies."""
    task_name: str
    task_index: int       # order in which this task was attempted

    # Baseline (no memory)
    baseline_found: bool
    baseline_expansions: int
    baseline_elapsed: float

    # Memory-guided
    guided_found: bool
    guided_expansions: int
    guided_elapsed: float
    memory_size_at_start: int   # how many programs were in memory
    guidance_confidence: float  # how confident the memory's guidance was
    nearest_neighbour: str      # name of the most similar stored program

    # CEGIS + memory
    cegis_found: bool
    cegis_expansions: int
    cegis_elapsed: float
    cegis_rounds: int
    cegis_counterexamples: int

    # Speedups (0 guided expansions → use 1 as floor for ratio)
    @property
    def memory_speedup(self) -> float:
        if self.guided_found:
            return self.baseline_expansions / max(self.guided_expansions, 1)
        return 1.0

    @property
    def cegis_speedup(self) -> float:
        if self.cegis_found:
            return self.baseline_expansions / max(self.cegis_expansions, 1)
        return 1.0

    @property
    def best_speedup(self) -> float:
        """Best speedup across all CSQP strategies."""
        return max(self.memory_speedup, self.cegis_speedup)

    @property
    def best_expansions(self) -> int:
        """Fewest expansions across all CSQP strategies."""
        candidates = []
        if self.guided_found:
            candidates.append(self.guided_expansions)
        if self.cegis_found:
            candidates.append(self.cegis_expansions)
        return min(candidates) if candidates else self.baseline_expansions

    @property
    def best_strategy(self) -> str:
        """Which strategy achieved the best result."""
        if self.memory_speedup >= self.cegis_speedup:
            return "transfer" if self.guided_expansions == 0 else "memory"
        return "cegis"


# ---------------------------------------------------------------------------
# Experiment result
# ---------------------------------------------------------------------------

@dataclass
class LearningResult:
    """Aggregate result of the learning experiment."""
    task_results: List[TaskResult]
    total_tasks: int
    baseline_solved: int
    guided_solved: int
    cegis_solved: int
    macros_discovered: int

    # Learning curve data
    cumulative_speedups: List[float]   # memory_speedup at each task index
    cumulative_cegis_speedups: List[float]
    cumulative_best_speedups: List[float]   # best-of-all at each task index

    # Memory stats
    final_memory_size: int
    discovered_macros: List = field(default_factory=list)   # BoolMacro list
    curriculum_type: str = "fixed"
    task_order_used: List[str] = field(default_factory=list)
    reusable_subexprs_total: int = 0

    @property
    def median_memory_speedup(self) -> float:
        spds = [r.memory_speedup for r in self.task_results if r.guided_found]
        return float(np.median(spds)) if spds else 1.0

    @property
    def median_cegis_speedup(self) -> float:
        spds = [r.cegis_speedup for r in self.task_results if r.cegis_found]
        return float(np.median(spds)) if spds else 1.0

    @property
    def median_best_speedup(self) -> float:
        spds = [r.best_speedup for r in self.task_results]
        return float(np.median(spds)) if spds else 1.0

    @property
    def n_transfers(self) -> int:
        return sum(1 for r in self.task_results if r.guided_expansions == 0)


# ---------------------------------------------------------------------------
# Auto-macro discovery from program memory
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BoolMacro:
    """A macro pattern discovered from the program memory."""
    name: str
    pattern_kind: str       # e.g. "And_Not", "Xor_And"
    frequency: int          # how many stored programs contain this pattern
    example_expr: Expr      # one example expression using this pattern
    avg_similarity: float   # average HDC similarity among instances


def auto_discover_bool_macros(
    memory: ProgramMemory,
    min_frequency: int = 3,
    max_macros: int = 10,
) -> List[BoolMacro]:
    """
    Discover common sub-pattern macros from the program memory.

    Strategy: for each stored program, extract all 2-level subtree patterns
    (e.g. And(Not(_), _), Or(And(_,_),_)).  Count pattern frequencies.
    Promote patterns with frequency ≥ min_frequency to macros.

    This is **unsupervised** macro discovery: no human labelling, just
    frequency analysis over the solved-program corpus.
    """
    # Extract 2-level subtree patterns from all stored programs
    pattern_counts: Dict[str, int] = {}
    pattern_examples: Dict[str, Expr] = {}
    pattern_exprs: Dict[str, List[Expr]] = {}

    for entry in memory._entries:
        expr = entry.expr
        patterns = _extract_shallow_patterns(expr)
        for pat_key, sub_expr in patterns:
            pattern_counts[pat_key] = pattern_counts.get(pat_key, 0) + 1
            if pat_key not in pattern_examples:
                pattern_examples[pat_key] = sub_expr
            if pat_key not in pattern_exprs:
                pattern_exprs[pat_key] = []
            pattern_exprs[pat_key].append(sub_expr)

    # Filter by frequency and sort
    frequent = [
        (key, count) for key, count in pattern_counts.items()
        if count >= min_frequency
    ]
    frequent.sort(key=lambda x: x[1], reverse=True)

    macros = []
    for key, count in frequent[:max_macros]:
        # Compute average structural similarity among instances
        instances = pattern_exprs[key]
        if len(instances) > 1:
            vecs = [encode_structure(e) for e in instances[:10]]  # cap for speed
            sims = []
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    sims.append(sim(vecs[i], vecs[j]))
            avg_sim = float(np.mean(sims)) if sims else 0.0
        else:
            avg_sim = 1.0

        macros.append(BoolMacro(
            name=f"MACRO_{key}",
            pattern_kind=key,
            frequency=count,
            example_expr=pattern_examples[key],
            avg_similarity=avg_sim,
        ))

    return macros


def _extract_shallow_patterns(expr: Expr) -> List[Tuple[str, Expr]]:
    """
    Extract 2-level subtree pattern keys from an expression.

    A pattern key encodes the root operator and child operator kinds,
    e.g. "And(Not,Var)" or "Or(And,And)".
    """
    patterns = []

    if expr.kind in ("Var", "Const"):
        return patterns

    # Build pattern key for this node's immediate structure
    child_kinds = tuple(c.kind for c in expr.children)
    pat_key = f"{expr.kind}({','.join(child_kinds)})"
    patterns.append((pat_key, expr))

    # Recurse into children
    for child in expr.children:
        patterns.extend(_extract_shallow_patterns(child))

    return patterns


# ---------------------------------------------------------------------------
# Adaptive curriculum — exact transfer-score ordering
# ---------------------------------------------------------------------------

def _permute_sig(
    sig: Tuple[int, ...], perm: Tuple[int, ...], n_vars: int,
) -> Tuple[int, ...]:
    """
    Apply a variable permutation to a truth-table signature.

    If the original expression has truth table *sig* with variables
    (v0, v1, …), the permuted expression (relabelling v_k → v_{perm[k]})
    has a truth table where:
        ``permuted_sig[i] = sig[j]``
    with *j* formed by reordering the bits of *i* according to *perm*.
    """
    n_rows = 1 << n_vars
    result = [0] * n_rows
    for i in range(n_rows):
        bits = [(i >> (n_vars - 1 - k)) & 1 for k in range(n_vars)]
        j_bits = [bits[perm[k]] for k in range(n_vars)]
        j = sum(b << (n_vars - 1 - k) for k, b in enumerate(j_bits))
        result[i] = sig[j]
    return tuple(result)


def _transfer_score(
    sig_a: Tuple[int, ...],
    sig_b: Tuple[int, ...],
    n_vars_a: int,
    n_vars_b: int,
) -> float:
    """
    Exact transfer score between two boolean tasks.

    Checks all n! variable permutations × {identity, complement}.
    Returns 1.0 if a permutation (+ optional Not) maps sig_a to sig_b,
    0.5 for no better than random, intermediate values for partial matches.
    """
    import itertools as _it

    if n_vars_a != n_vars_b:
        return 0.0

    n = n_vars_a
    n_rows = 1 << n
    best = 0.0

    for perm in _it.permutations(range(n)):
        permuted = _permute_sig(sig_a, perm, n)
        match = sum(a == b for a, b in zip(permuted, sig_b)) / n_rows
        comp = 1.0 - match  # complement fraction
        best = max(best, match, comp)
        if best == 1.0:
            return 1.0

    return best


def compute_adaptive_curriculum(
    tasks: Optional[Dict[str, BoolTask]] = None,
    task_pool: Optional[List[str]] = None,
) -> List[str]:
    """
    Compute a task ordering that maximises transfer opportunities.

    Uses **exact transfer scoring**: for each pair of tasks with the same
    number of variables, checks all n! variable permutations × {identity,
    complement} and computes the fraction of truth-table positions that
    match.  A score of 1.0 means the fast-transfer stage is guaranteed to
    find a zero-cost solution.

    Algorithm: greedy nearest-neighbour on transfer scores.

    1. Start from the simplest task (fewest variables).
    2. Greedily pick the unsolved task with the highest transfer score
       relative to the most recently solved task.
    3. Tie-break by preferring same n_vars, then fewer variables.
    """
    if tasks is None:
        tasks = BOOL_TASKS
    if task_pool is None:
        if tasks is BOOL_TASKS:
            from .bool_tasks import EASY_BOOL, MEDIUM_BOOL, HARD_BOOL
            task_pool = list(EASY_BOOL) + list(MEDIUM_BOOL) + list(HARD_BOOL)
        else:
            task_pool = list(tasks.keys())

    sigs = {}
    n_vars_map = {}
    for name in task_pool:
        task = tasks[name]
        sigs[name] = tuple(out for _, out in task)
        n_vars_map[name] = num_vars(task)

    # Start from the simplest task (fewest vars, then alphabetical)
    remaining = sorted(task_pool)   # sorted for determinism
    start = min(remaining, key=lambda n: (n_vars_map[n], n))
    curriculum = [start]
    remaining.remove(start)

    while remaining:
        best_name = None
        best_score = -1.0
        for name in remaining:          # already sorted → deterministic
            # Max transfer score against ANY previously solved task
            s = max(
                _transfer_score(
                    sigs[solved], sigs[name],
                    n_vars_map[solved], n_vars_map[name],
                )
                for solved in curriculum
            )
            # Tie-break: prefer fewer vars, then alphabetical
            if s > best_score or (
                s == best_score
                and best_name is not None
                and (n_vars_map[name], name) < (n_vars_map[best_name], best_name)
            ):
                best_score = s
                best_name = name
        curriculum.append(best_name)
        remaining.remove(best_name)

    return curriculum


# ---------------------------------------------------------------------------
# Memory-guided synthesis
# ---------------------------------------------------------------------------

def _synthesize_with_memory(
    task: BoolTask,
    memory: ProgramMemory,
    max_size: int = 16,
    k_neighbours: int = 5,
    extra_seeds: Optional[List] = None,
) -> Tuple[BoolSynthResult, BoolGuidance]:
    """
    Synthesize using program memory guidance.

    Multi-stage strategy:
      1. **Fast transfer** — for **every** entry in memory, check:
         - Direct reuse
         - Complement (Not(expr))
         - Variable permutations (all n! relabellings)
         - Complement + permutation
      2. **Seeded sig-first** — pre-seed the sig bank with top-k neighbor
         sub-expressions and run bottom-up enumeration.

    Stage 1 iterates over ALL memory entries (not just nearest HDC
    neighbours) because complement pairs have near-zero HDC cosine
    similarity due to orthogonal value-vector encoding, yet transfer
    with zero cost via the Not-wrapper.

    This gives dramatic speedups when the memory contains a structurally
    similar solution that differs only in variable naming or polarity.
    """
    import itertools
    from ..kernel.ast_nodes import Not as AstNot
    from ..kernel.semantics import eval_expr as _eval

    sig = tuple(out for _, out in task)
    guidance = memory.suggest_guidance(sig, k=k_neighbours)
    n_vars = len(task[0][0])
    var_names_t = VAR_NAMES[:n_vars]

    if guidance.has_guidance:
        t0 = time.time()

        # --- Stage 1: Fast transfer checks (ALL memory entries) ---
        all_exprs = [e.expr for e in memory._entries]
        for seed_expr in all_exprs:
            # Collect free vars in the seed
            free = set()
            for node in seed_expr.preorder():
                if node.kind == "Var":
                    free.add(node.var_name)

            # Try every variable permutation
            src_vars = sorted(free)
            if len(src_vars) <= n_vars:
                for perm in itertools.permutations(var_names_t, len(src_vars)):
                    mapping = dict(zip(src_vars, perm))
                    relabeled = _relabel(seed_expr, mapping)

                    # Check direct
                    if verify_bool(relabeled, task):
                        gc = sum(1 for n in relabeled.preorder()
                                 if n.kind not in ("Const", "Var"))
                        return BoolSynthResult(
                            expr=relabeled, found=True, expansions=0,
                            unique=0, elapsed=time.time() - t0,
                            gate_count=gc,
                        ), guidance

                    # Check complement
                    comp = AstNot(relabeled)
                    if verify_bool(comp, task):
                        gc = sum(1 for n in comp.preorder()
                                 if n.kind not in ("Const", "Var"))
                        return BoolSynthResult(
                            expr=comp, found=True, expansions=0,
                            unique=0, elapsed=time.time() - t0,
                            gate_count=gc,
                        ), guidance

        # --- Stage 2: Seeded sig-first (with sub-expression feedback) ---
        all_seeds = list(guidance.seed_exprs)
        if extra_seeds:
            all_seeds.extend(extra_seeds)
        result = synthesize_bool_seeded(
            task, seed_exprs=all_seeds, max_size=max_size,
        )
        return result, guidance

    # No memory guidance — fall back to seeded if extra_seeds available
    if extra_seeds:
        return synthesize_bool_seeded(
            task, seed_exprs=extra_seeds, max_size=max_size,
        ), guidance
    return synthesize_bool(task, max_size=max_size), guidance


def _relabel(expr, mapping: Dict[str, str]):
    """Re-label variables in an Expr according to *mapping*, using smart constructors."""
    from ..kernel.ast_nodes import (
        Var as AstVar, Const as AstConst,
        And as AstAnd, Or as AstOr, Not as AstNot, Xor as AstXor,
    )
    _BUILDERS = {
        "And": AstAnd, "Or": AstOr, "Not": AstNot, "Xor": AstXor,
    }

    if expr.kind == "Var":
        new_name = mapping.get(expr.var_name, expr.var_name)
        return AstVar(new_name)
    elif expr.kind == "Const":
        return AstConst(expr.value)
    else:
        new_children = tuple(_relabel(c, mapping) for c in expr.children)
        builder = _BUILDERS.get(expr.kind)
        if builder is None:
            raise ValueError(f"Unsupported kind for relabel: {expr.kind}")
        return builder(*new_children)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_learning_experiment(
    tasks: Optional[Dict[str, BoolTask]] = None,
    task_order: Optional[List[str]] = None,
    max_size: int = 16,
    k_neighbours: int = 5,
    curriculum: str = "adaptive",
    use_subexpr_feedback: bool = True,
    save_memory_path: Optional[str] = None,
    load_memory_path: Optional[str] = None,
) -> LearningResult:
    """
    Run the cumulative learning experiment.

    Solves tasks in order, accumulating a ProgramMemory.  For each task,
    runs three strategies: baseline, memory-guided, and CEGIS+memory.

    Parameters
    ----------
    tasks : dict, optional
        Task registry.  Defaults to BOOL_TASKS.
    task_order : list of str, optional
        Explicit task ordering (overrides *curriculum*).
    max_size : int
        Maximum AST size for synthesis.
    k_neighbours : int
        Number of nearest-neighbour programs to retrieve.
    curriculum : str
        ``'adaptive'`` — greedy nearest-neighbour ordering in HDC space
        (maximises transfer opportunities).
        ``'fixed'`` — easy → medium → hard (original ordering).
    use_subexpr_feedback : bool
        If True, extract frequent sub-expressions from memory and
        inject them as pre-built building blocks for later tasks.
    save_memory_path : str, optional
        If provided, persist the final ProgramMemory to this directory.
    load_memory_path : str, optional
        If provided, warm-start from a previously saved memory.
    """
    from .bool_tasks import EASY_BOOL, MEDIUM_BOOL, HARD_BOOL

    if tasks is None:
        tasks = BOOL_TASKS

    # ---- Determine task ordering ------------------------------------------
    if task_order is not None:
        ordered = list(task_order)
        curr_type = "explicit"
    elif curriculum == "adaptive":
        ordered = compute_adaptive_curriculum(tasks)
        curr_type = "adaptive"
    else:
        ordered = list(EASY_BOOL) + list(MEDIUM_BOOL) + list(HARD_BOOL)
        curr_type = "fixed"

    # ---- Create or load memory --------------------------------------------
    if load_memory_path is not None:
        memory = ProgramMemory.load(load_memory_path)
    else:
        memory = ProgramMemory()

    results: List[TaskResult] = []
    cumulative_speedups = []
    cumulative_cegis_speedups = []
    total_reusable = 0

    for idx, name in enumerate(ordered):
        task = tasks[name]
        n_v = num_vars(task)
        var_names = VAR_NAMES[:n_v]

        # --- Strategy 1: Baseline (no memory) ---
        r_base = synthesize_bool(task, max_size=max_size)

        # --- Sub-expression feedback from memory ---
        reusable: List = []
        if use_subexpr_feedback and memory.size > 0:
            reusable = extract_reusable_subexprs(memory, n_v)
            total_reusable += len(reusable)

        # --- Strategy 2: Memory-guided ---
        r_guided, guidance = _synthesize_with_memory(
            task, memory, max_size=max_size, k_neighbours=k_neighbours,
            extra_seeds=reusable,
        )

        # Find nearest neighbour name
        sig = tuple(out for _, out in task)
        nns = memory.query(sig, k=1)
        nn_name = nns[0][0].task_name if nns else "(none)"

        # --- Strategy 3: CEGIS + Memory ---
        # Use the nearest neighbour's expression as a seed candidate
        seed_expr = None
        if nns and nns[0][1] > 0.2:
            seed_expr = nns[0][0].expr
        r_cegis = synthesize_bool_cegis(
            task, max_size=max_size, seed_expr=seed_expr,
        )

        # --- Record result ---
        tr = TaskResult(
            task_name=name,
            task_index=idx,
            baseline_found=r_base.found,
            baseline_expansions=r_base.expansions,
            baseline_elapsed=r_base.elapsed,
            guided_found=r_guided.found,
            guided_expansions=r_guided.expansions,
            guided_elapsed=r_guided.elapsed,
            memory_size_at_start=memory.size,
            guidance_confidence=guidance.confidence,
            nearest_neighbour=nn_name,
            cegis_found=r_cegis.found,
            cegis_expansions=r_cegis.total_expansions,
            cegis_elapsed=r_cegis.elapsed,
            cegis_rounds=r_cegis.rounds,
            cegis_counterexamples=r_cegis.counterexamples_used,
        )
        results.append(tr)
        cumulative_speedups.append(tr.memory_speedup)
        cumulative_cegis_speedups.append(tr.cegis_speedup)

        # --- Feed solved expression into memory ---
        solved_expr = r_base.expr  # use baseline result (always available)
        if solved_expr is not None and r_base.found:
            sig = tuple(out for _, out in task)
            gc = sum(1 for n in solved_expr.preorder()
                     if n.kind not in ("Const", "Var"))
            memory.store(
                name, solved_expr, sig,
                n_vars=n_v, gate_count=gc,
            )

    # Auto-discover macros from the accumulated memory
    macros = auto_discover_bool_macros(memory, min_frequency=3)

    cumulative_best = [r.best_speedup for r in results]

    # ---- Persist memory if requested --------------------------------------
    if save_memory_path is not None:
        memory.save(save_memory_path)

    return LearningResult(
        task_results=results,
        total_tasks=len(results),
        baseline_solved=sum(1 for r in results if r.baseline_found),
        guided_solved=sum(1 for r in results if r.guided_found),
        cegis_solved=sum(1 for r in results if r.cegis_found),
        macros_discovered=len(macros),
        cumulative_speedups=cumulative_speedups,
        cumulative_cegis_speedups=cumulative_cegis_speedups,
        cumulative_best_speedups=cumulative_best,
        final_memory_size=memory.size,
        discovered_macros=macros,
        curriculum_type=curr_type,
        task_order_used=ordered,
        reusable_subexprs_total=total_reusable,
    )
