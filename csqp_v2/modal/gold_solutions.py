"""
gold_solutions.py
-----------------
Gold-standard solution data for all 57 tasks (27 integer + 30 boolean).

Maps each task to its known-correct Expr, canonical weave summary string,
NL description, and IO pairs.  Provides corpus builders for cross-modal
training and evaluation, plus an ECP-loop retrain hook.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..kernel import Const, Var, Add, Sub, Mul, If0, And, Or, Not, Xor
from ..weave.summary import weave_from_expr, summary as weave_summary
from ..tasks.toy_tasks import TASKS, TRAIN_TASKS, TEST_TASKS, Task
from ..tasks.bool_tasks import (
    BOOL_TASKS, BoolTask, EASY_BOOL, MEDIUM_BOOL, HARD_BOOL,
)
from .modal_trainer import AnnotatedTask, augment_descriptions


# =========================================================================
#  Gold solution Exprs  (mirrored from tests/test_tasks.py, test_bool.py)
# =========================================================================

x = Var("x")
a, b, c, d = Var("a"), Var("b"), Var("c"), Var("d")

INT_SOLUTIONS: Dict[str, object] = {
    "zero":            Const(0),
    "identity":        x,
    "double":          Add(x, x),
    "square":          Mul(x, x),
    "successor":       Add(x, Const(1)),
    "predecessor":     Sub(x, Const(1)),
    "triple":          Mul(x, Const(3)),
    "negate":          Sub(Const(0), x),
    "cube":            Mul(Mul(x, x), x),
    "abs_ish":         If0(x, Const(5), x),
    "sign_gate":       If0(x, Const(10), Const(20)),
    "square_plus_one": Add(Mul(x, x), Const(1)),
    "quartic":         Mul(Mul(x, x), Mul(x, x)),
    "two_x_plus_one":  Add(Add(x, x), Const(1)),
    "cond_square":     If0(x, Const(5), Mul(x, x)),
    "quintic":         Mul(Mul(Mul(x, x), Mul(x, x)), x),
    "three_x_squared": Mul(Mul(x, x), Const(3)),
    "x_squared_minus_one": Sub(Mul(x, x), Const(1)),
    "double_square":   Add(Mul(x, x), Mul(x, x)),
    "cond_negate":     If0(x, Const(7), Sub(Const(0), x)),
    "cond_cube":       If0(x, Const(10), Mul(Mul(x, x), x)),
    "sum_squares":     Add(Mul(x, x), Mul(x, x)),
    "square_minus_x":  Sub(Mul(x, x), x),
    "cond_double_or_triple": If0(x, Const(5), Mul(x, Const(3))),
    "nested_cond":     If0(x, Const(1), If0(Sub(x, Const(1)), Const(0), Mul(x, x))),
    "four_x":          Add(Add(x, x), Add(x, x)),
    "x_cubed_plus_x":  Add(Mul(Mul(x, x), x), x),
    "abs_square":      Mul(x, x),
    "mod_square":      Add(Mul(x, x), Const(1)),
    "nested_if":       If0(x, Const(3), If0(Sub(x, Const(1)), Const(0), Mul(x, x))),
    "polynomial_sign": If0(x, Const(7), x),
    "piecewise_linear": If0(x, Const(10), Mul(x, Const(3))),
}

BOOL_SOLUTIONS: Dict[str, object] = {
    # Easy
    "and_gate":         And(a, b),
    "or_gate":          Or(a, b),
    "xor_gate":         Xor(a, b),
    "nand_gate":        Not(And(a, b)),
    "nor_gate":         Not(Or(a, b)),
    "xnor_gate":        Not(Xor(a, b)),
    "implies":          Or(Not(a), b),
    "comparator_gt":    And(a, Not(b)),
    # Medium
    "half_sub_borrow":  And(Not(a), b),
    "mux_2to1":         Xor(b, And(a, Xor(b, c))),
    "maj3":             Or(And(a, b), And(Or(a, b), c)),
    "full_adder_sum":   Xor(a, Xor(b, c)),
    "nand3_gate":       Not(And(a, And(b, c))),
    "nor3_gate":        Not(Or(a, Or(b, c))),
    "and3":             And(a, And(b, c)),
    "or3":              Or(a, Or(b, c)),
    # Hard
    "even_parity_4":    Not(Xor(a, Xor(b, Xor(c, d)))),
    "mux_chain":        And(b, Xor(a, Not(c))),
    "aoi_gate":         Not(Or(And(a, b), c)),
    "exactly_one_3":    And(Xor(a, Xor(b, c)), Not(And(a, And(b, c)))),
    "exactly_two_3":    Or(And(Xor(a, b), c), And(And(a, b), Not(c))),
    "full_sub_borrow":  Or(And(Not(a), Or(b, c)), And(b, c)),
    "odd_parity_4":     Xor(a, Xor(b, Xor(c, d))),
    "any_pair_4":       Or(And(a, b), And(c, d)),
    "comparator_eq_2bit": And(Not(Xor(a, c)), Not(Xor(b, d))),
    "and_or_cascade_4": Or(And(a, b), Or(And(b, c), And(c, d))),
    "minority3":        Not(Or(And(a, b), And(Or(a, b), c))),
    "all_equal_3":      And(Not(Xor(a, b)), Not(Xor(a, c))),
    "even_parity_3":    Not(Xor(a, Xor(b, c))),
    "sorted_bits_3":    And(Or(Not(a), b), Or(Not(b), c)),
}


# =========================================================================
#  NL descriptions for all 57 tasks
# =========================================================================

_ALL_DESCRIPTIONS: Dict[str, str] = {
    # --- Integer tasks ---
    "zero":                   "compute zero regardless of input",
    "identity":               "return the input unchanged",
    "double":                 "compute double of x",
    "square":                 "compute the square of x",
    "successor":              "compute x plus one",
    "predecessor":            "compute x minus one",
    "triple":                 "compute triple of x",
    "negate":                 "compute the negation of x",
    "cube":                   "compute the cube of x",
    "square_plus_one":        "compute x squared plus one",
    "three_x_squared":        "compute three times x squared",
    "cond_negate":            "negate x if x is nonzero else return seven",
    "cond_cube":              "cube x unless x is zero then return ten",
    "abs_ish":                "return five when x is zero else return x",
    "sign_gate":              "return ten when x is zero else return twenty",
    "quartic":                "compute x to the fourth power",
    "two_x_plus_one":         "compute two times x plus one",
    "cond_square":            "square x unless x is zero then return five",
    "quintic":                "compute x to the fifth power",
    "x_squared_minus_one":    "compute x squared minus one",
    "double_square":          "compute two times x squared",
    "sum_squares":            "compute the sum of two copies of x squared",
    "square_minus_x":         "compute x squared minus x",
    "cond_double_or_triple":  "triple x unless x is zero then return five",
    "nested_cond":            "return one when x is zero else zero when x is one else square x",
    "four_x":                 "compute four times x",
    "x_cubed_plus_x":         "compute x cubed plus x",
    "abs_square":             "compute the square of the absolute value of x",
    "mod_square":             "compute x squared plus one",
    "nested_if":              "return three when x is zero else zero when x is one else square x",
    "polynomial_sign":        "return seven when x is zero else return x",
    "piecewise_linear":       "return ten when x is zero else triple x",
    # --- Boolean tasks ---
    "and_gate":               "compute the boolean AND of two inputs",
    "or_gate":                "compute the boolean OR of two inputs",
    "xor_gate":               "compute the boolean XOR of two inputs",
    "nand_gate":              "compute the boolean NAND of two inputs",
    "nor_gate":               "compute the boolean NOR of two inputs",
    "xnor_gate":              "compute the boolean XNOR of two inputs",
    "implies":                "compute logical implication a implies b",
    "comparator_gt":          "output one if a is greater than b",
    "half_sub_borrow":        "compute the borrow bit of half subtraction",
    "mux_2to1":               "select between b and c based on selector a",
    "maj3":                   "output one if at least two of three inputs are one",
    "full_adder_sum":         "compute the sum bit of a full adder",
    "nand3_gate":             "compute three-input NAND gate",
    "nor3_gate":              "compute three-input NOR gate",
    "and3":                   "compute the AND of three inputs",
    "or3":                    "compute the OR of three inputs",
    "even_parity_4":          "detect even parity across four bits",
    "mux_chain":              "cascaded multiplexer select",
    "aoi_gate":               "compute AND-OR-INVERT of three inputs",
    "exactly_one_3":          "output one if exactly one of three inputs is one",
    "exactly_two_3":          "output one if exactly two of three inputs are one",
    "full_sub_borrow":        "compute the borrow bit of full subtraction",
    "odd_parity_4":           "detect odd parity across four bits",
    "any_pair_4":             "output one if either pair ab or cd are both one",
    "comparator_eq_2bit":     "output one if two-bit numbers are equal",
    "and_or_cascade_4":       "cascaded AND-OR across four inputs",
    "minority3":              "output one if fewer than two of three inputs are one",
    "all_equal_3":            "output one if all three inputs are equal",
    "even_parity_3":          "detect even parity across three bits",
    "sorted_bits_3":          "output one if three bits are in non-decreasing order",
}


# =========================================================================
#  Expr → canonical weave summary
# =========================================================================

def expr_to_summary(expr) -> str:
    """Convert an Expr to its canonical weave summary string."""
    dag = weave_from_expr(expr)
    return weave_summary(dag)


def build_gold_summaries() -> Dict[str, str]:
    """Return task_name → summary_string for all 57 tasks."""
    result: Dict[str, str] = {}
    for name, expr in INT_SOLUTIONS.items():
        result[name] = expr_to_summary(expr)
    for name, expr in BOOL_SOLUTIONS.items():
        result[name] = expr_to_summary(expr)
    return result


# =========================================================================
#  Boolean IO conversion
# =========================================================================

def bool_io_to_int_io(task: BoolTask) -> List[Tuple[int, int]]:
    """Convert boolean IO pairs to integer IO pairs.

    Binary-encodes the input tuple: (a, b, c) → a*4 + b*2 + c*1.
    Output is 0 or 1 (already int).
    """
    result: List[Tuple[int, int]] = []
    for inputs, output in task:
        n = len(inputs)
        encoded = sum(v * (2 ** (n - 1 - i)) for i, v in enumerate(inputs))
        result.append((encoded, output))
    return result


# =========================================================================
#  Corpus builders
# =========================================================================

def _io_suffix(io_pairs: List[Tuple[int, int]], max_examples: int = 4) -> str:
    """Build a short IO-example suffix for a description.

    Selects up to max_examples representative pairs and formats them as
    'f(x)=y' for integer tasks or a truth-table row for boolean tasks
    (outputs are all 0/1 and inputs fit in a nibble).
    """
    if not io_pairs:
        return ""
    all_bool = all(y in (0, 1) and 0 <= x <= 15 for x, y in io_pairs)
    pairs = io_pairs if len(io_pairs) <= max_examples else io_pairs[:max_examples]
    if all_bool:
        parts = [f"f({x:04b})={y}" for x, y in pairs]
    else:
        parts = [f"f({x})={y}" for x, y in pairs]
    return " [" + ", ".join(parts) + "]"


def _make_annotated(
    name: str,
    io_pairs: List[Tuple[int, int]],
    summary_str: str,
    augment: bool,
) -> List[AnnotatedTask]:
    """Build one or more AnnotatedTasks for a single task (with optional augmentation)."""
    base = _ALL_DESCRIPTIONS.get(name, f"compute {name.replace('_', ' ')}")
    desc = base + _io_suffix(io_pairs)
    if augment:
        descs = augment_descriptions(desc, n=3)
    else:
        descs = [desc]
    tasks = []
    for d in descs:
        tasks.append(AnnotatedTask(
            name=name,
            description=d,
            io_pairs=io_pairs,
            solution_summaries=[summary_str],
            is_gold=True,
        ))
    return tasks


def build_int_corpus(
    augment: bool = True,
) -> Tuple[List[AnnotatedTask], List[AnnotatedTask]]:
    """Build integer task corpus with train/test split.

    Train: 12 tasks from TRAIN_TASKS.
    Test: 20 tasks from TEST_TASKS.
    """
    summaries = {n: expr_to_summary(e) for n, e in INT_SOLUTIONS.items()}
    train: List[AnnotatedTask] = []
    test: List[AnnotatedTask] = []
    for name in TRAIN_TASKS:
        io = list(TRAIN_TASKS[name])
        train.extend(_make_annotated(name, io, summaries[name], augment))
    for name in TEST_TASKS:
        io = list(TEST_TASKS[name])
        test.extend(_make_annotated(name, io, summaries[name], augment))
    return train, test


def build_bool_corpus(
    augment: bool = True,
) -> Tuple[List[AnnotatedTask], List[AnnotatedTask]]:
    """Build boolean task corpus with train/test split.

    Train: EASY_BOOL + MEDIUM_BOOL (16 tasks).
    Test:  HARD_BOOL (14 tasks).

    Using EASY+MEDIUM as train doubles the boolean training signal vs
    the previous EASY-only split, while HARD_BOOL provides a genuinely
    challenging held-out set (deeper circuits, 3-4 inputs).
    """
    summaries = {n: expr_to_summary(e) for n, e in BOOL_SOLUTIONS.items()}
    train_names = set(EASY_BOOL) | set(MEDIUM_BOOL)
    train: List[AnnotatedTask] = []
    test: List[AnnotatedTask] = []
    for name, btask in BOOL_TASKS.items():
        io = bool_io_to_int_io(btask)
        s = summaries[name]
        if name in train_names:
            train.extend(_make_annotated(name, io, s, augment))
        else:
            test.extend(_make_annotated(name, io, s, augment))
    return train, test


def _gold_fingerprints() -> set:
    from ..kernel.semantics import eval_expr as _eval
    _FP = list(range(-5, 6))
    fps = set()
    for expr in list(INT_SOLUTIONS.values()) + list(BOOL_SOLUTIONS.values()):
        try:
            fp = tuple(_eval(expr, {"x": x}) for x in _FP)
            fps.add(fp)
        except Exception:
            pass
    return fps


def build_full_corpus(
    augment: bool = True,
    extra_gold_n: int = 0,
    extra_gold_depth: int = 3,
    extra_gold_seed: int = 99,
) -> Tuple[List[AnnotatedTask], List[AnnotatedTask]]:
    """Build combined integer + boolean corpus."""
    int_train, int_test = build_int_corpus(augment)
    bool_train, bool_test = build_bool_corpus(augment)
    if extra_gold_n > 0:
        from .task_generator import generate_gold_int_tasks
        excl = _gold_fingerprints()
        extra = generate_gold_int_tasks(
            n=extra_gold_n,
            max_depth=extra_gold_depth,
            seed=extra_gold_seed,
            exclude_fingerprints=excl,
        )
        int_train = int_train + extra
    return int_train + bool_train, int_test + bool_test


# =========================================================================
#  ECP loop retrain hook
# =========================================================================

def augment_corpus_from_history(
    base_corpus: List[AnnotatedTask],
    history: List[Tuple],
) -> List[AnnotatedTask]:
    """Augment a training corpus with solutions discovered by the ECP loop.

    Args:
        base_corpus: Existing annotated tasks.
        history: List of (Expr, HVec) tuples from LoopState.history.

    Returns:
        Augmented corpus with new AnnotatedTask entries for each
        discovered solution.
    """
    augmented = list(base_corpus)
    for i, (expr, _vec) in enumerate(history):
        summ = expr_to_summary(expr)
        name = f"discovered_{i}"
        augmented.append(AnnotatedTask(
            name=name,
            description=f"synthesized program {name}",
            io_pairs=[],
            solution_summaries=[summ],
        ))
    return augmented
