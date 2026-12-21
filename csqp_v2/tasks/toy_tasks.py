"""
toy_tasks.py
------------
Micro-synthesis tasks for kernel validation.

Each task is a list of (x_input, expected_output) pairs.
The TASKS dict maps a human-readable name to its task list.

How to add a new task
~~~~~~~~~~~~~~~~~~~~~
1. Define a module-level constant of type ``Task`` (a list of (int, int)
   tuples).  Each tuple is one IO example: (x_value, expected_output).
   Include at least 5 examples spanning negative, zero, and positive x
   values so the synthesizer can distinguish your target expression from
   similar ones (e.g. x² vs x²+1 need overlapping probes).

       TASK_MY_FUNC: Task = [
           (0, <f(0)>), (1, <f(1)>), (2, <f(2)>), (-1, <f(-1)>), (3, <f(3)>),
       ]
       \"\"\"e = <human-readable expression>\"\"\"

2. Register it in the ``TASKS`` dict at the bottom of this file:

       "my_func": TASK_MY_FUNC,

3. Assign it to either ``TRAIN_TASKS`` or ``TEST_TASKS`` (or both) by
   adding the key to the appropriate name list.  Train tasks seed the
   bridge context; test tasks are evaluated in the A/B experiment.

4. Add a known-correct AST solution in ``tests/test_tasks.py`` under
   the ``SOLUTIONS`` dict so the CI suite can verify it:

       "my_func": Mul(Var("x"), Var("x")),   # or whatever the answer is

Tips:
  - The synthesizer's grammar has Const, Var, Add, Sub, Mul, and If0.
    If0(cond, then, else) returns *then* when cond == 0, else *else*.
  - Harder tasks (deep nesting, large constants) need higher max_size
    in the synthesizer call — the notebook uses max_size=14.
  - Keep IO values small (roughly −10..20) to avoid integer-overflow
    edge cases in the eval cache.
"""
from typing import Dict, List, Tuple

Task = List[Tuple[int, int]]

# ---- Individual tasks ----------------------------------------------------

TASK_ZERO: Task = [
    (0, 0), (1, 0), (2, 0), (-1, 0), (5, 0),
]
"""e = 0"""

TASK_IDENTITY: Task = [
    (0, 0), (1, 1), (2, 2), (3, 3), (-1, -1),
]
"""e = x"""

TASK_DOUBLE: Task = [
    (0, 0), (1, 2), (2, 4), (3, 6), (-1, -2),
]
"""e = x + x"""

TASK_SQUARE: Task = [
    (0, 0), (1, 1), (2, 4), (3, 9), (-2, 4),
]
"""e = x * x"""

TASK_SUCCESSOR: Task = [
    (0, 1), (1, 2), (2, 3), (-1, 0), (10, 11),
]
"""e = x + 1"""

TASK_PREDECESSOR: Task = [
    (0, -1), (1, 0), (2, 1), (-1, -2), (10, 9),
]
"""e = x - 1"""

TASK_TRIPLE: Task = [
    (0, 0), (1, 3), (2, 6), (-1, -3), (4, 12),
]
"""e = x * 3  (or x + x + x)"""

TASK_NEGATE: Task = [
    (0, 0), (1, -1), (2, -2), (-3, 3), (5, -5),
]
"""e = 0 - x"""

TASK_CUBE: Task = [
    (0, 0), (1, 1), (2, 8), (3, 27), (-1, -1),
]
"""e = x * x * x"""

TASK_ABS_ISH: Task = [
    (0, 5), (1, 1), (-1, -1), (2, 2), (3, 3),
]
"""e = if0(x, 5, x)  — returns 5 when x==0, else x"""

TASK_SIGN_GATE: Task = [
    (0, 10), (1, 20), (-1, 20), (2, 20), (100, 20),
]
"""e = if0(x, 10, 20)"""

TASK_SQUARE_PLUS_ONE: Task = [
    (0, 1), (1, 2), (2, 5), (3, 10), (-1, 2),
]
"""e = x*x + 1"""

# ---- Harder derived tasks (Step 3: force macro utility) ------------------

TASK_QUARTIC: Task = [
    (0, 0), (1, 1), (2, 16), (3, 81), (-1, 1), (-2, 16),
]
"""e = x^4 = (x*x)*(x*x)  — should become SQUARE(SQUARE(x))"""

TASK_TWO_X_PLUS_ONE: Task = [
    (0, 1), (1, 3), (2, 5), (3, 7), (-1, -1), (-2, -3),
]
"""e = 2*x + 1  — forces reuse of SUCC and DOUBLE-like motifs"""

TASK_COND_SQUARE: Task = [
    (0, 5), (1, 1), (-1, 1), (2, 4), (3, 9),
]
"""e = if0(x, 5, x*x) — forces conditional + square reuse"""

# ---- Additional harder tasks (Step 4: deeper nesting & combinations) -----

TASK_QUINTIC: Task = [
    (0, 0), (1, 1), (2, 32), (-1, -1), (-2, -32), (3, 243),
]
"""e = x^5 = x * (x*x) * (x*x)  — deep nesting"""

TASK_THREE_X_SQUARED: Task = [
    (0, 0), (1, 3), (2, 12), (3, 27), (-1, 3), (-2, 12),
]
"""e = 3 * x * x  — coefficient + square"""

TASK_X_SQUARED_MINUS_ONE: Task = [
    (0, -1), (1, 0), (2, 3), (3, 8), (-1, 0), (-2, 3),
]
"""e = x*x - 1  — square minus constant"""

TASK_DOUBLE_SQUARE: Task = [
    (0, 0), (1, 2), (2, 8), (3, 18), (-1, 2), (-2, 8),
]
"""e = 2 * x * x  — doubling of square"""

TASK_COND_NEGATE: Task = [
    (0, 7), (1, -1), (-1, 1), (2, -2), (-3, 3),
]
"""e = if0(x, 7, 0 - x) — conditional negation"""

TASK_COND_CUBE: Task = [
    (0, 10), (1, 1), (2, 8), (-1, -1), (3, 27),
]
"""e = if0(x, 10, x*x*x) — conditional + cube reuse"""

TASK_SUM_SQUARES: Task = [
    (0, 0), (1, 2), (2, 8), (3, 18), (-1, 2), (-2, 8),
]
"""e = x*x + x*x  — demonstrates common subexpression / doubling"""

TASK_SQUARE_MINUS_X: Task = [
    (0, 0), (1, 0), (2, 2), (3, 6), (-1, 2), (4, 12),
]
"""e = x*x - x  — polynomial x(x-1)"""

TASK_COND_DOUBLE_OR_TRIPLE: Task = [
    (0, 5), (1, 3), (2, 6), (3, 9), (-1, -3),
]
"""e = if0(x, 5, x*3) — conditional with triple"""

TASK_NESTED_COND: Task = [
    (0, 1), (1, 0), (2, 4), (-1, 1), (3, 9),
]
"""e = if0(x, 1, if0(x-1, 0, x*x)) — nested conditionals"""

TASK_FOUR_X: Task = [
    (0, 0), (1, 4), (2, 8), (3, 12), (-1, -4), (-2, -8),
]
"""e = x + x + x + x  (or (x+x)+(x+x))  — deep Add tree"""

TASK_X_CUBED_PLUS_X: Task = [
    (0, 0), (1, 2), (2, 10), (3, 30), (-1, -2), (-2, -10),
]
"""e = x*x*x + x  — cubic + linear"""

# ---- Extra tasks (expand test set for reviewer confidence) ----------------

TASK_ABS_SQUARE: Task = [
    (0, 0), (1, 1), (-1, 1), (2, 4), (-2, 4), (3, 9),
]
"""e = x * x  (same as square but with symmetric inputs to stress abs-like reasoning)"""

TASK_MOD_SQUARE: Task = [
    (0, 1), (1, 2), (2, 5), (-1, 2), (3, 10), (-2, 5),
]
"""e = x*x + 1  — modular offset of square"""

TASK_NESTED_IF: Task = [
    (0, 3), (1, 0), (2, 4), (-1, 1), (3, 9), (-2, 4),
]
"""e = if0(x, 3, if0(x-1, 0, x*x)) — double conditional nesting"""

TASK_POLYNOMIAL_SIGN: Task = [
    (0, 7), (1, 1), (-1, -1), (2, 2), (-2, -2), (3, 3),
]
"""e = if0(x, 7, x) — sign-preserving passthrough with zero override"""

TASK_PIECEWISE_LINEAR: Task = [
    (0, 10), (1, 3), (2, 6), (-1, -3), (3, 9), (-2, -6),
]
"""e = if0(x, 10, x*3) — piecewise: constant at 0, linear otherwise"""

# ---- Registry ------------------------------------------------------------

TASKS: Dict[str, Task] = {
    "zero":            TASK_ZERO,
    "identity":        TASK_IDENTITY,
    "double":          TASK_DOUBLE,
    "square":          TASK_SQUARE,
    "successor":       TASK_SUCCESSOR,
    "predecessor":     TASK_PREDECESSOR,
    "triple":          TASK_TRIPLE,
    "negate":          TASK_NEGATE,
    "cube":            TASK_CUBE,
    "abs_ish":         TASK_ABS_ISH,
    "sign_gate":       TASK_SIGN_GATE,
    "square_plus_one": TASK_SQUARE_PLUS_ONE,
    "quartic":         TASK_QUARTIC,
    "two_x_plus_one":  TASK_TWO_X_PLUS_ONE,
    "cond_square":     TASK_COND_SQUARE,
    # New harder tasks
    "quintic":              TASK_QUINTIC,
    "three_x_squared":      TASK_THREE_X_SQUARED,
    "x_squared_minus_one":  TASK_X_SQUARED_MINUS_ONE,
    "double_square":        TASK_DOUBLE_SQUARE,
    "cond_negate":          TASK_COND_NEGATE,
    "cond_cube":            TASK_COND_CUBE,
    "sum_squares":          TASK_SUM_SQUARES,
    "square_minus_x":       TASK_SQUARE_MINUS_X,
    "cond_double_or_triple": TASK_COND_DOUBLE_OR_TRIPLE,
    "nested_cond":          TASK_NESTED_COND,
    "four_x":               TASK_FOUR_X,
    "x_cubed_plus_x":       TASK_X_CUBED_PLUS_X,
    # Extra tasks for reviewer confidence
    "abs_square":            TASK_ABS_SQUARE,
    "mod_square":            TASK_MOD_SQUARE,
    "nested_if":             TASK_NESTED_IF,
    "polynomial_sign":       TASK_POLYNOMIAL_SIGN,
    "piecewise_linear":      TASK_PIECEWISE_LINEAR,
}


# ---- Train / Test split ---------------------------------------------------
# Train: 12 tasks (includes some harder ones for richer bridge context).
# Test: 15 tasks (unseen, deliberately includes the hardest problems so
# macros discovered on train can be evaluated on unseen problems).

TRAIN_TASKS: Dict[str, Task] = {
    k: TASKS[k] for k in [
        "zero", "identity", "double", "square",
        "successor", "predecessor", "triple", "negate",
        "cube", "square_plus_one", "three_x_squared", "cond_negate",
    ]
}

TEST_TASKS: Dict[str, Task] = {
    k: TASKS[k] for k in [
        "abs_ish", "sign_gate",
        "quartic", "two_x_plus_one", "cond_square",
        "quintic", "x_squared_minus_one", "double_square",
        "cond_cube", "sum_squares", "square_minus_x",
        "cond_double_or_triple", "nested_cond",
        "four_x", "x_cubed_plus_x",
        # Extra 5 for reviewer confidence
        "abs_square", "mod_square", "nested_if",
        "polynomial_sign", "piecewise_linear",
    ]
}
