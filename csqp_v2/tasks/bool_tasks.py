"""
bool_tasks.py
-------------
30 boolean circuit synthesis tasks across three difficulty tiers.

Every task has a **unique truth table** — no two tasks compute the same
boolean function, even under different names.  (Earlier versions included
half-adder aliases for XOR/AND; these were removed to avoid inflating
task counts with identical synthesis problems.)

Domain: multi-variable boolean functions over {0, 1}.
Each task is a complete truth table: every possible input combination
maps to an expected output bit.

Task format
~~~~~~~~~~~
    BoolTask = List[Tuple[Tuple[int, ...], int]]

Each tuple is ``(inputs, expected_output)`` where *inputs* is a tuple of
0/1 values (one per variable) and *expected_output* is 0 or 1.

Variables are named 'a', 'b', 'c', 'd' (left to right in the input
tuple).  The synthesizer grammar uses: And, Or, Not, Xor, Const(0/1),
Var('a'), Var('b'), ...

How to add a new task
~~~~~~~~~~~~~~~~~~~~~
1.  Define a ``BoolTask`` with the full truth table (2^n rows for n vars).
2.  Register it in ``BOOL_TASKS`` with a descriptive name.
3.  Verify the truth table is unique (no existing task has the same outputs).
4.  Add a known-correct solution in ``tests/test_bool.py``.

Difficulty tiers  (by synthesis expansion count)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  Easy   (2-input, ≤120 exp):       basic gates, identities, simple negations
  Medium (2-3 input, 120-2 500):    MUX, majority, 3-input gate inversions
  Hard   (3-4 input, 2 500+):       parity, cascades, popcount detectors, comparators
"""
from __future__ import annotations

from typing import Dict, List, Tuple

BoolTask = List[Tuple[Tuple[int, ...], int]]

VAR_NAMES = ('a', 'b', 'c', 'd')

# ---- Helper: generate all input combos for n variables --------------------

def _truth_table_inputs(n: int) -> List[Tuple[int, ...]]:
    """All 2^n input tuples for *n* boolean variables."""
    return [tuple((i >> (n - 1 - k)) & 1 for k in range(n)) for i in range(2 ** n)]


# ===========================================================================
#  EASY — 2-input gates (7 tasks)
# ===========================================================================

TASK_AND_GATE: BoolTask = [
    ((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1),
]
"""a & b"""

TASK_OR_GATE: BoolTask = [
    ((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1),
]
"""a | b"""

TASK_XOR_GATE: BoolTask = [
    ((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0),
]
"""a ^ b"""

TASK_NAND_GATE: BoolTask = [
    ((0, 0), 1), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0),
]
"""~(a & b)"""

TASK_NOR_GATE: BoolTask = [
    ((0, 0), 1), ((0, 1), 0), ((1, 0), 0), ((1, 1), 0),
]
"""~(a | b)"""

TASK_XNOR_GATE: BoolTask = [
    ((0, 0), 1), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1),
]
"""~(a ^ b)  — equivalence gate"""

TASK_IMPLIES: BoolTask = [
    ((0, 0), 1), ((0, 1), 1), ((1, 0), 0), ((1, 1), 1),
]
"""a → b  ≡  ~a | b"""


# ===========================================================================
#  MEDIUM — 2–3 input, composite gates (8 tasks)
# ===========================================================================

TASK_MUX_2TO1: BoolTask = [
    # sel=a, d0=b, d1=c  —  output = b when a=0, c when a=1
    ((0, 0, 0), 0), ((0, 0, 1), 0), ((0, 1, 0), 1), ((0, 1, 1), 1),
    ((1, 0, 0), 0), ((1, 0, 1), 1), ((1, 1, 0), 0), ((1, 1, 1), 1),
]
"""2:1 multiplexer: if0(a, b, c)  — select b when a=0, c when a=1"""

TASK_MAJ3: BoolTask = [
    ((0, 0, 0), 0), ((0, 0, 1), 0), ((0, 1, 0), 0), ((0, 1, 1), 1),
    ((1, 0, 0), 0), ((1, 0, 1), 1), ((1, 1, 0), 1), ((1, 1, 1), 1),
]
"""3-input majority: output 1 iff at least 2 inputs are 1"""

TASK_FULL_ADDER_SUM: BoolTask = [
    ((0, 0, 0), 0), ((0, 0, 1), 1), ((0, 1, 0), 1), ((0, 1, 1), 0),
    ((1, 0, 0), 1), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 1),
]
"""Full-adder sum bit:  a ^ b ^ c"""

# ===========================================================================
#  Remaining tasks — tier membership is in EASY_BOOL / MEDIUM_BOOL / HARD_BOOL
# ===========================================================================

TASK_COMPARATOR_GT: BoolTask = [
    # a > b  (a, b are single bits)
    ((0, 0), 0), ((0, 1), 0), ((1, 0), 1), ((1, 1), 0),
]
"""a > b  ≡  a & ~b"""

TASK_EVEN_PARITY_4: BoolTask = [
    ((0, 0, 0, 0), 1), ((0, 0, 0, 1), 0), ((0, 0, 1, 0), 0), ((0, 0, 1, 1), 1),
    ((0, 1, 0, 0), 0), ((0, 1, 0, 1), 1), ((0, 1, 1, 0), 1), ((0, 1, 1, 1), 0),
    ((1, 0, 0, 0), 0), ((1, 0, 0, 1), 1), ((1, 0, 1, 0), 1), ((1, 0, 1, 1), 0),
    ((1, 1, 0, 0), 1), ((1, 1, 0, 1), 0), ((1, 1, 1, 0), 0), ((1, 1, 1, 1), 1),
]
"""4-bit even parity: ~(a ^ b ^ c ^ d)"""

TASK_MUX_CHAIN: BoolTask = [
    # Two cascaded MUXes: sel1=a, sel2=b, data=c
    # Stage 1: m1 = if a then c else ~c
    # Stage 2: output = if b then m1 else 0
    # output = b & (a ^ ~c)  ... or equivalently from truth table:
    ((0, 0, 0), 0), ((0, 0, 1), 0), ((0, 1, 0), 1), ((0, 1, 1), 0),
    ((1, 0, 0), 0), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 1),
]
"""Cascaded MUX: b & ((a & c) | (~a & ~c))  ≡  b & ~(a ^ c)"""

TASK_AOI_GATE: BoolTask = [
    # AND-OR-INVERT:  ~((a & b) | c)
    ((0, 0, 0), 1), ((0, 0, 1), 0), ((0, 1, 0), 1), ((0, 1, 1), 0),
    ((1, 0, 0), 1), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 0),
]
"""AND-OR-INVERT gate: ~((a & b) | c)"""

TASK_HALF_SUB_BORROW: BoolTask = [
    ((0, 0), 0), ((0, 1), 1), ((1, 0), 0), ((1, 1), 0),
]
"""Half-subtractor borrow: ~a & b"""

TASK_NAND3_GATE: BoolTask = [
    ((0, 0, 0), 1), ((0, 0, 1), 1), ((0, 1, 0), 1), ((0, 1, 1), 1),
    ((1, 0, 0), 1), ((1, 0, 1), 1), ((1, 1, 0), 1), ((1, 1, 1), 0),
]
"""3-input NAND: ~(a & b & c)"""

TASK_NOR3_GATE: BoolTask = [
    ((0, 0, 0), 1), ((0, 0, 1), 0), ((0, 1, 0), 0), ((0, 1, 1), 0),
    ((1, 0, 0), 0), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 0),
]
"""3-input NOR: ~(a | b | c)"""

TASK_AND3: BoolTask = [
    ((0, 0, 0), 0), ((0, 0, 1), 0), ((0, 1, 0), 0), ((0, 1, 1), 0),
    ((1, 0, 0), 0), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 1),
]
"""3-input AND: a & b & c"""

TASK_OR3: BoolTask = [
    ((0, 0, 0), 0), ((0, 0, 1), 1), ((0, 1, 0), 1), ((0, 1, 1), 1),
    ((1, 0, 0), 1), ((1, 0, 1), 1), ((1, 1, 0), 1), ((1, 1, 1), 1),
]
"""3-input OR: a | b | c"""

TASK_EXACTLY_ONE_3: BoolTask = [
    # popcount(a, b, c) == 1
    ((0, 0, 0), 0), ((0, 0, 1), 1), ((0, 1, 0), 1), ((0, 1, 1), 0),
    ((1, 0, 0), 1), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 0),
]
"""Exactly-one detector (3-bit):  (a ^ b ^ c) & ~(a & b & c)"""

TASK_EXACTLY_TWO_3: BoolTask = [
    # popcount(a, b, c) == 2
    ((0, 0, 0), 0), ((0, 0, 1), 0), ((0, 1, 0), 0), ((0, 1, 1), 1),
    ((1, 0, 0), 0), ((1, 0, 1), 1), ((1, 1, 0), 1), ((1, 1, 1), 0),
]
"""Exactly-two detector (3-bit):  (a ^ b) & c | (a & b & ~c)  equivalent forms exist"""

TASK_FULL_SUB_BORROW: BoolTask = [
    # borrow_out = ~a & b | ~a & c | b & c  (a=minuend, b=subtrahend, c=borrow_in)
    ((0, 0, 0), 0), ((0, 0, 1), 1), ((0, 1, 0), 1), ((0, 1, 1), 1),
    ((1, 0, 0), 0), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 1),
]
"""Full-subtractor borrow-out: ~a(b|c) | (b&c)"""

TASK_ODD_PARITY_4: BoolTask = [
    ((0, 0, 0, 0), 0), ((0, 0, 0, 1), 1), ((0, 0, 1, 0), 1), ((0, 0, 1, 1), 0),
    ((0, 1, 0, 0), 1), ((0, 1, 0, 1), 0), ((0, 1, 1, 0), 0), ((0, 1, 1, 1), 1),
    ((1, 0, 0, 0), 1), ((1, 0, 0, 1), 0), ((1, 0, 1, 0), 0), ((1, 0, 1, 1), 1),
    ((1, 1, 0, 0), 0), ((1, 1, 0, 1), 1), ((1, 1, 1, 0), 1), ((1, 1, 1, 1), 0),
]
"""4-bit odd parity: a ^ b ^ c ^ d"""

TASK_ANY_PAIR_4: BoolTask = [
    # (a & b) | (c & d) — at least one adjacent pair both high
    ((0, 0, 0, 0), 0), ((0, 0, 0, 1), 0), ((0, 0, 1, 0), 0), ((0, 0, 1, 1), 1),
    ((0, 1, 0, 0), 0), ((0, 1, 0, 1), 0), ((0, 1, 1, 0), 0), ((0, 1, 1, 1), 1),
    ((1, 0, 0, 0), 0), ((1, 0, 0, 1), 0), ((1, 0, 1, 0), 0), ((1, 0, 1, 1), 1),
    ((1, 1, 0, 0), 1), ((1, 1, 0, 1), 1), ((1, 1, 1, 0), 1), ((1, 1, 1, 1), 1),
]
"""Pair detector (4-bit): (a & b) | (c & d)"""

TASK_COMPARATOR_EQ_2BIT: BoolTask = [
    # 2-bit equality: (a == c) & (b == d)  ≡  ~(a ^ c) & ~(b ^ d)
    ((0, 0, 0, 0), 1), ((0, 0, 0, 1), 0), ((0, 0, 1, 0), 0), ((0, 0, 1, 1), 0),
    ((0, 1, 0, 0), 0), ((0, 1, 0, 1), 1), ((0, 1, 1, 0), 0), ((0, 1, 1, 1), 0),
    ((1, 0, 0, 0), 0), ((1, 0, 0, 1), 0), ((1, 0, 1, 0), 1), ((1, 0, 1, 1), 0),
    ((1, 1, 0, 0), 0), ((1, 1, 0, 1), 0), ((1, 1, 1, 0), 0), ((1, 1, 1, 1), 1),
]
"""2-bit equality comparator: ~(a ^ c) & ~(b ^ d)"""

TASK_AND_OR_CASCADE_4: BoolTask = [
    # Sliding-window AND-OR: (a & b) | (b & c) | (c & d)
    ((0, 0, 0, 0), 0), ((0, 0, 0, 1), 0), ((0, 0, 1, 0), 0), ((0, 0, 1, 1), 1),
    ((0, 1, 0, 0), 0), ((0, 1, 0, 1), 0), ((0, 1, 1, 0), 1), ((0, 1, 1, 1), 1),
    ((1, 0, 0, 0), 0), ((1, 0, 0, 1), 0), ((1, 0, 1, 0), 0), ((1, 0, 1, 1), 1),
    ((1, 1, 0, 0), 1), ((1, 1, 0, 1), 1), ((1, 1, 1, 0), 1), ((1, 1, 1, 1), 1),
]
"""Sliding-window AND-OR chain (4-bit): (a & b) | (b & c) | (c & d)"""

TASK_MINORITY3: BoolTask = [
    # output 1 iff at most 1 input is 1  (complement of MAJ3)
    ((0, 0, 0), 1), ((0, 0, 1), 1), ((0, 1, 0), 1), ((0, 1, 1), 0),
    ((1, 0, 0), 1), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 0),
]
"""3-input minority (complement of MAJ3): ~((a&b)|(a&c)|(b&c))"""

TASK_ALL_EQUAL_3: BoolTask = [
    # output 1 iff all three inputs are the same (all-0 or all-1)
    ((0, 0, 0), 1), ((0, 0, 1), 0), ((0, 1, 0), 0), ((0, 1, 1), 0),
    ((1, 0, 0), 0), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 1),
]
"""All-equal detector (3-bit): ~(a ^ b) & ~(a ^ c)"""

TASK_EVEN_PARITY_3: BoolTask = [
    # ~(a ^ b ^ c): output 1 when popcount is even
    ((0, 0, 0), 1), ((0, 0, 1), 0), ((0, 1, 0), 0), ((0, 1, 1), 1),
    ((1, 0, 0), 0), ((1, 0, 1), 1), ((1, 1, 0), 1), ((1, 1, 1), 0),
]
"""3-bit even parity: ~(a ^ b ^ c)"""

TASK_SORTED_BITS_3: BoolTask = [
    # output 1 iff a <= b <= c  (monotonically non-decreasing)
    ((0, 0, 0), 1), ((0, 0, 1), 1), ((0, 1, 0), 0), ((0, 1, 1), 1),
    ((1, 0, 0), 0), ((1, 0, 1), 0), ((1, 1, 0), 0), ((1, 1, 1), 1),
]
"""Sorted-bits detector (3-bit):  (a→b) & (b→c) = (~a|b) & (~b|c)"""


# ===========================================================================
# Registry — 30 tasks, each with a unique truth table
# ===========================================================================

BOOL_TASKS: Dict[str, BoolTask] = {
    # Easy  (2-input, ≤120 CSQP expansions)
    "and_gate":           TASK_AND_GATE,
    "or_gate":            TASK_OR_GATE,
    "xor_gate":           TASK_XOR_GATE,
    "nand_gate":          TASK_NAND_GATE,
    "nor_gate":           TASK_NOR_GATE,
    "xnor_gate":          TASK_XNOR_GATE,
    "implies":            TASK_IMPLIES,
    "comparator_gt":      TASK_COMPARATOR_GT,
    # Medium  (2-3 input, 120–2 500 expansions)
    "half_sub_borrow":    TASK_HALF_SUB_BORROW,
    "mux_2to1":           TASK_MUX_2TO1,
    "maj3":               TASK_MAJ3,
    "full_adder_sum":     TASK_FULL_ADDER_SUM,
    "nand3_gate":         TASK_NAND3_GATE,
    "nor3_gate":          TASK_NOR3_GATE,
    "and3":               TASK_AND3,
    "or3":                TASK_OR3,
    # Hard  (3-4 input, 2 500+ expansions)
    "even_parity_4":      TASK_EVEN_PARITY_4,
    "mux_chain":          TASK_MUX_CHAIN,
    "aoi_gate":           TASK_AOI_GATE,
    "exactly_one_3":      TASK_EXACTLY_ONE_3,
    "exactly_two_3":      TASK_EXACTLY_TWO_3,
    "full_sub_borrow":    TASK_FULL_SUB_BORROW,
    "odd_parity_4":       TASK_ODD_PARITY_4,
    "any_pair_4":         TASK_ANY_PAIR_4,
    "comparator_eq_2bit": TASK_COMPARATOR_EQ_2BIT,
    "and_or_cascade_4":   TASK_AND_OR_CASCADE_4,
    "minority3":          TASK_MINORITY3,
    "all_equal_3":        TASK_ALL_EQUAL_3,
    "even_parity_3":      TASK_EVEN_PARITY_3,
    "sorted_bits_3":      TASK_SORTED_BITS_3,
}


# ---- Difficulty labels -----------------------------------------------------

EASY_BOOL = [
    "and_gate", "or_gate", "xor_gate", "nand_gate",
    "nor_gate", "xnor_gate", "implies", "comparator_gt",
]

MEDIUM_BOOL = [
    "half_sub_borrow", "mux_2to1", "maj3", "full_adder_sum",
    "nand3_gate", "nor3_gate", "and3", "or3",
]

HARD_BOOL = [
    "even_parity_4", "mux_chain", "aoi_gate",
    "exactly_one_3", "exactly_two_3", "full_sub_borrow",
    "odd_parity_4", "any_pair_4", "comparator_eq_2bit",
    "and_or_cascade_4",
    "minority3", "all_equal_3", "even_parity_3", "sorted_bits_3",
]


def num_vars(task: BoolTask) -> int:
    """Return the number of input variables for a boolean task."""
    return len(task[0][0])


def var_names_for(task: BoolTask) -> Tuple[str, ...]:
    """Return the variable name tuple ('a', 'b', ...) for a task."""
    return VAR_NAMES[:num_vars(task)]


def difficulty_of(name: str) -> str:
    """Return 'easy', 'medium', or 'hard' for a task name."""
    if name in EASY_BOOL:
        return "easy"
    if name in MEDIUM_BOOL:
        return "medium"
    if name in HARD_BOOL:
        return "hard"
    return "unknown"
