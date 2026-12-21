"""
operators.py
------------
Single source of truth for every operator in the CSQP kernel.

Each OperatorSpec defines arity, evaluation semantics, commutativity flag,
and simplification-rule names (applied by canonicalize.py).

All kernel behaviour ultimately derives from this table.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple


@dataclass(frozen=True)
class OperatorSpec:
    """Immutable descriptor for one kernel operator."""
    name: str
    arity: int
    eval_fn: Callable[..., int]       # (child_values...) -> int
    commutative: bool = False         # if True, children reordered by hash
    simplify_rules: Tuple[str, ...] = ()  # names of applicable simplifications


# -- Evaluation primitives (pure, deterministic) ----------------------------

def _eval_add(a: int, b: int) -> int:
    return a + b


def _eval_sub(a: int, b: int) -> int:
    return a - b


def _eval_mul(a: int, b: int) -> int:
    return a * b


def _eval_if0(cond: int, then: int, else_: int) -> int:
    return then if cond == 0 else else_


def _eval_and(a: int, b: int) -> int:
    return a & b


def _eval_or(a: int, b: int) -> int:
    return a | b


def _eval_not(a: int) -> int:
    return 1 - a


def _eval_xor(a: int, b: int) -> int:
    return a ^ b


# -- Operator table ---------------------------------------------------------

OPERATOR_TABLE: Dict[str, OperatorSpec] = {
    "Const": OperatorSpec(
        name="Const",
        arity=0,
        eval_fn=lambda v: v,            # value is baked into the node
        commutative=False,
    ),
    "Var": OperatorSpec(
        name="Var",
        arity=0,
        eval_fn=lambda env, name: env[name],
        commutative=False,
    ),
    "Add": OperatorSpec(
        name="Add",
        arity=2,
        eval_fn=_eval_add,
        commutative=True,
        simplify_rules=("add_identity",),
    ),
    "Sub": OperatorSpec(
        name="Sub",
        arity=2,
        eval_fn=_eval_sub,
        commutative=False,
        simplify_rules=("sub_identity", "sub_self"),
    ),
    "Mul": OperatorSpec(
        name="Mul",
        arity=2,
        eval_fn=_eval_mul,
        commutative=True,
        simplify_rules=("mul_identity", "mul_zero"),
    ),
    "If0": OperatorSpec(
        name="If0",
        arity=3,
        eval_fn=_eval_if0,
        commutative=False,
        simplify_rules=("if0_const_cond", "if0_same_branch"),
    ),
    # Boolean operators (operate on {0, 1} domain)
    "And": OperatorSpec(
        name="And",
        arity=2,
        eval_fn=_eval_and,
        commutative=True,
        simplify_rules=("and_identity", "and_zero", "and_idem"),
    ),
    "Or": OperatorSpec(
        name="Or",
        arity=2,
        eval_fn=_eval_or,
        commutative=True,
        simplify_rules=("or_identity", "or_one", "or_idem"),
    ),
    "Not": OperatorSpec(
        name="Not",
        arity=1,
        eval_fn=_eval_not,
        commutative=False,
        simplify_rules=("not_const", "not_not"),
    ),
    "Xor": OperatorSpec(
        name="Xor",
        arity=2,
        eval_fn=_eval_xor,
        commutative=True,
        simplify_rules=("xor_identity", "xor_self"),
    ),
}

