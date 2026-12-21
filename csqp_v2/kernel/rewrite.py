"""
rewrite.py
----------
First-class rewrite rules, pattern matching, and substitution.

A RewriteRule is (pattern, replacement, name, rule_kind).
Pattern ASTs may contain MetaVar nodes that match any sub-expression.
Applying a rule: match the pattern against an expression, then substitute
the matched bindings into the replacement template.

Rule discipline
~~~~~~~~~~~~~~~
* **canon** rules live in ``canon_rules()`` and are used during
  canonicalization.  They must be *size-decreasing* (or at least
  lex-decreasing) — they NEVER expand an expression.  This guarantees
  termination of the canon pipeline.
* **macro** rules live in ``macro_rules()`` and may *expand* an expression
  (e.g. ``double(x) → x + x``).  They must NOT be called during
  canonicalization.

Core invariant:  every rewrite preserves semantics.
In debug mode we assert eval equivalence on random inputs after each apply.
"""
from __future__ import annotations

import enum
import random
from typing import Optional, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from .ast_nodes import Expr

# ---------------------------------------------------------------------------
# Debug flag (mirrors ast_nodes.DEBUG)
# ---------------------------------------------------------------------------
DEBUG: bool = True


# ---------------------------------------------------------------------------
# RuleKind enum
# ---------------------------------------------------------------------------

class RuleKind(enum.Enum):
    """Classifies a rewrite rule for the termination discipline."""
    CANON = "canon"   # always size-reducing / used in normalization
    MACRO = "macro"   # may expand; never used during canonicalization


# ---------------------------------------------------------------------------
# RewriteRule
# ---------------------------------------------------------------------------

class RewriteRule:
    """
    Immutable rewrite rule:  pattern ⟶ replacement.

    Both *pattern* and *replacement* are AST templates that may contain
    MetaVar nodes.  A MetaVar with var_name "A" matches any sub-expression
    and binds it.

    ``rule_kind`` is ``RuleKind.CANON`` (size-reducing, safe for
    canonicalization) or ``RuleKind.MACRO`` (may expand).
    """
    __slots__ = ("pattern", "replacement", "name", "rule_kind")

    def __init__(
        self,
        pattern: "Expr",
        replacement: "Expr",
        name: str = "",
        rule_kind: RuleKind = RuleKind.CANON,
    ) -> None:
        self.pattern = pattern
        self.replacement = replacement
        self.name = name
        self.rule_kind = rule_kind

    def __repr__(self) -> str:
        return (
            f"RewriteRule({self.name!r} [{self.rule_kind.value}]: "
            f"{self.pattern} → {self.replacement})"
        )


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------

def match(pattern: "Expr", expr: "Expr") -> Optional[Dict[str, "Expr"]]:
    """
    Attempt to match *pattern* against *expr*.

    MetaVar nodes in *pattern* match any sub-expression and bind to
    the matched node.  If the same MetaVar name appears in multiple
    positions, the bound expressions must be structurally equal (by hash).

    Returns a substitution dict {meta_name: expr} on success, None on failure.
    """
    bindings: Dict[str, "Expr"] = {}
    if _match_rec(pattern, expr, bindings):
        return bindings
    return None


def _match_rec(
    pat: "Expr", expr: "Expr", bindings: Dict[str, "Expr"]
) -> bool:
    # MetaVar: bind or check consistency
    if pat.kind == "Meta":
        name = pat.var_name
        assert name is not None
        if name in bindings:
            return bindings[name] == expr  # structural equality via hash
        bindings[name] = expr
        return True

    # Kind must match
    if pat.kind != expr.kind:
        return False

    # Leaf nodes: check value / var_name
    if pat.kind == "Const":
        return pat.value == expr.value
    if pat.kind == "Var":
        return pat.var_name == expr.var_name

    # Internal nodes: children must match one-to-one
    if len(pat.children) != len(expr.children):
        return False
    for pc, ec in zip(pat.children, expr.children):
        if not _match_rec(pc, ec, bindings):
            return False
    return True


# ---------------------------------------------------------------------------
# Substitution
# ---------------------------------------------------------------------------

def substitute(template: "Expr", bindings: Dict[str, "Expr"]) -> "Expr":
    """
    Replace every MetaVar in *template* with the corresponding binding.
    Rebuilds the tree bottom-up through the public constructors, so the
    result is automatically canonicalized.
    """
    from .ast_nodes import MetaVar, Const, Var, Add, Sub, Mul, If0, Expr as _E

    if template.kind == "Meta":
        name = template.var_name
        assert name is not None and name in bindings, f"Unbound MetaVar: {name}"
        return bindings[name]

    if template.kind == "Const":
        return Const(template.value)  # type: ignore[arg-type]
    if template.kind == "Var":
        return Var(template.var_name)  # type: ignore[arg-type]

    # Recurse into children
    new_children = tuple(substitute(c, bindings) for c in template.children)

    # Rebuild through public constructors (which canonicalize)
    if template.kind == "Add":
        return Add(new_children[0], new_children[1])
    if template.kind == "Sub":
        return Sub(new_children[0], new_children[1])
    if template.kind == "Mul":
        return Mul(new_children[0], new_children[1])
    if template.kind == "If0":
        return If0(new_children[0], new_children[1], new_children[2])

    # Fallback: raw construction (shouldn't happen for the kernel grammar)
    return _E(kind=template.kind, children=new_children)


# ---------------------------------------------------------------------------
# apply_rule: match + substitute + semantic check
# ---------------------------------------------------------------------------

def apply_rule(rule: RewriteRule, expr: "Expr") -> Optional["Expr"]:
    """
    Apply *rule* to *expr* at the root.

    Returns the rewritten expression if the pattern matches, None otherwise.
    In DEBUG mode, asserts that the rewrite preserves semantics on random inputs
    and that canon rules never increase expression size.
    """
    bindings = match(rule.pattern, expr)
    if bindings is None:
        return None

    result = substitute(rule.replacement, bindings)

    if DEBUG:
        _assert_semantics_preserved(expr, result)
        # Canon rules must never expand
        if rule.rule_kind == RuleKind.CANON:
            assert result.size <= expr.size, (
                f"Canon rule {rule.name!r} expanded expression!\n"
                f"  before size={expr.size}: {expr}\n"
                f"  after  size={result.size}: {result}"
            )

    if DEBUG:
        _assert_semantics_preserved(expr, result)

    return result


def apply_rule_anywhere(rule: RewriteRule, expr: "Expr") -> Optional["Expr"]:
    """
    Apply *rule* to the first matching sub-expression (preorder).
    Returns the fully rebuilt tree, or None if no match.
    """
    # Try root
    root_result = apply_rule(rule, expr)
    if root_result is not None:
        return root_result

    # Try children recursively
    if not expr.children:
        return None

    from .ast_nodes import Add, Sub, Mul, If0, Expr as _E

    for i, child in enumerate(expr.children):
        child_result = apply_rule_anywhere(rule, child)
        if child_result is not None:
            new_children = list(expr.children)
            new_children[i] = child_result
            # Rebuild through constructors
            if expr.kind == "Add":
                return Add(new_children[0], new_children[1])
            if expr.kind == "Sub":
                return Sub(new_children[0], new_children[1])
            if expr.kind == "Mul":
                return Mul(new_children[0], new_children[1])
            if expr.kind == "If0":
                return If0(new_children[0], new_children[1], new_children[2])
            return _E(kind=expr.kind, children=tuple(new_children))
    return None


# ---------------------------------------------------------------------------
# Debug: semantic preservation check
# ---------------------------------------------------------------------------

_RANDOM_CHECK_INPUTS = list(range(-5, 6))  # [-5, …, 5]

def _assert_semantics_preserved(before: "Expr", after: "Expr") -> None:
    """Assert that before and after produce the same outputs on test inputs."""
    from .semantics import eval_vec
    v_before = eval_vec(before, _RANDOM_CHECK_INPUTS)
    v_after  = eval_vec(after,  _RANDOM_CHECK_INPUTS)
    assert v_before == v_after, (
        f"Rewrite broke semantics!\n"
        f"  before: {before} → {v_before}\n"
        f"  after:  {after}  → {v_after}"
    )


# ---------------------------------------------------------------------------
# Built-in kernel rewrite rules
# ---------------------------------------------------------------------------

def canon_rules() -> List[RewriteRule]:
    """
    Return the core algebraic rewrite rules marked ``CANON``.

    Every rule here is **size-reducing** — it can never increase an AST's
    ``size`` attribute.  Safe to use inside the canonicalization pipeline.
    """
    from .ast_nodes import MetaVar, Const, Add, Sub, Mul

    A = MetaVar("A")
    B = MetaVar("B")
    zero = Const(0)
    one  = Const(1)

    return [
        # 1.  A + 0 → A
        RewriteRule(
            pattern=_raw_binop("Add", A, zero),
            replacement=MetaVar("A"),
            name="add_identity",
            rule_kind=RuleKind.CANON,
        ),
        # 2.  A - 0 → A
        RewriteRule(
            pattern=_raw_binop("Sub", A, zero),
            replacement=MetaVar("A"),
            name="sub_identity",
            rule_kind=RuleKind.CANON,
        ),
        # 3.  A - A → 0
        RewriteRule(
            pattern=_raw_binop("Sub", A, MetaVar("A")),
            replacement=Const(0),
            name="sub_self",
            rule_kind=RuleKind.CANON,
        ),
        # 4.  A * 1 → A
        RewriteRule(
            pattern=_raw_binop("Mul", A, one),
            replacement=MetaVar("A"),
            name="mul_identity",
            rule_kind=RuleKind.CANON,
        ),
        # 5.  A * 0 → 0
        RewriteRule(
            pattern=_raw_binop("Mul", A, zero),
            replacement=Const(0),
            name="mul_zero",
            rule_kind=RuleKind.CANON,
        ),
    ]


def macro_rules() -> List[RewriteRule]:
    """
    Return expansion / macro rewrite rules marked ``MACRO``.

    These may *increase* expression size and must NEVER be used inside the
    canonicalization pipeline.  Currently empty — add rules like
    ``double(x) → x + x`` here as the grammar grows.
    """
    return []


def builtin_rules() -> List[RewriteRule]:
    """
    Return all built-in rules (canon + macro).
    Convenience wrapper for backwards compatibility.
    """
    return canon_rules() + macro_rules()


def _raw_binop(kind: str, left: "Expr", right: "Expr") -> "Expr":
    """Build a raw (non-canonicalized) binary AST for use in patterns."""
    from .ast_nodes import Expr as _E
    return _E(kind=kind, children=(left, right))
