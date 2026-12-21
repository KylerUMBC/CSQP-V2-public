"""
ast_nodes.py
------------
Immutable, canonicalized AST nodes for the CSQP symbolic kernel.

Construction flow:
    raw args → Flatten (assoc) → Simplify → Normalize (comm.) → Merkle hash → Expr

Invariants enforced in code:
  - Nodes are *frozen* after creation (no attribute mutation).
  - Hash depends only on canonical structure, never on object id.
  - Full 32-byte SHA-256 stored internally; truncated only for display.
  - Canonicalization is applied eagerly at node creation.
  - Structural equality ≡ hash equality.
  - Associative ops (Add/Mul) are flattened + sorted for AC-canonical form.

The module exposes factory functions (Const, Var, Add, …) as the *only*
public API for creating nodes.  Direct Expr() construction is reserved
for internal use by canonicalize.py.
"""
from __future__ import annotations

import hashlib
from typing import Optional, Tuple, Dict, FrozenSet


# ---------------------------------------------------------------------------
# Debug flag — set True to enable extra invariant assertions
# ---------------------------------------------------------------------------
DEBUG: bool = True


# ---------------------------------------------------------------------------
# Hash-consing / node interning table
# ---------------------------------------------------------------------------
# Maps hash_ → Expr.  Every canonical Expr is stored here; if we attempt
# to create a structurally identical node, we return the existing one.
# This eliminates duplicate object creation, speeds up equality (pointer),
# and reduces memory.

_INTERN: Dict[str, "Expr"] = {}


def intern_stats() -> Dict[str, int]:
    """Return current interning table statistics."""
    return {"size": len(_INTERN)}


def _intern_expr(e: "Expr") -> "Expr":
    """Return the canonical interned version of *e*."""
    existing = _INTERN.get(e.hash_)
    if existing is not None:
        return existing
    _INTERN[e.hash_] = e
    return e


# ---------------------------------------------------------------------------
# Core node
# ---------------------------------------------------------------------------

class Expr:
    """
    Base immutable AST node.

    Every field is set once during __init__ and never mutated afterwards.
    __setattr__ is overridden to enforce immutability after construction.
    """

    __slots__ = (
        "kind", "children", "value", "var_name",
        "type_", "hash_", "hash_short", "size", "depth",
        "node_id", "subtrees",
        "_frozen",
    )

    _id_counter: int = 0

    def __init__(
        self,
        kind: str,
        children: Tuple["Expr", ...] = (),
        value: Optional[int] = None,
        var_name: Optional[str] = None,
    ) -> None:
        # Bypass frozen guard during construction
        object.__setattr__(self, "_frozen", False)

        self.kind: str = kind
        self.children: Tuple[Expr, ...] = children
        self.value: Optional[int] = value
        self.var_name: Optional[str] = var_name
        self.type_: str = "Int"

        # Precomputed metrics
        self.size: int = 1 + sum(c.size for c in children)
        self.depth: int = (1 + max((c.depth for c in children), default=0)) if children else 0

        # Deterministic Merkle hash — full 64-hex-char SHA-256
        # stored internally; hash_short is first 16 chars for display/logging
        self.hash_: str = _compute_hash(kind, children, value, var_name)
        self.hash_short: str = self.hash_[:16]

        # Subtree hash set (for future quotienting) — uses full hashes
        st: FrozenSet[str] = frozenset({self.hash_})
        for c in children:
            st = st | c.subtrees
        self.subtrees: FrozenSet[str] = st

        # Unique debug id
        Expr._id_counter += 1
        self.node_id: int = Expr._id_counter

        # Freeze the node — no mutations after this line
        object.__setattr__(self, "_frozen", True)

    # ------------------------------------------------------------------
    # Immutability enforcement
    # ------------------------------------------------------------------

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"Expr nodes are immutable; cannot set '{name}'"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Expr nodes are immutable; cannot delete attributes")

    # ------------------------------------------------------------------
    # Equality / hashing — rely entirely on structural Merkle hash
    # ------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Expr) and self.hash_ == other.hash_

    def __hash__(self) -> int:
        return hash(self.hash_)

    def __repr__(self) -> str:
        return pretty(self)

    # ------------------------------------------------------------------
    # Traversal helpers
    # ------------------------------------------------------------------

    def preorder(self) -> list["Expr"]:
        """Yield all nodes in pre-order (self, then children L→R)."""
        result: list[Expr] = [self]
        for c in self.children:
            result.extend(c.preorder())
        return result

    def subtree_list(self) -> list[Tuple[str, "Expr"]]:
        """Return (hash, node) for every subtree in preorder."""
        return [(n.hash_, n) for n in self.preorder()]

    # ------------------------------------------------------------------
    # Explain / debug dump
    # ------------------------------------------------------------------

    def explain(self) -> str:
        """
        Human-readable dump of canonical form, hash, size, depth.
        Useful for debugging.
        """
        lines = [
            f"expr   : {pretty(self)}",
            f"kind   : {self.kind}",
            f"hash   : {self.hash_short}  (full: {self.hash_})",
            f"size   : {self.size}",
            f"depth  : {self.depth}",
            f"type   : {self.type_}",
            f"node_id: {self.node_id}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deterministic Merkle hash
# ---------------------------------------------------------------------------

def _compute_hash(
    kind: str,
    children: Tuple[Expr, ...],
    value: Optional[int],
    var_name: Optional[str],
) -> str:
    """
    Deterministic structural hash.
    Uses prefix-notation serialization fed into SHA-256.
    Depends ONLY on {kind, value, var_name, children hashes}.
    """
    parts: list[str] = [kind]
    if value is not None:
        parts.append(f"={value}")
    if var_name is not None:
        parts.append(f"@{var_name}")
    for c in children:
        parts.append(c.hash_)
    raw = "|".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()  # full 64-char hex digest


# ---------------------------------------------------------------------------
# Pretty-printer (stable, human-readable)
# ---------------------------------------------------------------------------

def pretty(e: Expr) -> str:
    """Stable printable representation for every node."""
    if e.kind == "Const":
        return str(e.value)
    if e.kind == "Var":
        return str(e.var_name)
    if e.kind == "Add":
        return f"({pretty(e.children[0])} + {pretty(e.children[1])})"
    if e.kind == "Sub":
        return f"({pretty(e.children[0])} - {pretty(e.children[1])})"
    if e.kind == "Mul":
        return f"({pretty(e.children[0])} * {pretty(e.children[1])})"
    if e.kind == "If0":
        a, b, c = e.children
        return f"if0({pretty(a)}, {pretty(b)}, {pretty(c)})"
    # Boolean operators
    if e.kind == "And":
        return f"({pretty(e.children[0])} & {pretty(e.children[1])})"
    if e.kind == "Or":
        return f"({pretty(e.children[0])} | {pretty(e.children[1])})"
    if e.kind == "Not":
        return f"~{pretty(e.children[0])}"
    if e.kind == "Xor":
        return f"({pretty(e.children[0])} ^ {pretty(e.children[1])})"
    # Fallback for unknown operators
    inner = ", ".join(pretty(c) for c in e.children)
    return f"{e.kind}({inner})"


# ---------------------------------------------------------------------------
# MetaVar — used only inside rewrite patterns (not a real program node)
# ---------------------------------------------------------------------------

class MetaVar(Expr):
    """
    Pattern variable for rewrite rules.
    Matches any sub-expression during pattern matching.
    Has a name but no children or value.
    """
    __slots__ = ()

    def __init__(self, name: str) -> None:
        # MetaVars get a special kind so they never collide with real nodes
        super().__init__(kind="Meta", var_name=name)


# ---------------------------------------------------------------------------
# Public constructors — the ONLY way users should build ASTs
# ---------------------------------------------------------------------------

def Const(value: int) -> Expr:
    """Integer literal."""
    return _intern_expr(Expr(kind="Const", value=value))


def Var(name: str = "x") -> Expr:
    """Variable reference.  Default is 'x' (single-variable kernel)."""
    return _intern_expr(Expr(kind="Var", var_name=name))


def Add(left: Expr, right: Expr) -> Expr:
    """Addition (commutative — children hash-ordered, then canonicalized)."""
    from .canonicalize import canonicalize
    raw = Expr(kind="Add", children=_comm_order(left, right))
    result = canonicalize(raw)
    if DEBUG:
        # Fixed-point assertion
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for Add"
    return _intern_expr(result)


def Sub(left: Expr, right: Expr) -> Expr:
    """Subtraction (not commutative)."""
    from .canonicalize import canonicalize
    raw = Expr(kind="Sub", children=(left, right))
    result = canonicalize(raw)
    if DEBUG:
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for Sub"
    return _intern_expr(result)


def Mul(left: Expr, right: Expr) -> Expr:
    """Multiplication (commutative — children hash-ordered, then canonicalized)."""
    from .canonicalize import canonicalize
    raw = Expr(kind="Mul", children=_comm_order(left, right))
    result = canonicalize(raw)
    if DEBUG:
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for Mul"
    return _intern_expr(result)


def If0(cond: Expr, then: Expr, else_: Expr) -> Expr:
    """Conditional: evaluates to *then* when cond == 0, else *else_*."""
    from .canonicalize import canonicalize
    raw = Expr(kind="If0", children=(cond, then, else_))
    result = canonicalize(raw)
    if DEBUG:
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for If0"
    return _intern_expr(result)


def And(left: Expr, right: Expr) -> Expr:
    """Boolean AND (commutative, operates on {0,1} domain)."""
    from .canonicalize import canonicalize
    raw = Expr(kind="And", children=_comm_order(left, right))
    result = canonicalize(raw)
    if DEBUG:
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for And"
    return _intern_expr(result)


def Or(left: Expr, right: Expr) -> Expr:
    """Boolean OR (commutative, operates on {0,1} domain)."""
    from .canonicalize import canonicalize
    raw = Expr(kind="Or", children=_comm_order(left, right))
    result = canonicalize(raw)
    if DEBUG:
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for Or"
    return _intern_expr(result)


def Not(child: Expr) -> Expr:
    """Boolean NOT (unary, operates on {0,1} domain)."""
    from .canonicalize import canonicalize
    raw = Expr(kind="Not", children=(child,))
    result = canonicalize(raw)
    if DEBUG:
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for Not"
    return _intern_expr(result)


def Xor(left: Expr, right: Expr) -> Expr:
    """Boolean XOR (commutative, operates on {0,1} domain)."""
    from .canonicalize import canonicalize
    raw = Expr(kind="Xor", children=_comm_order(left, right))
    result = canonicalize(raw)
    if DEBUG:
        assert canonicalize(result) == result, "canon(canon(e)) != canon(e) for Xor"
    return _intern_expr(result)


def _comm_order(a: Expr, b: Expr) -> Tuple[Expr, Expr]:
    """Canonical child ordering for commutative ops (by hash)."""
    return (a, b) if a.hash_ <= b.hash_ else (b, a)
