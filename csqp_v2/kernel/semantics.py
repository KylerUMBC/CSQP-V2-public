"""
semantics.py
------------
Single source of truth for CSQP expression semantics.

    eval_expr(e, env)    – recursive denotational semantics  ⟦e⟧(ρ)
    eval_vec(e, inputs)  – vectorised evaluation over a list of x-values
    EvalCache            – global memoisation store keyed by *canonical hash*

Core invariants:
  - eval_expr is deterministic and total for all well-formed ASTs.
  - EvalCache is keyed by (expr.hash_, inputs_tuple) — strict tuple keys.
  - Only canonical expressions may be cached (debug-asserted).
  - Cache hit returns the *exact* same tuple, no recomputation.
"""
from __future__ import annotations

from typing import Dict, List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .ast_nodes import Expr


# ---------------------------------------------------------------------------
# Denotational semantics  ⟦e⟧(ρ)
# ---------------------------------------------------------------------------

def eval_expr(e: "Expr", env: Dict[str, int]) -> int:
    """
    Evaluate expression *e* under environment *env* (var_name → int).

    Total: every well-formed AST evaluates to an integer.
    Deterministic: same (e, env) always gives the same result.
    Uses unbounded Python ints — no overflow.
    """
    kind = e.kind
    if kind == "Const":
        assert e.value is not None
        return e.value
    if kind == "Var":
        assert e.var_name is not None
        return env[e.var_name]
    if kind == "Add":
        return eval_expr(e.children[0], env) + eval_expr(e.children[1], env)
    if kind == "Sub":
        return eval_expr(e.children[0], env) - eval_expr(e.children[1], env)
    if kind == "Mul":
        return eval_expr(e.children[0], env) * eval_expr(e.children[1], env)
    if kind == "If0":
        cond_val = eval_expr(e.children[0], env)
        if cond_val == 0:
            return eval_expr(e.children[1], env)
        else:
            return eval_expr(e.children[2], env)
    # Boolean operators ({0,1} domain)
    if kind == "And":
        return eval_expr(e.children[0], env) & eval_expr(e.children[1], env)
    if kind == "Or":
        return eval_expr(e.children[0], env) | eval_expr(e.children[1], env)
    if kind == "Not":
        return 1 - eval_expr(e.children[0], env)
    if kind == "Xor":
        return eval_expr(e.children[0], env) ^ eval_expr(e.children[1], env)
    raise ValueError(f"Unknown operator kind: {kind!r}")


# ---------------------------------------------------------------------------
# Vectorised evaluation
# ---------------------------------------------------------------------------

def eval_vec(e: "Expr", inputs: List[int]) -> Tuple[int, ...]:
    """
    Evaluate *e* on each integer in *inputs* (bound to variable 'x').
    Returns a tuple of outputs with the same length as *inputs*.

    No caching here — caching is the caller's job via EvalCache.
    """
    results: list[int] = []
    for v in inputs:
        results.append(eval_expr(e, {"x": v}))
    return tuple(results)


# ---------------------------------------------------------------------------
# EvalCache — global memoisation keyed by canonical hash
# ---------------------------------------------------------------------------

class EvalCache:
    """
    Thread-local-ish dict: (hash_, inputs_tuple) → output tuple.

    Only canonical nodes should be stored.  In debug mode we assert
    that the expression is canonical (i.e. already a fixed-point of
    ``canonicalize``) before caching, preventing phantom cache misses.
    """

    __slots__ = ("_store", "_lookups", "_hits", "_misses")

    def __init__(self) -> None:
        self._store: Dict[Tuple[str, Tuple[int, ...]], Tuple[int, ...]] = {}
        self._lookups: int = 0
        self._hits: int = 0
        self._misses: int = 0

    def get(self, e: "Expr", inputs: List[int]) -> Tuple[int, ...]:
        """
        Return (and cache) eval_vec(e, inputs).
        Cache key is the strict tuple ``(e.hash_, tuple(inputs))``.

        In debug mode, asserts *e* is canonical before caching.
        """
        inputs_tuple: Tuple[int, ...] = tuple(inputs)
        key: Tuple[str, Tuple[int, ...]] = (e.hash_, inputs_tuple)
        self._lookups += 1
        if key in self._store:
            self._hits += 1
            return self._store[key]
        # Cache miss
        self._misses += 1
        # Debug: assert canonical (hash_ == canonicalize(e).hash_)
        from .ast_nodes import DEBUG as _DBG
        if _DBG:
            from .canonicalize import canonicalize
            ce = canonicalize(e)
            assert e.hash_ == ce.hash_, (
                f"EvalCache.get(): expression is NOT canonical!\n"
                f"  e.hash_  = {e.hash_}\n"
                f"  canon(e) = {ce.hash_}"
            )
        result = eval_vec(e, inputs)
        self._store[key] = result
        return result

    def contains(self, e: "Expr", inputs: List[int]) -> bool:
        return (e.hash_, tuple(inputs)) in self._store

    def size(self) -> int:
        return len(self._store)

    @property
    def lookups(self) -> int:
        """Total number of cache lookups (hits + misses)."""
        return self._lookups

    @property
    def hits(self) -> int:
        """Number of cache hits."""
        return self._hits

    @property
    def misses(self) -> int:
        """Number of cache misses."""
        return self._misses

    @property
    def hit_rate(self) -> float:
        """Cache hit rate (0.0–1.0). Returns 0.0 when no lookups."""
        return self._hits / self._lookups if self._lookups > 0 else 0.0

    def stats(self) -> Dict[str, int]:
        """Return cache statistics dict."""
        return {
            "size": len(self._store),
            "lookups": self._lookups,
            "hits": self._hits,
            "misses": self._misses,
        }

    def reset_counters(self) -> None:
        """Reset hit/miss counters without clearing stored data."""
        self._lookups = 0
        self._hits = 0
        self._misses = 0

    def clear(self) -> None:
        self._store.clear()
        self._lookups = 0
        self._hits = 0
        self._misses = 0


# Module-level shared cache
_global_cache = EvalCache()


def get_global_cache() -> EvalCache:
    """Return the module-level shared EvalCache singleton."""
    return _global_cache
