# csqp/kernel/__init__.py — public API surface

from .ast_nodes import Expr, Const, Var, Add, Sub, Mul, If0, And, Or, Not, Xor, MetaVar, pretty
from .semantics import eval_expr, eval_vec, EvalCache, get_global_cache
from .verifier import verify, verify_report, Task
from .canonicalize import canonicalize
from .rewrite import (
    RuleKind, RewriteRule, match, substitute,
    apply_rule, apply_rule_anywhere,
    canon_rules, macro_rules, builtin_rules,
)
from .weave import Weave, seed_weave, derive_weave
from .operators import OPERATOR_TABLE, OperatorSpec
