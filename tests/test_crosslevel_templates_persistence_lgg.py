"""
test_crosslevel_templates_persistence_lgg.py
--------------------------------------------
Tests for:
  - Cross-level encoding: level-aware HDC weights + cross-level projection
  - Template matching v2: multi-token slot binding, fuzzy matching, pruning
  - Macro persistence: MacroLibrary from_dict / save / load round-trips
  - Formal LGG: DAG memo, binding composition, deep-tree anti-unification
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from csqp_v2.hdc.vectors import (
    set_dimension, get_dimension, clear_cache, sim, base_vec,
)
from csqp_v2.hdc.encode import (
    encode_tokens, level_encode_tokens, cross_level_thread,
    clear_thread_cache, LEVEL_WEIGHTS,
)
from csqp_v2.lang.templates import (
    LangTemplate, Slot, induce_template, count_matches,
    prune_dead_templates, _char_edit_distance,
)
from csqp_v2.search.lgg import (
    lgg, lgg_multi, LGGResult, concrete_size, _count_holes,
    unique_holes, pattern_depth, _compose_bindings, _resolve_expr,
)
from csqp_v2.search.library import (
    MacroLibrary, MacroRecord, library_from_macros, parse_expr,
)
from csqp_v2.search.macros import Macro
from csqp_v2.kernel.ast_nodes import (
    Expr, Const, Var, Add, Sub, Mul, If0, MetaVar, pretty,
)


# ===========================================================================
# Fixture: small D for fast tests
# ===========================================================================

@pytest.fixture(autouse=True)
def small_d():
    old = get_dimension()
    set_dimension(2000)
    clear_cache()
    clear_thread_cache()
    yield
    set_dimension(old)
    clear_cache()
    clear_thread_cache()


# ===========================================================================
# Issue #2 — Level-aware encoding + cross-level projection
# ===========================================================================

class TestLevelWeights:
    """LEVEL_WEIGHTS presets exist and contain expected keys."""

    def test_presets_exist(self):
        assert "sentence" in LEVEL_WEIGHTS
        assert "chunk" in LEVEL_WEIGHTS
        assert "cross" in LEVEL_WEIGHTS

    def test_chunk_no_order(self):
        cw = LEVEL_WEIGHTS["chunk"]
        assert cw["order_weight"] == 0.0

    def test_sentence_has_order(self):
        sw = LEVEL_WEIGHTS["sentence"]
        assert sw["order_weight"] > 0.0

    def test_cross_is_midpoint(self):
        xw = LEVEL_WEIGHTS["cross"]
        sw = LEVEL_WEIGHTS["sentence"]
        cw = LEVEL_WEIGHTS["chunk"]
        # Cross order weight should be between chunk and sentence
        assert cw["order_weight"] <= xw["order_weight"] <= sw["order_weight"]


class TestLevelEncodeTokens:
    """level_encode_tokens uses presets correctly."""

    def test_returns_hvec(self):
        v = level_encode_tokens(["the", "cat", "sat"], level="sentence")
        assert v.shape == (get_dimension(),)
        assert v.dtype == np.int8

    def test_different_levels_differ(self):
        tokens = ["the", "quick", "brown", "fox", "jumps"]
        v_sent = level_encode_tokens(tokens, level="sentence")
        v_chunk = level_encode_tokens(tokens, level="chunk")
        # Different presets should produce different vectors
        # (not identical, since α/β differ)
        assert not np.array_equal(v_sent, v_chunk)

    def test_overrides_applied(self):
        tokens = ["hello", "world"]
        v_default = level_encode_tokens(tokens, level="sentence")
        v_custom = level_encode_tokens(tokens, level="sentence",
                                       content_weight=0.0, order_weight=1.0)
        # Override should make them differ significantly
        assert sim(v_default, v_custom) < 0.95

    def test_chunk_is_content_only(self):
        tokens = ["the", "cat", "sat"]
        v_chunk = level_encode_tokens(tokens, level="chunk")
        # Encode with explicit content-only params should match
        v_manual = encode_tokens(tokens, content_weight=1.0, order_weight=0.0,
                                 include_trigrams=False, use_char_ngrams=False,
                                 bigram_weight=0.0)
        assert np.array_equal(v_chunk, v_manual)


class TestCrossLevelThread:
    """cross_level_thread blends source-level and cross-level encodings."""

    def test_returns_hvec(self):
        v = cross_level_thread(["the", "cat"], source_level="sentence")
        assert v.shape == (get_dimension(),)

    def test_blend_0_is_cross(self):
        tokens = ["the", "cat", "sat"]
        v_blend0 = cross_level_thread(tokens, source_level="sentence", blend=0.0)
        v_cross = level_encode_tokens(tokens, level="cross")
        assert np.array_equal(v_blend0, v_cross)

    def test_blend_1_is_source(self):
        tokens = ["the", "cat", "sat"]
        v_blend1 = cross_level_thread(tokens, source_level="sentence", blend=1.0)
        v_src = level_encode_tokens(tokens, level="sentence")
        assert np.array_equal(v_blend1, v_src)

    def test_cross_level_similarity_improved(self):
        """
        Cross-level threads from the same content should be more similar
        than native-level threads.
        """
        tokens = ["the", "cat", "sat", "on", "the", "mat"]
        # Native sentence vs chunk
        v_sent = level_encode_tokens(tokens, level="sentence")
        v_chunk = level_encode_tokens(tokens, level="chunk")
        native_sim = sim(v_sent, v_chunk)

        # Cross-level projections
        v_sent_x = cross_level_thread(tokens, source_level="sentence")
        v_chunk_x = cross_level_thread(tokens, source_level="chunk")
        cross_sim = sim(v_sent_x, v_chunk_x)

        # Cross should be at least as good, and typically much better
        assert cross_sim >= native_sim - 0.05


# ===========================================================================
# Issue #3 — Multi-token slot binding + fuzzy matching + pruning
# ===========================================================================

class TestMultiTokenMatch:
    """Template.match() now supports multi-token slot binding."""

    def test_single_token_still_works(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        result = tpl.match(["the", "cat", "is", "big"])
        assert result is not None
        assert result["?X_0"] == ["cat"]
        assert result["?X_1"] == ["big"]

    def test_multi_token_binding(self):
        """Slot can bind to multiple consecutive tokens."""
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        result = tpl.match(["the", "new", "york", "is", "big"])
        assert result is not None
        assert result["?X_0"] == ["new", "york"]
        assert result["?X_1"] == ["big"]

    def test_multi_token_both_slots(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        result = tpl.match(["the", "united", "states", "is", "very", "large"])
        assert result is not None
        assert result["?X_0"] == ["united", "states"]
        assert result["?X_1"] == ["very", "large"]

    def test_no_match_still_fails(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is"),
            slot_names=("?X_0",),
        )
        # Missing "is" literal
        assert tpl.match(["the", "cat", "was"]) is None

    def test_all_literal_exact_match(self):
        tpl = LangTemplate(
            elements=("hello", "world"),
            slot_names=(),
        )
        assert tpl.match(["hello", "world"]) == {}
        assert tpl.match(["hello", "world", "extra"]) is None

    def test_all_slot_absorbs_all(self):
        tpl = LangTemplate(
            elements=(Slot("?X_0"),),
            slot_names=("?X_0",),
        )
        result = tpl.match(["a", "b", "c"])
        assert result is not None
        assert result["?X_0"] == ["a", "b", "c"]

    def test_repeated_slot_consistent(self):
        """Multi-occurrence slots must bind to the same sequence."""
        tpl = LangTemplate(
            elements=(Slot("?X_0"), "and", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        # "cat and cat" should match
        result = tpl.match(["cat", "and", "cat"])
        assert result is not None
        assert result["?X_0"] == ["cat"]

        # "cat and dog" should NOT match (inconsistent binding)
        result2 = tpl.match(["cat", "and", "dog"])
        assert result2 is None


class TestMultiTokenSearch:
    """Template.search() works with multi-token slots."""

    def test_search_finds_multi_token(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is"),
            slot_names=("?X_0",),
        )
        result = tpl.search(
            ["and", "the", "new", "york", "is", "great"]
        )
        assert result is not None
        start, end, bindings = result
        assert bindings["?X_0"] == ["new", "york"]

    def test_search_no_spurious(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is"),
            slot_names=("?X_0",),
        )
        assert tpl.search(["no", "match", "here"]) is None


class TestFuzzyMatch:
    """Template.match_fuzzy() tolerates minor typos in literals."""

    def test_exact_match_is_fuzzy(self):
        tpl = LangTemplate(
            elements=("colour", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        result = tpl.match_fuzzy(["colour", "red"])
        assert result is not None

    def test_one_edit_allowed(self):
        tpl = LangTemplate(
            elements=("colour", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        # "color" is 1 edit from "colour"
        result = tpl.match_fuzzy(["color", "red"], max_edits=1)
        assert result is not None
        assert result["?X_0"] == ["red"]

    def test_two_edits_rejected_when_max_is_one(self):
        tpl = LangTemplate(
            elements=("colour",),
            slot_names=(),
        )
        # "clor" is 2 edits from "colour"
        assert tpl.match_fuzzy(["clor"], max_edits=1) is None

    def test_char_edit_distance(self):
        assert _char_edit_distance("cat", "cat") == 0
        assert _char_edit_distance("cat", "bat") == 1
        assert _char_edit_distance("kitten", "sitting") == 3
        assert _char_edit_distance("", "abc") == 3


class TestPruneDeadTemplates:
    """prune_dead_templates partitions by coverage."""

    def test_basic_pruning(self):
        alive_tpl = LangTemplate(
            elements=("the", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        dead_tpl = LangTemplate(
            elements=("zzzzz", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        corpus = [
            ["the", "cat"],
            ["the", "dog"],
            ["the", "bird"],
        ]
        alive, dead = prune_dead_templates(
            [alive_tpl, dead_tpl], corpus, min_coverage=2,
        )
        assert len(alive) == 1
        assert len(dead) == 1
        assert alive[0] is alive_tpl

    def test_all_alive(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        corpus = [["the", "x"] for _ in range(10)]
        alive, dead = prune_dead_templates([tpl], corpus, min_coverage=1)
        assert len(alive) == 1
        assert len(dead) == 0


# ===========================================================================
# Issue #4 — MacroLibrary persistence
# ===========================================================================

class TestParseExpr:
    """parse_expr round-trips through pretty()."""

    def test_const(self):
        e = Const(42)
        assert parse_expr(str(e)) == e

    def test_var(self):
        e = Var("x")
        assert parse_expr(str(e)) == e

    def test_add(self):
        e = Add(Var("x"), Const(1))
        assert parse_expr(str(e)) == e

    def test_sub(self):
        e = Sub(Var("x"), Const(3))
        assert parse_expr(str(e)) == e

    def test_mul(self):
        e = Mul(Var("x"), Var("x"))
        assert parse_expr(str(e)) == e

    def test_nested(self):
        e = Add(Mul(Var("x"), Var("x")), Const(1))
        assert parse_expr(str(e)) == e

    def test_if0(self):
        e = If0(Var("x"), Const(1), Const(0))
        assert parse_expr(str(e)) == e

    def test_deep_nesting(self):
        # (((x * x) + x) - 1)
        e = Sub(Add(Mul(Var("x"), Var("x")), Var("x")), Const(1))
        assert parse_expr(str(e)) == e

    def test_negative_const(self):
        e = Const(-5)
        assert parse_expr(str(e)) == e

    def test_metavar(self):
        e = MetaVar("_0")
        result = parse_expr("_0")
        assert result.kind == "Meta"
        assert result.var_name == "_0"


class TestMacroLibraryFromDict:
    """from_dict() round-trips through to_dict()."""

    def _make_library(self) -> MacroLibrary:
        m1 = Macro("SQUARE", ("a",), Mul(Var("a"), Var("a")), call_cost=2)
        m2 = Macro("SUCC", ("a",), Add(Var("a"), Const(1)), call_cost=2)
        lib = library_from_macros([m1, m2], status="active")
        return lib

    def test_round_trip(self):
        lib = self._make_library()
        d = lib.to_dict()
        lib2 = MacroLibrary.from_dict(d)
        assert len(lib2) == len(lib)
        for rec in lib2.active:
            assert rec.status == "active"

    def test_body_preserved(self):
        lib = self._make_library()
        d = lib.to_dict()
        lib2 = MacroLibrary.from_dict(d)
        rec = lib2.get("SQUARE")
        assert rec is not None
        # The body should be structurally identical
        original = Mul(Var("a"), Var("a"))
        assert rec.body == original

    def test_params_preserved(self):
        lib = self._make_library()
        d = lib.to_dict()
        lib2 = MacroLibrary.from_dict(d)
        rec = lib2.get("SUCC")
        assert rec is not None
        assert rec.macro.params == ("a",)

    def test_metrics_preserved(self):
        lib = self._make_library()
        rec = lib.get("SQUARE")
        rec.metrics["uses"] = 42
        rec.metrics["wins"] = 10
        d = lib.to_dict()
        lib2 = MacroLibrary.from_dict(d)
        rec2 = lib2.get("SQUARE")
        assert rec2.metrics["uses"] == 42
        assert rec2.metrics["wins"] == 10


class TestMacroLibrarySaveLoad:
    """save() and load() persist to/from disk."""

    def test_save_load(self):
        m = Macro("SQUARE", ("a",), Mul(Var("a"), Var("a")))
        lib = library_from_macros([m])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "macros.json"
            lib.save(path)
            assert path.exists()

            lib2 = MacroLibrary.load(path)
            assert len(lib2) == 1
            rec = lib2.get("SQUARE")
            assert rec is not None
            assert rec.body == Mul(Var("a"), Var("a"))

    def test_save_creates_directories(self):
        m = Macro("SUCC", ("a",), Add(Var("a"), Const(1)))
        lib = library_from_macros([m])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub" / "dir" / "macros.json"
            lib.save(path)
            assert path.exists()

    def test_load_json_valid(self):
        m = Macro("PRED", ("a",), Sub(Var("a"), Const(1)))
        lib = library_from_macros([m])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "lib.json"
            lib.save(path)
            with open(path) as f:
                data = json.load(f)
            assert "active" in data
            assert len(data["active"]) == 1

    def test_deprecated_round_trip(self):
        m = Macro("OLD_MACRO", ("a",), Mul(Var("a"), Const(2)))
        lib = library_from_macros([m])
        lib.demote("OLD_MACRO")
        assert len(lib) == 0
        assert len(lib.deprecated) == 1
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "lib.json"
            lib.save(path)
            lib2 = MacroLibrary.load(path)
            # Deprecated macros come back (from_dict adds them)
            assert lib2.get("OLD_MACRO") is not None


# ===========================================================================
# Issue #5 — Formal anti-unification
# ===========================================================================

class TestLGGBasic:
    """Core 2-expression anti-unification."""

    def test_identical(self):
        e = Add(Var("x"), Const(1))
        r = lgg(e, e)
        assert r.pattern == e
        assert r.holes == 0

    def test_simple_diff(self):
        e1 = Add(Var("x"), Const(1))
        e2 = Add(Var("x"), Const(2))
        r = lgg(e1, e2)
        assert r.holes == 1
        assert r.pattern.kind == "Add"
        # First child should be Var(x) (shared)
        assert r.pattern.children[0] == Var("x")
        # Second child should be a MetaVar
        assert r.pattern.children[1].kind == "Meta"

    def test_bindings_correct(self):
        e1 = Add(Var("x"), Const(1))
        e2 = Add(Var("x"), Const(2))
        r = lgg(e1, e2)
        # Binding for e1: MetaVar → Const(1)
        # Binding for e2: MetaVar → Const(2)
        mv_name = r.pattern.children[1].var_name
        assert r.bindings[0][mv_name] == Const(1)
        assert r.bindings[1][mv_name] == Const(2)

    def test_completely_different(self):
        e1 = Const(1)
        e2 = Var("x")
        r = lgg(e1, e2)
        assert r.holes == 1
        assert r.pattern.kind == "Meta"

    def test_commutative_optimization(self):
        # Add(x, 1) vs Add(1, x) — commutative pairing should find 0 holes
        e1 = Add(Var("x"), Const(1))
        e2 = Add(Const(1), Var("x"))
        r = lgg(e1, e2)
        # Should be 0 holes since Add is canonicalized commutatively
        assert r.holes == 0


class TestLGGDagMemo:
    """DAG memo table reuses MetaVars for repeated sub-problems."""

    def test_repeated_subproblem(self):
        # Add(Const(1), Const(1)) vs Add(Const(2), Const(2))
        # Both children hit the same (Const(1), Const(2)) pair
        e1 = Expr(kind="Add", children=(Const(1), Const(1)))
        e2 = Expr(kind="Add", children=(Const(2), Const(2)))
        r = lgg(e1, e2)
        # The DAG memo should detect both children are the same sub-problem
        # and reuse the same MetaVar
        c0 = r.pattern.children[0]
        c1 = r.pattern.children[1]
        # Both should be MetaVars with the same name (DAG sharing)
        assert c0.kind == "Meta"
        assert c1.kind == "Meta"
        assert c0.var_name == c1.var_name
        # Only 1 hole because sub-problem is shared
        assert r.holes == 1


class TestLGGMulti:
    """Multi-expression LGG with proper binding composition."""

    def test_three_exprs(self):
        e1 = Add(Var("x"), Const(1))
        e2 = Add(Var("x"), Const(2))
        e3 = Add(Var("x"), Const(3))
        r = lgg_multi([e1, e2, e3])
        assert r.pattern.kind == "Add"
        assert r.holes >= 1
        assert len(r.bindings) == 3

    def test_bindings_map_to_original_exprs(self):
        """
        After multi-LGG, bindings[i] maps MetaVar names in the FINAL
        pattern to sub-expressions of the i-th ORIGINAL expression.
        """
        e1 = Add(Var("x"), Const(1))
        e2 = Add(Var("x"), Const(2))
        e3 = Add(Var("x"), Const(3))
        r = lgg_multi([e1, e2, e3])

        # The pattern should be Add(x, _hole)
        # Each binding should map _hole to the original Const
        for i, expected_val in enumerate([1, 2, 3]):
            for mv_name, expr in r.bindings[i].items():
                assert expr == Const(expected_val), (
                    f"bindings[{i}][{mv_name}] = {expr}, expected Const({expected_val})"
                )

    def test_four_exprs(self):
        exprs = [Add(Var("x"), Const(i)) for i in range(4)]
        r = lgg_multi(exprs)
        assert len(r.bindings) == 4
        assert r.holes >= 1

    def test_deep_multi_lgg(self):
        """Multi-LGG on depth-5+ expressions."""
        def make_deep(n: int) -> Expr:
            e = Const(n)
            for _ in range(5):
                e = Sub(e, Var("x"))  # Sub is non-commutative, no reordering
            return e
        exprs = [make_deep(i) for i in range(4)]
        r = lgg_multi(exprs)
        assert len(r.bindings) == 4
        assert pattern_depth(r.pattern) >= 5


class TestLGGBindingComposition:
    """_compose_bindings correctly resolves MetaVars through chains."""

    def test_simple_compose(self):
        # outer: {"_0": MetaVar("_1")}  inner: {"_1": Const(5)}
        # composed: {"_0": Const(5)}
        outer = {"_0": MetaVar("_1")}
        inner = {"_1": Const(5)}
        result = _compose_bindings(outer, inner)
        assert result["_0"] == Const(5)

    def test_nested_compose(self):
        # outer: {"_0": Add(MetaVar("_1"), Const(1))}
        # inner: {"_1": Var("x")}
        # composed: {"_0": Add(Var("x"), Const(1))}
        outer = {"_0": Expr(kind="Add", children=(MetaVar("_1"), Const(1)))}
        inner = {"_1": Var("x")}
        result = _compose_bindings(outer, inner)
        assert result["_0"].kind == "Add"
        assert result["_0"].children[0] == Var("x")

    def test_identity_compose(self):
        # outer maps to concrete nodes (no MetaVars) → same as outer
        outer = {"_0": Const(42)}
        inner = {}
        result = _compose_bindings(outer, inner)
        assert result["_0"] == Const(42)


class TestLGGPatternMetrics:
    """unique_holes, pattern_depth, concrete_size."""

    def test_unique_holes(self):
        p = Expr(kind="Add", children=(MetaVar("_0"), MetaVar("_1")))
        assert unique_holes(p) == {"_0", "_1"}

    def test_unique_holes_dedup(self):
        p = Expr(kind="Add", children=(MetaVar("_0"), MetaVar("_0")))
        assert unique_holes(p) == {"_0"}

    def test_pattern_depth_leaf(self):
        assert pattern_depth(Const(1)) == 1

    def test_pattern_depth_deep(self):
        e = Add(Add(Var("x"), Const(1)), Const(2))
        assert pattern_depth(e) >= 3

    def test_concrete_size_no_meta(self):
        e = Add(Var("x"), Const(1))
        assert concrete_size(e) == e.size

    def test_concrete_size_with_meta(self):
        p = Expr(kind="Add", children=(MetaVar("_0"), Const(1)))
        assert concrete_size(p) == 2  # Add + Const(1), meta doesn't count


class TestLGGDeepDAG:
    """Test on depth-10+ expressions as required by Issue #5."""

    @staticmethod
    def _build_chain(leaf: Expr, depth: int) -> Expr:
        """Build a depth-N chain using Sub (non-commutative) to avoid reordering."""
        e = leaf
        for i in range(depth):
            e = Sub(e, Var("x"))
        return e

    def test_depth_10(self):
        e1 = self._build_chain(Const(1), 10)
        e2 = self._build_chain(Const(2), 10)
        r = lgg(e1, e2)
        assert r.holes == 1  # Only the leaf differs
        assert pattern_depth(r.pattern) >= 10

    def test_depth_15(self):
        e1 = self._build_chain(Const(100), 15)
        e2 = self._build_chain(Const(200), 15)
        r = lgg(e1, e2)
        assert r.holes == 1
        assert concrete_size(r.pattern) >= 15

    def test_multi_lgg_depth_10(self):
        exprs = [self._build_chain(Const(i), 10) for i in range(5)]
        r = lgg_multi(exprs)
        assert len(r.bindings) == 5
        assert r.holes == 1
        # All bindings should map to the original leaf Const
        for i in range(5):
            for mv_name, bound_expr in r.bindings[i].items():
                assert bound_expr == Const(i)
