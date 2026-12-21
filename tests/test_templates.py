"""
test_templates.py
-----------------
Tests for csqp.lang.templates, template_library, and lang.lifecycle.
"""
import pytest
from csqp_v2.lang.templates import (
    LangTemplate, Slot,
    induce_template, induce_template_multi,
    count_matches, _align_tokens,
)
from csqp_v2.lang.template_library import TemplateLibrary, TemplateRecord
from csqp_v2.lang.corpus import tokenize


class TestSlot:
    def test_repr(self):
        s = Slot("?X_0")
        assert repr(s) == "?X_0"


class TestInduceTemplate:
    def test_identical(self):
        tpl = induce_template(["the", "cat"], ["the", "cat"])
        assert tpl.num_slots == 0
        assert tpl.num_literals == 2

    def test_substitution(self):
        tpl = induce_template(
            ["the", "result", "of", "X", "is", "Y"],
            ["the", "result", "of", "A", "is", "B"],
        )
        assert tpl.num_slots == 2
        assert tpl.num_literals == 4
        rendered = tpl.render()
        assert "?X_0" in rendered
        assert "?X_1" in rendered
        assert "the" in rendered
        assert "result" in rendered

    def test_different_lengths(self):
        tpl = induce_template(
            ["a", "b", "c"],
            ["a", "b", "c", "d"],
        )
        # Should handle length mismatch with slots/gaps
        assert tpl.length >= 3

    def test_case_insensitive(self):
        tpl = induce_template(["Hello"], ["hello"])
        assert tpl.num_slots == 0


class TestInduceMulti:
    def test_three_sequences(self):
        seqs = [
            ["the", "result", "of", "X", "is", "Y"],
            ["the", "result", "of", "A", "is", "B"],
            ["the", "result", "of", "Z", "is", "W"],
        ]
        tpl = induce_template_multi(seqs)
        assert tpl.stats["coverage"] == 3
        # Should have slots where X/A/Z and Y/B/W differ
        assert tpl.num_slots >= 2

    def test_single_sequence(self):
        tpl = induce_template_multi([["hello", "world"]])
        assert tpl.num_slots == 0
        assert tpl.num_literals == 2

    def test_empty(self):
        tpl = induce_template_multi([])
        assert tpl.length == 0


class TestTemplateMatch:
    def test_exact_match(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        result = tpl.match(["the", "cat", "is", "big"])
        assert result is not None
        assert result["?X_0"] == ["cat"]
        assert result["?X_1"] == ["big"]

    def test_no_match_wrong_literal(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        assert tpl.match(["a", "cat"]) is None

    def test_no_match_wrong_length(self):
        tpl = LangTemplate(
            elements=("hello",),
            slot_names=(),
        )
        assert tpl.match(["hello", "world"]) is None

    def test_instantiate(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        result = tpl.instantiate({"?X_0": "cat", "?X_1": "big"})
        assert result == ["the", "cat", "is", "big"]


class TestCompressionGain:
    def test_positive_gain(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        gain = tpl.compression_gain(10)
        # 10 * (4 - 3) - 4 = 10 - 4 = 6
        assert gain > 0

    def test_negative_gain_few_matches(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        gain = tpl.compression_gain(1)
        # 1 * (4 - 3) - 4 = 1 - 4 = -3
        assert gain < 0


class TestCountMatches:
    def test_basic(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0")),
            slot_names=("?X_0",),
        )
        spans = [
            ["the", "cat"],
            ["the", "dog"],
            ["a", "bird"],
        ]
        assert count_matches(tpl, spans) == 2


class TestAlignment:
    def test_same_length(self):
        alignment = _align_tokens(["a", "b", "c"], ["a", "x", "c"])
        assert len(alignment) == 3

    def test_different_length(self):
        alignment = _align_tokens(["a", "b"], ["a", "b", "c"])
        assert len(alignment) >= 2


# ===========================================================================
# Template Library
# ===========================================================================

class TestTemplateLibrary:
    def _make_record(self, name="", **kwargs):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        return TemplateRecord(template=tpl, name=name, **kwargs)

    def test_add(self):
        lib = TemplateLibrary()
        rec = self._make_record()
        name = lib.add(rec)
        assert name
        assert len(lib) == 1

    def test_get(self):
        lib = TemplateLibrary()
        rec = self._make_record()
        name = lib.add(rec)
        found = lib.get(name)
        assert found is not None
        assert found.template is rec.template

    def test_demote(self):
        lib = TemplateLibrary()
        rec = self._make_record()
        name = lib.add(rec)
        assert lib.demote(name)
        assert len(lib) == 0
        assert len(lib.deprecated) == 1

    def test_collapse_redundant(self):
        lib = TemplateLibrary()
        lib.add(self._make_record())
        lib.add(self._make_record())
        removed = lib.collapse_redundant()
        assert removed >= 1
        assert len(lib) == 1

    def test_capacity(self):
        lib = TemplateLibrary(capacity=2)
        for i in range(5):
            tpl = LangTemplate(
                elements=(f"word{i}", Slot("?X_0")),
                slot_names=("?X_0",),
            )
            lib.add(TemplateRecord(template=tpl, name=""))
        lib.enforce_capacity()
        assert len(lib) <= 2

    def test_find_matching(self):
        lib = TemplateLibrary()
        rec = self._make_record()
        lib.add(rec)
        matches = lib.find_matching(["the", "cat", "is", "big"])
        assert len(matches) >= 1

    def test_signature(self):
        rec = self._make_record()
        sig = rec.signature()
        assert isinstance(sig, str)
        assert len(sig) == 16
