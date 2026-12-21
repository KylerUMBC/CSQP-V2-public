"""
test_lang_lifecycle.py
----------------------
Tests for csqp.lang.lifecycle — language template promotion/demotion.
"""
import pytest
import numpy as np
from csqp_v2.hdc.vectors import set_dimension, get_dimension, clear_cache
from csqp_v2.hdc.encode import clear_thread_cache, encode_tokens
from csqp_v2.hdc.anchors import AnchorIndex
from csqp_v2.lang.corpus import Span, tokenize
from csqp_v2.lang.templates import LangTemplate, Slot, induce_template_multi
from csqp_v2.lang.template_library import TemplateLibrary, TemplateRecord
from csqp_v2.lang.lifecycle import (
    stage1_accept, stage2_validate,
    discover_templates_from_anchor,
    discover_and_promote,
    check_demotion,
)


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


def _make_spans(texts, doc_id="doc0"):
    """Helper to create Span objects from text strings."""
    spans = []
    for i, text in enumerate(texts):
        tokens = tuple(tokenize(text))
        spans.append(Span(
            doc_id=doc_id,
            span_id=f"{doc_id}:test:{i}",
            offset=0,
            level="sentence",
            raw_text=text,
            tokens=tokens,
        ))
    return spans


class TestStage1:
    def test_accept(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        corpus_spans = [
            ["the", "cat", "is", "big"],
            ["the", "dog", "is", "small"],
            ["the", "bird", "is", "red"],
            ["the", "fish", "is", "blue"],
            ["the", "car", "is", "fast"],
            ["a", "fish", "swims"],
        ]
        assert stage1_accept(tpl, corpus_spans, min_coverage=3)

    def test_reject_low_coverage(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        corpus_spans = [
            ["the", "cat", "is", "big"],
            ["a", "fish", "swims"],
        ]
        assert not stage1_accept(tpl, corpus_spans, min_coverage=3)

    def test_reject_all_slots(self):
        tpl = LangTemplate(
            elements=(Slot("?X_0"), Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        corpus_spans = [["a", "b"], ["c", "d"], ["e", "f"]]
        assert not stage1_accept(tpl, corpus_spans, min_coverage=3)


class TestStage2:
    def test_validation(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        rec = TemplateRecord(template=tpl, name="test", status="candidate")
        held_out = [
            ["the", "cat", "is", "big"],
            ["the", "dog", "is", "small"],
            ["the", "bird", "is", "red"],
            ["the", "fish", "is", "blue"],
            ["the", "car", "is", "fast"],
        ]
        promoted = stage2_validate([rec], held_out, min_coverage_ratio=0.1)
        assert len(promoted) >= 1

    def test_empty_held_out(self):
        rec = TemplateRecord(
            template=LangTemplate(elements=("x",), slot_names=()),
            name="t",
            status="candidate",
        )
        promoted = stage2_validate([rec], [])
        assert len(promoted) == 1  # passes through


class TestDiscoverFromAnchor:
    def test_discover(self):
        idx = AnchorIndex("sentence", spawn_threshold=0.0)
        span_store = {}

        texts = [
            "the cat is big",
            "the dog is small",
            "the bird is red",
        ]
        spans = _make_spans(texts)
        for span in spans:
            thread = encode_tokens(list(span.tokens))
            idx.add(thread, span.span_id)
            span_store[span.span_id] = span

        templates = discover_templates_from_anchor(
            idx, span_store, min_cluster_size=2,
        )
        assert len(templates) >= 1


class TestDemotion:
    def test_zero_usage(self):
        lib = TemplateLibrary()
        tpl = LangTemplate(
            elements=("never", "matched"),
            slot_names=(),
        )
        rec = TemplateRecord(
            template=tpl, name="dead",
            metrics={"uses": 0, "runs": 10, "matches": 0,
                     "total_compression_gain": 0.0},
        )
        lib.add(rec)
        demoted = check_demotion(lib, [], zero_usage_rounds=5)
        assert "dead" in demoted or len(lib.active) == 0
