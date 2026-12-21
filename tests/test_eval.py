"""
test_eval.py
------------
Tests for csqp.lang.eval — retrieval, compression, and cloze evaluation.
"""
import pytest
import numpy as np
from csqp_v2.hdc.vectors import set_dimension, get_dimension, clear_cache
from csqp_v2.hdc.encode import clear_thread_cache
from csqp_v2.hdc.lattice import AnchorLattice
from csqp_v2.lang.corpus import Corpus, Span
from csqp_v2.lang.templates import LangTemplate, Slot
from csqp_v2.lang.template_library import TemplateLibrary, TemplateRecord
from csqp_v2.lang.eval import (
    eval_retrieval, eval_compression, eval_cloze, evaluate,
    RetrievalMetrics, CompressionMetrics, ClozeMetrics, EvalReport,
    _jaccard,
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


def _build_lattice():
    corpus = Corpus(window_size=10, window_overlap=2)
    corpus.ingest(
        "The cat sat on the mat. The dog ran in the park. "
        "Birds fly in the sky. Fish swim in the sea."
    )
    corpus.ingest(
        "The result of X is Y. The result of A is B. "
        "The output of Z is W."
    )
    lattice = AnchorLattice(spawn_threshold=0.1)
    lattice.add_corpus(corpus)
    return lattice, corpus


class TestJaccard:
    def test_identical(self):
        assert _jaccard(["a", "b"], ["a", "b"]) == 1.0

    def test_disjoint(self):
        assert _jaccard(["a", "b"], ["c", "d"]) == 0.0

    def test_partial(self):
        j = _jaccard(["a", "b", "c"], ["b", "c", "d"])
        assert 0.0 < j < 1.0


class TestRetrievalEval:
    def test_basic(self):
        lattice, corpus = _build_lattice()
        query_spans = corpus.get_spans("sentence")[:3]
        metrics = eval_retrieval(lattice, query_spans, level="sentence", k=5)
        assert isinstance(metrics, RetrievalMetrics)
        assert metrics.total_queries == len(query_spans)
        assert 0.0 <= metrics.same_doc_hit_rate <= 1.0


class TestCompressionEval:
    def test_no_templates(self):
        _, corpus = _build_lattice()
        lib = TemplateLibrary()
        spans = corpus.get_spans("sentence")[:3]
        metrics = eval_compression(spans, lib)
        assert metrics.compression_ratio == pytest.approx(1.0)

    def test_with_templates(self):
        _, corpus = _build_lattice()
        lib = TemplateLibrary()
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "sat", "on", "the", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        lib.add(TemplateRecord(template=tpl, name=""))
        spans = corpus.get_spans("sentence")
        metrics = eval_compression(spans, lib)
        assert isinstance(metrics, CompressionMetrics)


class TestClozeEval:
    def test_basic(self):
        lattice, corpus = _build_lattice()
        lib = TemplateLibrary()
        test_spans = corpus.get_spans("sentence")[:3]
        metrics = eval_cloze(
            lattice, lib, test_spans, level="sentence", k_retrieve=3,
        )
        assert isinstance(metrics, ClozeMetrics)
        assert metrics.total >= 0


class TestFullEval:
    def test_evaluate(self):
        lattice, corpus = _build_lattice()
        lib = TemplateLibrary()
        spans = corpus.get_spans("sentence")[:3]
        report = evaluate(lattice, lib, spans, level="sentence", k=3)
        assert isinstance(report, EvalReport)
        summary = report.summary()
        assert "retrieval_same_doc_hit_rate" in summary
        assert "compression_ratio" in summary
        assert "cloze_accuracy_at_1" in summary
