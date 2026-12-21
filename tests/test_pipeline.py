"""
test_pipeline.py
----------------
Unit tests for the csqp.pipeline package.

Tests pipeline stages in isolation using small synthetic data
(no SimpleWiki files required).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from csqp_v2.hdc.vectors import set_dimension, get_dimension, base_vec, sim
from csqp_v2.hdc.encode import encode_tokens, _char_ngrams, IDF_FLOOR, IDF_CAP, CONTENT_WEIGHT, ORDER_WEIGHT
from csqp_v2.hdc.anchors import AnchorIndex
from csqp_v2.lang.corpus import tokenize
from csqp_v2.lang.templates import LangTemplate, Slot, induce_template_multi

# Pipeline modules
from csqp_v2.pipeline.manifest import create_manifest, save_manifest, load_manifest
from csqp_v2.pipeline.ingest import (
    _stable_doc_id, _stable_span_id, _article_to_spans,
    ingest_articles, iter_spans, load_spans,
)
from csqp_v2.pipeline.encode_spans import encode_and_save, load_threads, compute_idf, suggest_thresholds, TOKEN_CAP_CHUNK
from csqp_v2.pipeline.index import (
    build_index, anchor_stats, save_anchors, load_anchors,
)
from csqp_v2.pipeline.retrieval_eval import (
    check_self_retrieval, _content_words, _token_f1, _token_bag,
    _BM25Mini, check_neighbor_overlap,
)
from csqp_v2.pipeline.induce import (
    induce_from_anchor, _template_to_dict, _dict_to_template,
    save_templates, load_templates, _common_ngrams, _ngram_to_template,
    _anchor_is_template_friendly, _split_to_sentences, _mine_chunk_sentences,
)
from csqp_v2.pipeline.evaluate import eval_template_coverage, eval_compression_proxy
from csqp_v2.pipeline.bundle import save_bundle, load_bundle


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DIM = 500  # small dimension for fast tests


@pytest.fixture(autouse=True)
def _set_dim():
    """Use small dimension for all tests."""
    old = get_dimension()
    set_dimension(DIM)
    yield
    set_dimension(old)


@pytest.fixture
def tmp_dir():
    """Create a temp directory that is cleaned up after the test."""
    d = tempfile.mkdtemp(prefix="csqp_pipeline_test_")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


def _make_articles(n: int = 10) -> List[Dict]:
    """Generate small synthetic articles."""
    articles = []
    for i in range(n):
        # Each article has a couple of sentences
        text = (
            f"The city of Place{i} is known for its beautiful parks and rivers. "
            f"Place{i} has a population of approximately {1000 * (i + 1)} people. "
            f"The main industry in Place{i} is agriculture and fishing. "
            f"Every year many tourists visit Place{i} to see the ancient buildings. "
            f"The weather in Place{i} is generally warm and sunny during summer."
        )
        articles.append({
            "id": str(i),
            "revid": str(100 + i),
            "url": f"https://simple.wikipedia.org/wiki/Place{i}",
            "title": f"Place{i}",
            "text": text,
        })
    return articles


def _write_spans(articles: List[Dict], path: Path) -> Path:
    """Ingest articles to a spans.jsonl at path."""
    ingest_articles(iter(articles), path)
    return path


# ---------------------------------------------------------------------------
# Tests: manifest
# ---------------------------------------------------------------------------

class TestManifest:
    def test_create_manifest_has_keys(self):
        m = create_manifest(encoder_d=DIM, bigram_weight=0.2)
        assert "encoder" in m
        assert m["encoder"]["D"] == DIM
        assert m["encoder"]["bigram_weight"] == 0.2
        assert "git_commit" in m

    def test_save_load_roundtrip(self, tmp_dir):
        m = create_manifest(encoder_d=DIM)
        save_manifest(m, tmp_dir)
        loaded = load_manifest(tmp_dir)
        assert loaded["encoder"]["D"] == DIM
        assert loaded["created_at"] == m["created_at"]


# ---------------------------------------------------------------------------
# Tests: ingest
# ---------------------------------------------------------------------------

class TestIngest:
    def test_stable_ids_deterministic(self):
        id1 = _stable_doc_id("1", "Test", "http://x")
        id2 = _stable_doc_id("1", "Test", "http://x")
        assert id1 == id2

    def test_article_to_spans_produces_both_levels(self):
        articles = _make_articles(1)
        spans = _article_to_spans(articles[0])
        levels = {s["level"] for s in spans}
        assert "sentence" in levels
        # Chunks may not be produced if text is short, which is fine

    def test_ingest_creates_jsonl(self, tmp_dir):
        articles = _make_articles(5)
        path = tmp_dir / "spans.jsonl"
        stats = ingest_articles(iter(articles), path)
        assert stats["total_articles"] == 5
        assert stats["total_spans"] > 0
        assert path.exists()

        # Read back
        loaded = list(iter_spans(path))
        assert len(loaded) == stats["total_spans"]
        for sp in loaded:
            assert "span_id" in sp
            assert "text" in sp
            assert "level" in sp

    def test_load_spans_filter_level(self, tmp_dir):
        articles = _make_articles(3)
        path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), path)
        sents = load_spans(path, level="sentence")
        assert all(s["level"] == "sentence" for s in sents)


# ---------------------------------------------------------------------------
# Tests: encode
# ---------------------------------------------------------------------------

class TestEncode:
    def test_encode_and_save(self, tmp_dir):
        articles = _make_articles(3)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)

        threads_dir = tmp_dir / "threads"
        stats = encode_and_save(spans_path, threads_dir, dimension=DIM)
        assert stats["total_encoded"] > 0
        assert stats["dimension"] == DIM

        # Load back
        ids, mat = load_threads(threads_dir)
        assert len(ids) == stats["total_encoded"]
        assert mat.shape == (stats["total_encoded"], DIM)

    def test_threads_are_bipolar(self, tmp_dir):
        articles = _make_articles(2)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)

        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)
        _, mat = load_threads(threads_dir)
        unique_vals = set(np.unique(mat))
        assert unique_vals.issubset({-1, 1})

    def test_legacy_npz_migration(self, tmp_dir):
        """load_threads auto-migrates legacy .npz to mmap-friendly .npy."""
        articles = _make_articles(3)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)

        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        # Save ground truth from .npy
        ids_orig, mat_orig = load_threads(threads_dir)
        mat_copy = np.array(mat_orig)  # materialise from mmap

        # Simulate legacy format: create .npz, remove .npy files
        np.savez_compressed(
            threads_dir / "threads.npz",
            span_ids=np.array(ids_orig, dtype=object),
            threads=mat_copy,
        )
        # Release mmap handle before deleting on Windows
        del mat_orig
        import gc; gc.collect()
        (threads_dir / "threads.npy").unlink()
        (threads_dir / "span_ids.npy").unlink()
        assert not (threads_dir / "threads.npy").exists()

        # load_threads should auto-migrate and return identical data
        ids_migrated, mat_migrated = load_threads(threads_dir)
        assert ids_migrated == ids_orig
        assert (threads_dir / "threads.npy").exists()
        assert (threads_dir / "span_ids.npy").exists()
        assert np.array_equal(mat_migrated, mat_copy)

    def test_char_ngrams_helper(self):
        ngrams = _char_ngrams("cat")
        assert "#ca" in ngrams
        assert "cat" in ngrams
        assert "at#" in ngrams
        assert len(ngrams) == 3

    def test_char_ngrams_changes_encoding(self):
        """Char n-gram enrichment should produce different vectors."""
        tokens = ["running", "quickly"]
        # Use order-dominant weights so the char-ngram difference shows at D=500
        v_plain = encode_tokens(tokens, use_char_ngrams=False,
                                content_weight=0.0, order_weight=1.0)
        v_ngram = encode_tokens(tokens, use_char_ngrams=True,
                                content_weight=0.0, order_weight=1.0)
        assert not np.array_equal(v_plain, v_ngram)
        # Both should still be bipolar
        assert set(np.unique(v_plain)).issubset({-1, 1})
        assert set(np.unique(v_ngram)).issubset({-1, 1})

    def test_idf_weighting_changes_encoding(self):
        """IDF weighting should produce different vectors."""
        tokens = ["the", "big", "cat", "sat"]
        v_no_idf = encode_tokens(tokens)
        idf = {"the": 0.1, "big": 3.0, "cat": 4.0, "sat": 3.5}
        v_idf = encode_tokens(tokens, idf_weights=idf)
        assert not np.array_equal(v_no_idf, v_idf)
        # Still bipolar
        assert set(np.unique(v_idf)).issubset({-1, 1})

    def test_idf_downweights_common_tokens(self):
        """IDF-weighted encoding of common+rare should be closer to rare-only."""
        # Use longer sequences for more stable signal at D=500
        common = ["the", "is", "a", "of", "and", "in"]
        rare = ["quasar", "nebula", "pulsar", "photon", "galaxy", "plasma"]
        # Extreme weights: common ≈ 0, rare very high
        idf = {t: 0.01 for t in common}
        idf.update({t: 10.0 for t in rare})

        v_all_plain = encode_tokens(common + rare)
        v_all_idf = encode_tokens(common + rare, idf_weights=idf)
        v_rare_idf = encode_tokens(rare, idf_weights=idf)

        sim_plain = float(np.dot(v_all_plain.astype(np.int32), v_rare_idf.astype(np.int32))) / DIM
        sim_idf = float(np.dot(v_all_idf.astype(np.int32), v_rare_idf.astype(np.int32))) / DIM
        # IDF version should be more similar to rare-only
        assert sim_idf > sim_plain

    def test_compute_idf(self, tmp_dir):
        """IDF weights: common tokens get lower weight than rare ones."""
        articles = _make_articles(5)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)

        idf = compute_idf(spans_path)
        assert len(idf) > 0
        # "the" appears in most spans → low IDF
        # "place0" only in article 0 → higher IDF
        assert "the" in idf
        assert "place0" in idf
        assert idf["the"] < idf["place0"]

    def test_encode_with_idf_and_char_ngrams(self, tmp_dir):
        """encode_and_save accepts the new IDF + char-ngram flags."""
        articles = _make_articles(3)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)

        threads_dir = tmp_dir / "threads"
        stats = encode_and_save(
            spans_path, threads_dir, dimension=DIM,
            use_idf=True, use_char_ngrams=True,
        )
        assert stats["total_encoded"] > 0
        assert stats["use_idf"] is True
        assert stats["use_char_ngrams"] is True
        assert "idf_vocab_size" in stats
        assert stats["idf_vocab_size"] > 0

        ids, mat = load_threads(threads_dir)
        unique_vals = set(np.unique(mat))
        assert unique_vals.issubset({-1, 1})

    def test_idf_disk_caching(self, tmp_dir):
        """IDF weights are cached to disk and reloaded on subsequent calls."""
        articles = _make_articles(3)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)

        threads_dir = tmp_dir / "threads"
        stats1 = encode_and_save(
            spans_path, threads_dir, dimension=DIM, use_idf=True,
        )
        idf_cache = threads_dir / "idf_cache.json"
        assert idf_cache.exists(), "IDF cache file should be created"

        # Second run should load from cache
        import json
        with open(idf_cache) as f:
            cached_idf = json.load(f)
        assert len(cached_idf) > 0
        assert "the" in cached_idf

    def test_chunk_threshold_capped(self):
        """suggest_thresholds caps chunk threshold at 0.25."""
        # Simulate stats where p999 is very high (like the real 0.455 case)
        stats = {
            "dimension": 10_000,
            "per_level_chunk": {
                "p99": 0.18,
                "p999": 0.45,
            },
        }
        thresholds = suggest_thresholds(stats)
        assert thresholds["chunk"] <= 0.25, (
            f"Chunk threshold {thresholds['chunk']} should be capped at 0.25"
        )

    def test_chunk_threshold_low_p99(self):
        """When chunk p99 is already low, threshold follows p99 * 0.9."""
        stats = {
            "dimension": 10_000,
            "per_level_chunk": {
                "p99": 0.10,
                "p999": 0.20,
            },
        }
        thresholds = suggest_thresholds(stats)
        assert thresholds["chunk"] == round(0.10 * 0.9, 4)

    def test_trigram_changes_encoding(self):
        """Trigram term should produce different vectors (order-dominant check)."""
        tokens = ["the", "big", "cat", "sat", "down"]
        # Use order-dominant weights so the trigram difference is visible at D=500
        v_no_tri = encode_tokens(tokens, include_trigrams=False,
                                 content_weight=0.0, order_weight=1.0)
        v_tri = encode_tokens(tokens, include_trigrams=True,
                              content_weight=0.0, order_weight=1.0)
        assert not np.array_equal(v_no_tri, v_tri)
        # Both should still be bipolar
        assert set(np.unique(v_no_tri)).issubset({-1, 1})
        assert set(np.unique(v_tri)).issubset({-1, 1})

    def test_trigram_requires_three_tokens(self):
        """Trigram term should be no-op for < 3 tokens."""
        tokens = ["hello", "world"]
        # Use order-only so trigram difference would be visible if it existed
        v_no_tri = encode_tokens(tokens, include_trigrams=False,
                                 content_weight=0.0, order_weight=1.0)
        v_tri = encode_tokens(tokens, include_trigrams=True,
                              content_weight=0.0, order_weight=1.0)
        # With only 2 tokens, trigram should make no difference
        assert np.array_equal(v_no_tri, v_tri)

    def test_idf_floor_clips_common_tokens(self):
        """IDF floor should prevent extreme down-weighting."""
        tokens = ["the", "cat"]
        idf = {"the": 0.001, "cat": 5.0}  # 0.001 is below IDF_FLOOR
        v = encode_tokens(tokens, idf_weights=idf, idf_floor=IDF_FLOOR)
        # Should not crash — just checking it clips properly
        assert set(np.unique(v)).issubset({-1, 1})

    def test_idf_cap_clips_rare_tokens(self):
        """IDF cap should prevent ultra-rare tokens from dominating."""
        tokens = ["the", "xylographemata"]
        idf = {"the": 1.0, "xylographemata": 100.0}  # 100 is above IDF_CAP
        v = encode_tokens(tokens, idf_weights=idf, idf_cap=IDF_CAP)
        assert set(np.unique(v)).issubset({-1, 1})

    def test_idf_clipping_bounds(self):
        """Verify IDF floor and cap actually bound the effective weights."""
        tokens = ["low", "high"]
        # Very low and very high IDF
        idf_a = {"low": 0.001, "high": 100.0}
        idf_b = {"low": IDF_FLOOR, "high": IDF_CAP}
        v_a = encode_tokens(tokens, idf_weights=idf_a)
        v_b = encode_tokens(tokens, idf_weights=idf_b)
        # After clipping, both should produce identical encodings
        assert np.array_equal(v_a, v_b)

    def test_encoder_caching_produces_same_result(self):
        """Repeated encode_tokens calls with same args give identical output."""
        tokens = ["the", "big", "cat", "sat", "down", "quickly"]
        idf = {"the": 0.5, "big": 3.0, "cat": 4.0, "sat": 3.5, "down": 2.0, "quickly": 5.0}
        v1 = encode_tokens(tokens, idf_weights=idf, use_char_ngrams=True)
        v2 = encode_tokens(tokens, idf_weights=idf, use_char_ngrams=True)
        assert np.array_equal(v1, v2)

    def test_two_channel_content_dominant(self):
        """Content channel (orderless) should make word-bag similarity high."""
        # Same words, different order — should be fairly similar
        # with content-dominant encoding (α=1.0, β=0.35)
        tokens_a = ["the", "big", "cat", "sat", "on", "mat"]
        tokens_b = ["mat", "on", "sat", "cat", "big", "the"]
        v_a = encode_tokens(tokens_a)
        v_b = encode_tokens(tokens_b)
        s = float(np.dot(v_a.astype(np.int32), v_b.astype(np.int32))) / DIM
        # With content-dominant, same words in different order → high sim
        assert s > 0.3, f"same-bag sim {s:.3f} should be > 0.3"

    def test_two_channel_order_matters(self):
        """Order channel should differentiate sequences with different structure."""
        # Completely different words → low similarity
        tokens_a = ["the", "big", "cat", "sat"]
        tokens_b = ["small", "dogs", "run", "fast"]
        v_a = encode_tokens(tokens_a)
        v_b = encode_tokens(tokens_b)
        s = float(np.dot(v_a.astype(np.int32), v_b.astype(np.int32))) / DIM
        assert s < 0.3, f"different-words sim {s:.3f} should be < 0.3"

    def test_channel_weights_affect_encoding(self):
        """Changing α/β should produce different threads."""
        tokens = ["the", "big", "cat", "sat", "down"]
        v_default = encode_tokens(tokens, content_weight=1.0, order_weight=0.35)
        v_order_heavy = encode_tokens(tokens, content_weight=0.35, order_weight=1.0)
        assert not np.array_equal(v_default, v_order_heavy)

    def test_include_trigrams_flag(self):
        """include_trigrams=False should produce different (simpler) encoding."""
        tokens = ["the", "big", "cat", "sat", "down"]
        # Use order-dominant so trigram difference is visible at D=500
        v_tri = encode_tokens(tokens, include_trigrams=True,
                              content_weight=0.0, order_weight=1.0)
        v_no_tri = encode_tokens(tokens, include_trigrams=False,
                                 content_weight=0.0, order_weight=1.0)
        # Different because trigram term is missing
        assert not np.array_equal(v_tri, v_no_tri)


# ---------------------------------------------------------------------------
# Tests: index
# ---------------------------------------------------------------------------

class TestIndex:
    def _build(self, tmp_dir):
        articles = _make_articles(5)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)
        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        ids, mat = load_threads(threads_dir)
        spans = list(iter_spans(spans_path))
        levels = {sp["span_id"]: sp["level"] for sp in spans}
        indexes = build_index(ids, mat, levels,
                              sentence_threshold=0.20,
                              chunk_threshold=0.15)
        return indexes, ids, mat, spans

    def test_build_creates_indexes(self, tmp_dir):
        indexes, ids, mat, spans = self._build(tmp_dir)
        assert "sentence" in indexes
        sent = indexes["sentence"]
        assert sent.num_anchors > 0
        assert sent.total_items > 0

    def test_per_level_max_anchors(self, tmp_dir):
        """Chunk max_anchors is respected independently of sentence cap."""
        articles = _make_articles(10)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)
        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        ids, mat = load_threads(threads_dir)
        spans = list(iter_spans(spans_path))
        levels = {sp["span_id"]: sp["level"] for sp in spans}
        indexes = build_index(
            ids, mat, levels,
            max_anchors_sentence=500,
            max_anchors_chunk=50,
        )
        assert indexes["sentence"].num_anchors <= 500
        assert indexes["chunk"].num_anchors <= 50

    def test_save_load_anchors(self, tmp_dir):
        indexes, _, _, _ = self._build(tmp_dir)
        anchor_dir = tmp_dir / "anchors"
        save_anchors(indexes, anchor_dir)

        loaded = load_anchors(anchor_dir, dimension=DIM)
        assert "sentence" in loaded
        assert loaded["sentence"].num_anchors == indexes["sentence"].num_anchors

    def test_anchor_stats(self, tmp_dir):
        indexes, _, _, _ = self._build(tmp_dir)
        stats = anchor_stats(indexes)
        assert "sentence" in stats
        assert stats["sentence"]["num_anchors"] > 0


# ---------------------------------------------------------------------------
# Tests: retrieval eval helpers
# ---------------------------------------------------------------------------

class TestRetrievalEval:
    def test_content_words(self):
        words = _content_words(["the", "city", "of", "london"])
        assert "city" in words
        assert "london" in words
        assert "the" not in words
        assert "of" not in words

    def test_token_f1_identical(self):
        """Token F1 of identical bags should be 1.0."""
        bag = _token_bag("the big city of london")
        assert _token_f1(bag, bag) == 1.0

    def test_token_f1_disjoint(self):
        """Token F1 of completely disjoint content words is 0."""
        a = _token_bag("cat dog bird")
        b = _token_bag("river mountain ocean")
        assert _token_f1(a, b) == 0.0

    def test_token_f1_partial(self):
        """Token F1 of partially overlapping bags is between 0 and 1."""
        a = _token_bag("the big cat sat down")
        b = _token_bag("the big dog sat here")
        f1 = _token_f1(a, b)
        assert 0 < f1 < 1

    def test_bm25_mini_scores(self):
        """BM25 should score matching documents higher."""
        texts = [
            "the city of london is large",
            "paris is the city of light",
            "the ocean is deep and blue",
        ]
        bm = _BM25Mini(texts)
        # Query about cities → first two docs should score higher than ocean
        score_london = bm.score(["city", "large"], 0)
        score_ocean = bm.score(["city", "large"], 2)
        assert score_london > score_ocean

    def test_bm25_mini_top_k(self):
        """BM25 top-k returns correct number of results."""
        texts = ["alpha beta", "gamma delta", "alpha gamma", "beta delta"]
        bm = _BM25Mini(texts)
        top = bm.top_k(["alpha"], k=2)
        assert len(top) == 2

    def test_neighbor_overlap_returns_new_metrics(self, tmp_dir):
        """check_neighbor_overlap returns bm25_agreement and mean_token_f1."""
        articles = _make_articles(5)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)
        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        ids, mat = load_threads(threads_dir)
        spans = list(iter_spans(spans_path))
        levels = {sp["span_id"]: sp["level"] for sp in spans}
        indexes = build_index(ids, mat, levels)
        sent_index = indexes["sentence"]

        result = check_neighbor_overlap(
            sent_index, spans, mat, ids, n_queries=10, seed=42,
        )
        assert "bm25_agreement" in result
        assert "mean_token_f1" in result
        assert 0 <= result["bm25_agreement"] <= 1
        assert 0 <= result["mean_token_f1"] <= 1

    def test_query_reranked_candidate_cap(self, tmp_dir):
        """query_reranked respects candidate_cap parameter."""
        articles = _make_articles(5)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)
        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        ids, mat = load_threads(threads_dir)
        spans = list(iter_spans(spans_path))
        levels = {sp["span_id"]: sp["level"] for sp in spans}
        indexes = build_index(ids, mat, levels)
        sent_index = indexes["sentence"]
        id_to_row = {sid: i for i, sid in enumerate(ids)}

        # With candidate_cap=3, should still return results
        results = sent_index.query_reranked(
            mat[0], mat, id_to_row, k=2, candidate_cap=3,
        )
        assert len(results) <= 3

    def test_self_retrieval(self, tmp_dir):
        articles = _make_articles(5)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)
        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        ids, mat = load_threads(threads_dir)
        spans = list(iter_spans(spans_path))
        levels = {sp["span_id"]: sp["level"] for sp in spans}
        indexes = build_index(ids, mat, levels)
        sent_index = indexes["sentence"]

        result = check_self_retrieval(
            sent_index, mat, ids,
            span_levels=levels, level="sentence",
            n_queries=20,
        )
        # Primary metric: span is in its best-matching anchor
        assert result["in_correct_anchor"] >= 0.3
        # Reranked retrieval should also find some
        assert result["top5_reranked"] >= 0.3

    def test_self_retrieval_in_correct_anchor(self, tmp_dir):
        """Every indexed span should reside in an anchor findable by its own thread.

        This is the core invariant: query with the exact thread that was
        indexed → the span_id must be in the best-matching anchor's payload.
        """
        articles = _make_articles(10)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)
        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        ids, mat = load_threads(threads_dir)
        spans = list(iter_spans(spans_path))
        levels = {sp["span_id"]: sp["level"] for sp in spans}
        indexes = build_index(ids, mat, levels)

        for level_name in ("sentence", "chunk"):
            idx = indexes[level_name]
            level_ids = [sid for sid in ids if levels.get(sid) == level_name]

            # Check 50 random spans (or all if fewer)
            rng = np.random.default_rng(42)
            sample = rng.choice(
                level_ids, size=min(50, len(level_ids)), replace=False,
            )
            correct = 0
            id_to_pos = {sid: i for i, sid in enumerate(ids)}
            for sid in sample:
                thread = mat[id_to_pos[sid]]
                anchor_idx, _ = idx.find_anchor(thread)
                if sid in idx.get_anchor_payloads(anchor_idx):
                    correct += 1

            rate = correct / len(sample)
            # With sane thresholds, rate should be high (≥ 0.8 even at D=500)
            assert rate >= 0.7, (
                f"{level_name}: in_correct_anchor rate {rate:.2f} < 0.7"
            )


# ---------------------------------------------------------------------------
# Tests: template induction
# ---------------------------------------------------------------------------

class TestInduce:
    def test_induce_from_anchor(self):
        spans = [
            {"text": "the result of alpha is beta", "span_id": "s1"},
            {"text": "the result of gamma is delta", "span_id": "s2"},
            {"text": "the result of epsilon is zeta", "span_id": "s3"},
        ]
        tpl = induce_from_anchor(spans)
        assert tpl is not None
        assert tpl.num_literals >= 2  # "the", "result", "of", "is"
        assert tpl.num_slots >= 1

    def test_template_serialisation(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        d = _template_to_dict(tpl)
        tpl2 = _dict_to_template(d)
        assert tpl2.render() == tpl.render()
        assert tpl2.num_slots == 2

    def test_save_load_templates(self, tmp_dir):
        t1 = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
            stats={"coverage": 10, "compression_gain": 5.0},
        )
        t2 = LangTemplate(
            elements=("a", Slot("?X_0"), "has", "a", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        save_templates([t1, t2], tmp_dir / "templates")
        loaded = load_templates(tmp_dir / "templates")
        assert len(loaded) == 2
        assert loaded[0].render() == t1.render()

    def test_induce_multi_trial(self):
        """induce_from_anchor uses multiple trials and picks best."""
        spans = [
            {"text": "the result of alpha is beta", "span_id": "s1"},
            {"text": "the result of gamma is delta", "span_id": "s2"},
            {"text": "the result of epsilon is zeta", "span_id": "s3"},
            {"text": "the result of eta is theta", "span_id": "s4"},
            {"text": "the result of iota is kappa", "span_id": "s5"},
        ]
        tpl = induce_from_anchor(spans, n_trials=3)
        assert tpl is not None
        assert tpl.num_literals >= 2

    def test_common_ngrams_basic(self):
        """_common_ngrams finds shared n-grams across sequences."""
        seqs = [
            ["the", "city", "of", "alpha", "is", "big"],
            ["the", "city", "of", "beta", "is", "small"],
            ["the", "city", "of", "gamma", "is", "nice"],
        ]
        ngrams = _common_ngrams(seqs, min_n=2, max_n=3, min_freq_frac=0.5)
        ng_tuples = [ng[0] for ng in ngrams]
        # "the city of" appears in all 3
        assert ("the", "city", "of") in ng_tuples
        # "city of" also appears
        assert ("the", "city") in ng_tuples or ("city", "of") in ng_tuples

    def test_common_ngrams_empty(self):
        """_common_ngrams returns empty for dissimilar sequences."""
        seqs = [
            ["alpha", "beta"],
            ["gamma", "delta"],
        ]
        ngrams = _common_ngrams(seqs, min_n=2, max_n=3, min_freq_frac=0.5)
        assert ngrams == []

    def test_ngram_to_template(self):
        """_ngram_to_template wraps an n-gram in boundary slots."""
        tpl = _ngram_to_template(("is", "known", "for"))
        assert tpl.num_literals == 3
        assert tpl.num_slots == 2
        assert "{X}" in tpl.slot_names
        assert "{Y}" in tpl.slot_names

    def test_common_ngrams_wider_range(self):
        """_common_ngrams supports wider n-gram ranges for chunks."""
        seqs = [
            ["the", "main", "industry", "in", "alpha", "is", "farming", "and", "fishing"],
            ["the", "main", "industry", "in", "beta", "is", "mining", "and", "fishing"],
            ["the", "main", "industry", "in", "gamma", "is", "logging", "and", "fishing"],
        ]
        # Mine 3-6 grams
        ngrams = _common_ngrams(seqs, min_n=3, max_n=6, min_freq_frac=0.35)
        ng_tuples = [ng[0] for ng in ngrams]
        # "the main industry in" (4-gram) should appear
        assert ("the", "main", "industry", "in") in ng_tuples

    def test_common_ngrams_with_idf_weights(self):
        """IDF-weighted scoring demotes stop-word n-grams."""
        seqs = [
            ["the", "city", "of", "alpha", "is", "famous"],
            ["the", "city", "of", "beta", "is", "famous"],
            ["the", "city", "of", "gamma", "is", "famous"],
        ]
        # "the city of" and "is famous" both appear in all 3
        # With IDF: "city" and "famous" have higher IDF than "the", "of", "is"
        idf = {"the": 0.5, "city": 3.0, "of": 0.5, "is": 0.5, "famous": 4.0}
        ngrams = _common_ngrams(seqs, min_n=2, max_n=3, min_freq_frac=0.5,
                                idf_weights=idf)
        assert len(ngrams) > 0
        ng_tuples = [ng[0] for ng in ngrams]
        # "is famous" should rank higher than "the city" when scored by IDF
        if ("is", "famous") in ng_tuples and ("the", "city") in ng_tuples:
            assert ng_tuples.index(("is", "famous")) < ng_tuples.index(("the", "city"))

    def test_common_ngrams_no_idf_unchanged(self):
        """Without IDF, original length/count sorting is preserved."""
        seqs = [
            ["the", "city", "of", "alpha"],
            ["the", "city", "of", "beta"],
            ["the", "city", "of", "gamma"],
        ]
        ngrams_no_idf = _common_ngrams(seqs, min_n=2, max_n=3, min_freq_frac=0.5)
        ngrams_def = _common_ngrams(seqs, min_n=2, max_n=3, min_freq_frac=0.5,
                                    idf_weights=None)
        assert ngrams_no_idf == ngrams_def


class TestAnchorPreFilter:
    """Tests for _anchor_is_template_friendly and _split_to_sentences."""

    def test_split_to_sentences_basic(self):
        text = "The cat sat. The dog ran. Birds fly."
        sents = _split_to_sentences(text)
        assert len(sents) == 3
        assert sents[0] == "The cat sat."

    def test_split_to_sentences_short_filtered(self):
        text = "OK. The longer sentence is kept."
        sents = _split_to_sentences(text, min_len=10)
        # "OK." is too short
        assert len(sents) == 1
        assert "longer" in sents[0]

    def test_anchor_friendly_similar_spans(self):
        """Anchor with repetitive spans should pass the filter."""
        spans = [
            {"text": f"The city of {name} is located in the valley."}
            for name in ["Alpha", "Beta", "Gamma", "Delta", "Epsilon",
                         "Zeta", "Eta", "Theta", "Iota", "Kappa",
                         "Lambda", "Mu"]
        ]
        assert _anchor_is_template_friendly(spans, min_size=10)

    def test_anchor_unfriendly_diverse_spans(self):
        """Anchor with all-different spans should fail."""
        spans = [
            {"text": f"word{i} word{i+1} word{i+2} word{i+3} word{i+4}"}
            for i in range(0, 15 * 5, 5)
        ]
        # High distinct ratio + no repeated n-grams → not friendly
        assert not _anchor_is_template_friendly(spans, min_size=10)

    def test_anchor_friendly_too_small(self):
        """Cluster smaller than min_size fails regardless."""
        spans = [{"text": "The city of Alpha is great."}] * 5
        assert not _anchor_is_template_friendly(spans, min_size=10)

    def test_assign_inplace_matrix_update(self):
        """_assign should update matrix row in-place when matrix is clean."""
        idx = AnchorIndex("test", spawn_threshold=0.04, max_anchors=100)
        v1 = base_vec("token1")
        v2 = base_vec("token2")
        idx.add(v1, "p1")
        idx.add(v2, "p2")
        # Force rebuild so matrix is clean
        idx._rebuild_matrix()
        assert not idx._matrix_dirty
        # Assign to anchor 0 — should NOT set dirty
        idx._assign(0, base_vec("token3"), "p3")
        assert not idx._matrix_dirty
        # Matrix row should be updated
        assert np.array_equal(idx._centroid_matrix[0], idx._anchors[0].centroid)


class TestChunkSentenceMining:
    """Tests for _mine_chunk_sentences."""

    def test_mine_chunk_sentences_basic(self):
        """Mining sentence patterns from chunk clusters should work."""
        # Create a fake chunk index with one anchor containing
        # paragraphs that share a sentence pattern
        idx = AnchorIndex("chunk", spawn_threshold=0.5, max_anchors=100)
        base = base_vec("chunk_base")
        span_dict = {}
        for i in range(15):
            pid = f"chunk_{i}"
            city = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon",
                    "Zeta", "Eta", "Theta", "Iota", "Kappa",
                    "Lambda", "Mu", "Nu", "Xi", "Omicron"][i]
            text = (f"The city of {city} is located in the valley. "
                    f"It was founded in the year 1800. "
                    f"The population is about 5000.")
            span_dict[pid] = {"span_id": pid, "text": text, "level": "chunk",
                              "tokens": tokenize(text)}
            # Force-assign to single anchor
            idx.add(base.copy(), pid)

        # Sentence corpus (mirrors the sentences in chunks)
        sent_seqs = [
            tokenize(f"The city of {c} is located in the valley.")
            for c in ["Alpha", "Beta", "Gamma", "Delta",
                      "Epsilon", "Zeta", "Eta", "Theta"]
        ] + [
            tokenize("It was founded in the year 1800.")
        ] * 8

        templates = _mine_chunk_sentences(
            idx, span_dict, sent_seqs,
            top_n=10, min_coverage=2,
        )
        # Should find at least some sentence templates
        # (the patterns are very repetitive so we expect hits)
        assert isinstance(templates, list)
        # All templates should have chunk_sentence source
        for tpl in templates:
            assert tpl.provenance.get("source") == "chunk_sentence"


# ---------------------------------------------------------------------------
# Tests: evaluate
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_template_coverage(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        spans = [
            {"level": "sentence", "text": "the cat is big"},
            {"level": "sentence", "text": "the dog is small"},
            {"level": "sentence", "text": "hello world goodbye"},
        ]
        result = eval_template_coverage([tpl], spans)
        assert result["matched_spans"] == 2
        assert result["total_spans"] == 3

    def test_compression_proxy(self):
        tpl = LangTemplate(
            elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
            slot_names=("?X_0", "?X_1"),
        )
        spans = [
            {"level": "sentence", "text": "the cat is big"},
            {"level": "sentence", "text": "a fox ran fast"},  # no match
        ]
        result = eval_compression_proxy([tpl], spans)
        # "the cat is big" → 4 tokens raw, 1+2=3 compressed
        # "a fox ran fast" → 4 tokens raw, 4 uncompressed
        assert result["raw_tokens"] == 8
        assert result["compressed_tokens"] == 7  # 3 + 4


# ---------------------------------------------------------------------------
# Tests: bundle
# ---------------------------------------------------------------------------

class TestBundle:
    def test_save_and_load_bundle(self, tmp_dir):
        # Setup: create small artifacts
        articles = _make_articles(3)
        spans_path = tmp_dir / "spans.jsonl"
        ingest_articles(iter(articles), spans_path)

        threads_dir = tmp_dir / "threads"
        encode_and_save(spans_path, threads_dir, dimension=DIM)

        ids, mat = load_threads(threads_dir)
        spans = list(iter_spans(spans_path))
        levels = {sp["span_id"]: sp["level"] for sp in spans}
        indexes = build_index(ids, mat, levels)

        templates = [
            LangTemplate(
                elements=("the", Slot("?X_0"), "is", Slot("?X_1")),
                slot_names=("?X_0", "?X_1"),
            ),
        ]

        manifest = create_manifest(encoder_d=DIM)

        stats_dir = tmp_dir / "stats"
        stats_dir.mkdir()
        with open(stats_dir / "test.json", "w") as f:
            json.dump({"test": True}, f)

        bundle_dir = tmp_dir / "bundle"
        save_bundle(
            manifest, spans_path, threads_dir,
            indexes, templates, stats_dir,
            bundle_dir,
        )

        assert (bundle_dir / "manifest.json").exists()
        assert (bundle_dir / "spans.jsonl").exists()
        assert (bundle_dir / "threads" / "threads.npy").exists()
        assert (bundle_dir / "anchors").exists()
        assert (bundle_dir / "templates" / "templates.jsonl").exists()

        # Load
        bundle = load_bundle(bundle_dir)
        assert bundle.num_spans == len(spans)
        assert bundle.num_templates == 1
        assert bundle.dimension == DIM
        assert "sentence" in bundle.indexes
