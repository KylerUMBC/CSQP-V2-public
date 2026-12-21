"""
test_hdc.py
-----------
Tests for csqp.hdc — vectors, encoding, anchors, lattice.
"""
import pytest
import numpy as np
from csqp_v2.hdc.vectors import (
    base_vec, bind, bundle, bundle_weighted, permute,
    sim, hamming_dist, normalize, set_dimension, get_dimension,
    clear_cache, random_hv,
)
from csqp_v2.hdc.encode import (
    encode_tokens, encode_text, encode_span,
    clear_thread_cache, ENCODER_VERSION,
)
from csqp_v2.hdc.anchors import AnchorIndex
from csqp_v2.hdc.lattice import AnchorLattice
from csqp_v2.lang.corpus import Corpus, Span


# ---------------------------------------------------------------------------
# Fixture: use small D for fast tests
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def small_d():
    """Use D=2000 for faster tests, restore after."""
    old = get_dimension()
    set_dimension(2000)
    clear_cache()
    clear_thread_cache()
    yield
    set_dimension(old)
    clear_cache()
    clear_thread_cache()


# ===========================================================================
# 5.2 Vectors
# ===========================================================================

class TestBaseVec:
    def test_shape(self):
        v = base_vec("hello")
        assert v.shape == (2000,)

    def test_bipolar(self):
        v = base_vec("test")
        assert set(np.unique(v)).issubset({-1, 1})

    def test_deterministic(self):
        v1 = base_vec("key")
        v2 = base_vec("key")
        assert np.array_equal(v1, v2)

    def test_different_keys(self):
        v1 = base_vec("alpha")
        v2 = base_vec("beta")
        # Should be approximately orthogonal (sim ≈ 0)
        s = sim(v1, v2)
        assert abs(s) < 0.15


class TestBind:
    def test_self_inverse(self):
        a = base_vec("a")
        bound = bind(a, a)
        # a ⊗ a should be all +1
        assert np.all(bound == 1)

    def test_dissimilar(self):
        a = base_vec("x")
        b = base_vec("y")
        c = bind(a, b)
        assert abs(sim(c, a)) < 0.15
        assert abs(sim(c, b)) < 0.15

    def test_recoverable(self):
        a = base_vec("x")
        b = base_vec("y")
        c = bind(a, b)
        recovered = bind(c, b)  # should be similar to a
        assert sim(recovered, a) > 0.99


class TestBundle:
    def test_similar_to_inputs(self):
        vecs = [base_vec(f"v{i}") for i in range(5)]
        b = bundle(vecs)
        for v in vecs:
            assert sim(b, v) > 0.0  # should be positive

    def test_single(self):
        v = base_vec("single")
        b = bundle([v])
        assert np.array_equal(b, v)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            bundle([])


class TestBundleWeighted:
    def test_weighted(self):
        a = base_vec("a")
        b = base_vec("b")
        # Heavily weight a
        result = bundle_weighted([a, b], [10.0, 1.0])
        assert sim(result, a) > sim(result, b)


class TestPermute:
    def test_shift(self):
        v = base_vec("p")
        p = permute(v, 1)
        assert not np.array_equal(v, p)
        # Unshift should recover
        unshifted = permute(p, -1)
        assert np.array_equal(v, unshifted)


class TestSim:
    def test_self_similarity(self):
        v = base_vec("self")
        assert sim(v, v) == pytest.approx(1.0)

    def test_opposite(self):
        v = base_vec("pos")
        neg = (-v).astype(np.int8)
        assert sim(v, neg) == pytest.approx(-1.0)


# ===========================================================================
# 5.3 Encoding
# ===========================================================================

class TestEncodeTokens:
    def test_basic(self):
        v = encode_tokens(["hello", "world"])
        assert v.shape == (2000,)
        assert set(np.unique(v)).issubset({-1, 1})

    def test_deterministic(self):
        v1 = encode_tokens(["the", "cat", "sat"])
        v2 = encode_tokens(["the", "cat", "sat"])
        assert np.array_equal(v1, v2)

    def test_different_sequences(self):
        v1 = encode_tokens(["the", "cat", "sat"])
        v2 = encode_tokens(["a", "dog", "ran"])
        s = sim(v1, v2)
        assert s < 0.5  # different content

    def test_similar_sequences(self):
        v1 = encode_tokens(["the", "cat", "sat", "on", "the", "mat"])
        v2 = encode_tokens(["the", "cat", "sat", "on", "a", "mat"])
        s = sim(v1, v2)
        assert s > 0.2  # similar content

    def test_empty(self):
        v = encode_tokens([])
        assert v.shape == (2000,)


class TestEncodeText:
    def test_basic(self):
        v = encode_text("hello world")
        assert v.shape == (2000,)

    def test_caching(self):
        v1 = encode_text("test string")
        v2 = encode_text("test string")
        assert np.array_equal(v1, v2)


# ===========================================================================
# 5.4 Anchors
# ===========================================================================

class TestAnchorIndex:
    def test_create(self):
        idx = AnchorIndex("test")
        assert idx.num_anchors == 0
        assert idx.total_items == 0

    def test_add_spawns(self):
        idx = AnchorIndex("test", spawn_threshold=0.5)
        v = base_vec("item1")
        idx.add(v, "id1")
        assert idx.num_anchors == 1
        assert idx.total_items == 1

    def test_add_assigns(self):
        idx = AnchorIndex("test", spawn_threshold=0.0)
        v1 = base_vec("item1")
        v2 = base_vec("item1")  # same key → same vector → will assign
        idx.add(v1, "id1")
        idx.add(v2, "id2")
        assert idx.num_anchors == 1
        assert idx.total_items == 2

    def test_query_basic(self):
        idx = AnchorIndex("test", spawn_threshold=0.5)
        v = base_vec("target")
        idx.add(v, "target_id")
        results = idx.query(v, k=1)
        assert "target_id" in results

    def test_query_empty(self):
        idx = AnchorIndex("test")
        v = base_vec("q")
        results = idx.query(v, k=5)
        assert results == []

    def test_query_with_scores(self):
        idx = AnchorIndex("test", spawn_threshold=0.5)
        v = base_vec("x")
        idx.add(v, "x_id")
        scored = idx.query_with_scores(v, k=1)
        assert len(scored) == 1
        assert scored[0][0] == "x_id"
        assert scored[0][1] > 0.9

    def test_merge(self):
        idx = AnchorIndex("test", spawn_threshold=0.99)
        # Force two anchors
        idx.add(base_vec("a"), "id_a")
        idx.add(base_vec("b"), "id_b")
        assert idx.num_anchors == 2
        idx.merge_closest_pair()
        assert idx.num_anchors == 1


# ===========================================================================
# 5.5 Lattice
# ===========================================================================

class TestAnchorLattice:
    def _make_corpus(self):
        corpus = Corpus(window_size=10, window_overlap=2)
        corpus.ingest(
            "The cat sat on the mat. The dog ran in the park. "
            "Birds fly in the sky. Fish swim in the sea."
        )
        return corpus

    def test_add_corpus(self):
        corpus = self._make_corpus()
        lattice = AnchorLattice(spawn_threshold=0.1)
        total = lattice.add_corpus(corpus)
        assert total > 0
        stats = lattice.stats()
        assert stats["sentence"]["items"] > 0

    def test_retrieve(self):
        corpus = self._make_corpus()
        lattice = AnchorLattice(spawn_threshold=0.1)
        lattice.add_corpus(corpus)
        results = lattice.retrieve("cat on mat", level="sentence", k=3)
        assert len(results) > 0
        assert all(isinstance(r, Span) for r in results)

    def test_retrieve_multi_level(self):
        corpus = self._make_corpus()
        lattice = AnchorLattice(spawn_threshold=0.1)
        lattice.add_corpus(corpus)
        multi = lattice.retrieve_multi_level("cat", k_per_level=2)
        assert "sentence" in multi
        assert "paragraph" in multi

    def test_refine(self):
        corpus = self._make_corpus()
        lattice = AnchorLattice(spawn_threshold=0.1)
        lattice.add_corpus(corpus)
        results = lattice.refine(
            "cat sat",
            coarse_level="window",
            fine_level="sentence",
            coarse_k=2,
            fine_k=3,
        )
        assert isinstance(results, list)


# ===========================================================================
# _topk_indices helper
# ===========================================================================

class TestTopkIndices:
    """Regression guard: _topk_indices must return the k highest scores."""

    def test_basic_topk(self):
        from csqp_v2.hdc.anchors import _topk_indices
        scores = np.array([0.1, 0.9, 0.5, 0.3, 0.8, 0.2])
        idx = _topk_indices(scores, 3)
        # Highest three: 0.9 (idx 1), 0.8 (idx 4), 0.5 (idx 2)
        assert list(idx) == [1, 4, 2]

    def test_k_equals_n(self):
        from csqp_v2.hdc.anchors import _topk_indices
        scores = np.array([0.3, 0.1, 0.2])
        idx = _topk_indices(scores, 3)
        assert list(idx) == [0, 2, 1]

    def test_k_greater_than_n(self):
        from csqp_v2.hdc.anchors import _topk_indices
        scores = np.array([0.5, 0.1])
        idx = _topk_indices(scores, 10)
        assert list(idx) == [0, 1]

    def test_ties(self):
        from csqp_v2.hdc.anchors import _topk_indices
        scores = np.array([0.5, 0.5, 0.5, 0.1])
        idx = _topk_indices(scores, 2)
        # Any two of the 0.5-scored items is acceptable
        assert len(idx) == 2
        assert all(scores[i] == 0.5 for i in idx)

    def test_negative_scores(self):
        from csqp_v2.hdc.anchors import _topk_indices
        scores = np.array([-0.9, -0.1, -0.5])
        idx = _topk_indices(scores, 2)
        # -0.1 > -0.5 > -0.9
        assert list(idx) == [1, 2]

    def test_large_random_agrees_with_argsort(self):
        """Fuzz: _topk_indices must match argsort on random data."""
        from csqp_v2.hdc.anchors import _topk_indices
        rng = np.random.default_rng(12345)
        scores = rng.standard_normal(5000)
        for k in (1, 5, 50, 500, 5000):
            expected = np.argsort(-scores)[:k]
            got = _topk_indices(scores, k)
            assert np.array_equal(got, expected), (
                f"k={k}: got {got[:5]}... vs expected {expected[:5]}..."
            )


class TestQueryRerankedTopk:
    """End-to-end: query_reranked returns the correct top-k payloads."""

    def test_returns_highest_similarity_payloads(self):
        D = 2000
        N = 20
        rng = np.random.default_rng(99)

        # Build a known-order set of threads: thread[0] = query,
        # threads[1..N-1] = query + increasing noise.
        query = (rng.integers(0, 2, size=D) * 2 - 1).astype(np.int8)
        threads = np.empty((N, D), dtype=np.int8)
        threads[0] = query
        for i in range(1, N):
            flip_mask = rng.random(D) < (i * 0.02)  # more noise further away
            t = query.copy()
            t[flip_mask] *= -1
            threads[i] = t

        # True cosine order: 0, 1, 2, ... (lower index = higher sim)
        span_ids = [f"s{i}" for i in range(N)]
        id_to_row = {sid: i for i, sid in enumerate(span_ids)}

        idx = AnchorIndex("test", spawn_threshold=0.0, max_anchors=1)
        for sid in span_ids:
            idx.add(threads[id_to_row[sid]], sid)

        results = idx.query_reranked(
            query, threads, id_to_row, k=5, n_anchors=64,
        )
        result_ids = [pid for pid, _ in results]

        # The query itself (s0) and the 4 closest neighbours must be top-5
        assert result_ids[0] == "s0"
        assert set(result_ids) == {"s0", "s1", "s2", "s3", "s4"}
        # Scores must be descending
        result_scores = [sc for _, sc in results]
        assert result_scores == sorted(result_scores, reverse=True)
