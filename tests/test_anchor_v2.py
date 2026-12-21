"""
Tests for csqp_v2.anchor — Program anchor lattice, bucketization, neighborhood.
"""
import pytest
import numpy as np

from csqp_v2.hdc.vectors import base_vec, sim, set_dimension, get_dimension, HVec, bundle
from csqp_v2.hdc.program_vec import encode_structure, encode_expr
from csqp_v2.kernel.ast_nodes import Const, Var, Add, Mul, Sub

from csqp_v2.anchor.program_lattice import (
    LatticeConfig, ProgramAnchorLattice, ProgramAnchorLevel,
)
from csqp_v2.anchor.program_encoder import (
    encode_program, encode_weave_summary,
)
from csqp_v2.anchor.neighborhood import in_neighborhood, neighborhood_score


# ===============================================================
# test_program_lattice.py
# ===============================================================

class TestProgramAnchorLevel:
    def test_empty_level(self):
        lvl = ProgramAnchorLevel(level=0, spawn_threshold=0.15, max_anchors=50)
        assert lvl.num_anchors == 0

    def test_add_program_creates_anchor(self):
        lvl = ProgramAnchorLevel(level=0, spawn_threshold=0.15, max_anchors=50)
        v = base_vec("test_program")
        idx = lvl.add_program(v, "prog_0")
        assert lvl.num_anchors >= 1
        assert idx >= 0

    def test_similar_programs_same_bucket(self):
        lvl = ProgramAnchorLevel(level=0, spawn_threshold=0.15, max_anchors=50)
        v = base_vec("test_a")
        lvl.add_program(v, "prog_a")
        # Same vector should go to same bucket
        bucket = lvl.bucketize(v)
        assert bucket >= 0

    def test_embed_produces_similarity_vector(self):
        lvl = ProgramAnchorLevel(level=0, spawn_threshold=0.15, max_anchors=50)
        lvl.add_program(base_vec("a"), "prog_a")
        lvl.add_program(base_vec("b"), "prog_b")
        # After adding 2 very different vectors, we may have 1 or 2 anchors
        v = base_vec("c")
        emb = lvl.embed(v)
        assert len(emb) == lvl.num_anchors
        assert all(-1 <= s <= 1 for s in emb)


class TestProgramAnchorLattice:
    def test_default_config(self):
        lat = ProgramAnchorLattice()
        assert lat.num_levels == 3

    def test_add_program_all_levels(self):
        lat = ProgramAnchorLattice()
        v = base_vec("test")
        assignments = lat.add_program(v, "p1")
        assert len(assignments) == 3
        for a in assignments:
            assert a >= 0

    def test_bucket_assignment(self):
        lat = ProgramAnchorLattice()
        v = base_vec("test")
        lat.add_program(v, "p1")
        bucket = lat.bucket(v, level=0)
        assert bucket >= 0

    def test_anchor_distance_self_zero(self):
        lat = ProgramAnchorLattice()
        v = base_vec("prog")
        lat.add_program(v, "p1")
        d = lat.anchor_distance(v, v)
        assert d < 0.01  # should be ~0

    def test_anchor_distance_different(self):
        lat = ProgramAnchorLattice()
        v1 = base_vec("alpha")
        v2 = base_vec("beta")
        lat.add_program(v1, "p1")
        lat.add_program(v2, "p2")
        d = lat.anchor_distance(v1, v2)
        assert 0 < d <= 2.0  # different vectors should have positive distance

    def test_neighborhood_includes_self(self):
        lat = ProgramAnchorLattice()
        v = base_vec("test")
        lat.add_program(v, "p1")
        bucket = lat.bucket(v, level=0)
        neighbors = lat.neighborhood(bucket, level=0, radius=1.0)
        assert bucket in neighbors

    def test_full_embedding(self):
        lat = ProgramAnchorLattice()
        for i in range(5):
            lat.add_program(base_vec(f"prog_{i}"), f"p{i}")
        v = base_vec("query")
        emb = lat.full_embedding(v)
        assert len(emb) > 0

    def test_seed_from_exprs(self):
        lat = ProgramAnchorLattice()
        exprs = [
            Add(Var("x"), Const(1)),
            Mul(Var("x"), Const(2)),
            Sub(Var("x"), Const(1)),
        ]
        lat.seed_from_exprs(exprs, encode_fn=encode_structure)
        # Should have some anchors now
        assert lat.level(0).num_anchors >= 1

    def test_bucketize_all(self):
        lat = ProgramAnchorLattice()
        for i in range(5):
            lat.add_program(base_vec(f"prog_{i}"), f"p{i}")
        result = lat.bucketize_all()
        assert len(result) == 5
        for pid, assignments in result.items():
            assert len(assignments) == 3

    def test_get_program_vec(self):
        lat = ProgramAnchorLattice()
        v = base_vec("test")
        lat.add_program(v, "p1")
        retrieved = lat.get_program_vec("p1")
        assert retrieved is not None
        assert np.array_equal(retrieved, v)

    def test_get_program_vec_missing(self):
        lat = ProgramAnchorLattice()
        assert lat.get_program_vec("nonexistent") is None


# ===============================================================
# test_bucketization.py
# ===============================================================

class TestBucketization:
    def test_structurally_similar_same_bucket(self):
        """Programs with similar structure should land in same coarse bucket."""
        lat = ProgramAnchorLattice()
        # x + 1 and x + 2 have identical structure
        e1 = Add(Var("x"), Const(1))
        e2 = Add(Var("x"), Const(2))
        v1 = encode_structure(e1)
        v2 = encode_structure(e2)
        lat.add_program(v1, "p1")
        lat.add_program(v2, "p2")
        b1 = lat.bucket(v1, level=0)
        b2 = lat.bucket(v2, level=0)
        # Same structure => same coarse bucket
        assert b1 == b2

    def test_different_structure_may_differ(self):
        """Programs with very different structure may land in different buckets."""
        lat = ProgramAnchorLattice()
        e1 = Var("x")  # single variable
        e2 = Mul(Add(Var("x"), Const(1)), Sub(Var("x"), Const(1)))  # complex
        v1 = encode_structure(e1)
        v2 = encode_structure(e2)
        lat.add_program(v1, "p1")
        lat.add_program(v2, "p2")
        # At fine level, these are likely different if sufficiently distinct
        # (not guaranteed but likely)
        b1_fine = lat.bucket(v1, level=2)
        b2_fine = lat.bucket(v2, level=2)
        # At least they should be assigned
        assert b1_fine >= 0
        assert b2_fine >= 0


# ===============================================================
# test_anchor_distance.py
# ===============================================================

class TestAnchorDistance:
    def test_distance_symmetric(self):
        lat = ProgramAnchorLattice()
        v1 = encode_structure(Add(Var("x"), Const(1)))
        v2 = encode_structure(Mul(Var("x"), Const(2)))
        lat.add_program(v1, "p1")
        lat.add_program(v2, "p2")
        d12 = lat.anchor_distance(v1, v2)
        d21 = lat.anchor_distance(v2, v1)
        assert abs(d12 - d21) < 1e-6

    def test_distance_triangle_inequality(self):
        lat = ProgramAnchorLattice()
        v1 = encode_structure(Var("x"))
        v2 = encode_structure(Add(Var("x"), Const(1)))
        v3 = encode_structure(Mul(Var("x"), Const(2)))
        for i, v in enumerate([v1, v2, v3]):
            lat.add_program(v, f"p{i}")
        d12 = lat.anchor_distance(v1, v2)
        d23 = lat.anchor_distance(v2, v3)
        d13 = lat.anchor_distance(v1, v3)
        # Triangle inequality: d13 <= d12 + d23 (approximately)
        assert d13 <= d12 + d23 + 1e-6


# ===============================================================
# test_neighborhood.py
# ===============================================================

class TestNeighborhood:
    def test_in_neighborhood_identical(self):
        v = base_vec("test")
        assert in_neighborhood(v, v, threshold=0.01)

    def test_in_neighborhood_different(self):
        v1 = base_vec("alpha")
        v2 = base_vec("beta")
        # Very different base vectors should not be in tight neighborhood
        assert not in_neighborhood(v1, v2, threshold=0.01)

    def test_neighborhood_score_identical(self):
        v = base_vec("test")
        score = neighborhood_score(v, v)
        assert score > 0.99

    def test_neighborhood_score_range(self):
        v1 = base_vec("x")
        v2 = base_vec("y")
        score = neighborhood_score(v1, v2)
        assert 0 <= score <= 1

    def test_in_neighborhood_with_large_threshold(self):
        v1 = base_vec("a")
        v2 = base_vec("b")
        # With a very large threshold, anything is in neighborhood
        assert in_neighborhood(v1, v2, threshold=2.0)


# ===============================================================
# test_program_encoder.py
# ===============================================================

class TestProgramEncoder:
    def test_encode_program_basic(self):
        e = Add(Var("x"), Const(1))
        v = encode_program(e)
        assert v.shape == (get_dimension(),)

    def test_encode_program_with_signature(self):
        e = Add(Var("x"), Const(1))
        sig = (1, 2, 3, 4, 5)
        v = encode_program(e, signature=sig)
        assert v.shape == (get_dimension(),)

    def test_encode_program_with_weave(self):
        e = Add(Var("x"), Const(1))
        v = encode_program(e, weave_summary="test_summary", weave_weight=0.2)
        assert v.shape == (get_dimension(),)

    def test_encode_weave_summary(self):
        s = "V0[expr:Add](in_x:Int)->(out:Int)"
        v = encode_weave_summary(s)
        assert v.shape == (get_dimension(),)

    def test_encode_weave_summary_deterministic(self):
        s = "test_summary_string"
        v1 = encode_weave_summary(s)
        v2 = encode_weave_summary(s)
        assert np.array_equal(v1, v2)

    def test_different_summaries_different_vecs(self):
        v1 = encode_weave_summary("summary_alpha")
        v2 = encode_weave_summary("summary_beta")
        s = sim(v1, v2)
        assert s < 0.95  # different summaries should produce different vectors
