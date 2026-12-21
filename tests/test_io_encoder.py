"""Tests for modal/io_encoder.py."""
import torch
import pytest

from csqp_v2.modal.io_encoder import IOEncoder, DEFAULT_EMBED_DIM


class TestIOEncoder:
    """IOEncoder basic functionality."""

    def setup_method(self):
        self.enc = IOEncoder(embed_dim=DEFAULT_EMBED_DIM)

    def test_single_encode_shape(self):
        io_pairs = [(0, 0), (1, 1), (2, 4), (3, 9)]
        z = self.enc.encode(io_pairs)
        assert z.shape == (DEFAULT_EMBED_DIM,)

    def test_batch_encode_shape(self):
        batch = [
            [(0, 0), (1, 1), (2, 4)],
            [(0, 0), (1, 2), (2, 4)],
        ]
        z = self.enc(batch)
        assert z.shape == (2, DEFAULT_EMBED_DIM)

    def test_different_tasks_give_different_outputs(self):
        square = [(0, 0), (1, 1), (2, 4), (3, 9)]
        double = [(0, 0), (1, 2), (2, 4), (3, 6)]
        z_sq = self.enc.encode(square)
        z_db = self.enc.encode(double)
        # Untrained network may produce close values; just check not bitwise equal
        assert not torch.equal(z_sq, z_db)

    def test_deterministic_in_eval_mode(self):
        self.enc.eval()
        io = [(1, 2), (3, 4)]
        z1 = self.enc.encode(io)
        z2 = self.enc.encode(io)
        assert torch.allclose(z1, z2)

    def test_empty_io_pairs(self):
        z = self.enc.encode([])
        assert z.shape == (DEFAULT_EMBED_DIM,)
        assert torch.isfinite(z).all()

    def test_single_io_pair(self):
        z = self.enc.encode([(5, 25)])
        assert z.shape == (DEFAULT_EMBED_DIM,)

    def test_large_values_clamped(self):
        io = [(99999, -99999)]
        z = self.enc.encode(io)
        assert z.shape == (DEFAULT_EMBED_DIM,)
        assert torch.isfinite(z).all()

    def test_custom_embed_dim(self):
        enc = IOEncoder(embed_dim=64)
        z = enc.encode([(1, 2)])
        assert z.shape == (64,)

    def test_gradients_flow(self):
        self.enc.train()
        batch = [[(0, 0), (1, 1)], [(0, 0), (1, 2)]]
        z = self.enc(batch)
        loss = z.sum()
        loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in self.enc.parameters()
        )
        assert has_grad

    def test_permutation_invariance_approx(self):
        """IO order shouldn't matter much (DeepSets is order-invariant)."""
        self.enc.eval()
        io_a = [(1, 1), (2, 4), (3, 9)]
        io_b = [(3, 9), (1, 1), (2, 4)]
        z_a = self.enc.encode(io_a)
        z_b = self.enc.encode(io_b)
        # Should be identical since we use mean pooling
        assert torch.allclose(z_a, z_b, atol=1e-5)

    def test_varying_pair_counts_in_batch(self):
        batch = [
            [(0, 0)],
            [(0, 0), (1, 1), (2, 4), (3, 9), (-1, 1)],
        ]
        z = self.enc(batch)
        assert z.shape == (2, DEFAULT_EMBED_DIM)
