"""Tests for modal/text_encoder.py."""
import torch
import pytest

from csqp_v2.modal.text_encoder import TextEncoder, DEFAULT_EMBED_DIM


class TestTextEncoder:
    """TextEncoder basic functionality."""

    def setup_method(self):
        self.enc = TextEncoder(embed_dim=DEFAULT_EMBED_DIM)

    def test_single_encode_shape(self):
        z = self.enc.encode("compute the square of x")
        assert z.shape == (DEFAULT_EMBED_DIM,)

    def test_batch_encode_shape(self):
        descs = ["compute square", "compute double", "return identity"]
        z = self.enc(descs)
        assert z.shape == (3, DEFAULT_EMBED_DIM)

    def test_different_inputs_give_different_outputs(self):
        z1 = self.enc.encode("compute the square of x")
        z2 = self.enc.encode("return zero regardless of input")
        # Very unlikely to be identical for different inputs
        assert not torch.allclose(z1, z2, atol=1e-4)

    def test_deterministic_in_eval_mode(self):
        self.enc.eval()
        z1 = self.enc.encode("compute double of x")
        z2 = self.enc.encode("compute double of x")
        assert torch.allclose(z1, z2)

    def test_empty_string(self):
        z = self.enc.encode("")
        assert z.shape == (DEFAULT_EMBED_DIM,)
        assert torch.isfinite(z).all()

    def test_long_string_truncated(self):
        long_desc = "x" * 1000
        z = self.enc.encode(long_desc)
        assert z.shape == (DEFAULT_EMBED_DIM,)
        assert torch.isfinite(z).all()

    def test_custom_embed_dim(self):
        enc = TextEncoder(embed_dim=64)
        z = enc.encode("test")
        assert z.shape == (64,)

    def test_gradients_flow(self):
        self.enc.train()
        z = self.enc(["compute square", "compute double"])
        loss = z.sum()
        loss.backward()
        # Check at least one parameter has a gradient
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in self.enc.parameters()
        )
        assert has_grad

    def test_batch_size_one(self):
        z = self.enc(["hello"])
        assert z.shape == (1, DEFAULT_EMBED_DIM)

    def test_varying_length_batch(self):
        descs = ["hi", "a much longer description string", "x"]
        z = self.enc(descs)
        assert z.shape == (3, DEFAULT_EMBED_DIM)
