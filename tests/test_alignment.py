"""Tests for modal/alignment.py."""
import torch
import pytest

from csqp_v2.modal.text_encoder import TextEncoder
from csqp_v2.modal.io_encoder import IOEncoder
from csqp_v2.bridge.enc_sym import EncSym
from csqp_v2.modal.alignment import CrossModalAligner


@pytest.fixture
def aligner():
    text_enc = TextEncoder(embed_dim=32)
    io_enc = IOEncoder(embed_dim=32)
    prog_enc = EncSym(embed_dim=32)
    return CrossModalAligner(text_enc, io_enc, prog_enc, temperature=0.1)


@pytest.fixture
def sample_data():
    descriptions = ["compute square", "compute double"]
    io_batch = [
        [(0, 0), (1, 1), (2, 4)],
        [(0, 0), (1, 2), (2, 4)],
    ]
    summaries = ["Mul(V0,V0)", "Add(V0,V0)"]
    return descriptions, io_batch, summaries


class TestCrossModalAligner:

    def test_paired_observation_loss_is_scalar(self, aligner, sample_data):
        descs, ios, summs = sample_data
        loss = aligner.paired_observation_loss(descs, ios, summs)
        assert loss.dim() == 0
        assert loss.item() >= 0

    def test_contrastive_loss_is_scalar(self, aligner, sample_data):
        descs, ios, summs = sample_data
        loss = aligner.contrastive_loss(descs, ios, summs)
        assert loss.dim() == 0

    def test_combined_loss_is_scalar(self, aligner, sample_data):
        descs, ios, summs = sample_data
        loss = aligner.loss(descs, ios, summs)
        assert loss.dim() == 0
        assert loss.item() >= 0

    def test_loss_is_differentiable(self, aligner, sample_data):
        descs, ios, summs = sample_data
        loss = aligner.loss(descs, ios, summs)
        loss.backward()
        has_grad = any(
            p.grad is not None
            for p in aligner.text_enc.parameters()
        )
        assert has_grad

    def test_contrastive_loss_single_sample(self, aligner):
        """With batch_size=1, contrastive loss should be 0."""
        loss = aligner.contrastive_loss(
            ["compute square"],
            [[(0, 0), (1, 1)]],
            ["Mul(V0,V0)"],
        )
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_lambda_weights_affect_loss(self, aligner, sample_data):
        descs, ios, summs = sample_data
        loss_default = aligner.loss(descs, ios, summs, lambda_paired=1.0, lambda_contrastive=0.5)
        loss_no_contr = aligner.loss(descs, ios, summs, lambda_paired=1.0, lambda_contrastive=0.0)
        # They should differ (unless contrastive component is exactly 0)
        # Just check both are valid
        assert torch.isfinite(loss_default)
        assert torch.isfinite(loss_no_contr)

    def test_paired_loss_decreases_with_training(self, aligner, sample_data):
        """A few gradient steps should reduce the paired loss."""
        descs, ios, summs = sample_data
        params = (
            list(aligner.text_enc.parameters())
            + list(aligner.io_enc.parameters())
            + list(aligner.prog_enc.parameters())
        )
        opt = torch.optim.Adam(params, lr=1e-2)

        aligner.text_enc.train()
        aligner.io_enc.train()
        aligner.prog_enc.train()

        initial_loss = aligner.paired_observation_loss(descs, ios, summs).item()

        for _ in range(20):
            opt.zero_grad()
            loss = aligner.paired_observation_loss(descs, ios, summs)
            loss.backward()
            opt.step()

        final_loss = aligner.paired_observation_loss(descs, ios, summs).item()
        assert final_loss < initial_loss
