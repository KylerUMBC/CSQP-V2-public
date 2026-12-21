"""
Tests for Phase 6: Learned Bridge — enc_sym, dec_sym, losses, trainer, promotion map.
"""
import pytest
import torch
import numpy as np

from csqp_v2.bridge.enc_sym import EncSym, DEFAULT_EMBED_DIM, CHAR_VOCAB_SIZE
from csqp_v2.bridge.dec_sym import DecSym
from csqp_v2.bridge.cycle_loss import cycle_consistency_loss
from csqp_v2.bridge.comp_loss import (
    CompositionOperator, compositional_consistency_loss,
)
from csqp_v2.bridge.bridge_trainer import (
    BridgeTrainer, TrainingConfig, TrainingResult, collect_training_pairs,
)
from csqp_v2.bridge.promotion_map import SemanticPromotionMap


# ===============================================================
# EncSym tests
# ===============================================================

class TestEncSym:
    def test_construction(self):
        enc = EncSym()
        assert enc.embed_dim == DEFAULT_EMBED_DIM

    def test_forward_single(self):
        enc = EncSym(embed_dim=64)
        z = enc(["hello"])
        assert z.shape == (1, 64)

    def test_forward_batch(self):
        enc = EncSym(embed_dim=64)
        z = enc(["hello", "world", "test"])
        assert z.shape == (3, 64)

    def test_encode_single(self):
        enc = EncSym(embed_dim=64)
        z = enc.encode_single("hello")
        assert z.shape == (64,)

    def test_deterministic(self):
        enc = EncSym(embed_dim=64)
        enc.eval()
        z1 = enc.encode_single("Add(Mul(V0,V0),C0)")
        z2 = enc.encode_single("Add(Mul(V0,V0),C0)")
        assert torch.allclose(z1, z2)

    def test_different_inputs_different_outputs(self):
        enc = EncSym(embed_dim=64)
        enc.eval()
        z1 = enc.encode_single("Add(V0,C0)")
        z2 = enc.encode_single("Mul(V0,V1)")
        # Randomly initialized encoder should give different outputs
        assert not torch.allclose(z1, z2, atol=1e-3)

    def test_to_bipolar(self):
        enc = EncSym(embed_dim=64)
        z = enc(["test"])
        bp = enc.to_bipolar(z)
        # Should be {-1, 0, +1}
        assert torch.all((bp == -1) | (bp == 0) | (bp == 1))

    def test_empty_string(self):
        enc = EncSym(embed_dim=64)
        z = enc([""])
        assert z.shape == (1, 64)

    def test_long_string(self):
        enc = EncSym(embed_dim=64)
        z = enc(["x" * 1000])  # longer than MAX_SUMMARY_LEN
        assert z.shape == (1, 64)

    def test_gradients_flow(self):
        enc = EncSym(embed_dim=64)
        z = enc(["hello"])
        loss = z.sum()
        loss.backward()
        # Check at least one parameter has a gradient
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in enc.parameters())
        assert has_grad


# ===============================================================
# DecSym tests
# ===============================================================

class TestDecSym:
    def test_construction(self):
        dec = DecSym()
        assert dec.embed_dim == DEFAULT_EMBED_DIM

    def test_forward_shape(self):
        dec = DecSym(embed_dim=64, max_len=128)
        z = torch.randn(2, 64)
        logits = dec(z)
        assert logits.shape == (2, 128, CHAR_VOCAB_SIZE)

    def test_decode_greedy(self):
        dec = DecSym(embed_dim=64, max_len=128)
        z = torch.randn(2, 64)
        strings = dec.decode_greedy(z)
        assert len(strings) == 2
        assert all(isinstance(s, str) for s in strings)

    def test_decode_single(self):
        dec = DecSym(embed_dim=64, max_len=128)
        z = torch.randn(64)
        s = dec.decode_single(z)
        assert isinstance(s, str)

    def test_gradients_flow(self):
        dec = DecSym(embed_dim=64, max_len=32)
        z = torch.randn(1, 64, requires_grad=True)
        logits = dec(z)
        loss = logits.sum()
        loss.backward()
        assert z.grad is not None


# ===============================================================
# Cycle loss tests
# ===============================================================

class TestCycleLoss:
    def test_empty_summaries(self):
        enc = EncSym(embed_dim=64)
        dec = DecSym(embed_dim=64, max_len=32)
        loss = cycle_consistency_loss(enc, dec, [])
        assert loss.item() == pytest.approx(0.0)

    def test_nonzero_loss(self):
        enc = EncSym(embed_dim=64)
        dec = DecSym(embed_dim=64, max_len=32)
        loss = cycle_consistency_loss(enc, dec, ["hello", "world"])
        assert loss.item() > 0  # untrained, should have nonzero loss

    def test_loss_decreases_with_training(self):
        enc = EncSym(embed_dim=32)
        dec = DecSym(embed_dim=32, max_len=16)
        summaries = ["abc", "def", "ghi"]

        optimizer = torch.optim.Adam(
            list(enc.parameters()) + list(dec.parameters()), lr=1e-2
        )

        loss_start = cycle_consistency_loss(enc, dec, summaries).item()

        for _ in range(20):
            optimizer.zero_grad()
            loss = cycle_consistency_loss(enc, dec, summaries)
            loss.backward()
            optimizer.step()

        loss_end = cycle_consistency_loss(enc, dec, summaries).item()
        assert loss_end < loss_start

    def test_gradients_propagate(self):
        enc = EncSym(embed_dim=32)
        dec = DecSym(embed_dim=32, max_len=16)
        loss = cycle_consistency_loss(enc, dec, ["test"])
        loss.backward()
        enc_grads = any(p.grad is not None and p.grad.abs().sum() > 0
                        for p in enc.parameters())
        dec_grads = any(p.grad is not None and p.grad.abs().sum() > 0
                        for p in dec.parameters())
        assert enc_grads
        assert dec_grads


# ===============================================================
# Compositional consistency loss tests
# ===============================================================

class TestCompLoss:
    def test_composition_operator_shape(self):
        comp = CompositionOperator(embed_dim=64)
        z1 = torch.randn(3, 64)
        z2 = torch.randn(3, 64)
        out = comp(z1, z2)
        assert out.shape == (3, 64)

    def test_empty_loss(self):
        enc = EncSym(embed_dim=64)
        comp = CompositionOperator(embed_dim=64)
        loss = compositional_consistency_loss(enc, comp, [], [], [])
        assert loss.item() == pytest.approx(0.0)

    def test_nonzero_loss(self):
        enc = EncSym(embed_dim=64)
        comp = CompositionOperator(embed_dim=64)
        loss = compositional_consistency_loss(
            enc, comp, ["g1"], ["g2"], ["g1+g2"]
        )
        assert loss.item() > 0

    def test_loss_decreases_with_training(self):
        enc = EncSym(embed_dim=32)
        comp = CompositionOperator(embed_dim=32)
        g1s = ["abc", "def"]
        g2s = ["ghi", "jkl"]
        cs = ["abc+ghi", "def+jkl"]

        optimizer = torch.optim.Adam(
            list(enc.parameters()) + list(comp.parameters()), lr=1e-2
        )

        loss_start = compositional_consistency_loss(enc, comp, g1s, g2s, cs).item()

        for _ in range(30):
            optimizer.zero_grad()
            loss = compositional_consistency_loss(enc, comp, g1s, g2s, cs)
            loss.backward()
            optimizer.step()

        loss_end = compositional_consistency_loss(enc, comp, g1s, g2s, cs).item()
        assert loss_end < loss_start

    def test_gradients_propagate(self):
        enc = EncSym(embed_dim=32)
        comp = CompositionOperator(embed_dim=32)
        loss = compositional_consistency_loss(
            enc, comp, ["a"], ["b"], ["a+b"]
        )
        loss.backward()
        comp_grads = any(p.grad is not None and p.grad.abs().sum() > 0
                         for p in comp.parameters())
        assert comp_grads


# ===============================================================
# Bridge trainer tests
# ===============================================================

class TestBridgeTrainer:
    def test_construction_defaults(self):
        trainer = BridgeTrainer()
        assert isinstance(trainer.enc, EncSym)
        assert isinstance(trainer.dec, DecSym)
        assert isinstance(trainer.comp_op, CompositionOperator)

    def test_construction_custom(self):
        enc = EncSym(embed_dim=32)
        dec = DecSym(embed_dim=32, max_len=16)
        comp = CompositionOperator(embed_dim=32)
        cfg = TrainingConfig(epochs=5, batch_size=2)
        trainer = BridgeTrainer(enc, dec, comp, cfg)
        assert trainer.config.epochs == 5

    def test_train_empty(self):
        trainer = BridgeTrainer(
            EncSym(embed_dim=32),
            DecSym(embed_dim=32, max_len=16),
            CompositionOperator(embed_dim=32),
            TrainingConfig(epochs=2),
        )
        result = trainer.train([])
        assert result.epochs_trained == 0

    def test_train_with_summaries(self):
        trainer = BridgeTrainer(
            EncSym(embed_dim=32),
            DecSym(embed_dim=32, max_len=16),
            CompositionOperator(embed_dim=32),
            TrainingConfig(epochs=3, batch_size=2),
        )
        result = trainer.train(["hello", "world", "test"])
        assert result.epochs_trained == 3
        assert len(result.losses) == 3
        assert all(l >= 0 for l in result.losses)

    def test_train_with_composition(self):
        trainer = BridgeTrainer(
            EncSym(embed_dim=32),
            DecSym(embed_dim=32, max_len=16),
            CompositionOperator(embed_dim=32),
            TrainingConfig(epochs=2, batch_size=2),
        )
        summaries = ["a", "b", "c"]
        comp_triples = [("a", "b", "a+b"), ("b", "c", "b+c")]
        result = trainer.train(summaries, comp_triples=comp_triples)
        assert result.epochs_trained == 2
        assert len(result.comp_losses) == 2

    def test_lambda_comp_ramp(self):
        trainer = BridgeTrainer(
            config=TrainingConfig(lambda_comp_start=0.1, lambda_comp_end=0.5)
        )
        assert trainer._get_lambda_comp(0, 10) == pytest.approx(0.1)
        assert trainer._get_lambda_comp(9, 10) == pytest.approx(0.5)
        assert trainer._get_lambda_comp(4, 10) == pytest.approx(0.1 + 4/9 * 0.4, abs=0.01)

    def test_loss_trend_decreasing(self):
        trainer = BridgeTrainer(
            EncSym(embed_dim=32),
            DecSym(embed_dim=32, max_len=16),
            CompositionOperator(embed_dim=32),
            TrainingConfig(epochs=10, batch_size=4, lr=1e-2),
        )
        summaries = [f"test_{i}" for i in range(8)]
        result = trainer.train(summaries)
        # Average of last 3 should be less than average of first 3
        avg_first = sum(result.losses[:3]) / 3
        avg_last = sum(result.losses[-3:]) / 3
        assert avg_last < avg_first


class TestCollectTrainingPairs:
    def test_empty_history(self):
        s, c, a = collect_training_pairs([])
        assert s == []
        assert c == []
        assert a == []

    def test_with_tuples(self):
        from csqp_v2.kernel.ast_nodes import Var
        history = [(Var("x"), np.zeros(10)), (Var("y"), np.zeros(10))]
        s, c, a = collect_training_pairs(history)
        assert len(s) == 2
        assert len(c) == 1  # sequential pairs

    def test_with_summary_strings(self):
        from csqp_v2.kernel.ast_nodes import Var
        history = [
            (Var("x"), np.zeros(10), "summary_x"),
            (Var("y"), np.zeros(10), "summary_y"),
        ]
        s, c, a = collect_training_pairs(history)
        assert s == ["summary_x", "summary_y"]


# ===============================================================
# Promotion map tests
# ===============================================================

class TestPromotionMap:
    def _make_map(self):
        from csqp_v2.anchor.program_lattice import (
            ProgramAnchorLattice, LatticeConfig,
        )
        from csqp_v2.hdc.vectors import random_hv

        enc = EncSym(embed_dim=32)
        lattice = ProgramAnchorLattice(
            LatticeConfig(num_levels=1, spawn_thresholds=(0.15,), max_anchors=(50,))
        )
        # Seed lattice with some programs
        for i in range(5):
            lattice.add_program(random_hv(), f"seed_{i}")

        return SemanticPromotionMap(enc, lattice)

    def test_construction(self):
        pm = self._make_map()
        assert pm.enc is not None
        assert pm.lattice is not None

    def test_promote_single(self):
        from csqp_v2.kernel.ast_nodes import Add, Var, Const
        from csqp_v2.weave.summary import weave_from_expr

        pm = self._make_map()
        w = weave_from_expr(Add(Var("x"), Const(1)))
        bucket = pm.promote(w)
        assert isinstance(bucket, int)

    def test_promote_batch(self):
        from csqp_v2.kernel.ast_nodes import Add, Mul, Var, Const
        from csqp_v2.weave.summary import weave_from_expr

        pm = self._make_map()
        weaves = [
            weave_from_expr(Add(Var("x"), Const(1))),
            weave_from_expr(Mul(Var("x"), Var("x"))),
        ]
        buckets = pm.promote_batch(weaves)
        assert len(buckets) == 2
        assert all(isinstance(b, int) for b in buckets)

    def test_embed_returns_tensor(self):
        from csqp_v2.kernel.ast_nodes import Var
        from csqp_v2.weave.summary import weave_from_expr

        pm = self._make_map()
        w = weave_from_expr(Var("x"))
        z = pm.embed(w)
        assert z.shape == (32,)

    def test_embed_batch(self):
        from csqp_v2.kernel.ast_nodes import Add, Var, Const
        from csqp_v2.weave.summary import weave_from_expr

        pm = self._make_map()
        weaves = [
            weave_from_expr(Add(Var("x"), Const(1))),
            weave_from_expr(Add(Var("x"), Const(2))),
        ]
        z = pm.embed_batch(weaves)
        assert z.shape == (2, 32)

    def test_similarity(self):
        from csqp_v2.kernel.ast_nodes import Add, Var, Const
        from csqp_v2.weave.summary import weave_from_expr

        pm = self._make_map()
        w1 = weave_from_expr(Add(Var("x"), Const(1)))
        w2 = weave_from_expr(Add(Var("x"), Const(1)))
        sim = pm.similarity(w1, w2)
        # Same input → same encoding → similarity 1.0
        assert sim == pytest.approx(1.0, abs=0.01)

    def test_different_weaves_different_similarity(self):
        from csqp_v2.kernel.ast_nodes import Add, Mul, Var, Const
        from csqp_v2.weave.summary import weave_from_expr

        pm = self._make_map()
        w1 = weave_from_expr(Add(Var("x"), Const(1)))
        w2 = weave_from_expr(Mul(Var("x"), Var("x")))
        sim = pm.similarity(w1, w2)
        # Different structures → similarity < 1.0
        assert sim < 1.0


# ===============================================================
# Public API re-export tests
# ===============================================================

class TestPublicAPI:
    def test_imports_from_bridge_package(self):
        from csqp_v2.bridge import (
            EncSym, DecSym,
            cycle_consistency_loss,
            CompositionOperator, compositional_consistency_loss,
            BridgeTrainer, TrainingConfig, TrainingResult,
            SemanticPromotionMap,
        )
        assert EncSym is not None
        assert DecSym is not None
        assert BridgeTrainer is not None
        assert SemanticPromotionMap is not None
