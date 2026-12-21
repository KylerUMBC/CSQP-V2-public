"""Integration test: train and evaluate cross-modal alignment end-to-end."""
import pytest
import torch

from csqp_v2.modal.train_modal import train_cross_modal
from csqp_v2.modal.eval_modal import evaluate_cross_modal
from csqp_v2.modal.modal_trainer import ModalTrainingConfig


class TestTrainAndEval:

    def test_training_loss_decreases(self):
        config = ModalTrainingConfig(epochs=10, lr=1e-3, batch_size=8)
        result = train_cross_modal(
            config=config, include_bool=False, augment=False, verbose=False,
        )
        losses = result["losses"]
        assert len(losses) == 10
        # Loss should decrease from first to last epoch
        assert losses[-1] < losses[0], f"Loss didn't decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    def test_eval_metrics_computed(self):
        config = ModalTrainingConfig(epochs=15, lr=1e-3, batch_size=8)
        result = train_cross_modal(
            config=config, include_bool=True, augment=False, verbose=False,
        )
        all_corpus = result["train_corpus"] + result["test_corpus"]
        test_names = {t.name for t in result["test_corpus"]}

        metrics = evaluate_cross_modal(
            result["text_enc"], result["io_enc"], result["prog_enc"],
            all_corpus, test_names, k=5, verbose=False,
        )

        # All expected keys present
        assert "text_to_prog_recall_at_k_test" in metrics
        assert "io_to_prog_recall_at_k_test" in metrics
        assert "mean_cosine_text_io" in metrics
        assert "mean_cosine_io_prog" in metrics
        assert "mean_cosine_text_prog" in metrics

        # Recall should be non-negative
        assert metrics["text_to_prog_recall_at_k_test"] >= 0
        assert metrics["io_to_prog_recall_at_k_test"] >= 0

        # Train recall should be decent after training
        assert metrics["text_to_prog_recall_at_k_train"] > 0
        assert metrics["io_to_prog_recall_at_k_train"] > 0

    def test_full_training_50_epochs(self):
        """Full training run — reports results."""
        config = ModalTrainingConfig(epochs=50, lr=1e-3, batch_size=16)
        result = train_cross_modal(
            config=config, include_bool=True, augment=True, verbose=False,
        )
        all_corpus = result["train_corpus"] + result["test_corpus"]
        test_names = {t.name for t in result["test_corpus"]}

        metrics = evaluate_cross_modal(
            result["text_enc"], result["io_enc"], result["prog_enc"],
            all_corpus, test_names, k=5, verbose=True,
        )

        losses = result["losses"]
        assert losses[-1] < losses[0]
        print(f"\nFinal loss: {losses[-1]:.4f} (from {losses[0]:.4f})")
        print(f"Text→Prog recall@5 (test): {metrics['text_to_prog_recall_at_k_test']:.3f}")
        print(f"IO→Prog recall@5 (test):   {metrics['io_to_prog_recall_at_k_test']:.3f}")
