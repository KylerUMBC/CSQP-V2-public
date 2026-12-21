"""
Tests for Phase 7: Learned Proposal Network P_θ — proposal network,
policy gradient training, replay buffer, learned expander.
"""
import pytest
import torch
import numpy as np

from csqp_v2.search.proposal_net import ProposalNetwork, DEFAULT_OP_VOCAB
from csqp_v2.search.replay_buffer import (
    Experience, Trajectory, ReplayBuffer,
)
from csqp_v2.search.policy_gradient import (
    PolicyGradientTrainer, PolicyGradientConfig,
)
from csqp_v2.search.proposal_expand import (
    LearnedExpander, LearnedExpandConfig,
)
from csqp_v2.bridge.enc_sym import EncSym, DEFAULT_EMBED_DIM


# ===============================================================
# ProposalNetwork tests
# ===============================================================

class TestProposalNetwork:
    def test_construction(self):
        net = ProposalNetwork()
        assert net.num_ops == len(DEFAULT_OP_VOCAB)

    def test_construction_custom_vocab(self):
        net = ProposalNetwork(op_vocab=["Add", "Sub", "Mul"])
        assert net.num_ops == 3

    def test_forward_shape(self):
        net = ProposalNetwork(input_dim=64)
        task = torch.randn(2, 64)
        hist = torch.randn(2, 64)
        part = torch.randn(2, 64)
        log_probs = net(task, hist, part)
        assert log_probs.shape == (2, net.num_ops)
        # Log probs should be negative
        assert (log_probs <= 0).all()

    def test_forward_sums_to_one(self):
        net = ProposalNetwork(input_dim=64)
        task = torch.randn(1, 64)
        hist = torch.randn(1, 64)
        part = torch.randn(1, 64)
        log_probs = net(task, hist, part)
        probs = log_probs.exp()
        assert probs.sum().item() == pytest.approx(1.0, abs=0.01)

    def test_sample_action(self):
        net = ProposalNetwork(input_dim=64)
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        action, log_prob = net.sample_action(task, hist, part)
        assert isinstance(action, int)
        assert 0 <= action < net.num_ops
        assert log_prob.item() <= 0

    def test_score_action(self):
        net = ProposalNetwork(input_dim=64)
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        log_prob = net.score_action(task, hist, part, 0)
        assert log_prob.item() <= 0

    def test_get_probs(self):
        net = ProposalNetwork(input_dim=64)
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        probs = net.get_probs(task, hist, part)
        assert probs.shape == (net.num_ops,)
        assert (probs >= 0).all()
        assert probs.sum().item() == pytest.approx(1.0, abs=0.01)

    def test_entropy(self):
        net = ProposalNetwork(input_dim=64)
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        h = net.entropy(task, hist, part)
        assert h >= 0
        # Entropy should be bounded by log(num_ops)
        max_entropy = np.log(net.num_ops)
        assert h <= max_entropy + 0.1

    def test_gradients_flow(self):
        net = ProposalNetwork(input_dim=64)
        task = torch.randn(1, 64)
        hist = torch.randn(1, 64)
        part = torch.randn(1, 64)
        log_probs = net(task, hist, part)
        loss = -log_probs.sum()
        loss.backward()
        has_grad = any(p.grad is not None for p in net.parameters())
        assert has_grad

    def test_deterministic_eval(self):
        net = ProposalNetwork(input_dim=64)
        net.eval()
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        p1 = net.get_probs(task, hist, part)
        p2 = net.get_probs(task, hist, part)
        assert torch.allclose(p1, p2)


# ===============================================================
# ReplayBuffer tests
# ===============================================================

def _make_exp(reward=1.0, action=0):
    return Experience(
        task_emb=torch.randn(64),
        history_emb=torch.randn(64),
        partial_emb=torch.randn(64),
        action_idx=action,
        log_prob=-0.5,
        reward=reward,
    )


class TestReplayBuffer:
    def test_empty_buffer(self):
        buf = ReplayBuffer()
        assert buf.size == 0
        assert buf.num_trajectories == 0
        assert buf.mean_reward() == 0.0

    def test_add_experience(self):
        buf = ReplayBuffer()
        buf.add_experience(_make_exp())
        assert buf.size == 1

    def test_capacity_limit(self):
        buf = ReplayBuffer(capacity=5)
        for i in range(10):
            buf.add_experience(_make_exp(reward=float(i)))
        assert buf.size == 5

    def test_add_trajectory(self):
        buf = ReplayBuffer()
        traj = Trajectory()
        traj.add(_make_exp(reward=1.0))
        traj.add(_make_exp(reward=2.0))
        buf.add_trajectory(traj)
        assert buf.size == 2
        assert buf.num_trajectories == 1

    def test_sample_uniform(self):
        buf = ReplayBuffer()
        for i in range(20):
            buf.add_experience(_make_exp(reward=float(i)))
        samples = buf.sample(5)
        assert len(samples) == 5

    def test_sample_priority(self):
        buf = ReplayBuffer()
        for i in range(20):
            buf.add_experience(_make_exp(reward=float(i)))
        samples = buf.sample_priority(5)
        assert len(samples) == 5

    def test_sample_empty(self):
        buf = ReplayBuffer()
        assert buf.sample(5) == []
        assert buf.sample_priority(5) == []

    def test_sample_trajectories(self):
        buf = ReplayBuffer()
        for _ in range(3):
            traj = Trajectory()
            traj.add(_make_exp())
            buf.add_trajectory(traj)
        trajs = buf.sample_trajectories(2)
        assert len(trajs) == 2

    def test_clear(self):
        buf = ReplayBuffer()
        buf.add_experience(_make_exp())
        traj = Trajectory()
        traj.add(_make_exp())
        buf.add_trajectory(traj)
        buf.clear()
        assert buf.size == 0
        assert buf.num_trajectories == 0

    def test_mean_reward(self):
        buf = ReplayBuffer()
        buf.add_experience(_make_exp(reward=2.0))
        buf.add_experience(_make_exp(reward=4.0))
        assert buf.mean_reward() == pytest.approx(3.0)


class TestTrajectory:
    def test_empty(self):
        traj = Trajectory()
        assert traj.length == 0
        assert traj.total_reward == 0.0

    def test_add_experience(self):
        traj = Trajectory()
        traj.add(_make_exp(reward=1.5))
        assert traj.length == 1
        assert traj.total_reward == 1.5

    def test_multiple_experiences(self):
        traj = Trajectory()
        traj.add(_make_exp(reward=1.0))
        traj.add(_make_exp(reward=2.0))
        traj.add(_make_exp(reward=3.0))
        assert traj.length == 3
        assert traj.total_reward == 6.0


# ===============================================================
# PolicyGradientTrainer tests
# ===============================================================

class TestPolicyGradientTrainer:
    def test_construction(self):
        net = ProposalNetwork(input_dim=64)
        trainer = PolicyGradientTrainer(net)
        assert trainer.baseline == 0.0

    def test_compute_returns(self):
        net = ProposalNetwork(input_dim=64)
        trainer = PolicyGradientTrainer(net, PolicyGradientConfig(gamma=0.99))
        rewards = [1.0, 2.0, 3.0]
        returns = trainer.compute_returns(rewards)
        assert len(returns) == 3
        # Last return = last reward
        assert returns[-1] == pytest.approx(3.0)
        # Second-to-last = 2.0 + 0.99 * 3.0
        assert returns[-2] == pytest.approx(2.0 + 0.99 * 3.0)

    def test_compute_returns_gamma_zero(self):
        net = ProposalNetwork(input_dim=64)
        trainer = PolicyGradientTrainer(net, PolicyGradientConfig(gamma=0.0))
        rewards = [1.0, 2.0, 3.0]
        returns = trainer.compute_returns(rewards)
        # With γ=0, returns = rewards
        assert returns == pytest.approx(rewards)

    def test_update_empty(self):
        net = ProposalNetwork(input_dim=64)
        trainer = PolicyGradientTrainer(net)
        loss = trainer.update([])
        assert loss == 0.0

    def test_update_single_trajectory(self):
        net = ProposalNetwork(input_dim=64)
        trainer = PolicyGradientTrainer(net)

        traj = Trajectory()
        traj.add(_make_exp(reward=1.0, action=0))
        traj.add(_make_exp(reward=0.5, action=1))

        loss = trainer.update([traj])
        assert isinstance(loss, float)

    def test_baseline_updates(self):
        net = ProposalNetwork(input_dim=64)
        trainer = PolicyGradientTrainer(net)

        traj = Trajectory()
        traj.add(_make_exp(reward=5.0))
        trainer.update([traj])

        # Baseline should have moved toward 5.0
        assert trainer.baseline > 0

    def test_epsilon_decays(self):
        net = ProposalNetwork(input_dim=64)
        config = PolicyGradientConfig(
            epsilon_start=0.3, epsilon_end=0.05, epsilon_decay_steps=10,
        )
        trainer = PolicyGradientTrainer(net, config)
        eps_start = trainer.epsilon
        # Simulate updates
        for _ in range(10):
            traj = Trajectory()
            traj.add(_make_exp(reward=1.0))
            trainer.update([traj])
        eps_end = trainer.epsilon
        assert eps_start > eps_end

    def test_gradient_clipping(self):
        """Verify gradient clipping doesn't cause errors."""
        net = ProposalNetwork(input_dim=64)
        config = PolicyGradientConfig(max_grad_norm=0.1)
        trainer = PolicyGradientTrainer(net, config)

        traj = Trajectory()
        traj.add(_make_exp(reward=1000.0))  # large reward
        loss = trainer.update([traj])
        assert isinstance(loss, float)


# ===============================================================
# LearnedExpander tests
# ===============================================================

class TestLearnedExpander:
    def test_construction(self):
        net = ProposalNetwork(input_dim=64)
        enc = EncSym(embed_dim=64)
        expander = LearnedExpander(net, enc)
        assert expander.proposal_net is net

    def test_get_op_weights(self):
        net = ProposalNetwork(input_dim=64)
        enc = EncSym(embed_dim=64)
        expander = LearnedExpander(net, enc)
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        weights = expander.get_op_weights(task, hist, part)
        assert isinstance(weights, dict)
        assert len(weights) == net.num_ops
        assert all(v >= 0 for v in weights.values())
        assert sum(weights.values()) == pytest.approx(1.0, abs=0.05)

    def test_get_op_weights_fallback(self):
        """Should fall back to uniform when confidence is low."""
        net = ProposalNetwork(input_dim=64)
        enc = EncSym(embed_dim=64)
        config = LearnedExpandConfig(confidence_threshold=0.99)  # very high
        expander = LearnedExpander(net, enc, config=config)
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        weights = expander.get_op_weights(task, hist, part)
        # Should be approximately uniform
        expected = 1.0 / net.num_ops
        for v in weights.values():
            assert v == pytest.approx(expected, abs=0.01)

    def test_expand_returns_weights_and_trajectory(self):
        net = ProposalNetwork(input_dim=64)
        enc = EncSym(embed_dim=64)
        expander = LearnedExpander(net, enc)
        weights, traj = expander.expand(
            task_ios=[(0, 1), (1, 2)],
            history_summaries=["Add(V0,C0)"],
            current_summary="partial",
        )
        assert isinstance(weights, dict)
        assert isinstance(traj, Trajectory)
        assert traj.length == 1

    def test_should_use_learned(self):
        net = ProposalNetwork(input_dim=64)
        enc = EncSym(embed_dim=64)
        expander = LearnedExpander(net, enc)
        assert not expander.should_use_learned(0)
        assert not expander.should_use_learned(2)
        assert expander.should_use_learned(3)
        assert expander.should_use_learned(10)

    def test_epsilon_greedy_mixing(self):
        net = ProposalNetwork(input_dim=64)
        enc = EncSym(embed_dim=64)
        config = LearnedExpandConfig(
            confidence_threshold=0.0,
            use_epsilon_greedy=True,
        )
        expander = LearnedExpander(net, enc, config=config, epsilon=0.5)
        task = torch.randn(64)
        hist = torch.randn(64)
        part = torch.randn(64)
        weights = expander.get_op_weights(task, hist, part)
        # With ε=0.5, all weights should be > 0 (mixed with uniform)
        assert all(v > 0 for v in weights.values())
