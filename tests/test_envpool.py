import subprocess

import envpool
import numpy as np
import torch
from torch.distributions.categorical import Categorical

from cleanrl.ppo_atari_envpool import (
    compute_gae,
    compute_policy_diagnostics,
    compute_policy_loss,
    compute_value_loss,
    get_valid_transition_mask,
)


def test_ppo_atari_envpool():
    subprocess.run(
        "python cleanrl/ppo_atari_envpool.py --num-envs 8 --num-steps 32 --total-timesteps 256",
        shell=True,
        check=True,
    )


def test_ppo_rnd_envpool():
    subprocess.run(
        "python cleanrl/ppo_rnd_envpool.py --num-envs 8 --num-steps 32 --num-iterations-obs-norm-init 1 --total-timesteps 256",
        shell=True,
        check=True,
    )


def test_ppo_atari_envpool_xla_jax():
    subprocess.run(
        "python cleanrl/ppo_atari_envpool_xla_jax.py --num-envs 8 --num-steps 6 --update-epochs 1 --num-minibatches 1 --total-timesteps 256",
        shell=True,
        check=True,
    )


def test_ppo_atari_envpool_xla_jax_scan():
    subprocess.run(
        "python cleanrl/ppo_atari_envpool_xla_jax_scan.py --num-envs 8 --num-steps 6 --update-epochs 1 --num-minibatches 1 --total-timesteps 256",
        shell=True,
        check=True,
    )


def test_ppo_atari_envpool_xla_jax_scan_eval():
    subprocess.run(
        "python cleanrl/ppo_atari_envpool_xla_jax_scan.py --save-model --num-envs 8 --num-steps 6 --update-epochs 1 --num-minibatches 1 --total-timesteps 256",
        shell=True,
        check=True,
    )


def test_compute_gae_cuts_both_sides_of_internal_dummy_transition():
    rewards = torch.zeros((3, 1))
    dones = torch.tensor([[False], [True], [False]])
    values = torch.tensor([[1.0], [2.0], [10.0]])

    advantages = compute_gae(
        rewards,
        dones,
        values,
        next_done=torch.tensor([False]),
        next_value=torch.tensor([10.0]),
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(advantages, torch.tensor([[-1.0], [-2.0], [-0.1]]))


def test_compute_gae_cuts_dummy_transition_at_rollout_end():
    rewards = torch.zeros((1, 1))
    dones = torch.tensor([[True]])
    values = torch.tensor([[2.0]])

    advantages = compute_gae(
        rewards,
        dones,
        values,
        next_done=torch.tensor([False]),
        next_value=torch.tensor([10.0]),
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.equal(advantages, torch.tensor([[-2.0]]))


def test_compute_gae_preserves_continuing_transitions():
    rewards = torch.tensor([[1.0], [2.0]])
    dones = torch.zeros((2, 1))
    values = torch.tensor([[0.5], [1.5]])

    advantages = compute_gae(
        rewards,
        dones,
        values,
        next_done=torch.tensor([False]),
        next_value=torch.tensor([2.5]),
        gamma=0.9,
        gae_lambda=0.8,
    )

    assert torch.allclose(advantages, torch.tensor([[3.83], [2.75]]))


def test_valid_transition_mask_excludes_only_observations_after_boundaries():
    dones = torch.tensor([[False], [True], [False], [True], [False]])

    assert torch.equal(
        get_valid_transition_mask(dones),
        torch.tensor([[True], [False], [True], [False], [True]]),
    )


def test_envpool_done_marks_the_action_that_is_discarded():
    num_envs = 8

    def make_env():
        return envpool.make(
            "Breakout-v5",
            env_type="gym",
            num_envs=num_envs,
            episodic_life=True,
            reward_clip=True,
            seed=1,
        )

    envs = [make_env() for _ in range(2)]
    try:
        np.testing.assert_array_equal(envs[0].reset(), envs[1].reset())
        pending_dones = [np.zeros(num_envs, dtype=bool) for _ in envs]
        rng = np.random.default_rng(1)
        dummy_rows_checked = 0

        for _ in range(512):
            np.testing.assert_array_equal(pending_dones[0], pending_dones[1])
            dummy_mask = pending_dones[0]
            actions = rng.integers(0, envs[0].action_space.n, size=num_envs)
            changed_actions = actions.copy()
            changed_actions[dummy_mask] = (actions[dummy_mask] + 1) % envs[0].action_space.n

            obs_a, rewards_a, dones_a, _ = envs[0].step(actions)
            obs_b, rewards_b, dones_b, _ = envs[1].step(changed_actions)

            np.testing.assert_array_equal(obs_a, obs_b)
            np.testing.assert_array_equal(rewards_a, rewards_b)
            np.testing.assert_array_equal(dones_a, dones_b)

            if dummy_mask.any():
                valid_mask = get_valid_transition_mask(torch.as_tensor(dummy_mask))
                assert not valid_mask[dummy_mask].any()
                dummy_rows_checked += int(dummy_mask.sum())
                break

            pending_dones = [np.asarray(dones_a, dtype=bool), np.asarray(dones_b, dtype=bool)]

        assert dummy_rows_checked > 0, "EnvPool did not produce a boundary within 512 steps"
    finally:
        for env in envs:
            env.close()


def _policy_loss_and_gradient(actions):
    logits = torch.tensor([[0.8, -0.3], [0.2, 0.6], [1.0, -0.5]], requires_grad=True)
    distribution = Categorical(logits=logits)
    logprob = distribution.log_prob(torch.tensor(actions))
    ratio = (logprob - logprob.detach()).exp()
    advantages = torch.tensor([1.0, 2.0, 100.0])
    valid_mask = torch.tensor([True, True, False])

    policy_loss, entropy_loss = compute_policy_loss(
        ratio,
        distribution.entropy(),
        advantages,
        valid_mask,
        clip_coef=0.1,
        norm_adv=True,
    )
    gradient = torch.autograd.grad(policy_loss - 0.01 * entropy_loss, logits)[0]
    return policy_loss, entropy_loss, gradient


def test_discarded_action_does_not_change_actor_or_entropy_update():
    original = _policy_loss_and_gradient([0, 1, 0])
    changed_dummy_action = _policy_loss_and_gradient([0, 1, 1])

    assert torch.equal(original[0], changed_dummy_action[0])
    assert torch.equal(original[1], changed_dummy_action[1])
    assert torch.equal(original[2], changed_dummy_action[2])


def test_valid_action_can_change_policy_gradient():
    original = _policy_loss_and_gradient([0, 1, 0])
    changed_valid_action = _policy_loss_and_gradient([1, 1, 0])

    assert not torch.allclose(original[2], changed_valid_action[2])


def test_invalid_advantage_does_not_affect_valid_row_normalization():
    ratio = torch.tensor([0.8, 1.05, 1.2])
    entropy = torch.tensor([0.2, 0.4, 0.6])
    valid_mask = torch.tensor([True, True, False])

    original = compute_policy_loss(ratio, entropy, torch.tensor([1.0, 3.0, 100.0]), valid_mask, clip_coef=0.1, norm_adv=True)
    changed_invalid_advantage = compute_policy_loss(
        ratio, entropy, torch.tensor([1.0, 3.0, -10000.0]), valid_mask, clip_coef=0.1, norm_adv=True
    )

    assert torch.equal(original[0], changed_invalid_advantage[0])
    assert torch.equal(original[1], changed_invalid_advantage[1])


def test_policy_diagnostics_ignore_invalid_rows():
    valid_mask = torch.tensor([True, True, False])

    def diagnostics(invalid_ratio):
        ratio = torch.tensor([1.05, 0.95, invalid_ratio])
        return compute_policy_diagnostics(ratio.log(), ratio, valid_mask, clip_coef=0.1)

    original = diagnostics(1.0)
    changed_invalid_action = diagnostics(1.5)

    assert torch.equal(original[0], changed_invalid_action[0])
    assert torch.equal(original[1], changed_invalid_action[1])
    assert torch.equal(original[2], changed_invalid_action[2])


def test_policy_loss_with_one_valid_row_is_finite():
    policy_loss, entropy_loss = compute_policy_loss(
        torch.tensor([1.0]),
        torch.tensor([0.5]),
        torch.tensor([2.0]),
        torch.tensor([True]),
        clip_coef=0.1,
        norm_adv=True,
    )

    assert torch.isfinite(policy_loss)
    assert torch.isfinite(entropy_loss)


def test_policy_loss_is_zero_when_minibatch_has_no_valid_rows():
    ratio = torch.tensor([0.8, 1.2], requires_grad=True)
    entropy = torch.tensor([0.2, 0.4], requires_grad=True)

    policy_loss, entropy_loss = compute_policy_loss(
        ratio,
        entropy,
        torch.tensor([1.0, 3.0]),
        torch.tensor([False, False]),
        clip_coef=0.1,
        norm_adv=True,
    )

    assert policy_loss.item() == 0
    assert entropy_loss.item() == 0
    ratio_gradient, entropy_gradient = torch.autograd.grad(policy_loss + entropy_loss, (ratio, entropy))
    assert torch.equal(ratio_gradient, torch.zeros_like(ratio))
    assert torch.equal(entropy_gradient, torch.zeros_like(entropy))


def test_critic_loss_still_includes_invalid_rows():
    new_values = torch.tensor([0.0, 0.0], requires_grad=True)
    old_values = torch.zeros(2)
    returns = torch.tensor([0.0, 2.0])

    value_loss = compute_value_loss(new_values, old_values, returns, clip_coef=0.1, clip_vloss=True)
    gradient = torch.autograd.grad(value_loss, new_values)[0]

    assert gradient[1] != 0
