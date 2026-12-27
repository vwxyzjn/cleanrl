import subprocess

import gymnasium as gym
import numpy as np

from cleanrl_utils.buffers import ReplayBuffer


def test_optimized_replay_keeps_truncated_next_observation():
    # The same slot holds a truncated transition, then an ordinary one after wraparound.
    with gym.vector.SyncVectorEnv([lambda: gym.make("MountainCar-v0", max_episode_steps=2)]) as envs:
        rb = ReplayBuffer(
            3,
            envs.single_observation_space,
            envs.single_action_space,
            "cpu",
            optimize_memory_usage=True,
            handle_timeout_termination=False,
        )
        obs, _ = envs.reset(seed=0)
        actions = np.array([0])
        for step in range(6):
            next_obs, rewards, terminated, truncated, infos = envs.step(actions)
            real_next_obs = next_obs.copy()
            if truncated[0]:
                real_next_obs[0] = infos["final_observation"][0]
            rb.add(obs, real_next_obs, actions, rewards, terminated, infos)
            if step > 0:
                # Read after the subsequent add has written its observation into the shared slot.
                sample = rb._get_samples(np.array([(step - 1) % rb.buffer_size]))
                np.testing.assert_array_equal(sample.next_observations.numpy(), previous_next_obs)
                assert sample.dones.item() == 0
            previous_next_obs = real_next_obs
            obs = next_obs


def test_dqn():
    subprocess.run(
        "python cleanrl/dqn_atari.py --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4",
        shell=True,
        check=True,
    )


def test_dqn_eval():
    subprocess.run(
        "python cleanrl/dqn_atari.py --save-model --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4",
        shell=True,
        check=True,
    )


def test_qdagger_dqn_atari_impalacnn():
    subprocess.run(
        "python cleanrl/qdagger_dqn_atari_impalacnn.py --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4 --teacher-steps 16 --offline-steps 16 --teacher-eval-episodes 1",
        shell=True,
        check=True,
    )


def test_qdagger_dqn_atari_impalacnn_eval():
    subprocess.run(
        "python cleanrl/qdagger_dqn_atari_impalacnn.py --save-model --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4 --teacher-steps 16 --offline-steps 16 --teacher-eval-episodes 1",
        shell=True,
        check=True,
    )


def test_c51_atari():
    subprocess.run(
        "python cleanrl/c51_atari.py --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4",
        shell=True,
        check=True,
    )


def test_c51_atari_eval():
    subprocess.run(
        "python cleanrl/c51_atari.py --save-model --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4",
        shell=True,
        check=True,
    )


def test_rainbow_atari():
    subprocess.run(
        "python cleanrl/rainbow_atari.py --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4",
        shell=True,
        check=True,
    )


def test_rainbow_atari_eval():
    subprocess.run(
        "python cleanrl/rainbow_atari.py --save-model --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4",
        shell=True,
        check=True,
    )


def test_sac():
    subprocess.run(
        "python cleanrl/sac_atari.py --learning-starts 10 --total-timesteps 16 --buffer-size 10 --batch-size 4",
        shell=True,
        check=True,
    )
