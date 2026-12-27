import random
import runpy
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch


def test_dqn():
    subprocess.run(
        "python cleanrl/dqn.py --learning-starts 200 --total-timesteps 205",
        shell=True,
        check=True,
    )


@pytest.mark.parametrize("terminated, truncated", [(False, False), (False, True), (True, False)])
def test_dqn_td_target(monkeypatch, tmp_path, terminated, truncated):
    class ToyEnv(gym.Env):
        observation_space = gym.spaces.Box(0, 10, shape=(1,), dtype=np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.array([1.0], dtype=np.float32), {}

        def step(self, action):
            return np.array([9.0], dtype=np.float32), 3.0, terminated, truncated, {}

    # Both transitions have the same reward and successor, so replay sampling order doesn't matter.
    script = Path(__file__).resolve().parents[1] / "cleanrl" / "dqn.py"
    args = [
        str(script),
        "--no-cuda",
        "--total-timesteps=2",
        "--learning-starts=0",
        "--train-frequency=1",
        "--buffer-size=2",
        "--batch-size=2",
        "--gamma=0.5",
    ]
    monkeypatch.setattr(gym, "make", lambda env_id: ToyEnv())
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.chdir(tmp_path)

    # The training script seeds global generators and sets the cuDNN deterministic flag.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]), torch.backends.cudnn.flags():
            result = runpy.run_path(str(script), run_name="__main__")
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)

    data = result["data"]
    assert (data.dones == terminated).all()
    expected = 3.0
    if not terminated:
        # Truncations bootstrap from the final observation (9), never the autoreset observation (1).
        assert (data.next_observations == 9.0).all()
        with torch.no_grad():
            expected += 0.5 * result["target_network"](torch.tensor([[9.0]])).max().item()
    torch.testing.assert_close(result["td_target"], torch.full((2,), expected))


def test_c51():
    subprocess.run(
        "python cleanrl/c51.py --learning-starts 200 --total-timesteps 205",
        shell=True,
        check=True,
    )


def test_c51_eval():
    subprocess.run(
        "python cleanrl/c51.py --save-model --learning-starts 200 --total-timesteps 205",
        shell=True,
        check=True,
    )
