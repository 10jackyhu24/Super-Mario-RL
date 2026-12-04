from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from PIL import Image

from .config import Config


# Reference endpoint x coordinates from ppaquette/gym-super-mario.
DISTANCE_REFERENCE = {"1-1": 3266, "1-2": 3266, "1-3": 2514, "1-4": 2430}
OBS_SHAPE = (4, 84, 84)


@dataclass(frozen=True)
class Episode:
    episode_return: float
    environment_return: float
    steps: int
    clear: bool
    death: bool
    truncated: bool
    farthest_x: int
    normalized_distance: float
    stall_ratio: float
    no_progress_ratio: float


class Mario(gym.Wrapper):
    def __init__(self, env, world: str, config: Config):
        super().__init__(env)
        self.config = config
        self.reference_x = DISTANCE_REFERENCE[world]
        self.observation_space = gym.spaces.Box(0, 255, OBS_SHAPE, np.uint8)
        self.frames = deque(maxlen=OBS_SHAPE[0])

    @staticmethod
    def _frame(rgb):
        return np.asarray(Image.fromarray(rgb).convert("L").resize((84, 84), Image.Resampling.BILINEAR))

    def reset(self, *, seed=None, options=None):
        rgb, info = self.env.reset(seed=seed, options=options)
        noops = self.env.np_random.integers(self.config.reset_noops + 1)
        for _ in range(noops):
            rgb, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                rgb, info = self.env.reset()
                break

        self.steps = self.stall_run = self.stalled_steps = self.no_progress_steps = 0
        self.episode_return = self.environment_return = 0.0
        self.start_x = self.farthest_x = int(info["x_pos"])
        self.frames.clear()
        self.frames.extend([self._frame(rgb)] * OBS_SHAPE[0])
        return np.stack(self.frames), info

    def step(self, action):
        progress = 0
        for _ in range(self.config.frame_skip):
            rgb, reward, terminated, truncated, info = self.env.step(action)
            self.environment_return += float(reward)
            progress += int(info["reward_components"]["progress"])
            self.farthest_x = max(self.farthest_x, int(info["x_pos"]))
            if terminated or truncated:
                break

        self.steps += 1
        clear = bool(info["flag_get"])
        death = not clear and bool(info["is_dying"] or info["is_dead"])
        terminated = bool(terminated or clear or death)
        truncated = bool(not terminated and (truncated or self.steps >= self.config.max_episode_steps))
        self.stall_run = 0 if progress else self.stall_run + 1
        stalled = self.stall_run >= self.config.stall_steps
        self.stalled_steps += int(stalled)
        self.no_progress_steps += int(progress == 0)

        shaped = (self.config.progress_reward * progress + self.config.clear_reward * clear
                  - self.config.death_penalty * death - self.config.stall_penalty * stalled)
        self.episode_return += shaped
        self.frames.append(self._frame(rgb))
        if terminated or truncated:
            distance = (self.farthest_x - self.start_x) / max(1, self.reference_x - self.start_x)
            info = dict(info, episode=Episode(
                self.episode_return, self.environment_return, self.steps, clear, death, truncated,
                self.farthest_x, 1.0 if clear else min(1.0, distance), self.stalled_steps / self.steps,
                self.no_progress_steps / self.steps,
            ))
        return np.stack(self.frames), shaped, terminated, truncated, info


def make_mario(world: str, config: Config, render: bool = False, *, capture: bool = False):
    try:
        from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
        from nes_py.wrappers import JoypadSpace
    except ImportError as error:
        raise ValueError("Install the Mario environment with pip install -r requirements.txt") from error

    env_id = f"SuperMarioBros-{world}-v0"
    render_mode = "rgb_array" if capture else None
    env = gym.make(env_id, render_mode="human" if render else render_mode)
    return Mario(JoypadSpace(env, SIMPLE_MOVEMENT), world, config)
