import json
from dataclasses import dataclass
from pathlib import Path


WORLDS = ("1-1", "1-2", "1-3", "1-4")
METHODS = ("dqn", "phe", "lmc")
SYNC_MODES = ("none", "fixed", "threshold")


@dataclass(frozen=True)
class Config:
    worlds: tuple[str, ...] = WORLDS
    method: str = "dqn"
    sync_mode: str = "none"
    seed: int = 11
    eval_seed: int = 41901
    device: str = "auto"
    tensor_threads: int = 2
    steps_per_world: int = 100_000
    max_episode_steps: int = 3000
    frame_skip: int = 4
    reset_noops: int = 30
    replay_capacity: int = 10_000
    warmup_steps: int = 2000
    batch_size: int = 32
    update_interval: int = 4
    target_interval: int = 1000
    learning_rate: float = 0.00025
    gamma: float = 0.99
    epsilon_min: float = 0.05
    epsilon_decay_steps: int = 50_000
    phe_std: float = 0.1
    lmc_scale: float = 0.003
    progress_reward: float = 0.025
    death_penalty: float = 10.0
    clear_reward: float = 25.0
    stall_steps: int = 30
    stall_penalty: float = 0.05
    sync_interval: int = 2000
    sync_threshold: int = 4000
    eval_interval: int = 10_000
    eval_episodes: int = 10
    clear_threshold: float = 0.5
    until_plateau: bool = False
    plateau_patience: int = 5
    plateau_min_distance_gain: float = 0.005

    def __post_init__(self):
        object.__setattr__(self, "worlds", tuple(self.worlds))
        if not self.worlds or len(set(self.worlds)) != len(self.worlds) or not set(self.worlds) <= set(WORLDS):
            raise ValueError("worlds must contain distinct stages from 1-1 to 1-4")
        if self.method not in METHODS or self.sync_mode not in SYNC_MODES:
            raise ValueError("unknown method or sync mode")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        for field in (
            "tensor_threads", "steps_per_world", "max_episode_steps", "frame_skip",
            "replay_capacity", "batch_size", "update_interval", "target_interval",
            "epsilon_decay_steps", "stall_steps", "sync_interval", "sync_threshold",
            "eval_interval", "eval_episodes", "plateau_patience",
        ):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be positive")
        for field in (
            "seed", "eval_seed", "reset_noops", "warmup_steps", "phe_std", "lmc_scale",
            "progress_reward", "death_penalty", "clear_reward", "stall_penalty",
        ):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be non-negative")
        if self.batch_size > self.replay_capacity or not self.learning_rate > 0:
            raise ValueError("batch_size must fit in replay and learning_rate must be positive")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon_min <= 1 or not 0 < self.clear_threshold <= 1:
            raise ValueError("gamma, epsilon_min and clear_threshold must be valid probabilities")
        if not 0 < self.plateau_min_distance_gain <= 1:
            raise ValueError("plateau_min_distance_gain must be greater than zero and at most one")
        if self.sync_mode != "none" and len(self.worlds) < 2:
            raise ValueError("replay sharing requires at least two worlds")

    @classmethod
    def load(cls, path: Path, **overrides):
        return cls(**(json.loads(path.read_text(encoding="utf-8-sig")) | overrides))
