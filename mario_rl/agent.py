from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import WORLDS, Config


@dataclass(frozen=True, slots=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    terminated: bool

    @property
    def payload_bytes(self):
        # Two uint8 observations, uint8 action, float32 reward, and one-byte terminal flag.
        return self.state.nbytes + self.next_state.nbytes + 6


class Replay:
    def __init__(self, capacity, sampling_rng, noise_rng, noise_std):
        self.capacity = capacity
        self.sampling_rng = sampling_rng
        self.noise_rng = noise_rng
        self.noise_std = noise_std
        self.entries = []
        self.next_index = 0

    def append(self, transition):
        # Each agent keeps its own perturbation for each transition it sees.
        entry = (transition, self.noise_std * self.noise_rng.standard_normal() if self.noise_std else 0.0)
        if len(self.entries) < self.capacity:
            self.entries.append(entry)
        else:
            self.entries[self.next_index] = entry
        self.next_index = (self.next_index + 1) % self.capacity

    def sample(self, batch_size):
        indices = self.sampling_rng.choice(len(self.entries), batch_size, replace=False)
        return [self.entries[index] for index in indices]


class QNetwork(nn.Sequential):
    def __init__(self, actions):
        super().__init__(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(),
            nn.Flatten(), nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, actions),
        )

    def forward(self, observation):
        return super().forward(observation.float() / 255.0)


@torch.inference_mode()
def greedy(network, observation, device):
    return network(torch.as_tensor(observation, device=device).unsqueeze(0)).argmax(dim=1).item()


class Agent:
    def __init__(self, world: str, actions: int, config: Config, device: torch.device):
        self.config = config
        self.device = device
        self.actions = int(actions)
        seeds = np.random.SeedSequence([config.seed, WORLDS.index(world)]).spawn(5)
        self.rng = np.random.default_rng(seeds[0])
        self.online = QNetwork(self.actions).to(device)
        self.target = QNetwork(self.actions).to(device).eval()
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.replay = Replay(config.replay_capacity, np.random.default_rng(seeds[1]),
                             np.random.default_rng(seeds[2]), config.phe_std if config.method == "phe" else 0.0)
        self.env_seed = int(seeds[3].generate_state(1)[0])
        self.lmc_rng = torch.Generator(device=device).manual_seed(int(seeds[4].generate_state(1)[0]))
        self.updates = 0

    def action(self, observation, steps_seen):
        config = self.config
        if steps_seen < config.warmup_steps:
            return int(self.rng.integers(self.actions))
        if config.method == "dqn":
            elapsed = steps_seen - config.warmup_steps
            epsilon = 1.0 - (1.0 - config.epsilon_min) * min(1.0, elapsed / config.epsilon_decay_steps)
            if self.rng.random() < epsilon:
                return int(self.rng.integers(self.actions))
        return greedy(self.online, observation, self.device)

    def learn(self, step):
        config = self.config
        if step >= max(config.warmup_steps, config.batch_size) and step % config.update_interval == 0:
            self._update()
        if step % config.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())

    def _update(self):
        entries = self.replay.sample(self.config.batch_size)
        states = self._tensor(np.stack([transition.state for transition, _ in entries]))
        actions = self._tensor([transition.action for transition, _ in entries])
        rewards = self._tensor([transition.reward + noise for transition, noise in entries], torch.float32)
        next_states = self._tensor(np.stack([transition.next_state for transition, _ in entries]))
        terminal = self._tensor([transition.terminated for transition, _ in entries])
        with torch.no_grad():
            targets = rewards + self.config.gamma * self.target(next_states).amax(dim=1) * (~terminal)
        predictions = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        self.optimizer.zero_grad(set_to_none=True)
        F.smooth_l1_loss(predictions, targets).backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10)
        self.optimizer.step()
        if self.config.method == "lmc":
            self._apply_langevin_noise()
        self.updates += 1

    def _tensor(self, values, dtype=None):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    @torch.no_grad()
    def _apply_langevin_noise(self):
        scale = self.config.lmc_scale * sqrt(2 * self.config.learning_rate)
        for parameter in self.online.parameters():
            noise = torch.randn(parameter.shape, dtype=parameter.dtype, device=self.device, generator=self.lmc_rng)
            parameter.add_(noise, alpha=scale)
