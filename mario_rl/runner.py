import os
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter, sleep

import numpy as np
import torch

from .agent import Agent, QNetwork, Transition, greedy
from .config import Config, WORLDS
from .environment import make_mario
from .plotting import GamePreview, TrainingMonitor
from .reports import EPISODE_COLUMNS, LEARNING_COLUMNS, csv_log, episode_metrics, run_summary, write_json


EVAL_COLUMNS = ["environment_steps", "world", "evaluation_seed", "episode", *EPISODE_COLUMNS]
TRAIN_COLUMNS = ["environment_steps", "world", "episode", *EPISODE_COLUMNS]
SYNC_COLUMNS = ["environment_steps", "sync", "transitions", "upload_bytes", "download_bytes", "transfer_bytes", "local_seconds"]


class ReplayServer:
    def __init__(self, config):
        self.config = config
        self.pending = {world: [] for world in config.worlds}
        self.count = self.transfer_bytes = 0

    def collect(self, world, transition):
        if self.config.sync_mode != "none":
            self.pending[world].append(transition)

    def sync(self, step, agents):
        config = self.config
        pending = sum(map(len, self.pending.values()))
        due = (config.sync_mode == "fixed" and step % config.sync_interval == 0
               or config.sync_mode == "threshold" and pending >= config.sync_threshold)
        if not due or not pending:
            return None

        started = perf_counter()
        uploaded = 0
        for sender, transitions in self.pending.items():
            uploaded += sum(transition.payload_bytes for transition in transitions)
            for recipient, agent in agents.items():
                if recipient != sender:
                    for transition in transitions:
                        agent.replay.append(transition)
            transitions.clear()
        downloaded = uploaded * (len(agents) - 1)
        self.count += 1
        self.transfer_bytes += uploaded + downloaded
        return dict(environment_steps=step * len(agents), sync=self.count, transitions=pending,
                    upload_bytes=uploaded, download_bytes=downloaded, transfer_bytes=uploaded + downloaded,
                    local_seconds=perf_counter() - started)


def set_device(name, tensor_threads):
    torch.set_num_threads(tensor_threads)
    torch.use_deterministic_algorithms(True)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable with this PyTorch installation. Use --device cpu.")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return torch.device(name)


def evaluate_models(config, models, device, step, logger, render=False, *, monitor=None):
    by_world = {}
    for world, network in models.items():
        with ExitStack() as stack:
            preview = GamePreview(world) if render else None
            if preview:
                stack.callback(preview.close)
                preview.pyplot.show(block=False)
            capture = render or (monitor is not None and monitor.world == world)
            env = make_mario(world, config, capture=capture)
            stack.callback(env.close)
            by_world[world] = episodes = []
            for index in range(config.eval_episodes):
                seed = int(np.random.SeedSequence([config.eval_seed, WORLDS.index(world), index]).generate_state(1)[0])
                state, _ = env.reset(seed=seed)
                while True:
                    state, _, terminated, truncated, info = env.step(greedy(network, state, device))
                    if preview and preview.visible:
                        started = perf_counter()
                        preview.update(env, "Evaluation")
                        preview.figure.canvas.flush_events()
                        sleep(max(0, config.frame_skip / 60 - (perf_counter() - started)))
                    done = terminated or truncated
                    if done:
                        episode = info["episode"]
                        episodes.append(episode)
                        logger.writerow(dict(environment_steps=step, world=world, evaluation_seed=seed,
                                             episode=index + 1, **asdict(episode)))
                    if monitor:
                        monitor.refresh(world, env, evaluating=True)
                    if done:
                        break
    return by_world


def _record_evaluation(config, agents, device, step, completed, server, curve, evaluation_log, learning_log, monitor):
    models = {world: agent.online for world, agent in agents.items()}
    rows = evaluate_models(config, models, device, step, evaluation_log, monitor=monitor)
    world_metrics = {world: episode_metrics(episodes) for world, episodes in rows.items()}
    overall = episode_metrics([episode for episodes in rows.values() for episode in episodes])
    metadata = dict(environment_steps=step, training_episodes=sum(completed.values()),
                    sync_count=server.count, transfer_bytes=server.transfer_bytes)
    learning_log.writerows(dict(metadata, world=world, **metrics) for world, metrics in world_metrics.items())
    row = dict(metadata, world="all", **overall)
    if curve and (syncs := server.count - curve[-1]["sync_count"]):
        row["clear_rate_change_per_sync"] = (row["clear_rate"] - curve[-1]["clear_rate"]) / syncs
        row["distance_change_per_sync"] = (row["mean_normalized_distance"] - curve[-1]["mean_normalized_distance"]) / syncs
    learning_log.writerow(row)
    curve.append(row)
    monitor.refresh()
    print(f"{config.method}/{config.sync_mode} seed={config.seed} steps={step:,} "
          f"clear={overall['clear_rate']:.1%} distance={overall['mean_normalized_distance']:.1%} syncs={server.count}", flush=True)
    return world_metrics


def train(config: Config, output, *, show_plots=False, render_world=None):
    if render_world and render_world not in config.worlds:
        raise ValueError(f"Training configuration does not include world {render_world}.")
    device = set_device(config.device, config.tensor_threads)
    torch.manual_seed(config.seed)
    output.mkdir(parents=True, exist_ok=False)
    budget = config.steps_per_world * len(config.worlds)
    print(f"Training {config.method}/{config.sync_mode} seed={config.seed} on {device} "
          f"with {budget:,} steps across {len(config.worlds)} worlds.", flush=True)
    write_json(output / "config.json", asdict(config))
    write_json(output / "runtime.json", dict(device=str(device), packages={name: version(name) for name in (
        "torch", "numpy", "Pillow", "gymnasium", "nes-py", "gym-super-mario-bros", "matplotlib",
    )}))
    with ExitStack() as stack:
        training_log = stack.enter_context(csv_log(output / "training.csv", TRAIN_COLUMNS))
        evaluation_log = stack.enter_context(csv_log(output / "evaluation.csv", EVAL_COLUMNS))
        learning_log = stack.enter_context(csv_log(output / "learning.csv", LEARNING_COLUMNS))
        sync_log = stack.enter_context(csv_log(output / "sync.csv", SYNC_COLUMNS))
        monitor = TrainingMonitor(output, show_plots=show_plots, world=render_world)
        stack.callback(monitor.close)
        envs, agents, states = {}, {}, {}
        completed = dict.fromkeys(config.worlds, 0)
        for world in config.worlds:
            envs[world] = env = make_mario(world, config, capture=world == render_world)
            stack.callback(env.close)
            agents[world] = agent = Agent(world, env.action_space.n, config, device)
            states[world], _ = env.reset(seed=agent.env_seed)
            if world == render_world:
                monitor.refresh(world, env)

        server = ReplayServer(config)
        curve = []
        _record_evaluation(config, agents, device, 0, completed, server, curve, evaluation_log, learning_log, monitor)
        for step in range(1, config.steps_per_world + 1):
            total_steps = step * len(agents)
            for world, agent in agents.items():
                env, state = envs[world], states[world]
                action = agent.action(state, step - 1)
                next_state, reward, terminated, truncated, info = env.step(action)
                transition = Transition(state, action, reward, next_state, terminated)
                agent.replay.append(transition)
                server.collect(world, transition)
                states[world] = next_state
                if terminated or truncated:
                    completed[world] += 1
                    training_log.writerow(dict(environment_steps=total_steps, world=world, episode=completed[world],
                                                  **asdict(info["episode"])))
                if world == render_world:
                    monitor.refresh(world, env)
                if terminated or truncated:
                    states[world], _ = env.reset()
            if sync := server.sync(step, agents):
                sync_log.writerow(sync)
            for agent in agents.values():
                agent.learn(step)
            monitor.refresh()
            if step % config.eval_interval == 0 or step == config.steps_per_world:
                world_metrics = _record_evaluation(config, agents, device, total_steps, completed, server,
                                                   curve, evaluation_log, learning_log, monitor)
                checkpoint = dict(config=asdict(config), environment_steps=total_steps,
                                  models={world: agent.online.state_dict() for world, agent in agents.items()},
                                  actions={world: agent.actions for world, agent in agents.items()})
                temporary = output / "checkpoint.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / "checkpoint.pt")

    result = run_summary(config, curve, world_metrics, sum(agent.updates for agent in agents.values()))
    write_json(output / "summary.json", result)
    return result


def evaluate_checkpoint(checkpoint, output, overrides, world, render):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Config(**(data["config"] | overrides))
    if world and world not in config.worlds:
        raise ValueError(f"The checkpoint does not include world {world}.")
    device = set_device(config.device, config.tensor_threads)
    models = {}
    for label in (world,) if world else config.worlds:
        network = QNetwork(data["actions"][label]).to(device).eval()
        network.load_state_dict(data["models"][label])
        models[label] = network
    output.parent.mkdir(parents=True, exist_ok=True)
    with csv_log(output, EVAL_COLUMNS) as logger:
        rows = evaluate_models(config, models, device, data["environment_steps"], logger, render)
    return {world: episode_metrics(episodes) for world, episodes in rows.items()}
