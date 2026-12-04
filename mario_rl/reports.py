import csv
import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import fields
from statistics import mean, stdev

from .environment import Episode


EPISODE_COLUMNS = [field.name for field in fields(Episode)]
METRICS = (
    "clear_rate", "death_rate", "timeout_rate", "mean_normalized_distance", "mean_farthest_x",
    "mean_return", "mean_environment_return", "mean_stall_ratio", "mean_clear_steps",
)
LEARNING_COLUMNS = (
    "environment_steps", "training_episodes", "world", *METRICS, "sync_count", "transfer_bytes",
    "clear_rate_change_per_sync", "distance_change_per_sync",
)


@contextmanager
def csv_log(path, columns):
    with path.open("x", encoding="utf-8", newline="", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        yield writer


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def episode_metrics(episodes):
    clear_steps = [ep.steps for ep in episodes if ep.clear]
    return dict(
        clear_rate=mean(ep.clear for ep in episodes),
        death_rate=mean(ep.death for ep in episodes),
        timeout_rate=mean(ep.truncated for ep in episodes),
        mean_normalized_distance=mean(ep.normalized_distance for ep in episodes),
        mean_farthest_x=mean(ep.farthest_x for ep in episodes),
        mean_return=mean(ep.episode_return for ep in episodes),
        mean_environment_return=mean(ep.environment_return for ep in episodes),
        mean_stall_ratio=mean(ep.stall_ratio for ep in episodes),
        mean_clear_steps=mean(clear_steps) if clear_steps else None,
    )


def run_summary(config, curve, world_rows, total_updates):
    final = curve[-1]
    reached = next((row for row in curve if row["clear_rate"] >= config.clear_threshold), None)
    result = {key: final[key] for key in (*METRICS, "environment_steps", "training_episodes", "sync_count", "transfer_bytes")}
    result["updates"] = total_updates
    result["steps_to_threshold"] = reached["environment_steps"] if reached else None
    result["episodes_to_threshold"] = reached["training_episodes"] if reached else None
    for metric in ("clear_rate", "mean_normalized_distance"):
        area = sum(
            (right["environment_steps"] - left["environment_steps"]) * (left[metric] + right[metric]) / 2
            for left, right in zip(curve, curve[1:])
        )
        result[f"{metric}_auc"] = area / final["environment_steps"]
    worst = min(world_rows, key=lambda world: (world_rows[world]["clear_rate"], world_rows[world]["mean_normalized_distance"]))
    return dict(result, worst_world=worst, worlds=world_rows)


def _seed_statistics(rows, metrics):
    result = {}
    for metric in metrics:
        values = [row[metric] for row in rows if row[metric] is not None]
        result[f"{metric}_mean"] = mean(values) if values else None
        result[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        result[f"{metric}_n"] = len(values)
    return result


def report_matrix(directory, results):
    groups = defaultdict(list)
    for method, mode, seed, result in results:
        groups[method, mode].append(result)
    rows = []
    world_rows = []
    for (method, mode), summaries in groups.items():
        group = dict(method=method, sync=mode, seeds=len(summaries))
        worlds = []
        for world in summaries[0]["worlds"]:
            metrics = _seed_statistics([run["worlds"][world] for run in summaries], METRICS)
            worlds.append(dict(group, world=world, **metrics))
        worst = min(worlds, key=lambda row: (row["clear_rate_mean"], row["mean_normalized_distance_mean"]))
        world_rows.extend(worlds)
        metrics = [key for key in summaries[0] if key not in ("worst_world", "worlds")]
        rows.append(dict(group, worst_world=worst["world"], **_seed_statistics(summaries, metrics)))

    runs = [dict(method=method, sync=mode, seed=seed, **{k: v for k, v in run.items() if k != "worlds"})
            for method, mode, seed, run in results]
    for name, data in (("runs.csv", runs), ("summary.csv", rows), ("world_summary.csv", world_rows)):
        with csv_log(directory / name, data[0].keys()) as writer:
            writer.writerows(data)
