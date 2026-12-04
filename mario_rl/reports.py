import csv
import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, fields
from statistics import mean, stdev

from .config import Config
from .environment import Episode


EPISODE_COLUMNS = [field.name for field in fields(Episode)]
METRICS = (
    "clear_rate", "death_rate", "timeout_rate", "mean_normalized_distance", "mean_farthest_x",
    "mean_return", "mean_environment_return", "mean_stall_ratio", "mean_no_progress_ratio", "mean_clear_steps",
)
LEARNING_COLUMNS = (
    "environment_steps", "training_episodes", "world", *METRICS, "sync_count", "transfer_bytes",
    "clear_rate_change_per_sync", "distance_change_per_sync",
)
REPORT_CURVES = ("clear_rate", "mean_normalized_distance", "death_rate", "mean_no_progress_ratio")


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
        mean_no_progress_ratio=mean(ep.no_progress_ratio for ep in episodes),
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
        values = [value for row in rows if (value := row.get(metric)) is not None]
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
    metrics = dict.fromkeys(METRICS)
    for _, _, _, result in results:
        metrics.update(dict.fromkeys(key for key in result if key not in ("worst_world", "worlds", "stop_reason")))
    for (method, mode), summaries in groups.items():
        group = dict(method=method, sync=mode, seeds=len(summaries))
        worlds = []
        for world in summaries[0]["worlds"]:
            world_metrics = _seed_statistics([run["worlds"][world] for run in summaries], METRICS)
            worlds.append(dict(group, world=world, **world_metrics))
        worst = min(worlds, key=lambda row: (row["clear_rate_mean"], row["mean_normalized_distance_mean"]))
        world_rows.extend(worlds)
        rows.append(dict(group, worst_world=worst["world"], **_seed_statistics(summaries, metrics)))

    runs = [dict(method=method, sync=mode, seed=seed)
            | dict.fromkeys(METRICS) | {k: v for k, v in run.items() if k != "worlds"}
            for method, mode, seed, run in results]
    for name, data in (("runs.csv", runs), ("summary.csv", rows), ("world_summary.csv", world_rows)):
        columns = dict.fromkeys(key for row in data for key in row)
        with csv_log(directory / name, columns) as writer:
            writer.writerows(data)


def summarize_runs(directory, output):
    from .plotting import plot_comparison

    results = []
    curves = defaultdict(list)
    seen = set()
    fixed_intervals = set()
    common_settings = None
    variable_fields = {"method", "sync_mode", "seed", "sync_interval", "sync_threshold"}
    if not directory.is_dir():
        raise ValueError(f"Run directory does not exist: {directory}")
    for config_path in sorted(directory.rglob("config.json")):
        run = config_path.parent
        summary_path = run / "summary.json"
        if not summary_path.is_file():
            raise ValueError(f"Incomplete run: {run}. Move unfinished runs outside the input directory.")
        config = asdict(Config.load(config_path))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        comparable_settings = {key: value for key, value in config.items() if key not in variable_fields}
        if common_settings is None:
            common_settings = comparable_settings
        elif common_settings != comparable_settings:
            raise ValueError(f"Run settings differ from the shared experimental settings: {run}")

        method, sync, seed = config["method"], config["sync_mode"], config["seed"]
        if sync == "threshold":
            sync = f"threshold:{config['sync_threshold']}"
        elif sync == "fixed":
            fixed_intervals.add(config["sync_interval"])
            if len(fixed_intervals) > 1:
                raise ValueError("Fixed-sync runs must use the same interval.")
        if (method, sync, seed) in seen:
            raise ValueError(f"Duplicate method, sync and seed: {method}/{sync}/{seed}")
        seen.add((method, sync, seed))

        worlds = len(config["worlds"])
        interval = worlds * config["eval_interval"]
        final_step = summary["environment_steps"]
        if config["until_plateau"]:
            complete = (summary.get("stop_reason") == "plateau"
                        and final_step >= interval * config["plateau_patience"] and final_step % interval == 0)
        else:
            complete = final_step == worlds * config["steps_per_world"]
        expected_steps = set(range(0, final_step, interval)) | {final_step}
        with (run / "learning.csv").open(encoding="utf-8", newline="") as stream:
            learning = {int(row["environment_steps"]): row for row in csv.DictReader(stream) if row["world"] == "all"}
        if not complete or set(learning) != expected_steps:
            raise ValueError(f"Run is missing the expected evaluation checkpoints: {run}")

        results.append((method, sync, seed, summary))
        for steps, row in learning.items():
            curves[method, sync, steps].append(
                {metric: float(value) for metric in REPORT_CURVES if (value := row.get(metric))}
            )

    if not results:
        raise ValueError(f"No completed run folders found in {directory}")
    rows = [dict(method=method, sync=sync, environment_steps=steps, **_seed_statistics(samples, REPORT_CURVES))
            for (method, sync, steps), samples in sorted(curves.items())]
    output.mkdir(parents=True, exist_ok=False)
    report_matrix(output, results)
    with csv_log(output / "learning_summary.csv", rows[0].keys()) as writer:
        writer.writerows(rows)
    plot_comparison(rows, REPORT_CURVES, output / "learning_curves.png")
