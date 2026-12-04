import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

from .config import Config, METHODS, SYNC_MODES, WORLDS


DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "baseline.json"


def add_training_arguments(parser):
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument("--steps-per-world", type=int, help="use a fixed training budget per world")
    stopping.add_argument("--until-plateau", action="store_true", default=None,
                          help="train until evaluation stops improving")
    parser.add_argument("--plateau-patience", type=int, help="number of evaluations without improvement")
    parser.add_argument("--plateau-min-distance-gain", type=float,
                        help="minimum increase in normalized distance when clear rate ties")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output", type=Path)


def parse_sync(label):
    if label in SYNC_MODES:
        return label, {}
    mode, separator, threshold = label.partition(":")
    if mode == "threshold" and separator and threshold.isascii() and threshold.isdecimal() and int(threshold) > 0:
        return mode, {"sync_threshold": int(threshold)}
    raise argparse.ArgumentTypeError("use none, fixed, threshold or threshold:<positive transition count>")


def new_output(name):
    return Path("runs") / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"


def specified(args, *names):
    return {name: value for name in names if (value := getattr(args, name)) is not None}


def run_matrix(args, config):
    from .reports import report_matrix
    from .runner import train

    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("matrix seeds must be distinct and non-negative")
    if len(set(args.methods)) != len(args.methods) or len(set(args.sync)) != len(args.sync):
        raise ValueError("matrix methods and sync settings must be distinct")
    runs = []
    for method in args.methods:
        for label in args.sync:
            mode, overrides = parse_sync(label)
            for seed in args.seeds:
                settings = replace(config, method=method, sync_mode=mode, seed=seed, **overrides)
                runs.append((method, label, settings))

    output = args.output or new_output("matrix")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Running {len(runs)} experiments in {output}", flush=True)
    results = []
    for method, label, settings in runs:
        run_path = output / f"{method}-{label.replace(':', '-')}-seed{settings.seed}"
        results.append((method, label, settings.seed, train(settings, run_path)))
    report_matrix(output, results)
    return output


def main():
    parser = argparse.ArgumentParser(description="Multi-agent Mario exploration benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train and evaluate one configuration")
    add_training_arguments(train_parser)
    train_parser.add_argument("--method", choices=METHODS)
    train_parser.add_argument("--sync", dest="sync_mode", choices=SYNC_MODES)
    train_parser.add_argument("--sync-interval", type=int)
    train_parser.add_argument("--sync-threshold", type=int)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--plot", action="store_true", help="show the live training charts")
    train_parser.add_argument("--render", nargs="?", const="first", choices=("first", *WORLDS), metavar="WORLD",
                              help="show a live game preview for a world (default: first configured world)")

    matrix_parser = commands.add_parser("matrix", help="compare methods, sync settings and seeds")
    add_training_arguments(matrix_parser)
    matrix_parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    matrix_parser.add_argument("--sync", nargs="+", default=("none", "fixed"))
    matrix_parser.add_argument("--seeds", nargs="+", type=int, default=(11, 22, 33))

    summary_parser = commands.add_parser("summarize", help="combine completed training runs for a report")
    summary_parser.add_argument("runs", type=Path, help="directory containing the run folders, including nested runs")
    summary_parser.add_argument("--output", type=Path)

    eval_parser = commands.add_parser("evaluate", help="run a saved model on held-out evaluation episodes")
    eval_parser.add_argument("checkpoint", type=Path)
    eval_parser.add_argument("--world", choices=WORLDS)
    eval_parser.add_argument("--episodes", dest="eval_episodes", type=int)
    eval_parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    eval_parser.add_argument("--render", action="store_true")
    eval_parser.add_argument("--output", type=Path)

    plot_parser = commands.add_parser("plot", help="draw charts from a run's CSV files")
    plot_parser.add_argument("run", type=Path)
    plot_parser.add_argument("--show", action="store_true", help="open the saved chart in a desktop window")
    plot_parser.add_argument("--watch", action="store_true", help="show and refresh the chart while CSV files change")

    args = parser.parse_args()
    try:
        if args.command == "plot":
            from .plotting import plot_run

            output = plot_run(args.run, show=args.show, watch=args.watch)
        elif args.command == "summarize":
            from .reports import summarize_runs

            output = args.output or new_output("summary")
            summarize_runs(args.runs, output)
        elif args.command == "evaluate":
            from .runner import evaluate_checkpoint

            output = args.output or new_output("evaluate") / "evaluation.csv"
            metrics = evaluate_checkpoint(args.checkpoint, output, specified(args, "eval_episodes", "device"),
                                          args.world, args.render)
            print(json.dumps(metrics, indent=2))
        else:
            overrides = specified(args, "device", "steps_per_world", "until_plateau",
                                  "plateau_patience", "plateau_min_distance_gain")
            if args.steps_per_world is not None:
                overrides["until_plateau"] = False
            if args.command == "matrix":
                output = run_matrix(args, Config.load(args.config, **overrides))
            else:
                from .runner import train

                overrides.update(specified(args, "method", "sync_mode", "sync_interval", "sync_threshold", "seed"))
                config = Config.load(args.config, **overrides)
                output = args.output or new_output(f"{config.method}-{config.sync_mode}-seed{config.seed}")
                render_world = config.worlds[0] if args.render == "first" else args.render
                train(config, output, show_plots=args.plot, render_world=render_world)
        print(f"Output: {output}")
    except (OSError, ValueError, TypeError, argparse.ArgumentTypeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
