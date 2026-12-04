import csv
from itertools import accumulate
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from time import monotonic

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


CSV_NAMES = ("training", "learning", "evaluation", "sync")
EVALUATION_METRICS = (
    ("Clear rate", "clear_rate", "clear"),
    ("Death rate", "death_rate", "death"),
    ("Distance", "mean_normalized_distance", "normalized_distance"),
    ("Stall ratio", "mean_stall_ratio", "stall_ratio"),
    ("No progress", "mean_no_progress_ratio", "no_progress_ratio"),
)


def _live_figure(title, size):
    from matplotlib import pyplot

    try:
        figure = pyplot.figure(figsize=size, layout="constrained")
    except ImportError as error:
        raise ValueError("A desktop Matplotlib backend is required to open a window.") from error
    if figure.canvas.required_interactive_framework is None:
        pyplot.close(figure)
        raise ValueError("A desktop Matplotlib backend is required to open a window.")
    figure.canvas.manager.set_window_title(title)
    return figure, pyplot


def _rolling_mean(values, window=20):
    totals = list(accumulate(values, initial=0.0))
    means = []
    for end in range(1, len(totals)):
        start = max(0, end - window)
        means.append((totals[end] - totals[start]) / (end - start))
    return means


def _read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        # A separate process can be in the middle of appending a row.
        return list(csv.DictReader(line for line in stream if line.endswith("\n")))


class RunPlots:
    def __init__(self, directory, *, show=False):
        self.directory = directory
        self.output = directory / "plots.png"
        self.pyplot = None
        if show:
            self.figure, self.pyplot = _live_figure(f"Mario metrics · {directory.name}", (11, 7))
        else:
            self.figure = Figure(figsize=(11, 7), layout="constrained")
            FigureCanvasAgg(self.figure)
        self.axes = self.figure.subplots(2, 2).ravel()
        self.signatures = {}
        self.rows = dict.fromkeys(CSV_NAMES, ())
        self.next_refresh = 0.0

    @property
    def visible(self):
        return self.pyplot is not None and self.pyplot.fignum_exists(self.figure.number)

    def refresh(self, *, force=False, save=True):
        now = monotonic()
        if not force and now < self.next_refresh:
            return
        self.next_refresh = now + 2
        changed = not self.signatures
        for name in CSV_NAMES:
            path = self.directory / f"{name}.csv"
            try:
                stat = path.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
            except FileNotFoundError:
                signature = None
            if name not in self.signatures or signature != self.signatures[name]:
                try:
                    self.rows[name] = _read_rows(path) if signature else ()
                except FileNotFoundError:
                    self.rows[name] = ()
                self.signatures[name] = signature
                changed = True
        if not changed:
            return
        self._draw()
        if save:
            self._save()
        if self.visible:
            self.figure.canvas.draw_idle()

    def _draw(self):
        episode_return, distance, evaluation, sync = self.axes
        titles = ("Training return", "Training distance", "Evaluation", "Replay transfer")
        latest = max((int(rows[-1]["environment_steps"]) for rows in self.rows.values() if rows), default=0)
        extent = max(1, latest)
        for axis, title in zip(self.axes, titles):
            axis.clear()
            axis.set_title(title, loc="left")
            axis.set_xlabel("Total training steps")
            axis.set_xlim(-0.02 * extent, 1.02 * extent)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            axis.grid(alpha=0.23)
        episode_return.set_ylabel("Episode return · 20-episode mean")
        distance.set_ylabel("Normalized distance · 20-episode mean")
        evaluation.set_ylabel("Share")
        sync.set_ylabel("Cumulative estimated MiB")
        for axis in (distance, evaluation):
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.set_ylim(-0.025, 1.025)

        by_world = {}
        for row in self.rows["training"]:
            by_world.setdefault(row["world"], []).append(row)
        for world, episodes in sorted(by_world.items()):
            steps = [int(row["environment_steps"]) for row in episodes]
            for axis, metric in ((episode_return, "episode_return"), (distance, "normalized_distance")):
                axis.plot(steps, _rolling_mean(float(row[metric]) for row in episodes), label=world, marker=".")
        if by_world:
            episode_return.legend(ncols=min(len(by_world), 4))
        else:
            episode_return.text(0.5, 0.5, "Waiting for training episodes", ha="center",
                                transform=episode_return.transAxes)

        checkpoints = [row for row in self.rows["learning"] if row["world"] == "all"]
        steps = [int(row["environment_steps"]) for row in checkpoints]
        last_step = steps[-1] if steps else -1
        pending = [row for row in self.rows["evaluation"] if int(row["environment_steps"]) > last_step]
        if pending:
            pending_step = max(int(row["environment_steps"]) for row in pending)
            pending = [row for row in pending if int(row["environment_steps"]) == pending_step]
        for label, metric, episode_metric in EVALUATION_METRICS:
            points = [(step, float(row[metric])) for step, row in zip(steps, checkpoints) if row.get(metric)]
            values = [row[episode_metric] for row in pending if row.get(episode_metric)]
            if points or values:
                line, = evaluation.plot([x for x, _ in points], [y for _, y in points], label=label, marker="o")
                if values:
                    partial_mean = (mean(value.lower() == "true" for value in values)
                                    if episode_metric in ("clear", "death") else mean(map(float, values)))
                    evaluation.plot(pending_step, partial_mean, marker="o", color=line.get_color(),
                                    markerfacecolor="none", linestyle="none")
        if evaluation.get_legend_handles_labels()[0]:
            evaluation.legend(ncols=2, fontsize="small")
        else:
            evaluation.text(0.5, 0.5, "Waiting for evaluation episodes", ha="center",
                            transform=evaluation.transAxes)

        sync_rows = self.rows["sync"]
        if sync_rows:
            sync.step([0, *(int(row["environment_steps"]) for row in sync_rows)],
                      [0, *accumulate(int(row["transfer_bytes"]) / 2**20 for row in sync_rows)], where="post")
        else:
            sync.text(0.5, 0.5, "No replay exchanges logged", ha="center", transform=sync.transAxes)

    def _save(self):
        with NamedTemporaryFile(dir=self.directory, prefix=".plots-", suffix=".png", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            self.figure.savefig(temporary, dpi=120)
            temporary.replace(self.output)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self):
        if self.visible:
            self.pyplot.close(self.figure)


class GamePreview:
    def __init__(self, world):
        self.world = world
        self.figure, self.pyplot = _live_figure(f"Mario · World {world}", (5.5, 5.5))
        self.axis = self.figure.subplots()
        self.axis.set_axis_off()
        self.image = None
        self.next_frame = 0.0

    @property
    def visible(self):
        return self.pyplot.fignum_exists(self.figure.number)

    def update(self, env, phase):
        frame = env.render()
        if self.image is None:
            self.image = self.axis.imshow(frame, interpolation="nearest")
        else:
            self.image.set_data(frame)
        title = f"{phase} · World {self.world}"
        if title != self.axis.get_title():
            self.axis.set_title(title)
        self.figure.canvas.draw_idle()

    def close(self):
        if self.visible:
            self.pyplot.close(self.figure)


class TrainingMonitor:
    def __init__(self, directory, *, show_plots, world):
        self.world = world
        self.plots = RunPlots(directory, show=show_plots)
        try:
            self.game = GamePreview(world) if world else None
        except Exception:
            self.plots.close()
            raise
        self.next_events = 0.0
        live = self.game or (self.plots if show_plots else None)
        if live:
            live.pyplot.show(block=False)

    def refresh(self, world=None, env=None, *, evaluating=False):
        self.plots.refresh()
        now = monotonic()
        if self.game and world == self.world and now >= self.game.next_frame and self.game.visible:
            self.game.update(env, "Evaluation" if evaluating else "Training")
            self.game.next_frame = now + 1 / 15
        if now >= self.next_events:
            window = self.plots if self.plots.visible else self.game
            if window and window.visible:
                window.figure.canvas.flush_events()
            self.next_events = now + 1 / 20

    def close(self):
        try:
            self.plots.refresh(force=True)
        finally:
            self.plots.close()
            if self.game:
                self.game.close()


def plot_run(directory, *, show=False, watch=False):
    if not directory.is_dir():
        raise ValueError(f"Run directory does not exist: {directory}")
    plots = RunPlots(directory, show=show or watch)
    try:
        plots.refresh(force=True, save=not watch)
        if watch:
            timer = plots.figure.canvas.new_timer(interval=1000)
            timer.add_callback(plots.refresh, save=False)
            timer.start()
            try:
                plots.pyplot.show()
            finally:
                timer.stop()
            return directory
        if show:
            plots.pyplot.show()
        return plots.output
    finally:
        plots.close()


def plot_comparison(rows, metrics, output):
    figure = Figure(figsize=(12, 7), layout="constrained")
    FigureCanvasAgg(figure)
    groups = {}
    for row in rows:
        groups.setdefault((row["method"], row["sync"]), []).append(row)
    group_sizes = {key: group[0]["clear_rate_n"] for key, group in groups.items()}
    titles = ("Clear rate", "Normalized distance", "Death rate", "No-progress ratio")
    axes = figure.subplots(2, 2, sharex=True).ravel()
    for axis, metric, title in zip(axes, metrics, titles):
        has_data = False
        for key, group in groups.items():
            method, sync = key
            shared = [row for row in group if row[f"{metric}_n"] == group_sizes[key]]
            has_data = has_data or bool(shared)
            axis.plot([row["environment_steps"] for row in shared],
                      [row[f"{metric}_mean"] for row in shared], marker=".", label=f"{method.upper()} / {sync}")
        axis.set_title(title, loc="left")
        axis.set_ylim(-0.025, 1.025)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.23)
        if not has_data:
            axis.text(0.5, 0.5, "No historical data for this metric", ha="center", transform=axis.transAxes)
    for axis in axes[2:]:
        axis.set_xlabel("Total training steps")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=min(4, len(groups)), title="Mean across training seeds")
    figure.savefig(output, dpi=140)
