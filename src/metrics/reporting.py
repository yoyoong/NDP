"""Repeat aggregation and diagnostic plots for evaluated predictions."""
from __future__ import annotations

import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .regression import point_regression_metrics, regression_metrics_from_summary

METRICS = ("r2", "mae", "rmse", "gaussian_nll", "interval_coverage",
           "mean_interval_width", "mean_predictive_std")
CONTEXT_COLUMNS = ("task_id", "task_label", "context_repeat", "context_type", "context_num",
                   "context_percentage", "actual_context_percentage", "context_size",
                   "row_id", "condition", "observed_yield")

# Muted blue, sage, terracotta, violet, ochre and slate. A task keeps its color
# across the parity, error and uncertainty figures; line styles encode metrics.
PLOT_COLORS = ("#587B96", "#729487", "#B18475", "#91839C", "#B09B69", "#758B91")


def _publication_style():
    """Prefer Arial, but keep evaluation usable on hosts without that font."""
    from matplotlib import font_manager

    family = "Arial"
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError:
        # Explicit paths also work when fontconfig or its cache omits fonts
        # installed on a cluster node. Project-local fonts allow portable runs.
        root = Path(__file__).resolve().parents[2]
        font_dirs = (
            root / "fonts", root / "assets" / "fonts",
            Path.home() / ".fonts", Path.home() / ".local" / "share" / "fonts",
            Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
        )
        candidates = set(font_manager.findSystemFonts())
        for directory in font_dirs:
            if directory.is_dir():
                candidates.update(str(path) for path in directory.rglob("*")
                                  if path.suffix.lower() in {".ttf", ".otf", ".ttc"})
        for filename in sorted(candidates):
            name = Path(filename).stem.lower().replace("-", "").replace("_", "")
            if "arial" in name or "liberationsans" in name:
                try:
                    font_manager.fontManager.addfont(filename)
                except (OSError, RuntimeError):
                    # One missing, unreadable or invalid file must not prevent
                    # other installed fonts from being tried.
                    continue
        try:
            font_manager.findfont("Arial", fallback_to_default=False)
        except ValueError:
            try:
                font_manager.findfont("Liberation Sans", fallback_to_default=False)
                family = "Liberation Sans"
            except ValueError:
                # DejaVu Sans ships with Matplotlib, so no system install is
                # needed to finish saving the evaluation figures.
                family = "DejaVu Sans"
            warnings.warn(
                f"Arial is unavailable; using {family} for evaluation figures. "
                "To use Arial, place Arial TTF files in the project's fonts/ "
                "directory or install them in a system/user font directory.",
                RuntimeWarning, stacklevel=2,
            )

    return {
        "font.family": family, "font.sans-serif": [family], "font.size": 9,
        "axes.labelsize": 10, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.titlepad": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.title_fontsize": 9,
        "text.usetex": False, "text.color": "#333333",
        "axes.labelcolor": "#333333", "axes.edgecolor": "#555555",
        "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": False,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": .8, "ytick.major.width": .8,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "savefig.dpi": 600,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }


def _save_figure(fig, output, stem):
    """Save one raster preview and one vector export per distinct figure."""
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=600,
                    bbox_inches="tight", pad_inches=.08, facecolor="white")


def aggregate_task_predictions(task, rows, interval_level, variance_floor):
    """Match the original evaluator: pool available repeats by experimental row.

    Every repeat has the same number of samples, so the pooled sample mean is
    the mean of its repeat predictions. Pooling also retains within-repeat and
    between-Context variation for intervals and uncertainty metrics. A row can
    be a held-out Target in some repeats and Context in others; only its actual
    held-out predictions are included here.
    """
    by_level = {}
    for row in rows:
        key = (row.get("context_type","percentages"), row.get("context_num",row["context_percentage"]))
        by_level.setdefault(key, []).append(row)
    row_ids = task["row_id"].detach().cpu().tolist()
    predictions, summary = [], []
    alpha = (1 - interval_level) / 2
    for (kind, level), repeats in by_level.items():
        points = {}
        for row in repeats:
            for column, target in enumerate(row["target_indices"].tolist()):
                point = points.setdefault(row_ids[target], {
                    "condition": task["condition_labels"][target],
                    "truth": row["truth"][column], "samples": [],
                })
                point["samples"].append(row["samples"][:, column])
        info = {
            "task_id": task["task_id"], "task_label": task.get("task_label", task["task_id"]),
            "context_type":kind,"context_num":level,
            "context_percentage":repeats[0]["context_percentage"],
            "actual_context_percentage":100.*repeats[0]["context_size"]/len(row_ids),
            "context_size": repeats[0]["context_size"],
            "finetune_applied": any(row["finetune_applied"] for row in repeats),
        }
        task_predictions = []
        for row_id, point in sorted(points.items()):
            samples = np.concatenate(point["samples"])
            lower, upper = np.quantile(samples, [alpha, 1 - alpha])
            mean, std = float(samples.mean()), float(samples.std())
            task_predictions.append({
                **info, "row_id": row_id, "condition": point["condition"],
                "true_yield": float(point["truth"]), "n_repeats": len(point["samples"]),
                "prediction_mean": mean, "prediction_std": std,
                # Retain the old Test/NDP column names for downstream readers.
                "predicted_yield": mean, "std": std,
                "lower": float(lower), "upper": float(upper),
                "sample_boundary_fraction": float(((samples == 0) | (samples == 1)).mean()),
            })
        frame = pd.DataFrame(task_predictions)
        scores = regression_metrics_from_summary(
            frame.true_yield, frame.prediction_mean, frame.prediction_std,
            frame.lower, frame.upper, variance_floor,
        )
        summary.append({
            **info, "context_repeats": len(repeats), "target_points": len(frame), **scores,
            "sample_boundary_fraction": float(frame.sample_boundary_fraction.mean()),
        })
        predictions.extend(task_predictions)
    return predictions, summary


def write_yield_tables(predictions, by_task, contexts, output, *, finetune, variance_floor=1e-4):
    """Score all evaluated rows together, separately for each Context level.

    Repeats have already been pooled per experimental row. Task scores remain
    available in metrics_by_task.csv and do not enter the dataset-wide scores.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = predictions.drop(columns=["predicted_yield", "std", "context_percentage"], errors="ignore")
    if finetune:
        predictions.to_csv(output / "predictions.csv", index=False)
        contexts.drop(columns=["context_percentage"],errors="ignore").to_csv(output / "contexts.csv", index=False)
        by_task.drop(columns=["context_percentage"],errors="ignore").to_csv(output / "metrics_by_task.csv", index=False)
        rows = []
        for (kind, level), group in predictions.groupby(["context_type","context_num"], sort=True):
            scores = regression_metrics_from_summary(
                group.true_yield, group.prediction_mean, group.prediction_std,
                group.lower, group.upper, variance_floor,
            )
            rows.append({"context_type":kind,"context_num":level,"n_tasks":group.task_id.nunique(),
                         "target_points": len(group),
                         **{name: scores[name] for name in METRICS}})
        summary = pd.DataFrame(rows)
        summary.to_csv(output / "metrics_summary.csv", index=False)
    else:
        predictions = predictions.drop(columns=["task_id", "task_label", "context_percentage",
            "context_type", "context_num", "actual_context_percentage", "context_size", "finetune_applied"], errors="ignore")
        predictions.to_csv(output / "predictions.csv", index=False)
        scores = regression_metrics_from_summary(predictions.true_yield, predictions.prediction_mean,
            predictions.prediction_std, predictions.lower, predictions.upper, variance_floor)
        summary = pd.DataFrame([{"target_points": len(predictions), **scores}])
        summary.to_csv(output / "metrics.csv", index=False)
    return summary


def make_general_yield_plots(predictions, metrics, output):
    """A single parity plot for general prediction; no Context comparison curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_publication_style()):
        fig, ax = plt.subplots(figsize=(4.1, 4.1), layout="constrained")
        try:
            ax.scatter(predictions.true_yield, predictions.prediction_mean, s=10, alpha=.55,
                       color=PLOT_COLORS[0], linewidths=0, rasterized=True)
            ax.plot([0, 1], [0, 1], "--", color="#707070", linewidth=.9)
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="True yield", ylabel="Predicted yield",
                   title=f"General yield prediction (n = {len(predictions)})")
            scores = metrics.iloc[0]
            ax.text(.05, .95, f"R² = {scores.r2:.3f}\nMAE = {scores.mae:.3f}\nRMSE = {scores.rmse:.3f}",
                    va="top", transform=ax.transAxes, fontsize=8)
            _save_figure(fig, output, "predicted_vs_true")
        finally:
            plt.close(fig)


def make_finetune_yield_plots(predictions, metrics, output):
    """Arial-preferred, muted task colors and publication prediction exports.

    Keep every Context level for a task on one row, expanding the figure width
    to fit all columns. Paginate across tasks, with at most eight tasks per page.
    Append a pooled scatter row for all evaluated targets on the final page.
    All styling is local to this call rather than changing other plotting code.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    levels = sorted(metrics.context_num.unique())
    kind = metrics.context_type.iloc[0]
    def level_label(value):
        return f"Fine-tune samples = {value:g}" if kind=="count" else f"Fine-tune = {value:g}%"
    tasks = list(dict.fromkeys(predictions.task_id))
    task_colors = {task_id: PLOT_COLORS[i % len(PLOT_COLORS)] for i, task_id in enumerate(tasks)}
    markers = ("o", "s", "^", "D", "v", "P", "X", "h")
    task_markers = {task_id: markers[i % len(markers)] for i, task_id in enumerate(tasks)}
    ncols = len(levels)
    tasks_per_page = 8
    with plt.rc_context(_publication_style()):
        for page, page_start in enumerate(range(0, len(tasks), tasks_per_page), start=1):
            page_tasks = tasks[page_start:page_start + tasks_per_page]
            final_page = page_start + tasks_per_page >= len(tasks)
            nrows = len(page_tasks) + int(final_page)
            fig, axes = plt.subplots(
                nrows, ncols, squeeze=False,
                figsize=(2.5 * ncols, 2.9 * nrows), layout="constrained",
            )
            try:
                for ax in axes.flat:
                    ax.set_axis_off()
                for task_row, task_id in enumerate(page_tasks):
                    for index, level in enumerate(levels):
                        ax = axes[task_row, index]
                        selected = predictions[(predictions.task_id == task_id) &
                                               (predictions.context_num == level)]
                        scores = metrics[(metrics.task_id == task_id) &
                                         (metrics.context_num == level)]
                        if selected.empty or scores.empty:
                            continue
                        ax.set_axis_on()
                        ax.scatter(selected.true_yield, selected.prediction_mean,
                                   s=10, alpha=.55, color=task_colors[task_id],
                                   linewidths=0, rasterized=True, zorder=2)
                        ax.plot([0, 1], [0, 1], linestyle="--", color="#707070",
                                linewidth=.9, zorder=1)
                        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
                               xlabel="True yield", ylabel="Predicted yield",
                               xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
                        label = textwrap.fill(str(selected.task_label.iloc[0]), width=32,
                                              break_long_words=False, break_on_hyphens=False)
                        ax.set_title(f"{label}\n{level_label(level)} (K = {int(scores.context_size.iloc[0])})")
                        ax.text(.05, .95, f"R² = {scores.r2.iloc[0]:.3f}\nMAE = {scores.mae.iloc[0]:.3f}",
                                va="top", transform=ax.transAxes, fontsize=8,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=2))
                if final_page:
                    for index, level in enumerate(levels):
                        selected = predictions[predictions.context_num == level]
                        if selected.empty:
                            continue
                        scores = point_regression_metrics(selected.true_yield, selected.prediction_mean)
                        ax = axes[-1, index]
                        ax.set_axis_on()
                        ax.scatter(selected.true_yield, selected.prediction_mean,
                                   s=10, alpha=.55, color=[task_colors[task_id] for task_id in selected.task_id],
                                   linewidths=0, rasterized=True, zorder=2)
                        ax.plot([0, 1], [0, 1], linestyle="--", color="#707070",
                                linewidth=.9, zorder=1)
                        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
                               xlabel="True yield", ylabel="Predicted yield",
                               xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
                        ax.set_title(f"All targets (n = {len(selected)})\n{level_label(level)}")
                        ax.text(.05, .95, f"R² = {scores['r2']:.3f}\nMAE = {scores['mae']:.3f}\nRMSE = {scores['rmse']:.3f}",
                                va="top", transform=ax.transAxes, fontsize=8,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=2))
                stem = "predicted_vs_true" if page == 1 else f"predicted_vs_true_page_{page}"
                _save_figure(fig, output, stem)
            finally:
                plt.close(fig)
        if ncols < 2:
            return
        for columns, ylabel, stem in (
            (["r2"], "R²", "finetune_samples_vs_r2"),
            (["mae", "rmse"], "Prediction error", "finetune_samples_vs_error"),
            (["mean_predictive_std"], "Predictive standard deviation", "uncertainty_vs_finetune_samples"),
        ):
            fig, ax = plt.subplots(figsize=(5.2, 3.7), layout="constrained")
            try:
                task_handles = []
                for task_id, task_scores in metrics.groupby("task_id", sort=False):
                    task_scores = task_scores.sort_values("context_num")
                    color, marker = task_colors[task_id], task_markers[task_id]
                    label = " ".join(str(task_scores.task_label.iloc[0]).splitlines())
                    task_handles.append(Line2D([], [], color=color, marker=marker, linestyle="none",
                                               markersize=4, label=label))
                    for name in columns:
                        ax.plot(task_scores.context_num, task_scores[name],
                                marker=marker, linestyle="--" if name == "rmse" else "-",
                                color=color, linewidth=1.3, markersize=4,
                                markerfacecolor="white", markeredgewidth=1, clip_on=False)
                ax.set(xlabel="Fine-tune samples" if kind=="count" else "Fine-tune samples (%)", ylabel=ylabel, xticks=levels)
                ax.set_xticklabels([f"{level:g}" for level in levels],
                                   rotation=45, ha="right", rotation_mode="anchor")
                ax.grid(axis="y", color="#E5E5E5", linewidth=.6)
                ax.margins(x=.04, y=.12)
                if len(columns) > 1:
                    metric_handles = [Line2D([], [], color="#555555",
                                            linestyle="--" if name == "rmse" else "-",
                                            linewidth=1.3, label=name.upper()) for name in columns]
                    metric_legend = ax.legend(handles=metric_handles, loc="upper right", frameon=False,
                                              ncol=len(columns), handlelength=2.2)
                    ax.add_artist(metric_legend)
                ax.legend(handles=task_handles, loc="upper left", bbox_to_anchor=(0, -.26),
                          borderaxespad=0, frameon=False, handletextpad=.5)
                _save_figure(fig, output, stem)
            finally:
                plt.close(fig)
