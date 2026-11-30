"""Plotting utilities for Rescue-RL experiment CSVs.

Turns CSV outputs from src/experiments.py into publication-ready figures:
learning curves (mean +/- std across seeds), bar charts for E1-E4, and
Q-learning vs SARSA training visit-count heatmaps around initial fire cells.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.geometry import Layout, get_default_layout

DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_FIGURES_DIR = Path("results") / "figures"

AGENT_LABELS: dict[str, str] = {
    "random": "Random",
    "greedy": "Greedy",
    "qlearning": "Q-learning",
    "sarsa": "SARSA",
}

AGENT_COLORS: dict[str, str] = {
    "random": "#7f7f7f",
    "greedy": "#2ca02c",
    "qlearning": "#1f77b4",
    "sarsa": "#d62728",
}

FIG_DPI = 150


def _agg_mean_std(
    df: pd.DataFrame, group_cols: list[str], metric: str
) -> pd.DataFrame:
    """Compute mean and std across seeds for a metric, filling NaN std with 0."""
    grouped = df.groupby(group_cols)[metric].agg(["mean", "std"]).reset_index()
    grouped["std"] = grouped["std"].fillna(0.0)
    return grouped


def _clipped_rate_yerr(means: list[float], stds: list[float]) -> np.ndarray:
    """Clip symmetric +/- std error bars so percentage rates stay within [0, 100]."""
    m = np.asarray(means, dtype=np.float64)
    s = np.asarray(stds, dtype=np.float64)
    lower = np.minimum(s, np.maximum(0.0, m))
    upper = np.minimum(s, np.maximum(0.0, 100.0 - m))
    return np.vstack([lower, upper])


def _plot_grouped_bars(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    x_vals: list[object],
    x_labels: list[str],
    agents: list[str],
    metric: str,
    ylabel: str,
    title: str,
    scale: float = 1.0,
    clip_rates: bool = False,
) -> None:
    """Draw grouped bars with +/- 1 std error bars across seeds."""
    x = np.arange(len(x_vals))
    width = 0.78 / max(1, len(agents))
    stats = _agg_mean_std(df, [x_col, "agent"], metric)

    for idx, agent in enumerate(agents):
        means, stds = [], []
        for xv in x_vals:
            sub = stats[(stats[x_col] == xv) & (stats["agent"] == agent)]
            means.append(float(sub["mean"].iloc[0]) * scale if len(sub) else 0.0)
            stds.append(float(sub["std"].iloc[0]) * scale if len(sub) else 0.0)
        yerr = _clipped_rate_yerr(means, stds) if clip_rates else stds
        offset = (idx - (len(agents) - 1) / 2.0) * width
        ax.bar(
            x + offset, means, width, yerr=yerr, capsize=3,
            label=AGENT_LABELS.get(agent, agent),
            color=AGENT_COLORS.get(agent), alpha=0.9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()


def plot_learning_curves(results_dir: Path, out_dir: Path) -> Path | None:
    """Plot E1 learning curves (eval success, eval return, train fire-death rate)."""
    csv_path = results_dir / "e1_learning_curves.csv"
    if not csv_path.is_file():
        return None

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    specs = [
        ("eval_success_rate", "Eval Success Rate (%)", "Greedy Eval Success Rate", 100.0, True),
        ("eval_mean_return", "Eval Mean Return", "Greedy Eval Return", 1.0, False),
        ("train_fire_death_rate", "Train Fire-Death Rate (%)", "Training Fire-Death Rate (H1)", 100.0, True),
    ]

    for ax, (metric, ylabel, title, scale, is_rate) in zip(axes, specs):
        stats = _agg_mean_std(df, ["agent", "episode"], metric)
        for agent in ("qlearning", "sarsa"):
            sub = stats[stats["agent"] == agent].sort_values("episode")
            ep = sub["episode"].to_numpy()
            mean = sub["mean"].to_numpy() * scale
            std = sub["std"].to_numpy() * scale
            low = np.clip(mean - std, 0.0, 100.0) if is_rate else mean - std
            high = np.clip(mean + std, 0.0, 100.0) if is_rate else mean + std
            color = AGENT_COLORS[agent]
            ax.plot(ep, mean, label=AGENT_LABELS[agent], color=color, linewidth=2)
            ax.fill_between(ep, low, high, color=color, alpha=0.2)
        ax.set_xlabel("Training Episode")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()

    fig.tight_layout()
    out_path = out_dir / "fig_learning_curves.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_e1_bars(results_dir: Path, out_dir: Path) -> Path | None:
    """Plot E1 comparison bar chart across Random, Greedy, Q-learning, and SARSA."""
    csv_path = results_dir / "e1_summary.csv"
    if not csv_path.is_file():
        return None

    df = pd.read_csv(csv_path)
    order = [a for a in ("random", "greedy", "qlearning", "sarsa") if a in set(df["agent"])]
    stats = df.groupby("agent")[
        ["success_rate", "mean_return", "fire_death_rate", "oxygen_death_rate"]
    ].agg(["mean", "std"]).fillna(0.0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    labels = [AGENT_LABELS[a] for a in order]
    colors = [AGENT_COLORS[a] for a in order]
    x = np.arange(len(order))

    for ax, metric, title, ylabel, scale, is_rate in (
        (axes[0], "success_rate", "E1: Success Rate", "Success Rate (%)", 100.0, True),
        (axes[1], "mean_return", "E1: Mean Return", "Mean Return", 1.0, False),
    ):
        means = [float(stats.loc[a, (metric, "mean")]) * scale for a in order]
        stds = [float(stats.loc[a, (metric, "std")]) * scale for a in order]
        yerr = _clipped_rate_yerr(means, stds) if is_rate else stds
        ax.bar(x, means, yerr=yerr, capsize=4, color=colors, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    width = 0.35
    fire_m = [float(stats.loc[a, ("fire_death_rate", "mean")]) * 100 for a in order]
    fire_s = [float(stats.loc[a, ("fire_death_rate", "std")]) * 100 for a in order]
    oxy_m = [float(stats.loc[a, ("oxygen_death_rate", "mean")]) * 100 for a in order]
    oxy_s = [float(stats.loc[a, ("oxygen_death_rate", "std")]) * 100 for a in order]
    axes[2].bar(
        x - width / 2, fire_m, width, yerr=_clipped_rate_yerr(fire_m, fire_s),
        capsize=3, label="Fire death", color="#d62728", alpha=0.85,
    )
    axes[2].bar(
        x + width / 2, oxy_m, width, yerr=_clipped_rate_yerr(oxy_m, oxy_s),
        capsize=3, label="Oxygen death", color="#9467bd", alpha=0.85,
    )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Death Rate (%)")
    axes[2].set_title("E1: Eval Deaths by Cause")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend()

    fig.tight_layout()
    out_path = out_dir / "fig_e1_comparison.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_e2_bars(results_dir: Path, out_dir: Path) -> Path | None:
    """Plot E2 Q-learning hyperparameter sensitivity bar charts for alpha and eps_decay."""
    csv_path = results_dir / "e2_summary.csv"
    if not csv_path.is_file():
        return None

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    alpha_df = df[np.isclose(df["eps_decay"], config.EPS_DECAY)]
    alphas = sorted(alpha_df["alpha"].unique().tolist())
    alpha_labels = [
        f"{a:g}\n(default)" if np.isclose(a, config.ALPHA) else f"{a:g}"
        for a in alphas
    ]
    _plot_grouped_bars(
        axes[0], alpha_df, "alpha", alphas, alpha_labels,
        ["qlearning"], "success_rate", "Success Rate (%)",
        f"E2: Q-learning Learning Rate (decay={config.EPS_DECAY})",
        scale=100.0, clip_rates=True,
    )

    decay_df = df[np.isclose(df["alpha"], config.ALPHA)]
    decays = sorted(decay_df["eps_decay"].unique().tolist())
    decay_labels = [
        f"{d:g}\n(default)" if np.isclose(d, config.EPS_DECAY) else f"{d:g}"
        for d in decays
    ]
    _plot_grouped_bars(
        axes[1], decay_df, "eps_decay", decays, decay_labels,
        ["qlearning"], "success_rate", "Success Rate (%)",
        f"E2: Q-learning Epsilon Decay (alpha={config.ALPHA})",
        scale=100.0, clip_rates=True,
    )

    fig.tight_layout()
    out_path = out_dir / "fig_e2_hyperparams.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_e3_bars(results_dir: Path, out_dir: Path) -> Path | None:
    """Plot E3 Q-learning reward shaping off vs on bar charts."""
    csv_path = results_dir / "e3_summary.csv"
    if not csv_path.is_file():
        return None

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    _plot_grouped_bars(
        axes[0], df, "shaping", [False, True], ["Shaping Off (E1)", "Shaping On"],
        ["qlearning"], "success_rate", "Success Rate (%)",
        "E3: Q-learning Shaping — Success Rate", scale=100.0, clip_rates=True,
    )
    _plot_grouped_bars(
        axes[1], df, "shaping", [False, True], ["Shaping Off (E1)", "Shaping On"],
        ["qlearning"], "mean_return", "Mean Unshaped Return",
        "E3: Q-learning Shaping — Mean Return", scale=1.0, clip_rates=False,
    )

    fig.tight_layout()
    out_path = out_dir / "fig_e3_shaping.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_e4_bars(results_dir: Path, out_dir: Path) -> Path | None:
    """Plot E4 fire-scale degradation bar charts across E4_FIRE_SCALES."""
    csv_path = results_dir / "e4_summary.csv"
    if not csv_path.is_file():
        return None

    df = pd.read_csv(csv_path)
    scales = sorted(df["fire_scale"].unique().tolist())
    scale_labels = [f"{s:g}" for s in scales]
    agents = [a for a in ("random", "greedy", "qlearning", "sarsa") if a in set(df["agent"])]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    _plot_grouped_bars(
        axes[0], df, "fire_scale", scales, scale_labels, agents,
        "success_rate", "Success Rate (%)", "E4: Success Rate vs FIRE_SCALE",
        scale=100.0, clip_rates=True,
    )
    _plot_grouped_bars(
        axes[1], df, "fire_scale", scales, scale_labels, agents,
        "fire_death_rate", "Eval Fire-Death Rate (%)", "E4: Fire Deaths vs FIRE_SCALE",
        scale=100.0, clip_rates=True,
    )

    fig.tight_layout()
    out_path = out_dir / "fig_e4_fire_scale.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def _annotate_grid_symbols(
    ax: plt.Axes,
    layout: Layout,
    values: np.ndarray,
    is_diff: bool = False,
    dark_threshold: float | None = None,
) -> None:
    """Overlay terrain tags (S, A, V, F, R, #) and fire outlines on 10x10 heatmap."""
    victim_set = set(layout.victim_cells)
    fire_set = set(layout.initial_fire_cells)
    for r in range(layout.rows):
        for c in range(layout.cols):
            pos = (r, c)
            if pos in layout.walls:
                ax.add_patch(patches.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#2b2b2b"))
                ax.text(c, r, "#", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
                continue

            tag = ""
            if pos == layout.S:
                tag = "S"
            elif pos == layout.A:
                tag = "A"
            elif pos in victim_set:
                tag = "V"
            elif pos in fire_set:
                tag = "F"
                ax.add_patch(
                    patches.Rectangle(
                        (c - 0.48, r - 0.48), 0.96, 0.96,
                        fill=False, edgecolor="#ff2a2a", linewidth=1.6,
                    )
                )
            elif pos in layout.rubble:
                tag = "R"

            val_str = f"{values[r, c]:+.0f}" if is_diff else f"{values[r, c]:.0f}"
            label = f"{tag}\n{val_str}" if tag else val_str
            is_dark = (
                dark_threshold is not None
                and float(np.log1p(max(0.0, values[r, c]))) > dark_threshold
            )
            txt_color = "white" if is_dark else "black"
            ax.text(c, r, label, ha="center", va="center", fontsize=6.2, color=txt_color)


def plot_visit_heatmaps(results_dir: Path, out_dir: Path) -> Path | None:
    """Plot Q-learning vs SARSA mean training visit heatmaps around fire cells."""
    csv_path = results_dir / "e1_visit_counts.csv"
    if not csv_path.is_file():
        return None

    df = pd.read_csv(csv_path)
    layout = get_default_layout()
    grids: dict[str, np.ndarray] = {}
    for algo in ("qlearning", "sarsa"):
        sub = df[df["agent"] == algo].groupby(["row", "col"])["visits"].mean().reset_index()
        grid = np.zeros((layout.rows, layout.cols), dtype=np.float64)
        for _, row in sub.iterrows():
            grid[int(row["row"]), int(row["col"])] = float(row["visits"])
        grids[algo] = grid

    vmax_log = float(np.log1p(max(grids["qlearning"].max(), grids["sarsa"].max())))
    diff_grid = grids["qlearning"] - grids["sarsa"]
    diff_abs = float(np.max(np.abs(diff_grid))) or 1.0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, algo in zip(axes[:2], ("qlearning", "sarsa")):
        im = ax.imshow(np.log1p(grids[algo]), cmap="YlOrRd", vmin=0.0, vmax=vmax_log)
        _annotate_grid_symbols(ax, layout, grids[algo], is_diff=False, dark_threshold=0.65 * vmax_log)
        ax.set_title(f"{AGENT_LABELS[algo]} Mean Visits (log scale)")
        ax.set_xticks(range(layout.cols))
        ax.set_yticks(range(layout.rows))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    im_diff = axes[2].imshow(diff_grid, cmap="coolwarm", vmin=-diff_abs, vmax=diff_abs)
    _annotate_grid_symbols(axes[2], layout, diff_grid, is_diff=True)
    axes[2].set_title("Visit Diff (Q-learning - SARSA)")
    axes[2].set_xticks(range(layout.cols))
    axes[2].set_yticks(range(layout.rows))
    fig.colorbar(im_diff, ax=axes[2], fraction=0.046, pad=0.04)

    # Print H1 fire-proximity summary (visits to cells within Manhattan 1 of initial fire)
    fire_nbrs = {
        nbr
        for f in layout.initial_fire_cells
        for nbr in (f, *layout.neighbors4(f))
        if nbr not in layout.walls
    }
    q_near = sum(grids["qlearning"][r, c] for r, c in fire_nbrs)
    s_near = sum(grids["sarsa"][r, c] for r, c in fire_nbrs)
    print(f"H1 fire-zone mean visits/seed: Q-learning={q_near:.1f}, SARSA={s_near:.1f}")

    fig.tight_layout()
    out_path = out_dir / "fig_visit_heatmap.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def generate_all_plots(results_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all figures whose corresponding CSV files exist."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plotters = (
        plot_learning_curves,
        plot_e1_bars,
        plot_e2_bars,
        plot_e3_bars,
        plot_e4_bars,
        plot_visit_heatmaps,
    )
    saved: list[Path] = []
    for fn in plotters:
        path = fn(results_dir, out_dir)
        if path is not None:
            saved.append(path)
            print(f"Saved figure -> {path}")
    if not saved:
        print(f"No experiment CSVs found in {results_dir}; run python -m src.experiments first.")
    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for figure generation."""
    parser = argparse.ArgumentParser(description="Generate Rescue-RL figures from experiment CSVs.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory with CSVs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Directory for PNG figures.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for turning experiment CSVs into figures."""
    args = parse_args(argv)
    generate_all_plots(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
