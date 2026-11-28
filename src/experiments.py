"""Experiment runner for DESIGN.md section 10 (E1-E4) and Hypothesis H1.

Runs experiments E1 through E4 across N_SEEDS training seeds, logs summary
and learning-curve CSVs to results/, and records per-cell visit counts during
E1 training for the Q-learning vs SARSA fire-proximity heatmap.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.agents import GreedyAgent, QLearningAgent, RandomAgent, SarsaAgent
from src.env import RescueEnv
from src.evaluate import evaluate
from src.train import EVAL_SEED_BASE, build_learner

# DESIGN 10: Experiment parameter grids
E2_ALPHAS: tuple[float, ...] = (0.05, 0.1, 0.3)
E2_EPS_DECAYS: tuple[float, ...] = (0.999, 0.9995, 0.9999)
E3_SHAPING_OPTIONS: tuple[bool, ...] = (False, True)
E4_FIRE_SCALES: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)

# Smoke-run settings for quick verification without running full 30k x 5-seed sweeps
SMOKE_SEEDS = 2
SMOKE_EPISODES = 200
SMOKE_EVAL_EVERY = 100
SMOKE_EVAL_EPISODES = 20

DEFAULT_OUT_DIR = Path("results")


def _run_training_episode(
    env: RescueEnv,
    agent: QLearningAgent | SarsaAgent,
    visit_counts: np.ndarray | None = None,
) -> tuple[float, dict[str, Any]]:
    """Run one training episode, updating TD learner and optional visit grid."""
    state, info = env.reset()
    action = agent.act(state, env=env, explore=True)
    ep_return = 0.0
    done = False

    while not done:
        next_state, reward, terminated, truncated, info = env.step(action)
        if visit_counts is not None:
            r, c = env.agent_pos
            visit_counts[r, c] += 1
        done = terminated or truncated
        # DESIGN 9.4: choose next_action before update so SARSA uses actual next action
        next_action = 0 if terminated else agent.act(next_state, env=env, explore=True)
        agent.update(state, action, reward, next_state, next_action, terminated)
        ep_return += reward
        state = next_state
        action = next_action

    agent.end_episode()
    return ep_return, info


def _make_summary_row(
    exp_name: str,
    agent_name: str,
    seed: int,
    eval_metrics: dict[str, float],
    alpha: float | str,
    eps_decay: float | str,
    shaping: bool,
    fire_scale: float,
    train_fire_death_rate: float | str,
    train_mean_return: float | str,
) -> dict[str, Any]:
    """Build one summary CSV row from evaluation and training metrics."""
    return {
        "exp": exp_name,
        "agent": agent_name,
        "seed": seed,
        "alpha": alpha,
        "eps_decay": eps_decay,
        "shaping": shaping,
        "fire_scale": fire_scale,
        "success_rate": round(eval_metrics["success_rate"], 6),
        "mean_return": round(eval_metrics["mean_return"], 6),
        "mean_delivered": round(eval_metrics["mean_delivered"], 6),
        "fire_death_rate": round(eval_metrics["fire_death_rate"], 6),
        "oxygen_death_rate": round(eval_metrics["oxygen_death_rate"], 6),
        "mean_steps": round(eval_metrics["mean_steps"], 6),
        "train_fire_death_rate": train_fire_death_rate,
        "train_mean_return": train_mean_return,
    }


def _make_curve_row(
    exp_name: str,
    agent_name: str,
    seed: int,
    episode: int,
    epsilon: float,
    eval_metrics: dict[str, float],
    window_fire_death_rate: float,
    window_mean_return: float,
    alpha: float,
    eps_decay: float,
    shaping: bool,
    fire_scale: float,
) -> dict[str, Any]:
    """Build one learning-curve checkpoint CSV row."""
    return {
        "exp": exp_name,
        "agent": agent_name,
        "seed": seed,
        "alpha": alpha,
        "eps_decay": eps_decay,
        "shaping": shaping,
        "fire_scale": fire_scale,
        "episode": episode,
        "epsilon": round(epsilon, 6),
        "eval_success_rate": round(eval_metrics["success_rate"], 6),
        "eval_mean_return": round(eval_metrics["mean_return"], 6),
        "eval_mean_delivered": round(eval_metrics["mean_delivered"], 6),
        "eval_fire_death_rate": round(eval_metrics["fire_death_rate"], 6),
        "eval_oxygen_death_rate": round(eval_metrics["oxygen_death_rate"], 6),
        "eval_mean_steps": round(eval_metrics["mean_steps"], 6),
        "train_fire_death_rate": round(window_fire_death_rate, 6),
        "train_mean_return": round(window_mean_return, 6),
    }


def _train_single_seed(
    exp_name: str,
    algo: str,
    seed: int,
    episodes: int,
    eval_every: int,
    eval_episodes: int,
    alpha: float,
    eps_decay: float,
    shaping: bool,
    fire_scale: float,
    record_visits: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Train one learner seed and return its summary, curve, and visit rows."""
    env = RescueEnv(seed=seed, shaping=shaping, fire_scale=fire_scale)
    agent = build_learner(algo, seed=seed, alpha=alpha, eps_decay=eps_decay)
    visit_counts = (
        np.zeros((env.layout.rows, env.layout.cols), dtype=np.int64)
        if record_visits
        else None
    )

    curve_rows: list[dict[str, Any]] = []
    win_returns: list[float] = []
    win_fire_deaths = 0
    total_return = 0.0
    total_fire_deaths = 0
    final_eval: dict[str, float] | None = None

    for ep in range(1, episodes + 1):
        ep_ret, info = _run_training_episode(env, agent, visit_counts=visit_counts)
        is_fire = int(info["death_cause"] == "fire")
        win_returns.append(ep_ret)
        win_fire_deaths += is_fire
        total_return += ep_ret
        total_fire_deaths += is_fire

        if (eval_every > 0 and ep % eval_every == 0) or ep == episodes:
            # DESIGN 7 & 8: always evaluate greedily without shaping on fixed eval seeds
            eval_metrics = evaluate(
                agent, n_episodes=eval_episodes, seed=EVAL_SEED_BASE,
                shaping=False, fire_scale=fire_scale,
            )
            final_eval = eval_metrics
            curve_rows.append(
                _make_curve_row(
                    exp_name, algo, seed, ep, agent.epsilon, eval_metrics,
                    win_fire_deaths / len(win_returns),
                    sum(win_returns) / len(win_returns),
                    alpha, eps_decay, shaping, fire_scale,
                )
            )
            win_returns.clear()
            win_fire_deaths = 0

    assert final_eval is not None
    summary_row = _make_summary_row(
        exp_name, algo, seed, final_eval, alpha, eps_decay, shaping, fire_scale,
        round(total_fire_deaths / episodes, 6),
        round(total_return / episodes, 6),
    )
    visit_rows = _visit_grid_to_rows(algo, seed, visit_counts) if visit_counts is not None else []
    return summary_row, curve_rows, visit_rows


def _visit_grid_to_rows(
    algo: str, seed: int, visit_counts: np.ndarray
) -> list[dict[str, Any]]:
    """Flatten a 2D visit-count array into CSV-ready row dictionaries."""
    rows, cols = visit_counts.shape
    return [
        {"agent": algo, "seed": seed, "row": r, "col": c, "visits": int(visit_counts[r, c])}
        for r in range(rows)
        for c in range(cols)
    ]


def _run_learner_sweep(
    exp_name: str,
    algo: str,
    seeds: int,
    episodes: int,
    eval_every: int,
    eval_episodes: int,
    alpha: float = config.ALPHA,
    eps_decay: float = config.EPS_DECAY,
    shaping: bool = False,
    fire_scale: float = config.FIRE_SCALE,
    record_visits: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one learner configuration over seeds and return collected rows."""
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    visits: list[dict[str, Any]] = []

    for seed in range(seeds):
        s_row, c_rows, v_rows = _train_single_seed(
            exp_name, algo, seed, episodes, eval_every, eval_episodes,
            alpha, eps_decay, shaping, fire_scale, record_visits,
        )
        summaries.append(s_row)
        curves.extend(c_rows)
        visits.extend(v_rows)

    mean_succ = sum(r["success_rate"] for r in summaries) / len(summaries)
    mean_ret = sum(r["mean_return"] for r in summaries) / len(summaries)
    print(
        f"[{exp_name}] {algo} alpha={alpha} decay={eps_decay} "
        f"shaping={shaping} fire_scale={fire_scale} -> "
        f"succ={mean_succ*100:.1f}%, ret={mean_ret:.1f}"
    )
    return summaries, curves, visits


def _run_baseline_eval(
    exp_name: str,
    agent_name: str,
    seeds: int,
    eval_episodes: int,
    fire_scale: float = config.FIRE_SCALE,
) -> list[dict[str, Any]]:
    """Evaluate a baseline agent across seeds on the shared evaluation suite."""
    rows: list[dict[str, Any]] = []
    for seed in range(seeds):
        agent = RandomAgent(seed=seed) if agent_name == "random" else GreedyAgent()
        metrics = evaluate(
            agent, n_episodes=eval_episodes, seed=EVAL_SEED_BASE,
            shaping=False, fire_scale=fire_scale,
        )
        rows.append(
            _make_summary_row(
                exp_name, agent_name, seed, metrics,
                "", "", False, fire_scale, "", "",
            )
        )
    mean_succ = sum(r["success_rate"] for r in rows) / len(rows)
    mean_ret = sum(r["mean_return"] for r in rows) / len(rows)
    print(f"[{exp_name}] {agent_name} fire_scale={fire_scale} -> succ={mean_succ*100:.1f}%, ret={mean_ret:.1f}")
    return rows


def _save_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write a list of row dicts to CSV, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {len(rows)} rows -> {path}")
    return path


def _print_group_summary(df: pd.DataFrame, group_cols: list[str], title: str) -> None:
    """Print mean +/- std summary across seeds for a completed experiment."""
    print(f"\n=== {title} ===")
    grouped = df.groupby(group_cols, dropna=False)[
        ["success_rate", "mean_return", "fire_death_rate", "oxygen_death_rate"]
    ].agg(["mean", "std"]).fillna(0.0)
    for keys, row in grouped.iterrows():
        label = ", ".join(f"{c}={v}" for c, v in zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        succ_m = row[("success_rate", "mean")] * 100
        succ_s = row[("success_rate", "std")] * 100
        ret_m = row[("mean_return", "mean")]
        ret_s = row[("mean_return", "std")]
        fire_m = row[("fire_death_rate", "mean")] * 100
        print(f"  {label:<45} | succ={succ_m:5.1f}+/-{succ_s:4.1f}% | ret={ret_m:6.1f}+/-{ret_s:5.1f} | fire_death={fire_m:4.1f}%")


def run_e1(
    out_dir: Path, seeds: int, episodes: int, eval_every: int, eval_episodes: int
) -> None:
    """Run E1: baselines vs Q-learning vs SARSA plus training visit counts."""
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    visits: list[dict[str, Any]] = []

    for baseline in ("random", "greedy"):
        summaries.extend(_run_baseline_eval("E1", baseline, seeds, eval_episodes))
    for algo in ("qlearning", "sarsa"):
        s, c, v = _run_learner_sweep(
            "E1", algo, seeds, episodes, eval_every, eval_episodes, record_visits=True
        )
        summaries.extend(s)
        curves.extend(c)
        visits.extend(v)

    _save_csv(summaries, out_dir / "e1_summary.csv")
    _save_csv(curves, out_dir / "e1_learning_curves.csv")
    _save_csv(visits, out_dir / "e1_visit_counts.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent"], "E1: Baselines vs Learners")


def run_e2(
    out_dir: Path, seeds: int, episodes: int, eval_every: int, eval_episodes: int
) -> None:
    """Run E2: sensitivity to alpha and epsilon decay for Q-learning and SARSA."""
    # Two 1D sweeps around default (ALPHA, EPS_DECAY) without duplicating the shared baseline config
    configs: list[tuple[float, float]] = [(a, config.EPS_DECAY) for a in E2_ALPHAS]
    for decay in E2_EPS_DECAYS:
        pair = (config.ALPHA, decay)
        if pair not in configs:
            configs.append(pair)

    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for algo in ("qlearning", "sarsa"):
        for alpha, eps_decay in configs:
            s, c, _ = _run_learner_sweep(
                "E2", algo, seeds, episodes, eval_every, eval_episodes,
                alpha=alpha, eps_decay=eps_decay,
            )
            summaries.extend(s)
            curves.extend(c)

    _save_csv(summaries, out_dir / "e2_summary.csv")
    _save_csv(curves, out_dir / "e2_learning_curves.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent", "alpha", "eps_decay"], "E2: Hyperparameters")


def run_e3(
    out_dir: Path, seeds: int, episodes: int, eval_every: int, eval_episodes: int
) -> None:
    """Run E3: potential-based reward shaping off vs on."""
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for algo in ("qlearning", "sarsa"):
        for shaping in E3_SHAPING_OPTIONS:
            s, c, _ = _run_learner_sweep(
                "E3", algo, seeds, episodes, eval_every, eval_episodes, shaping=shaping
            )
            summaries.extend(s)
            curves.extend(c)

    _save_csv(summaries, out_dir / "e3_summary.csv")
    _save_csv(curves, out_dir / "e3_learning_curves.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent", "shaping"], "E3: Reward Shaping")


def run_e4(
    out_dir: Path, seeds: int, episodes: int, eval_every: int, eval_episodes: int
) -> None:
    """Run E4: performance degradation across FIRE_SCALE in {0.5, 1, 2, 3}."""
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for fire_scale in E4_FIRE_SCALES:
        summaries.extend(_run_baseline_eval("E4", "greedy", seeds, eval_episodes, fire_scale=fire_scale))
        for algo in ("qlearning", "sarsa"):
            s, c, _ = _run_learner_sweep(
                "E4", algo, seeds, episodes, eval_every, eval_episodes, fire_scale=fire_scale
            )
            summaries.extend(s)
            curves.extend(c)

    _save_csv(summaries, out_dir / "e4_summary.csv")
    _save_csv(curves, out_dir / "e4_learning_curves.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent", "fire_scale"], "E4: Fire Scale")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Rescue-RL experiments E1-E4."""
    parser = argparse.ArgumentParser(description="Run Rescue-RL experiments E1-E4.")
    parser.add_argument(
        "--exp", choices=("E1", "E2", "E3", "E4", "all"), default="all",
        help="Experiment to run (default: all).",
    )
    parser.add_argument("--seeds", type=int, default=config.N_SEEDS, help="Training seeds per condition.")
    parser.add_argument("--episodes", type=int, default=config.N_EPISODES, help="Training episodes per seed.")
    parser.add_argument("--eval-every", type=int, default=config.EVAL_EVERY, help="Greedy eval interval.")
    parser.add_argument("--eval-episodes", type=int, default=config.EVAL_EPISODES, help="Greedy eval episodes.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for CSVs.")
    parser.add_argument("--smoke", action="store_true", help="Override with tiny smoke-run settings.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for running experiments E1-E4."""
    args = parse_args(argv)
    seeds = SMOKE_SEEDS if args.smoke else args.seeds
    episodes = SMOKE_EPISODES if args.smoke else args.episodes
    eval_every = SMOKE_EVAL_EVERY if args.smoke else args.eval_every
    eval_episodes = SMOKE_EVAL_EPISODES if args.smoke else args.eval_episodes

    runners = {"E1": run_e1, "E2": run_e2, "E3": run_e3, "E4": run_e4}
    selected = list(runners.keys()) if args.exp == "all" else [args.exp]
    for exp_id in selected:
        runners[exp_id](args.out_dir, seeds, episodes, eval_every, eval_episodes)


if __name__ == "__main__":
    main()
