"""Experiment runner for DESIGN.md section 10 (E1-E4) and Hypothesis H1.

Runs experiments E1 through E4 using settings from config.py, caches each
individual run (and Q-table) in results/raw/, writes combined CSVs to results/,
and records per-cell visit counts during E1 training for fire-proximity heatmaps.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.agents import GreedyAgent, QLearningAgent, RandomAgent, SarsaAgent
from src.env import RescueEnv
from src.evaluate import evaluate
from src.train import EVAL_SEED_BASE, build_learner

DEFAULT_OUT_DIR = Path("results")
RAW_SUBDIR = "raw"


@dataclass(frozen=True)
class ExperimentSettings:
    """Resolved experiment parameters derived from config.py and CLI flags."""

    smoke: bool
    force: bool
    episodes: int
    eval_every: int
    eval_episodes: int
    e1_seeds: int
    e2_seeds: int
    e3_seeds: int
    e4_eval_episodes: int
    out_dir: Path

    @property
    def raw_dir(self) -> Path:
        """Return directory holding per-run Q-tables and raw CSVs."""
        return self.out_dir / RAW_SUBDIR


def _resolve_settings(args: argparse.Namespace) -> ExperimentSettings:
    """Build ExperimentSettings from config.py, swapping SMOKE_* when --smoke is set."""
    if args.smoke:
        return ExperimentSettings(
            smoke=True,
            force=args.force,
            episodes=config.SMOKE_EPISODES,
            eval_every=config.EVAL_EVERY,
            eval_episodes=config.SMOKE_EVAL_EPISODES,
            e1_seeds=config.SMOKE_SEEDS,
            e2_seeds=config.SMOKE_SEEDS,
            e3_seeds=config.SMOKE_SEEDS,
            e4_eval_episodes=config.SMOKE_EVAL_EPISODES,
            out_dir=args.out_dir,
        )
    return ExperimentSettings(
        smoke=False,
        force=args.force,
        episodes=config.N_EPISODES,
        eval_every=config.EVAL_EVERY,
        eval_episodes=config.EVAL_EPISODES,
        e1_seeds=config.E1_SEEDS,
        e2_seeds=config.E2_SEEDS,
        e3_seeds=config.E3_SEEDS,
        e4_eval_episodes=config.E4_EVAL_EPISODES,
        out_dir=args.out_dir,
    )


def _print_settings(settings: ExperimentSettings) -> None:
    """Print resolved experiment configuration at startup."""
    print("=== Experiment Settings ===")
    print(
        f"smoke={settings.smoke} force={settings.force} out_dir={settings.out_dir} "
        f"episodes={settings.episodes} eval_every={settings.eval_every} "
        f"eval_episodes={settings.eval_episodes}"
    )
    print(
        f"E1_SEEDS={settings.e1_seeds} E2_SEEDS={settings.e2_seeds} "
        f"E3_SEEDS={settings.e3_seeds} E2_ALPHAS={config.E2_ALPHAS} "
        f"E2_EPS_DECAYS={config.E2_EPS_DECAYS}"
    )
    print(
        f"E4_FIRE_SCALES={config.E4_FIRE_SCALES} "
        f"E4_EVAL_EPISODES={settings.e4_eval_episodes}"
    )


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
        next_action = config.UP if terminated else agent.act(next_state, env=env, explore=True)
        agent.update(state, action, reward, next_state, next_action, terminated)
        ep_return += reward
        state = next_state
        action = next_action

    info["truncated"] = truncated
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
    train_stuck_rate: float | str,
    train_mean_return: float | str,
    episodes: int | str,
    eval_episodes: int,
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
        "episodes": episodes,
        "eval_episodes": eval_episodes,
        "success_rate": eval_metrics["success_rate"],
        "mean_return": eval_metrics["mean_return"],
        "mean_delivered": eval_metrics["mean_delivered"],
        "fire_death_rate": eval_metrics["fire_death_rate"],
        "oxygen_death_rate": eval_metrics["oxygen_death_rate"],
        "stuck_rate": eval_metrics["stuck_rate"],
        "mean_steps": eval_metrics["mean_steps"],
        "train_fire_death_rate": train_fire_death_rate,
        "train_stuck_rate": train_stuck_rate,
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
    window_stuck_rate: float,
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
        "epsilon": epsilon,
        "eval_success_rate": eval_metrics["success_rate"],
        "eval_mean_return": eval_metrics["mean_return"],
        "eval_mean_delivered": eval_metrics["mean_delivered"],
        "eval_fire_death_rate": eval_metrics["fire_death_rate"],
        "eval_oxygen_death_rate": eval_metrics["oxygen_death_rate"],
        "eval_stuck_rate": eval_metrics["stuck_rate"],
        "eval_mean_steps": eval_metrics["mean_steps"],
        "train_fire_death_rate": window_fire_death_rate,
        "train_stuck_rate": window_stuck_rate,
        "train_mean_return": window_mean_return,
    }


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


def _save_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write a list of row dicts to CSV, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {len(rows)} rows -> {path}")
    return path


def _load_cached_learner_run(
    raw_dir: Path,
    run_id: str,
    episodes: int,
    eval_episodes: int,
    record_visits: bool,
    force: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Load cached per-run learner outputs if valid and not forced."""
    if force:
        return None
    qtable_path = raw_dir / f"{run_id}.pkl"
    summary_path = raw_dir / f"{run_id}_summary.csv"
    curve_path = raw_dir / f"{run_id}_curve.csv"
    visits_path = raw_dir / f"{run_id}_visits.csv"

    required = [qtable_path, summary_path, curve_path]
    if record_visits:
        required.append(visits_path)
    if not all(p.is_file() for p in required):
        return None

    summary_df = pd.read_csv(summary_path)
    if summary_df.empty or "episodes" not in summary_df.columns or "eval_episodes" not in summary_df.columns:
        return None
    if int(summary_df["episodes"].iloc[0]) != episodes or int(summary_df["eval_episodes"].iloc[0]) != eval_episodes:
        return None

    curve_rows = pd.read_csv(curve_path).to_dict("records")
    visit_rows = pd.read_csv(visits_path).to_dict("records") if record_visits else []
    print(f"Skipping existing run: {run_id}")
    return summary_df.to_dict("records")[0], curve_rows, visit_rows


def _save_learner_run(
    raw_dir: Path,
    run_id: str,
    agent: QLearningAgent | SarsaAgent,
    summary_row: dict[str, Any],
    curve_rows: list[dict[str, Any]],
    visit_rows: list[dict[str, Any]],
    record_visits: bool,
) -> None:
    """Persist Q-table and per-run CSV files in results/raw/."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    agent.save(raw_dir / f"{run_id}.pkl")
    pd.DataFrame([summary_row]).to_csv(raw_dir / f"{run_id}_summary.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(raw_dir / f"{run_id}_curve.csv", index=False)
    if record_visits:
        pd.DataFrame(visit_rows).to_csv(raw_dir / f"{run_id}_visits.csv", index=False)


def _train_fresh_run(
    exp_name: str,
    algo: str,
    seed: int,
    settings: ExperimentSettings,
    alpha: float,
    eps_decay: float,
    shaping: bool,
    record_visits: bool,
) -> tuple[QLearningAgent | SarsaAgent, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Train one learner seed from scratch and return agent plus collected rows."""
    env = RescueEnv(seed=seed, shaping=shaping, fire_scale=config.FIRE_SCALE)
    agent = build_learner(algo, seed=seed, alpha=alpha, eps_decay=eps_decay)
    visit_counts = (
        np.zeros((env.layout.rows, env.layout.cols), dtype=np.int64) if record_visits else None
    )
    curve_rows: list[dict[str, Any]] = []
    win_returns: list[float] = []
    win_fire_deaths, win_stuck = 0, 0
    total_return, total_fire_deaths, total_stuck = 0.0, 0, 0
    final_eval: dict[str, float] | None = None

    for ep in range(1, settings.episodes + 1):
        ep_ret, info = _run_training_episode(env, agent, visit_counts=visit_counts)
        is_fire = int(info["death_cause"] == "fire")
        is_stuck = int(bool(info.get("truncated", False)))
        win_returns.append(ep_ret)
        win_fire_deaths += is_fire
        win_stuck += is_stuck
        total_return += ep_ret
        total_fire_deaths += is_fire
        total_stuck += is_stuck

        if (settings.eval_every > 0 and ep % settings.eval_every == 0) or ep == settings.episodes:
            # DESIGN 7 & 8: evaluate greedily without shaping on fixed eval seeds
            final_eval = evaluate(
                agent, n_episodes=settings.eval_episodes, seed=EVAL_SEED_BASE,
                shaping=False, fire_scale=config.FIRE_SCALE,
            )
            curve_rows.append(
                _make_curve_row(
                    exp_name, algo, seed, ep, agent.epsilon, final_eval,
                    win_fire_deaths / len(win_returns), win_stuck / len(win_returns),
                    sum(win_returns) / len(win_returns),
                    alpha, eps_decay, shaping, config.FIRE_SCALE,
                )
            )
            win_returns.clear()
            win_fire_deaths, win_stuck = 0, 0

    assert final_eval is not None
    summary_row = _make_summary_row(
        exp_name, algo, seed, final_eval, alpha, eps_decay, shaping, config.FIRE_SCALE,
        total_fire_deaths / settings.episodes, total_stuck / settings.episodes,
        total_return / settings.episodes, settings.episodes, settings.eval_episodes,
    )
    visit_rows = _visit_grid_to_rows(algo, seed, visit_counts) if visit_counts is not None else []
    return agent, summary_row, curve_rows, visit_rows


def _train_or_load_run(
    run_id: str,
    exp_name: str,
    algo: str,
    seed: int,
    settings: ExperimentSettings,
    alpha: float = config.ALPHA,
    eps_decay: float = config.EPS_DECAY,
    shaping: bool = False,
    record_visits: bool = False,
    force: bool | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Train one learner run or reuse cached outputs from results/raw/."""
    use_force = settings.force if force is None else force
    cached = _load_cached_learner_run(
        settings.raw_dir, run_id, settings.episodes, settings.eval_episodes, record_visits, use_force
    )
    if cached is not None:
        return cached

    agent, summary_row, curve_rows, visit_rows = _train_fresh_run(
        exp_name, algo, seed, settings, alpha, eps_decay, shaping, record_visits
    )
    _save_learner_run(settings.raw_dir, run_id, agent, summary_row, curve_rows, visit_rows, record_visits)
    return summary_row, curve_rows, visit_rows


def _load_cached_eval_run(
    raw_dir: Path,
    run_id: str,
    eval_episodes: int,
    force: bool,
    min_mtime: float | None = None,
) -> dict[str, Any] | None:
    """Load cached evaluation-only summary row if valid and not forced."""
    if force:
        return None
    summary_path = raw_dir / f"{run_id}_summary.csv"
    if not summary_path.is_file():
        return None
    if min_mtime is not None and summary_path.stat().st_mtime < min_mtime:
        return None
    summary_df = pd.read_csv(summary_path)
    if summary_df.empty or "eval_episodes" not in summary_df.columns:
        return None
    if int(summary_df["eval_episodes"].iloc[0]) != eval_episodes:
        return None
    print(f"Skipping existing eval: {run_id}")
    return summary_df.to_dict("records")[0]


def _eval_or_load_run(
    run_id: str,
    exp_name: str,
    agent_name: str,
    seed: int,
    agent_factory: Any,
    eval_episodes: int,
    fire_scale: float,
    settings: ExperimentSettings,
    alpha: float | str = "",
    eps_decay: float | str = "",
    min_mtime: float | None = None,
) -> dict[str, Any]:
    """Run an evaluation-only entry or reuse its cached raw summary CSV."""
    cached = _load_cached_eval_run(
        settings.raw_dir, run_id, eval_episodes, settings.force, min_mtime=min_mtime
    )
    if cached is not None:
        return cached

    agent = agent_factory()
    metrics = evaluate(
        agent, n_episodes=eval_episodes, seed=EVAL_SEED_BASE,
        shaping=False, fire_scale=fire_scale,
    )
    row = _make_summary_row(
        exp_name, agent_name, seed, metrics,
        alpha, eps_decay, False, fire_scale, "", "", "", "", eval_episodes,
    )
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(settings.raw_dir / f"{run_id}_summary.csv", index=False)
    return row


def _retag_rows(rows: list[dict[str, Any]], exp_name: str) -> list[dict[str, Any]]:
    """Return shallow copies of row dicts with their exp column updated."""
    return [{**row, "exp": exp_name} for row in rows]


def _ensure_e1_qlearning(
    seed: int, settings: ExperimentSettings, target_exp: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load E1 Q-learning run for seed (training it only if missing) and retag exp."""
    s_row, c_rows, _ = _train_or_load_run(
        run_id=f"e1_qlearning_seed{seed}",
        exp_name="E1",
        algo="qlearning",
        seed=seed,
        settings=settings,
        record_visits=True,
        force=False,
    )
    return {**s_row, "exp": target_exp}, _retag_rows(c_rows, target_exp)


def _print_group_summary(df: pd.DataFrame, group_cols: list[str], title: str) -> None:
    """Print mean +/- std summary across seeds for a completed experiment."""
    print(f"\n=== {title} ===")
    grouped = df.groupby(group_cols, dropna=False)[
        ["success_rate", "mean_return", "fire_death_rate", "oxygen_death_rate", "stuck_rate"]
    ].agg(["mean", "std"]).fillna(0.0)
    for keys, row in grouped.iterrows():
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        label = ", ".join(f"{c}={v}" for c, v in zip(group_cols, key_tuple))
        succ_m = row[("success_rate", "mean")]
        succ_s = row[("success_rate", "std")]
        ret_m = row[("mean_return", "mean")]
        ret_s = row[("mean_return", "std")]
        fire_m = row[("fire_death_rate", "mean")]
        stuck_m = row[("stuck_rate", "mean")]
        print(
            f"  {label:<42} | succ={succ_m:5.1%}+/-{succ_s:4.1%} | "
            f"ret={ret_m:6.1f}+/-{ret_s:5.1f} | fire={fire_m:4.1%} | stuck={stuck_m:4.1%}"
        )


def run_e1(settings: ExperimentSettings) -> None:
    """Run E1: evaluate baselines and train Q-learning & SARSA with visit counts."""
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    visits: list[dict[str, Any]] = []

    for baseline in ("random", "greedy"):
        for seed in range(settings.e1_seeds):
            factory = (lambda s=seed: RandomAgent(seed=s)) if baseline == "random" else GreedyAgent
            row = _eval_or_load_run(
                run_id=f"e1_{baseline}_seed{seed}",
                exp_name="E1",
                agent_name=baseline,
                seed=seed,
                agent_factory=factory,
                eval_episodes=settings.eval_episodes,
                fire_scale=config.FIRE_SCALE,
                settings=settings,
            )
            summaries.append(row)

    for algo in ("qlearning", "sarsa"):
        for seed in range(settings.e1_seeds):
            s_row, c_rows, v_rows = _train_or_load_run(
                run_id=f"e1_{algo}_seed{seed}",
                exp_name="E1",
                algo=algo,
                seed=seed,
                settings=settings,
                record_visits=True,
            )
            summaries.append(s_row)
            curves.extend(c_rows)
            visits.extend(v_rows)

    _save_csv(summaries, settings.out_dir / "e1_summary.csv")
    _save_csv(curves, settings.out_dir / "e1_learning_curves.csv")
    _save_csv(visits, settings.out_dir / "e1_visit_counts.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent"], "E1: Baselines vs Learners")


def run_e2(settings: ExperimentSettings) -> None:
    """Run E2: Q-learning 1D sweeps over E2_ALPHAS and E2_EPS_DECAYS, reusing E1 default."""
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []

    # Reuse E1 Q-learning runs for the default (ALPHA, EPS_DECAY) configuration
    for seed in range(settings.e2_seeds):
        s_row, c_rows = _ensure_e1_qlearning(seed, settings, "E2")
        summaries.append(s_row)
        curves.extend(c_rows)

    sweep_configs: list[tuple[float, float]] = [(a, config.EPS_DECAY) for a in config.E2_ALPHAS]
    sweep_configs.extend((config.ALPHA, d) for d in config.E2_EPS_DECAYS)

    for alpha, eps_decay in sweep_configs:
        for seed in range(settings.e2_seeds):
            run_id = f"e2_qlearning_a{alpha:g}_d{eps_decay:g}_seed{seed}"
            s_row, c_rows, _ = _train_or_load_run(
                run_id=run_id,
                exp_name="E2",
                algo="qlearning",
                seed=seed,
                settings=settings,
                alpha=alpha,
                eps_decay=eps_decay,
            )
            summaries.append(s_row)
            curves.extend(c_rows)

    _save_csv(summaries, settings.out_dir / "e2_summary.csv")
    _save_csv(curves, settings.out_dir / "e2_learning_curves.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent", "alpha", "eps_decay"], "E2: Hyperparameters")


def run_e3(settings: ExperimentSettings) -> None:
    """Run E3: Q-learning with shaping=True, reusing E1 Q-learning for shaping=False."""
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []

    for seed in range(settings.e3_seeds):
        s_row, c_rows = _ensure_e1_qlearning(seed, settings, "E3")
        summaries.append(s_row)
        curves.extend(c_rows)

    for seed in range(settings.e3_seeds):
        s_row, c_rows, _ = _train_or_load_run(
            run_id=f"e3_qlearning_shapingTrue_seed{seed}",
            exp_name="E3",
            algo="qlearning",
            seed=seed,
            settings=settings,
            shaping=True,
        )
        summaries.append(s_row)
        curves.extend(c_rows)

    _save_csv(summaries, settings.out_dir / "e3_summary.csv")
    _save_csv(curves, settings.out_dir / "e3_learning_curves.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent", "shaping"], "E3: Reward Shaping")


def _load_e1_agent(raw_dir: Path, algo: str, seed: int) -> tuple[QLearningAgent | SarsaAgent, float]:
    """Load an E1 Q-table from results/raw/ and return (agent, file_mtime)."""
    qtable_path = raw_dir / f"e1_{algo}_seed{seed}.pkl"
    if not qtable_path.is_file():
        raise FileNotFoundError(
            f"Missing E1 Q-table {qtable_path}; run --exp E1 first."
        )
    agent = build_learner(algo, seed=seed)
    agent.load(qtable_path)
    return agent, qtable_path.stat().st_mtime


def run_e4(settings: ExperimentSettings) -> None:
    """Run E4: evaluate E1 Q-tables plus random and greedy across E4_FIRE_SCALES."""
    summaries: list[dict[str, Any]] = []

    for fire_scale in config.E4_FIRE_SCALES:
        for baseline in ("random", "greedy"):
            for seed in range(settings.e1_seeds):
                factory = (lambda s=seed: RandomAgent(seed=s)) if baseline == "random" else GreedyAgent
                row = _eval_or_load_run(
                    run_id=f"e4_{baseline}_fs{fire_scale:g}_seed{seed}",
                    exp_name="E4",
                    agent_name=baseline,
                    seed=seed,
                    agent_factory=factory,
                    eval_episodes=settings.e4_eval_episodes,
                    fire_scale=fire_scale,
                    settings=settings,
                )
                summaries.append(row)

        for algo in ("qlearning", "sarsa"):
            for seed in range(settings.e1_seeds):
                qtable_path = settings.raw_dir / f"e1_{algo}_seed{seed}.pkl"
                if not qtable_path.is_file():
                    raise FileNotFoundError(f"Missing E1 Q-table {qtable_path}; run --exp E1 first.")
                row = _eval_or_load_run(
                    run_id=f"e4_{algo}_fs{fire_scale:g}_seed{seed}",
                    exp_name="E4",
                    agent_name=algo,
                    seed=seed,
                    agent_factory=lambda a=algo, s=seed: _load_e1_agent(settings.raw_dir, a, s)[0],
                    eval_episodes=settings.e4_eval_episodes,
                    fire_scale=fire_scale,
                    settings=settings,
                    alpha=config.ALPHA,
                    eps_decay=config.EPS_DECAY,
                    min_mtime=qtable_path.stat().st_mtime,
                )
                summaries.append(row)

    _save_csv(summaries, settings.out_dir / "e4_summary.csv")
    _print_group_summary(pd.DataFrame(summaries), ["agent", "fire_scale"], "E4: Fire Scale")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Rescue-RL experiments E1-E4."""
    parser = argparse.ArgumentParser(description="Run Rescue-RL experiments E1-E4.")
    parser.add_argument(
        "--exp", choices=("E1", "E2", "E3", "E4", "all"), default="all",
        help="Experiment to run (default: all).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for CSVs.")
    parser.add_argument("--smoke", action="store_true", help="Swap in config.SMOKE_* settings.")
    parser.add_argument("--force", action="store_true", help="Re-run even if raw files already exist.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for running experiments E1-E4."""
    args = parse_args(argv)
    settings = _resolve_settings(args)
    _print_settings(settings)

    runners = {"E1": run_e1, "E2": run_e2, "E3": run_e3, "E4": run_e4}
    selected = list(runners.keys()) if args.exp == "all" else [args.exp]
    for exp_id in selected:
        runners[exp_id](settings)


if __name__ == "__main__":
    main()
