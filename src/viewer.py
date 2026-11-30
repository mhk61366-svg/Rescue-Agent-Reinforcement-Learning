"""Interactive Pygame dashboard for Rescue-RL.

Implements DESIGN.md section 11: live simulation with in-GUI agent/model
selection (Random, Greedy, Q-learning, SARSA), comparison plots tab for E1-E4
figures, and experiment stats tab summarizing E1-E4 CSV metrics and H1 results.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import statistics
from typing import Any

import pygame

import config
from src.agents import GreedyAgent, QLearningAgent, RandomAgent, SarsaAgent
from src.env import ACTION_NAMES, RescueEnv
from src.geometry import get_default_layout

Color = tuple[int, int, int]

# Window and simulation layout constants
WIN_W = 1120
WIN_H = 680
TOP_BAR_H = 48
CELL_SIZE = 54
GRID_X = 20
GRID_Y = 66
RIGHT_X = 580
RIGHT_W = 520
RENDER_FPS = 60
DEFAULT_STEP_FPS = 4
MIN_STEP_FPS = 1
MAX_STEP_FPS = 30

RESULTS_DIR = Path("results")
RAW_DIR = RESULTS_DIR / "raw"
FIGURES_DIR = RESULTS_DIR / "figures"

# Color palette (plain 2D shapes, no external art assets)
BG_COLOR: Color = (22, 26, 34)
TOPBAR_COLOR: Color = (30, 35, 46)
PANEL_BG: Color = (32, 37, 48)
PANEL_BORDER: Color = (68, 77, 96)
CARD_ALT_BG: Color = (38, 44, 58)
BTN_BG: Color = (46, 53, 68)
BTN_HOVER: Color = (62, 72, 92)
BTN_ACTIVE: Color = (45, 110, 200)
BTN_DISABLED: Color = (36, 40, 50)
GRID_LINE_COLOR: Color = (180, 188, 198)
TEXT_COLOR: Color = (236, 240, 244)
MUTED_COLOR: Color = (165, 174, 188)
DIM_COLOR: Color = (110, 118, 132)

FREE_COLOR: Color = (234, 238, 243)
WALL_COLOR: Color = (45, 52, 64)
RUBBLE_COLOR: Color = (166, 124, 82)
SAFE_COLOR: Color = (76, 175, 80)
AMBULANCE_COLOR: Color = (33, 150, 243)
FIRE_OUTER_COLOR: Color = (229, 57, 53)
FIRE_INNER_COLOR: Color = (255, 167, 38)

AGENT_COLOR: Color = (25, 65, 165)
AGENT_OUTLINE_COLOR: Color = (255, 255, 255)
INJURED_COLOR: Color = (216, 27, 96)
NON_INJURED_COLOR: Color = (245, 179, 1)

SUCCESS_COLOR: Color = (102, 187, 106)
FAIL_COLOR: Color = (239, 83, 80)
WARN_COLOR: Color = (255, 202, 40)
PLOT_CARD_BG: Color = (250, 251, 253)

AGENT_TYPES: tuple[tuple[str, str], ...] = (
    ("random", "Random"),
    ("greedy", "Greedy"),
    ("qlearning", "Q-learning"),
    ("sarsa", "SARSA"),
)

PLOT_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "curves",
        "Learning Curves",
        "fig_learning_curves.png",
        "E1 training curves: greedy eval success rate, eval return, and training fire-death rate (mean +/- std).",
    ),
    (
        "e1",
        "E1 Comparison",
        "fig_e1_comparison.png",
        "E1 baseline vs learners: final success rate, mean return, and evaluation deaths by cause.",
    ),
    (
        "e2",
        "E2 Hyperparams",
        "fig_e2_hyperparams.png",
        "E2 Q-learning sensitivity across learning rate (alpha) and epsilon decay around defaults.",
    ),
    (
        "e3",
        "E3 Shaping",
        "fig_e3_shaping.png",
        "E3 potential-based reward shaping off vs on (evaluated on the unshaped objective).",
    ),
    (
        "e4",
        "E4 Fire Scale",
        "fig_e4_fire_scale.png",
        "E4 policy robustness under increasing FIRE_SCALE (0.075 to 0.6) without retraining.",
    ),
    (
        "heatmap",
        "Visit Heatmap",
        "fig_visit_heatmap.png",
        "E1 training visit-count heatmaps and Q-learning minus SARSA difference around initial fire (H1).",
    ),
)


@dataclass
class Button:
    """Clickable rectangular button in the pygame dashboard."""

    rect: pygame.Rect
    label: str
    action: str
    active: bool = False
    enabled: bool = True


def _model_sort_key(path: Path) -> tuple[int, str]:
    """Order E1 checkpoints before E2/E3/standalone checkpoints."""
    name = path.name.lower()
    if name.startswith("e1_"):
        return (0, name)
    if name.startswith("e2_"):
        return (1, name)
    if name.startswith("e3_"):
        return (2, name)
    return (3, name)


def discover_models(raw_dir: Path = RAW_DIR) -> dict[str, list[Path]]:
    """Discover saved Q-learning and SARSA .pkl checkpoints in results/raw/."""
    models: dict[str, list[Path]] = {"qlearning": [], "sarsa": []}
    if not raw_dir.is_dir():
        return models
    for path in sorted(raw_dir.glob("*.pkl"), key=_model_sort_key):
        stem = path.stem.lower()
        if "sarsa" in stem:
            models["sarsa"].append(path)
        else:
            models["qlearning"].append(path)
    return models


def _load_learner_from_path(algo: str, path: Path, seed: int) -> Any:
    """Load a QLearningAgent or SarsaAgent from a saved pickle checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(f"Q-table file not found: {path}")
    agent = SarsaAgent(seed=seed) if algo == "sarsa" else QLearningAgent(seed=seed)
    agent.load(path)
    return agent


def build_agent(
    agent_name: str, seed: int, qtable: Path | None = None
) -> tuple[Any, str]:
    """Instantiate a baseline agent or load a saved Q-table policy."""
    if qtable is not None:
        algo = "sarsa" if "sarsa" in qtable.stem.lower() else "qlearning"
        return _load_learner_from_path(algo, qtable, seed), qtable.stem
    if agent_name == "random":
        return RandomAgent(seed=seed), "random"
    if agent_name == "greedy":
        return GreedyAgent(), "greedy"
    if agent_name in ("qlearning", "sarsa"):
        models = discover_models()
        if not models[agent_name]:
            raise FileNotFoundError(f"No saved {agent_name} .pkl files found in {RAW_DIR}")
        chosen = models[agent_name][0]
        return _load_learner_from_path(agent_name, chosen, seed), chosen.stem
    raise ValueError(f"Unsupported agent type: {agent_name}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the Rescue-RL dashboard."""
    parser = argparse.ArgumentParser(description="Rescue-RL interactive pygame dashboard.")
    parser.add_argument(
        "--agent",
        choices=("random", "greedy", "qlearning", "sarsa"),
        default="greedy",
        help="Initial agent to load in Live Simulation (default: greedy).",
    )
    parser.add_argument(
        "--qtable",
        type=Path,
        default=None,
        help="Optional path to a saved Q-table (.pkl) to load initially.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Initial episode random seed (default: 0).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_STEP_FPS,
        help=f"Initial simulation steps per second ({MIN_STEP_FPS}-{MAX_STEP_FPS}).",
    )
    return parser.parse_args(argv)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read CSV rows as dictionaries, returning empty list if missing."""
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Return sample mean and std (ddof=1) for a list of floats."""
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def _fmt_pct(mean_val: float, std_val: float) -> str:
    """Format a 0..1 rate as percentage mean +/- std."""
    return f"{mean_val * 100:.1f}±{std_val * 100:.1f}"


def _fmt_num(mean_val: float, std_val: float, decimals: int = 1) -> str:
    """Format a numeric metric as mean +/- std."""
    return f"{mean_val:.{decimals}f}±{std_val:.{decimals}f}"


def _aggregate_group(
    rows: list[dict[str, str]],
    label: str,
    extra: str = "",
    use_train_ret: bool = False,
) -> list[str]:
    """Aggregate numeric summary CSV rows into formatted table cells."""
    def vals(col: str) -> list[float]:
        return [float(r[col]) for r in rows if r.get(col, "") != ""]

    suc = _mean_std(vals("success_rate"))
    ret = _mean_std(vals("mean_return"))
    deliv = _mean_std(vals("mean_delivered"))
    fire = _mean_std(vals("fire_death_rate"))
    oxy = _mean_std(vals("oxygen_death_rate"))
    stuck = _mean_std(vals("stuck_rate"))
    steps = _mean_std(vals("mean_steps"))
    t_ret = _mean_std(vals("train_mean_return"))

    cells = [label]
    if extra:
        cells.append(extra)
    cells.extend([
        str(len(rows)),
        _fmt_pct(*suc),
        _fmt_num(*ret, 1),
        _fmt_num(*deliv, 2),
        _fmt_pct(*fire),
        _fmt_pct(*oxy),
        _fmt_pct(*stuck),
        _fmt_num(*t_ret, 1) if use_train_ret and vals("train_mean_return") else (
            "-" if use_train_ret else _fmt_num(*steps, 1)
        ),
    ])
    return cells


def _compute_h1_visits(results_dir: Path) -> tuple[float, float] | None:
    """Compute mean fire-zone training visits per seed for Q-learning vs SARSA."""
    rows = _read_csv_rows(results_dir / "e1_visit_counts.csv")
    if not rows:
        return None
    layout = get_default_layout()
    fire_zone = {
        nbr
        for f in layout.initial_fire_cells
        for nbr in (f, *layout.neighbors4(f))
        if nbr not in layout.walls
    }
    totals: dict[str, dict[str, float]] = {"qlearning": {}, "sarsa": {}}
    for r in rows:
        agent = r["agent"]
        if agent not in totals:
            continue
        pos = (int(r["row"]), int(r["col"]))
        if pos in fire_zone:
            seed = r["seed"]
            totals[agent][seed] = totals[agent].get(seed, 0.0) + float(r["visits"])
    if not totals["qlearning"] or not totals["sarsa"]:
        return None
    q_mean = statistics.mean(totals["qlearning"].values())
    s_mean = statistics.mean(totals["sarsa"].values())
    return q_mean, s_mean


def _build_e1_data(results_dir: Path) -> dict[str, Any]:
    """Build E1 table and insights from e1_summary.csv and visit counts."""
    rows = _read_csv_rows(results_dir / "e1_summary.csv")
    headers = ["Agent", "Seeds", "Success %", "Return", "Deliv", "Fire %", "O2 %", "Stuck %", "Steps"]
    if not rows:
        return {"headers": headers, "rows": [], "notes": ["Missing results/e1_summary.csv."]}

    order = ("random", "greedy", "qlearning", "sarsa")
    names = {"random": "Random", "greedy": "Greedy", "qlearning": "Q-learning", "sarsa": "SARSA"}
    table_rows = []
    by_agent: dict[str, list[dict[str, str]]] = {}
    for ag in order:
        sub = [r for r in rows if r["agent"] == ag]
        if sub:
            by_agent[ag] = sub
            table_rows.append(_aggregate_group(sub, names[ag]))

    notes: list[str] = []
    for ag in ("qlearning", "sarsa"):
        sub = by_agent.get(ag, [])
        t_fire = [float(r["train_fire_death_rate"]) for r in sub if r.get("train_fire_death_rate")]
        t_ret = [float(r["train_mean_return"]) for r in sub if r.get("train_mean_return")]
        if t_fire and t_ret:
            f_m, f_s = _mean_std(t_fire)
            r_m, r_s = _mean_std(t_ret)
            notes.append(
                f"{names[ag]} training: fire-death {_fmt_pct(f_m, f_s)}%, mean train return {_fmt_num(r_m, r_s, 1)}"
            )
    visits = _compute_h1_visits(results_dir)
    if visits is not None:
        notes.append(f"H1 fire-zone visits/seed: Q-learning={visits[0]:,.0f} vs SARSA={visits[1]:,.0f}")
    return {"headers": headers, "rows": table_rows, "notes": notes}


def _build_e2_data(results_dir: Path) -> dict[str, Any]:
    """Build E2 hyperparameter sensitivity table and insights."""
    rows = _read_csv_rows(results_dir / "e2_summary.csv")
    headers = ["Config (alpha, decay)", "Seeds", "Success %", "Return", "Deliv", "Fire %", "O2 %", "Stuck %", "Steps"]
    if not rows:
        return {"headers": headers, "rows": [], "notes": ["Missing results/e2_summary.csv."]}

    seen_keys: list[tuple[str, str]] = []
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        key = (r["alpha"], r["eps_decay"])
        if key not in grouped:
            seen_keys.append(key)
            grouped[key] = []
        grouped[key].append(r)

    table_rows = []
    best_cfg, best_suc = "", -1.0
    for alpha_s, decay_s in seen_keys:
        sub = grouped[(alpha_s, decay_s)]
        is_def = abs(float(alpha_s) - config.ALPHA) < 1e-9 and abs(float(decay_s) - config.EPS_DECAY) < 1e-9
        tag = f"a={alpha_s}, d={decay_s}" + (" (def)" if is_def else "")
        table_rows.append(_aggregate_group(sub, tag))
        suc_m = statistics.mean(float(r["success_rate"]) for r in sub)
        if suc_m > best_suc:
            best_suc, best_cfg = suc_m, tag

    notes = [
        f"Best E2 config by eval success: {best_cfg} ({best_suc * 100:.1f}%).",
        "Slow decay (0.9999) leaves epsilon high late into 20k episodes, degrading greedy eval.",
    ]
    return {"headers": headers, "rows": table_rows, "notes": notes}


def _build_e3_data(results_dir: Path) -> dict[str, Any]:
    """Build E3 reward shaping ablation table and insights."""
    rows = _read_csv_rows(results_dir / "e3_summary.csv")
    headers = ["Setting", "Seeds", "Success %", "Eval Ret", "Deliv", "Fire %", "O2 %", "Stuck %", "Train Ret"]
    if not rows:
        return {"headers": headers, "rows": [], "notes": ["Missing results/e3_summary.csv."]}

    table_rows = []
    suc_by_flag: dict[str, float] = {}
    for flag, label in (("False", "Shaping Off (E1)"), ("True", "Shaping On")):
        sub = [r for r in rows if r["shaping"] == flag]
        if sub:
            table_rows.append(_aggregate_group(sub, label, use_train_ret=True))
            suc_by_flag[flag] = statistics.mean(float(r["success_rate"]) for r in sub)

    notes = ["Potential-based shaping uses Phi(s) = -static_cost(pos, goal); eval is unshaped."]
    if "False" in suc_by_flag and "True" in suc_by_flag:
        diff = (suc_by_flag["True"] - suc_by_flag["False"]) * 100
        notes.append(f"Mean eval success change with shaping: {diff:+.1f} percentage points.")
    return {"headers": headers, "rows": table_rows, "notes": notes}


def _build_e4_data(results_dir: Path) -> dict[str, Any]:
    """Build E4 fire-scale stress test table and insights."""
    rows = _read_csv_rows(results_dir / "e4_summary.csv")
    headers = ["Scale", "Agent", "N", "Success %", "Return", "Deliv", "Fire %", "O2 %", "Stuck %", "Steps"]
    if not rows:
        return {"headers": headers, "rows": [], "notes": ["Missing results/e4_summary.csv."]}

    scales = sorted({r["fire_scale"] for r in rows}, key=float)
    names = {"random": "Random", "greedy": "Greedy", "qlearning": "Q-learning", "sarsa": "SARSA"}
    table_rows = []
    for sc in scales:
        for ag in ("random", "greedy", "qlearning", "sarsa"):
            sub = [r for r in rows if r["fire_scale"] == sc and r["agent"] == ag]
            if sub:
                table_rows.append(_aggregate_group(sub, sc, extra=names[ag]))

    notes = [
        "Evaluated trained E1 policies across FIRE_SCALE in {0.075, 0.15, 0.3, 0.6} (no retraining).",
        "Higher fire spread reduces success and increases timeouts/stuck episodes as routes burn.",
    ]
    return {"headers": headers, "rows": table_rows, "notes": notes}


def load_experiment_tables(results_dir: Path = RESULTS_DIR) -> dict[str, dict[str, Any]]:
    """Load and aggregate E1-E4 experiment statistics from CSV files."""
    return {
        "E1": _build_e1_data(results_dir),
        "E2": _build_e2_data(results_dir),
        "E3": _build_e3_data(results_dir),
        "E4": _build_e4_data(results_dir),
    }


class RescueViewer:
    """Interactive pygame dashboard for Rescue-RL replay, plots, and stats."""

    def __init__(
        self,
        agent: Any,
        agent_label: str,
        seed: int = 0,
        step_fps: int = DEFAULT_STEP_FPS,
        qtable_path: Path | None = None,
    ) -> None:
        """Initialize environment, models, experiment caches, and pygame UI."""
        self.seed: int = seed
        self.step_fps: int = max(MIN_STEP_FPS, min(MAX_STEP_FPS, step_fps))
        self.active_tab: str = "sim"
        self.active_plot_idx: int = 0
        self.active_exp: str = "E1"

        self.models: dict[str, list[Path]] = discover_models()
        self.model_idx: dict[str, int] = {"qlearning": 0, "sarsa": 0}
        self.agent_type: str = self._infer_agent_type(agent)
        self.agent: Any = agent
        self.agent_label: str = agent_label
        self.status_notice: str = ""
        if qtable_path is not None:
            self._register_cli_qtable(qtable_path)

        self.env: RescueEnv = RescueEnv(seed=self.seed)
        self.state: tuple[int, ...] = ()
        self.info: dict[str, Any] = {}
        self.ep_return: float = 0.0
        self.last_action: str = "-"
        self.terminated: bool = False
        self.truncated: bool = False
        self.paused: bool = False
        self.step_timer: float = 0.0
        self.reset_episode(increment_seed=False)

        self.plot_cache: dict[str, pygame.Surface | None] = {}
        self.stats_data: dict[str, dict[str, Any]] = load_experiment_tables()
        self.buttons: list[Button] = []

        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("Rescue-RL Dashboard")
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.SysFont("consolas", 18, bold=True)
        self.font_hdr = pygame.font.SysFont("consolas", 15, bold=True)
        self.font_body = pygame.font.SysFont("consolas", 14)
        self.font_small = pygame.font.SysFont("consolas", 12)
        self.font_cell = pygame.font.SysFont("consolas", 19, bold=True)

    @staticmethod
    def _infer_agent_type(agent: Any) -> str:
        """Infer dashboard agent-type key from an initial agent instance."""
        if isinstance(agent, RandomAgent):
            return "random"
        if isinstance(agent, GreedyAgent):
            return "greedy"
        if isinstance(agent, SarsaAgent):
            return "sarsa"
        return "qlearning"

    def _register_cli_qtable(self, qtable_path: Path) -> None:
        """Register an explicitly provided CLI --qtable path into model lists."""
        resolved = qtable_path.resolve()
        bucket = "sarsa" if "sarsa" in qtable_path.stem.lower() else "qlearning"
        self.agent_type = bucket
        paths = self.models[bucket]
        for idx, item in enumerate(paths):
            if item.resolve() == resolved:
                self.model_idx[bucket] = idx
                return
        paths.insert(0, qtable_path)
        self.model_idx[bucket] = 0

    @property
    def done(self) -> bool:
        """Return True when the current simulation episode has ended."""
        return self.terminated or self.truncated

    def reset_episode(self, increment_seed: bool = False) -> None:
        """Reset environment for a new replay episode."""
        if increment_seed:
            self.seed += 1
        self.state, self.info = self.env.reset(seed=self.seed)
        self.ep_return = 0.0
        self.last_action = "-"
        self.terminated = False
        self.truncated = False
        self.step_timer = 0.0

    def switch_agent_type(self, agent_type: str) -> None:
        """Switch active agent type and reset episode on the current seed."""
        self.agent_type = agent_type
        self.status_notice = ""
        if agent_type == "random":
            self.agent = RandomAgent(seed=self.seed)
            self.agent_label = "Random"
        elif agent_type == "greedy":
            self.agent = GreedyAgent()
            self.agent_label = "Greedy"
        else:
            self._load_selected_model(agent_type)
        self.reset_episode(increment_seed=False)

    def _load_selected_model(self, algo: str) -> None:
        """Load currently selected checkpoint for qlearning or sarsa."""
        paths = self.models.get(algo, [])
        if not paths:
            self.agent = None
            self.agent_label = f"{algo} (none)"
            self.status_notice = f"No {algo} .pkl found in {RAW_DIR}"
            return
        idx = self.model_idx[algo] % len(paths)
        self.model_idx[algo] = idx
        chosen = paths[idx]
        self.agent = _load_learner_from_path(algo, chosen, self.seed)
        self.agent_label = chosen.stem
        self.status_notice = ""

    def cycle_model(self, delta: int) -> None:
        """Cycle prev/next checkpoint when Q-learning or SARSA is selected."""
        if self.agent_type not in ("qlearning", "sarsa"):
            return
        paths = self.models.get(self.agent_type, [])
        if not paths:
            return
        self.model_idx[self.agent_type] = (self.model_idx[self.agent_type] + delta) % len(paths)
        self._load_selected_model(self.agent_type)
        self.reset_episode(increment_seed=False)

    def step_once(self) -> None:
        """Query active agent greedily and advance the environment one step."""
        if self.done or self.agent is None:
            return
        # DESIGN 11: replay policy greedily through the unified act interface
        action = self.agent.act(self.state, env=self.env, explore=False)
        self.last_action = ACTION_NAMES.get(action, str(action))
        self.state, reward, self.terminated, self.truncated, self.info = self.env.step(action)
        self.ep_return += reward

    def outcome_text(self) -> tuple[str, Color]:
        """Return human-readable episode status label and display color."""
        if self.agent is None:
            return ("NO MODEL", WARN_COLOR)
        if not self.done:
            return ("PAUSED", WARN_COLOR) if self.paused else ("RUNNING", TEXT_COLOR)
        delivered = int(self.info.get("delivered", 0))
        death_cause = self.info.get("death_cause")
        if delivered == config.N_VICTIMS:
            return (f"SUCCESS ({delivered}/{config.N_VICTIMS})", SUCCESS_COLOR)
        if death_cause == "fire":
            return ("DEAD (Fire)", FAIL_COLOR)
        if death_cause == "oxygen":
            return ("DEAD (Oxygen)", FAIL_COLOR)
        if self.truncated:
            return (f"TRUNCATED ({delivered}/{config.N_VICTIMS})", WARN_COLOR)
        return (f"ENDED ({delivered}/{config.N_VICTIMS})", WARN_COLOR)

    def handle_key(self, key: int) -> bool:
        """Process global and per-tab keyboard shortcuts; return False to quit."""
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key == pygame.K_1:
            self.active_tab = "sim"
        elif key == pygame.K_2:
            self.active_tab = "plots"
        elif key == pygame.K_3:
            self.active_tab = "stats"
        elif self.active_tab == "sim":
            self._handle_sim_key(key)
        elif self.active_tab == "plots":
            if key == pygame.K_LEFT:
                self.active_plot_idx = (self.active_plot_idx - 1) % len(PLOT_SPECS)
            elif key == pygame.K_RIGHT:
                self.active_plot_idx = (self.active_plot_idx + 1) % len(PLOT_SPECS)
        elif self.active_tab == "stats":
            exps = ("E1", "E2", "E3", "E4")
            idx = exps.index(self.active_exp)
            if key == pygame.K_LEFT:
                self.active_exp = exps[(idx - 1) % len(exps)]
            elif key == pygame.K_RIGHT:
                self.active_exp = exps[(idx + 1) % len(exps)]
        return True

    def _handle_sim_key(self, key: int) -> None:
        """Process simulation playback keyboard controls."""
        if key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_n:
            self.paused = True
            self.step_once()
        elif key == pygame.K_r:
            self.reset_episode(increment_seed=True)
        elif key == pygame.K_UP:
            self.step_fps = min(MAX_STEP_FPS, self.step_fps + 1)
        elif key == pygame.K_DOWN:
            self.step_fps = max(MIN_STEP_FPS, self.step_fps - 1)
        elif key == pygame.K_LEFT:
            self.cycle_model(-1)
        elif key == pygame.K_RIGHT:
            self.cycle_model(1)

    def handle_click(self, pos: tuple[int, int]) -> None:
        """Dispatch mouse clicks against currently rendered dashboard buttons."""
        for btn in self.buttons:
            if btn.enabled and btn.rect.collidepoint(pos):
                self._trigger_action(btn.action)
                return

    def _trigger_action(self, action: str) -> None:
        """Execute a dashboard button action string."""
        if action.startswith("tab:"):
            self.active_tab = action.split(":", 1)[1]
        elif action.startswith("agent:"):
            self.switch_agent_type(action.split(":", 1)[1])
        elif action == "model:prev":
            self.cycle_model(-1)
        elif action == "model:next":
            self.cycle_model(1)
        elif action == "models:refresh":
            self.models = discover_models()
            if self.agent_type in ("qlearning", "sarsa"):
                self._load_selected_model(self.agent_type)
        elif action == "sim:toggle_pause":
            self.paused = not self.paused
        elif action == "sim:step":
            self.paused = True
            self.step_once()
        elif action == "sim:reset":
            self.reset_episode(increment_seed=False)
        elif action == "sim:seed_prev":
            self.seed = max(0, self.seed - 1)
            self.reset_episode(increment_seed=False)
        elif action == "sim:seed_next":
            self.reset_episode(increment_seed=True)
        elif action == "sim:fps_down":
            self.step_fps = max(MIN_STEP_FPS, self.step_fps - 1)
        elif action == "sim:fps_up":
            self.step_fps = min(MAX_STEP_FPS, self.step_fps + 1)
        elif action.startswith("plot:"):
            self.active_plot_idx = int(action.split(":", 1)[1])
        elif action == "plots:reload":
            self.plot_cache.clear()
        elif action.startswith("exp:"):
            self.active_exp = action.split(":", 1)[1]
        elif action == "stats:reload":
            self.stats_data = load_experiment_tables()

    def _draw_button(self, btn: Button, mouse_pos: tuple[int, int]) -> None:
        """Draw a styled dashboard button and register it for hit-testing."""
        self.buttons.append(btn)
        hovered = btn.enabled and btn.rect.collidepoint(mouse_pos)
        if not btn.enabled:
            bg, fg, border = BTN_DISABLED, DIM_COLOR, PANEL_BORDER
        elif btn.active:
            bg, fg, border = BTN_ACTIVE, AGENT_OUTLINE_COLOR, AGENT_OUTLINE_COLOR
        elif hovered:
            bg, fg, border = BTN_HOVER, TEXT_COLOR, MUTED_COLOR
        else:
            bg, fg, border = BTN_BG, TEXT_COLOR, PANEL_BORDER

        pygame.draw.rect(self.screen, bg, btn.rect, border_radius=5)
        pygame.draw.rect(self.screen, border, btn.rect, 1, border_radius=5)
        surf = self.font_small.render(btn.label, True, fg)
        self.screen.blit(surf, surf.get_rect(center=btn.rect.center))

    def _draw_text(
        self, text: str, x: int, y: int, color: Color = TEXT_COLOR, font: Any = None
    ) -> int:
        """Render one line of text and return the next y position."""
        use_font = font if font is not None else self.font_body
        surf = use_font.render(text, True, color)
        self.screen.blit(surf, (x, y))
        return y + surf.get_height() + 5

    def _draw_top_bar(self, mouse_pos: tuple[int, int]) -> None:
        """Draw top navigation menu bar with Simulation, Plots, and Stats tabs."""
        bar = pygame.Rect(0, 0, WIN_W, TOP_BAR_H)
        pygame.draw.rect(self.screen, TOPBAR_COLOR, bar)
        pygame.draw.line(self.screen, PANEL_BORDER, (0, TOP_BAR_H - 1), (WIN_W, TOP_BAR_H - 1), 2)

        title = self.font_title.render("Rescue-RL Dashboard", True, TEXT_COLOR)
        self.screen.blit(title, (20, 14))

        tabs = [
            ("sim", "[1] Live Simulation", 250, 165),
            ("plots", "[2] Comparison Plots", 425, 180),
            ("stats", "[3] Experiment Stats (E1-E4)", 615, 225),
        ]
        for tab_id, label, x, w in tabs:
            self._draw_button(
                Button(pygame.Rect(x, 8, w, 32), label, f"tab:{tab_id}", active=(self.active_tab == tab_id)),
                mouse_pos,
            )

        badge = self.font_small.render(f"Active: {self.agent_label}", True, MUTED_COLOR)
        self.screen.blit(badge, (WIN_W - badge.get_width() - 18, 17))

    def _cell_rect(self, row: int, col: int) -> pygame.Rect:
        """Compute pixel rectangle for grid cell (row, col)."""
        return pygame.Rect(GRID_X + col * CELL_SIZE, GRID_Y + row * CELL_SIZE, CELL_SIZE, CELL_SIZE)

    def _draw_grid(self) -> None:
        """Draw 10x10 terrain cells, S/A markers, rubble tags, and active fire."""
        layout = self.env.layout
        for r in range(layout.rows):
            for c in range(layout.cols):
                pos = (r, c)
                rect = self._cell_rect(r, c)
                color = FREE_COLOR
                if pos in layout.walls:
                    color = WALL_COLOR
                elif pos in layout.rubble:
                    color = RUBBLE_COLOR
                elif pos == layout.S:
                    color = SAFE_COLOR
                elif pos == layout.A:
                    color = AMBULANCE_COLOR

                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, GRID_LINE_COLOR, rect, 1)

                if pos in self.env.fire:
                    pygame.draw.rect(self.screen, FIRE_OUTER_COLOR, rect.inflate(-6, -6))
                    pygame.draw.rect(self.screen, FIRE_INNER_COLOR, rect.inflate(-18, -18))
                elif pos == layout.S or pos == layout.A:
                    tag = "S" if pos == layout.S else "A"
                    surf = self.font_cell.render(tag, True, AGENT_OUTLINE_COLOR)
                    self.screen.blit(surf, surf.get_rect(center=rect.center))
                elif pos in layout.rubble:
                    surf = self.font_small.render("R", True, AGENT_OUTLINE_COLOR)
                    self.screen.blit(surf, (rect.x + 5, rect.y + 4))

    def _draw_victims_and_agent(self) -> None:
        """Draw waiting victim diamonds, agent circle, and carried victim badge."""
        for v in self.env.victims:
            if v["status"] != "waiting":
                continue
            rect = self._cell_rect(*v["pos"])
            cx, cy = rect.center
            half = CELL_SIZE // 4
            color = INJURED_COLOR if v["injured"] else NON_INJURED_COLOR
            diamond = [(cx, cy - half), (cx + half, cy), (cx, cy + half), (cx - half, cy)]
            pygame.draw.polygon(self.screen, color, diamond)
            pygame.draw.polygon(self.screen, WALL_COLOR, diamond, 2)
            if v["injured"]:
                pygame.draw.line(self.screen, AGENT_OUTLINE_COLOR, (cx - 5, cy), (cx + 5, cy), 2)
                pygame.draw.line(self.screen, AGENT_OUTLINE_COLOR, (cx, cy - 5), (cx, cy + 5), 2)

        agent_rect = self._cell_rect(*self.env.agent_pos)
        radius = int(CELL_SIZE * 0.32)
        pygame.draw.circle(self.screen, AGENT_COLOR, agent_rect.center, radius)
        pygame.draw.circle(self.screen, AGENT_OUTLINE_COLOR, agent_rect.center, radius, 2)
        if self.env.carrying is not None:
            carried = self.env.victims[self.env.carrying]
            badge_color = INJURED_COLOR if carried["injured"] else NON_INJURED_COLOR
            pygame.draw.circle(self.screen, badge_color, agent_rect.center, radius // 2)

    def _draw_victim_strip(self) -> None:
        """Draw compact V1-V4 status cards below the 10x10 grid."""
        strip_y = GRID_Y + self.env.layout.rows * CELL_SIZE + 12
        card_w = (self.env.layout.cols * CELL_SIZE - 18) // 4
        status_colors = {
            "waiting": TEXT_COLOR,
            "carried": WARN_COLOR,
            "delivered": SUCCESS_COLOR,
            "dead": FAIL_COLOR,
        }
        for idx, v in enumerate(self.env.victims):
            x = GRID_X + idx * (card_w + 6)
            rect = pygame.Rect(x, strip_y, card_w, 44)
            pygame.draw.rect(self.screen, PANEL_BG, rect, border_radius=5)
            pygame.draw.rect(self.screen, PANEL_BORDER, rect, 1, border_radius=5)
            kind = "Inj->A" if v["injured"] else "Non->S"
            kind_c = INJURED_COLOR if v["injured"] else NON_INJURED_COLOR
            st = v["status"].upper()
            top = self.font_small.render(f"V{idx + 1} {kind}", True, kind_c)
            bot = self.font_small.render(st, True, status_colors.get(v["status"], TEXT_COLOR))
            self.screen.blit(top, (x + 8, strip_y + 6))
            self.screen.blit(bot, (x + 8, strip_y + 23))

    def _draw_controls_panel(self, mouse_pos: tuple[int, int]) -> None:
        """Draw agent selector, model checkpoint switcher, and playback buttons."""
        panel = pygame.Rect(RIGHT_X, GRID_Y, RIGHT_W, 174)
        pygame.draw.rect(self.screen, PANEL_BG, panel, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, panel, 2, border_radius=6)

        x = RIGHT_X + 14
        self._draw_text("Agent & Model Selection", x, GRID_Y + 10, TEXT_COLOR, self.font_hdr)

        btn_w = (RIGHT_W - 28 - 24) // 4
        for idx, (key, label) in enumerate(AGENT_TYPES):
            bx = x + idx * (btn_w + 8)
            self._draw_button(
                Button(pygame.Rect(bx, GRID_Y + 36, btn_w, 30), label, f"agent:{key}", active=(self.agent_type == key)),
                mouse_pos,
            )

        # Model checkpoint selector row
        is_learner = self.agent_type in ("qlearning", "sarsa")
        paths = self.models.get(self.agent_type, []) if is_learner else []
        has_models = is_learner and len(paths) > 0
        self._draw_button(
            Button(pygame.Rect(x, GRID_Y + 76, 36, 28), "<", "model:prev", enabled=has_models and len(paths) > 1),
            mouse_pos,
        )
        self._draw_button(
            Button(pygame.Rect(x + 42, GRID_Y + 76, 36, 28), ">", "model:next", enabled=has_models and len(paths) > 1),
            mouse_pos,
        )
        self._draw_button(
            Button(pygame.Rect(RIGHT_X + RIGHT_W - 84, GRID_Y + 76, 70, 28), "Reload", "models:refresh"),
            mouse_pos,
        )

        if not is_learner:
            model_txt = f"Baseline policy ({self.agent_label}) - no Q-table"
            model_col = MUTED_COLOR
        elif has_models:
            idx = self.model_idx[self.agent_type] % len(paths)
            n_states = len(self.agent.q_table) if self.agent is not None else 0
            model_txt = f"{paths[idx].name} ({idx + 1}/{len(paths)}, {n_states:,} states)"
            model_col = TEXT_COLOR
        else:
            model_txt = self.status_notice or f"No {self.agent_type} .pkl in {RAW_DIR}"
            model_col = WARN_COLOR
        self.screen.blit(self.font_small.render(model_txt, True, model_col), (x + 86, GRID_Y + 83))

        # Playback controls row
        py = GRID_Y + 116
        pause_lbl = "Resume" if self.paused else "Pause"
        controls = [
            (x, 76, pause_lbl, "sim:toggle_pause", self.agent is not None),
            (x + 82, 56, "Step", "sim:step", self.agent is not None and not self.done),
            (x + 144, 62, "Reset", "sim:reset", True),
            (x + 216, 46, "Sd-", "sim:seed_prev", self.seed > 0),
            (x + 268, 46, "Sd+", "sim:seed_next", True),
            (x + 368, 56, "Spd-", "sim:fps_down", self.step_fps > MIN_STEP_FPS),
            (x + 430, 56, "Spd+", "sim:fps_up", self.step_fps < MAX_STEP_FPS),
        ]
        for bx, bw, lbl, act, en in controls:
            self._draw_button(Button(pygame.Rect(bx, py, bw, 30), lbl, act, enabled=en), mouse_pos)
        seed_surf = self.font_small.render(f"S:{self.seed}", True, MUTED_COLOR)
        self.screen.blit(seed_surf, (x + 320, py + 8))

    def _draw_oxygen_bar(self, x: int, y: int, width: int) -> int:
        """Draw color-coded oxygen progress bar and return next y coordinate."""
        ratio = max(0.0, min(1.0, self.env.oxygen / float(config.OXYGEN_MAX)))
        bar_rect = pygame.Rect(x, y, width, 16)
        pygame.draw.rect(self.screen, BG_COLOR, bar_rect)
        fill_color = SUCCESS_COLOR if ratio > 0.5 else (WARN_COLOR if ratio > 0.2 else FAIL_COLOR)
        fill_w = int(width * ratio)
        if fill_w > 0:
            pygame.draw.rect(self.screen, fill_color, pygame.Rect(x, y, fill_w, 16))
        pygame.draw.rect(self.screen, PANEL_BORDER, bar_rect, 1)
        return y + 24

    def _draw_legend_and_keys(self, x: int, y: int) -> None:
        """Draw two-column map legend and keyboard shortcuts inside the HUD."""
        y = self._draw_text("Legend & Shortcuts:", x, y, MUTED_COLOR, self.font_small)
        items = [
            (AGENT_COLOR, "Agent"),
            (INJURED_COLOR, "Injured V (+ -> A)"),
            (NON_INJURED_COLOR, "Non-inj V (-> S)"),
            (FIRE_OUTER_COLOR, "Fire (fatal)"),
            (RUBBLE_COLOR, "Rubble (5 O2)"),
            (SAFE_COLOR, "Safe S (refill)"),
            (AMBULANCE_COLOR, "Ambulance A"),
            (WALL_COLOR, "Wall (blocked)"),
        ]
        for idx, (color, label) in enumerate(items):
            col_x = x + (idx % 2) * 246
            row_y = y + (idx // 2) * 19
            swatch = pygame.Rect(col_x, row_y + 1, 11, 11)
            pygame.draw.rect(self.screen, color, swatch)
            pygame.draw.rect(self.screen, GRID_LINE_COLOR, swatch, 1)
            surf = self.font_small.render(label, True, MUTED_COLOR)
            self.screen.blit(surf, (col_x + 17, row_y))

        fy = y + 4 * 19 + 8
        self._draw_text(
            "[Space] Pause  [N] Step  [R] New Seed  [Up/Down] Speed  [Left/Right] Model  [Esc] Quit",
            x, fy, DIM_COLOR, self.font_small,
        )

    def _draw_hud(self) -> None:
        """Draw simulation metrics HUD, oxygen bar, carrying status, and legend."""
        hud_y = GRID_Y + 186
        hud_h = WIN_H - hud_y - 18
        panel = pygame.Rect(RIGHT_X, hud_y, RIGHT_W, hud_h)
        pygame.draw.rect(self.screen, PANEL_BG, panel, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, panel, 2, border_radius=6)

        x = RIGHT_X + 14
        y = hud_y + 12
        col2 = RIGHT_X + 266
        outcome, outcome_color = self.outcome_text()

        self.screen.blit(self.font_hdr.render(f"Outcome: {outcome}", True, outcome_color), (x, y))
        spd_s = self.font_small.render(f"Speed: {self.step_fps} Hz | Seed: {self.seed}", True, MUTED_COLOR)
        self.screen.blit(spd_s, (col2, y + 2))
        y += 28

        delivered = self.info.get("delivered", 0)
        dead_v = self.info.get("dead_victims", 0)
        pairs = (
            (f"Step: {self.env.steps} / {config.STEP_CAP}", f"Return: {self.ep_return:+.1f}"),
            (f"Last Action: {self.last_action}", f"Fire Cells: {len(self.env.fire)} / {config.FIRE_CAP}"),
            (f"Delivered: {delivered} / {config.N_VICTIMS}", f"Dead Victims: {dead_v}"),
        )
        for left_txt, right_txt in pairs:
            self.screen.blit(self.font_body.render(left_txt, True, TEXT_COLOR), (x, y))
            self.screen.blit(self.font_body.render(right_txt, True, TEXT_COLOR), (col2, y))
            y += 22

        y += 4
        y = self._draw_text(f"Oxygen: {self.env.oxygen} / {config.OXYGEN_MAX}", x, y)
        y = self._draw_oxygen_bar(x, y, RIGHT_W - 28)

        if self.env.carrying is None:
            carry_txt, carry_col = "Carrying: None", TEXT_COLOR
        else:
            v = self.env.victims[self.env.carrying]
            kind = "Injured -> A" if v["injured"] else "Non-injured -> S"
            carry_txt = f"Carrying: V{self.env.carrying + 1} ({kind})"
            carry_col = INJURED_COLOR if v["injured"] else NON_INJURED_COLOR
        y = self._draw_text(carry_txt, x, y, carry_col)
        pygame.draw.line(self.screen, PANEL_BORDER, (x, y + 2), (RIGHT_X + RIGHT_W - 14, y + 2), 1)
        self._draw_legend_and_keys(x, y + 12)

    def _draw_sim_tab(self, mouse_pos: tuple[int, int]) -> None:
        """Render the Live Simulation tab (grid, victim strip, controls, HUD)."""
        self._draw_grid()
        self._draw_victims_and_agent()
        self._draw_victim_strip()
        self._draw_controls_panel(mouse_pos)
        self._draw_hud()

    def _get_plot_surface(self, filename: str) -> pygame.Surface | None:
        """Load and cache a PNG figure from results/figures/."""
        if filename not in self.plot_cache:
            path = FIGURES_DIR / filename
            if path.is_file():
                self.plot_cache[filename] = pygame.image.load(str(path)).convert_alpha()
            else:
                self.plot_cache[filename] = None
        return self.plot_cache[filename]

    def _draw_plots_tab(self, mouse_pos: tuple[int, int]) -> None:
        """Render the Comparison Plots tab displaying E1-E4 figures."""
        btn_y = 62
        x = 20
        for idx, (_, label, _, _) in enumerate(PLOT_SPECS):
            bw = 154
            self._draw_button(
                Button(pygame.Rect(x, btn_y, bw, 32), label, f"plot:{idx}", active=(self.active_plot_idx == idx)),
                mouse_pos,
            )
            x += bw + 8
        self._draw_button(
            Button(pygame.Rect(WIN_W - 110, btn_y, 90, 32), "Reload", "plots:reload"),
            mouse_pos,
        )

        _, title, filename, caption = PLOT_SPECS[self.active_plot_idx]
        card = pygame.Rect(20, 108, WIN_W - 40, 506)
        pygame.draw.rect(self.screen, PLOT_CARD_BG, card, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, card, 2, border_radius=6)

        surf = self._get_plot_surface(filename)
        if surf is None:
            msg = f"Figure not found: {FIGURES_DIR / filename}  (run: python -m src.plots)"
            err = self.font_hdr.render(msg, True, FAIL_COLOR)
            self.screen.blit(err, err.get_rect(center=card.center))
        else:
            max_w, max_h = card.width - 24, card.height - 24
            sw, sh = surf.get_size()
            scale = min(max_w / sw, max_h / sh)
            tw, th = max(1, int(sw * scale)), max(1, int(sh * scale))
            scaled = pygame.transform.smoothscale(surf, (tw, th))
            self.screen.blit(scaled, scaled.get_rect(center=card.center))

        footer = pygame.Rect(20, 624, WIN_W - 40, 42)
        pygame.draw.rect(self.screen, PANEL_BG, footer, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, footer, 1, border_radius=6)
        self.screen.blit(self.font_body.render(f"{title}: {caption}", True, TEXT_COLOR), (32, 632))
        hint = self.font_small.render(f"File: {FIGURES_DIR / filename}  |  [Left/Right] Switch Plot", True, MUTED_COLOR)
        self.screen.blit(hint, (32, 649))

    def _draw_table(self, headers: list[str], rows: list[list[str]], rect: pygame.Rect) -> None:
        """Draw a fixed-width aligned statistics table inside rect."""
        pygame.draw.rect(self.screen, PANEL_BG, rect, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, rect, 2, border_radius=6)
        n_cols = len(headers)
        first_w = 195 if len(headers[0]) > 8 else 115
        col_w = (rect.width - 24 - first_w) // max(1, n_cols - 1)

        def col_x(c: int) -> int:
            return rect.x + 14 if c == 0 else rect.x + 14 + first_w + (c - 1) * col_w

        hy = rect.y + 10
        pygame.draw.rect(self.screen, CARD_ALT_BG, pygame.Rect(rect.x + 4, hy - 4, rect.width - 8, 26))
        for c, h in enumerate(headers):
            self.screen.blit(self.font_hdr.render(h, True, WARN_COLOR), (col_x(c), hy))

        row_h = 22 if len(rows) > 10 else 30
        ry = hy + 30
        for idx, row in enumerate(rows):
            if ry + row_h > rect.bottom - 6:
                break
            if idx % 2 == 1:
                pygame.draw.rect(self.screen, CARD_ALT_BG, pygame.Rect(rect.x + 4, ry - 2, rect.width - 8, row_h))
            for c, val in enumerate(row):
                color = TEXT_COLOR if c == 0 else MUTED_COLOR
                if headers[c].startswith("Success") and val != "-":
                    color = SUCCESS_COLOR
                self.screen.blit(self.font_small.render(val, True, color), (col_x(c), ry + 3))
            ry += row_h

    def _draw_stats_tab(self, mouse_pos: tuple[int, int]) -> None:
        """Render the Experiment Stats tab showing E1-E4 CSV tables and insights."""
        exp_buttons = (
            ("E1", "E1: Baselines vs Learners", 220),
            ("E2", "E2: Hyperparameters", 190),
            ("E3", "E3: Reward Shaping", 180),
            ("E4", "E4: Fire Scale Stress", 200),
        )
        x, y = 20, 62
        for exp_id, label, bw in exp_buttons:
            self._draw_button(
                Button(pygame.Rect(x, y, bw, 32), label, f"exp:{exp_id}", active=(self.active_exp == exp_id)),
                mouse_pos,
            )
            x += bw + 10
        self._draw_button(Button(pygame.Rect(WIN_W - 110, y, 90, 32), "Reload", "stats:reload"), mouse_pos)

        data = self.stats_data.get(self.active_exp, {"headers": [], "rows": [], "notes": []})
        table_rect = pygame.Rect(20, 108, WIN_W - 40, 424)
        self._draw_table(data["headers"], data["rows"], table_rect)

        notes_rect = pygame.Rect(20, 544, WIN_W - 40, 122)
        pygame.draw.rect(self.screen, PANEL_BG, notes_rect, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, notes_rect, 2, border_radius=6)
        ny = self._draw_text(
            f"{self.active_exp} Summary & Key Findings (mean +/- std across seeds):",
            34, 554, TEXT_COLOR, self.font_hdr,
        )
        for note in data["notes"]:
            ny = self._draw_text(f"- {note}", 38, ny, MUTED_COLOR, self.font_body)

    def render(self) -> None:
        """Render the active dashboard tab."""
        self.buttons.clear()
        mouse_pos = pygame.mouse.get_pos()
        self.screen.fill(BG_COLOR)
        self._draw_top_bar(mouse_pos)
        if self.active_tab == "sim":
            self._draw_sim_tab(mouse_pos)
        elif self.active_tab == "plots":
            self._draw_plots_tab(mouse_pos)
        else:
            self._draw_stats_tab(mouse_pos)
        pygame.display.flip()

    def run(self) -> None:
        """Execute main event, stepping, and rendering loop until exit."""
        running = True
        while running:
            dt = self.clock.tick(RENDER_FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                if event.type == pygame.KEYDOWN and not self.handle_key(event.key):
                    running = False
                    break
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)

            if self.active_tab == "sim" and not self.paused and not self.done and self.agent is not None:
                self.step_timer += dt
                step_interval = 1.0 / float(self.step_fps)
                while self.step_timer >= step_interval and not self.done:
                    self.step_timer -= step_interval
                    self.step_once()

            self.render()

        pygame.quit()


def main(argv: list[str] | None = None) -> None:
    """Entry point for CLI execution of the Rescue-RL dashboard."""
    args = parse_args(argv)
    agent, agent_label = build_agent(args.agent, seed=args.seed, qtable=args.qtable)
    viewer = RescueViewer(
        agent=agent,
        agent_label=agent_label,
        seed=args.seed,
        step_fps=args.fps,
        qtable_path=args.qtable,
    )
    viewer.run()


if __name__ == "__main__":
    main()
