"""Interactive Pygame dashboard for Rescue-RL.

Implements DESIGN.md section 11: live simulation with in-GUI agent/model
selection (Random, Greedy, Q-learning, SARSA), comparison plots tab for E1-E4
figures, and experiment stats tab summarizing E1-E4 CSV metrics and H1 results.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np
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
IMAGES_DIR = Path("Images")
MUSIC_PATH = IMAGES_DIR / "audio" / "DavidKBD - Code injection Pack - 01 - Underbeat.ogg"
MUSIC_VOLUME = 0.35
LOW_OXYGEN_THRESHOLD = 6
TRAIL_MAX_LEN = 6

SPRITE_FILES: dict[str, str] = {
    "ambulance": "ambulance-cartoon.jpg",
    "agent": "brawlbot_trans.png",
    "fire": "fire_prev.png",
    "victim_injured": "human.png",
    "victim_non_injured": "npchuman.gif",
    "rubble": "Red rubble ch16.png",
}

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    config.UP: (-1, 0),
    config.DOWN: (1, 0),
    config.LEFT: (0, -1),
    config.RIGHT: (0, 1),
}

# Color palette (cohesive dark-slate tactical grid so photo/painted sprites blend cleanly)
BG_COLOR: Color = (20, 24, 31)
TOPBAR_COLOR: Color = (28, 33, 44)
PANEL_BG: Color = (30, 36, 47)
PANEL_BORDER: Color = (68, 77, 96)
CARD_ALT_BG: Color = (38, 44, 58)
BTN_BG: Color = (46, 53, 68)
BTN_HOVER: Color = (62, 72, 92)
BTN_ACTIVE: Color = (45, 110, 200)
BTN_DISABLED: Color = (36, 40, 50)
GRID_LINE_COLOR: Color = (92, 102, 118)
TEXT_COLOR: Color = (236, 240, 244)
MUTED_COLOR: Color = (165, 174, 188)
DIM_COLOR: Color = (110, 118, 132)

FREE_COLOR: Color = (72, 79, 90)
FREE_ALT_COLOR: Color = (66, 73, 84)
WALL_COLOR: Color = (31, 35, 43)
WALL_TOP_COLOR: Color = (54, 60, 72)
RUBBLE_COLOR: Color = (116, 94, 78)
SAFE_COLOR: Color = (52, 168, 92)
AMBULANCE_COLOR: Color = (48, 136, 224)
FIRE_OUTER_COLOR: Color = (229, 75, 45)
FIRE_INNER_COLOR: Color = (255, 182, 56)

AGENT_COLOR: Color = (64, 156, 232)
AGENT_OUTLINE_COLOR: Color = (255, 255, 255)
INJURED_COLOR: Color = (235, 64, 112)
NON_INJURED_COLOR: Color = (245, 190, 48)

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


@dataclass
class FloatingText:
    """Short-lived reward/event popup floating upward on the board."""

    x: float
    y: float
    text: str
    color: Color
    age: float = 0.0
    duration: float = 0.95


@dataclass
class RingEffect:
    """Expanding circular pulse ring for pickups, drops, refills, and hazards."""

    x: float
    y: float
    color: Color
    start_r: float
    end_r: float
    age: float = 0.0
    duration: float = 0.5
    width: int = 3


@dataclass
class Particle:
    """Small drifting ember or spark particle over active fire or events."""

    x: float
    y: float
    vx: float
    vy: float
    size: float
    color: Color
    age: float = 0.0
    duration: float = 0.7


def _ease_out_cubic(t: float) -> float:
    """Map linear progress t in [0, 1] to smooth ease-out cubic curve."""
    clamped = max(0.0, min(1.0, t))
    inv = 1.0 - clamped
    return 1.0 - inv * inv * inv


def _surface_to_rgba(surface: pygame.Surface) -> tuple[np.ndarray, np.ndarray]:
    """Copy a pygame surface into (rgb[w,h,3], alpha[w,h]) uint8 numpy arrays."""
    conv = surface.convert_alpha()
    rgb = pygame.surfarray.array3d(conv).copy()
    alpha = pygame.surfarray.array_alpha(conv).copy()
    return rgb, alpha


def _rgba_to_surface(rgb: np.ndarray, alpha: np.ndarray) -> pygame.Surface:
    """Build an SRCALPHA pygame surface from (rgb[w,h,3], alpha[w,h]) arrays."""
    w, h = alpha.shape
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.surfarray.blit_array(surf, rgb)
    pygame.surfarray.pixels_alpha(surf)[:, :] = alpha
    return surf.convert_alpha()


def _flood_remove_bg(alpha: np.ndarray, bg_mask: np.ndarray) -> np.ndarray:
    """Clear alpha on background pixels connected to the image border via BFS."""
    w, h = bg_mask.shape
    visited = np.zeros((w, h), dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if bg_mask[x, y] and not visited[x, y]:
                visited[x, y] = True
                queue.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if bg_mask[x, y] and not visited[x, y]:
                visited[x, y] = True
                queue.append((x, y))
    while queue:
        cx, cy = queue.popleft()
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h and not visited[nx, ny] and bg_mask[nx, ny]:
                visited[nx, ny] = True
                queue.append((nx, ny))
    out = alpha.copy()
    out[visited] = 0
    return out


def _drop_small_islands(alpha: np.ndarray, min_pixels: int) -> np.ndarray:
    """Zero out tiny disconnected opaque fragments (such as cartoon speed lines)."""
    w, h = alpha.shape
    opaque = alpha > 24
    seen = np.zeros((w, h), dtype=bool)
    out = alpha.copy()
    for sx in range(w):
        for sy in range(h):
            if not opaque[sx, sy] or seen[sx, sy]:
                continue
            comp: list[tuple[int, int]] = []
            queue: deque[tuple[int, int]] = deque([(sx, sy)])
            seen[sx, sy] = True
            while queue:
                cx, cy = queue.popleft()
                comp.append((cx, cy))
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    for ny in range(max(0, cy - 1), min(h, cy + 2)):
                        if not seen[nx, ny] and opaque[nx, ny]:
                            seen[nx, ny] = True
                            queue.append((nx, ny))
            if len(comp) < min_pixels:
                for px, py in comp:
                    out[px, py] = 0
    return out


def _tint_surface(surface: pygame.Surface, tint: Color, strength: float) -> pygame.Surface:
    """Blend a subtle color tint over opaque pixels while keeping shading intact."""
    rgb, alpha = _surface_to_rgba(surface)
    rgb_f = rgb.astype(np.float32)
    tint_arr = np.array(tint, dtype=np.float32)
    blended = np.clip(rgb_f * (1.0 - strength) + tint_arr * strength, 0, 255).astype(np.uint8)
    return _rgba_to_surface(blended, alpha)


def _crop_and_fit(
    surface: pygame.Surface,
    canvas_size: int,
    fill_ratio: float = 0.84,
    bottom_align: bool = False,
) -> pygame.Surface:
    """Trim transparent margins and proportionally fit sprite into a square canvas."""
    bounds = surface.get_bounding_rect(min_alpha=14)
    cropped = surface.subsurface(bounds).copy() if bounds.width > 0 and bounds.height > 0 else surface
    cw, ch = cropped.get_size()
    max_dim = max(1, int(round(canvas_size * fill_ratio)))
    scale = min(max_dim / float(cw), max_dim / float(ch))
    tw, th = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    scaled = pygame.transform.smoothscale(cropped, (tw, th))
    canvas = pygame.Surface((canvas_size, canvas_size), pygame.SRCALPHA)
    tx = (canvas_size - tw) // 2
    ty = canvas_size - th - max(2, (canvas_size - max_dim) // 2) if bottom_align else (canvas_size - th) // 2
    canvas.blit(scaled, (tx, ty))
    return canvas.convert_alpha()


def _make_clean_ambulance(path: Path, cell_size: int) -> pygame.Surface:
    """Remove white JPEG outer background and cartoon speed dashes from ambulance."""
    raw = pygame.image.load(str(path))
    rgb, alpha = _surface_to_rgba(raw)
    rgb_i = rgb.astype(np.int16)
    chroma = rgb_i.max(axis=2) - rgb_i.min(axis=2)
    near_white = (rgb_i.min(axis=2) >= 224) & (chroma <= 26)
    alpha = _flood_remove_bg(alpha, near_white)
    # Remove detached cartoon speed lines/dots around the vehicle.
    alpha = _drop_small_islands(alpha, min_pixels=80)
    # Soften anti-aliased light fringes left by JPEG compression.
    fringe = (alpha > 0) & (rgb_i.min(axis=2) >= 210) & (chroma <= 20)
    # Only fade bright pixels adjacent to transparency so the white body stays solid.
    padded = np.pad(alpha == 0, 1, constant_values=True)
    touches_bg = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    alpha[fringe & touches_bg] = 90
    cleaned = _rgba_to_surface(rgb, alpha)
    return _crop_and_fit(cleaned, cell_size, fill_ratio=0.90, bottom_align=False)


def _make_clean_human(path: Path, cell_size: int) -> pygame.Surface:
    """Strip dark charcoal background from human.png and tint rose for injured clarity."""
    raw = pygame.image.load(str(path))
    rgb, alpha = _surface_to_rgba(raw)
    dark_bg = rgb.max(axis=2) <= 52
    alpha = _flood_remove_bg(alpha, dark_bg)
    # Feather faint dark halo pixels touching the newly cleared background.
    padded = np.pad(alpha == 0, 1, constant_values=True)
    touches_bg = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    dark_halo = (alpha > 0) & (rgb.max(axis=2) <= 88) & touches_bg
    alpha[dark_halo] = 0
    cleaned = _rgba_to_surface(rgb, alpha)
    tinted = _tint_surface(cleaned, (242, 108, 138), strength=0.28)
    return _crop_and_fit(tinted, cell_size, fill_ratio=0.80, bottom_align=True)


def _make_textured_tile(base: Color, seed: int, size: int, grain: int = 8) -> pygame.Surface:
    """Generate a subtle procedural asphalt/concrete tile matching realistic sprites."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(-grain, grain + 1, size=(size, size, 1), dtype=np.int16)
    arr = np.broadcast_to(np.array(base, dtype=np.int16), (size, size, 3)).copy()
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    surf = pygame.Surface((size, size))
    pygame.surfarray.blit_array(surf, arr)
    # Subtle bevel border gives tiles depth without harsh white grid lines.
    pygame.draw.line(surf, tuple(min(255, c + 12) for c in base), (0, 0), (size - 1, 0), 1)
    pygame.draw.line(surf, tuple(min(255, c + 10) for c in base), (0, 0), (0, size - 1), 1)
    pygame.draw.line(surf, tuple(max(0, c - 14) for c in base), (0, size - 1), (size - 1, size - 1), 1)
    pygame.draw.line(surf, tuple(max(0, c - 14) for c in base), (size - 1, 0), (size - 1, size - 1), 1)
    return surf.convert()


def _make_wall_tile(size: int) -> pygame.Surface:
    """Build a dark concrete/brick barrier tile with raised top bevel."""
    surf = _make_textured_tile(WALL_COLOR, seed=101, size=size, grain=5)
    top = pygame.Rect(3, 3, size - 6, size - 10)
    pygame.draw.rect(surf, WALL_TOP_COLOR, top, border_radius=3)
    # Subtle masonry seam lines.
    mid_y = top.y + top.height // 2
    pygame.draw.line(surf, WALL_COLOR, (top.x, mid_y), (top.right - 1, mid_y), 2)
    pygame.draw.line(surf, WALL_COLOR, (top.centerx, top.y), (top.centerx, mid_y), 2)
    pygame.draw.line(surf, WALL_COLOR, (top.x + top.width // 4, mid_y), (top.x + top.width // 4, top.bottom - 1), 2)
    pygame.draw.line(surf, WALL_COLOR, (top.x + (3 * top.width) // 4, mid_y), (top.x + (3 * top.width) // 4, top.bottom - 1), 2)
    pygame.draw.rect(surf, (74, 82, 98), top, 1, border_radius=3)
    return surf.convert()


def _make_safe_tile(size: int, font: pygame.font.Font) -> pygame.Surface:
    """Build a cohesive emerald safe-zone bay tile matching the dark asphalt theme."""
    surf = _make_textured_tile((42, 68, 56), seed=202, size=size, grain=5)
    pad = pygame.Rect(4, 4, size - 8, size - 8)
    pygame.draw.rect(surf, (38, 108, 68), pad, border_radius=6)
    pygame.draw.rect(surf, SAFE_COLOR, pad, 2, border_radius=6)
    center = (size // 2, size // 2)
    pygame.draw.circle(surf, (218, 250, 226), center, size // 3, 2)
    s_txt = font.render("S", True, (240, 255, 244))
    surf.blit(s_txt, s_txt.get_rect(center=center))
    return surf.convert()


def _make_ambulance_bay_tile(size: int) -> pygame.Surface:
    """Build a dark blue emergency bay pad underneath the ambulance sprite."""
    surf = _make_textured_tile((42, 54, 72), seed=303, size=size, grain=5)
    pad = pygame.Rect(3, 3, size - 6, size - 6)
    pygame.draw.rect(surf, (36, 72, 118), pad, border_radius=6)
    pygame.draw.rect(surf, AMBULANCE_COLOR, pad, 2, border_radius=6)
    return surf.convert()


def _make_rubble_tile(path: Path, size: int) -> pygame.Surface:
    """Scale rubble photo texture full-bleed with a subtle vignette border."""
    raw = pygame.image.load(str(path)).convert_alpha()
    tile = pygame.transform.smoothscale(raw, (size, size))
    # Slightly darken edges so rubble cells sit cleanly beside asphalt tiles.
    shade = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.rect(shade, (0, 0, 0, 95), shade.get_rect(), 2)
    tile.blit(shade, (0, 0))
    return tile.convert_alpha()


def _load_single_sprite(key: str, path: Path, cell_size: int) -> pygame.Surface | None:
    """Load, clean, and normalize one image from Images/ if it exists."""
    if not path.is_file():
        return None
    if key == "ambulance":
        return _make_clean_ambulance(path, cell_size)
    if key == "victim_injured":
        return _make_clean_human(path, cell_size)
    if key == "rubble":
        return _make_rubble_tile(path, cell_size)
    raw = pygame.image.load(str(path)).convert_alpha()
    if key == "agent":
        return _crop_and_fit(raw, cell_size, fill_ratio=0.86, bottom_align=True)
    if key == "fire":
        return _crop_and_fit(raw, cell_size, fill_ratio=0.96, bottom_align=True)
    if key == "victim_non_injured":
        # Lightly soften saturated pixel-art colors to blend better with dark slate terrain.
        softened = _tint_surface(raw, (186, 178, 166), strength=0.14)
        return _crop_and_fit(softened, cell_size, fill_ratio=0.80, bottom_align=True)
    return _crop_and_fit(raw, cell_size, fill_ratio=0.84)


def _build_legend_icon(base: pygame.Surface | None, size: int, fallback: Color) -> pygame.Surface:
    """Create a crisp square thumbnail for the HUD legend."""
    icon = pygame.Surface((size, size), pygame.SRCALPHA)
    if base is not None:
        scaled = pygame.transform.smoothscale(base, (size, size))
        icon.blit(scaled, (0, 0))
    else:
        pygame.draw.rect(icon, fallback, icon.get_rect(), border_radius=2)
    return icon.convert_alpha()


def load_visual_assets(cell_size: int, font_cell: pygame.font.Font, images_dir: Path = IMAGES_DIR) -> dict[str, Any]:
    """Load and prepare all normalized sprites, procedural tiles, and thumbnails."""
    sprites: dict[str, pygame.Surface | None] = {}
    missing: list[str] = []
    for key, filename in SPRITE_FILES.items():
        try:
            loaded = _load_single_sprite(key, images_dir / filename, cell_size)
        except (pygame.error, OSError):
            loaded = None
        sprites[key] = loaded
        if loaded is None:
            missing.append(filename)

    agent_surf = sprites["agent"]
    agent_left = pygame.transform.flip(agent_surf, True, False).convert_alpha() if agent_surf else None
    inj_surf = sprites["victim_injured"]
    non_surf = sprites["victim_non_injured"]
    amb_surf = sprites["ambulance"]
    amb_bay = _make_ambulance_bay_tile(cell_size)
    safe_tile = _make_safe_tile(cell_size, font_cell)
    wall_tile = _make_wall_tile(cell_size)

    # Composite ambulance thumbnail over its bay tile for clarity in the legend.
    amb_legend_base = amb_bay.copy()
    if amb_surf is not None:
        amb_legend_base.blit(amb_surf, (0, 0))

    # Pre-rendered soft radial fire glow so flames blend into dark asphalt with zero hard edge.
    fire_glow = pygame.Surface((cell_size, cell_size), pygame.SRCALPHA)
    gc = (cell_size // 2, int(cell_size * 0.68))
    for step in range(18, 0, -1):
        frac = step / 18.0
        rx = max(2, int(cell_size * 0.48 * frac))
        ry = max(2, int(cell_size * 0.34 * frac))
        alpha = int(16 * (1.0 - frac * 0.72))
        col = (255, int(170 - 90 * frac), 24, alpha)
        pygame.draw.ellipse(fire_glow, col, (gc[0] - rx, gc[1] - ry, rx * 2, ry * 2))

    mini_size = 20
    carry_inj = pygame.transform.smoothscale(inj_surf, (mini_size, mini_size)).convert_alpha() if inj_surf else None
    carry_non = pygame.transform.smoothscale(non_surf, (mini_size, mini_size)).convert_alpha() if non_surf else None

    legend_sz = 16
    return {
        "sprites": sprites,
        "agent_right": agent_surf,
        "agent_left": agent_left,
        "carry_injured": carry_inj,
        "carry_non_injured": carry_non,
        "fire_glow": fire_glow.convert_alpha(),
        "tile_free": _make_textured_tile(FREE_COLOR, seed=11, size=cell_size, grain=6),
        "tile_free_alt": _make_textured_tile(FREE_ALT_COLOR, seed=23, size=cell_size, grain=6),
        "tile_wall": wall_tile,
        "tile_safe": safe_tile,
        "tile_amb_bay": amb_bay,
        "missing": missing,
        "legend": {
            "agent": _build_legend_icon(agent_surf, legend_sz, AGENT_COLOR),
            "victim_injured": _build_legend_icon(inj_surf, legend_sz, INJURED_COLOR),
            "victim_non_injured": _build_legend_icon(non_surf, legend_sz, NON_INJURED_COLOR),
            "fire": _build_legend_icon(sprites["fire"], legend_sz, FIRE_OUTER_COLOR),
            "rubble": _build_legend_icon(sprites["rubble"], legend_sz, RUBBLE_COLOR),
            "safe": _build_legend_icon(safe_tile, legend_sz, SAFE_COLOR),
            "ambulance": _build_legend_icon(amb_legend_base, legend_sz, AMBULANCE_COLOR),
            "wall": _build_legend_icon(wall_tile, legend_sz, WALL_COLOR),
        },
        "strip_icons": {
            True: pygame.transform.smoothscale(inj_surf, (28, 28)).convert_alpha() if inj_surf else None,
            False: pygame.transform.smoothscale(non_surf, (28, 28)).convert_alpha() if non_surf else None,
        },
    }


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

        # Smooth transition and visual effect state (decoupled from simulation tick).
        self.anim_time: float = 0.0
        self.visual_agent_from: tuple[float, float] = (0.0, 0.0)
        self.visual_agent_to: tuple[float, float] = (0.0, 0.0)
        self.move_progress: float = 1.0
        self.move_duration: float = 0.18
        self.agent_facing_left: bool = False
        self.move_tilt_sign: float = 0.0
        self.agent_trail: deque[tuple[int, int]] = deque(maxlen=TRAIL_MAX_LEN)
        self.bump_dir: tuple[int, int] = (0, 0)
        self.bump_timer: float = 0.0
        self.visual_oxygen: float = float(config.OXYGEN_MAX)
        self.fire_ages: dict[tuple[int, int], float] = {}
        self.shake_timer: float = 0.0
        self.shake_strength: float = 0.0
        self.ember_acc: float = 0.0
        self.episode_end_age: float = 0.0
        self.popups: list[FloatingText] = []
        self.rings: list[RingEffect] = []
        self.particles: list[Particle] = []
        self.vfx_rng = np.random.default_rng(12345)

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
        self.font_tiny = pygame.font.SysFont("consolas", 10, bold=True)
        self.font_cell = pygame.font.SysFont("consolas", 19, bold=True)
        self.assets = load_visual_assets(CELL_SIZE, self.font_cell)
        board_w = self.env.layout.cols * CELL_SIZE
        board_h = self.env.layout.rows * CELL_SIZE
        self.board_surf = pygame.Surface((board_w, board_h)).convert()
        self.music_available: bool = False
        self.music_muted: bool = False
        self._init_music()
        self.reset_episode(increment_seed=False)

    def _init_music(self) -> None:
        """Start looping background music if pygame mixer and audio file are available."""
        if not MUSIC_PATH.is_file():
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(str(MUSIC_PATH))
            pygame.mixer.music.set_volume(MUSIC_VOLUME)
            pygame.mixer.music.play(loops=-1, fade_ms=900)
            self.music_available = True
        except pygame.error:
            self.music_available = False

    def toggle_mute(self) -> None:
        """Mute or unmute looping background music without losing track position."""
        self.music_muted = not self.music_muted
        if not self.music_available:
            return
        try:
            if self.music_muted:
                pygame.mixer.music.pause()
            else:
                pygame.mixer.music.unpause()
        except pygame.error:
            pass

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
        """Reset environment and clear transition/effect state for a new episode."""
        if increment_seed:
            self.seed += 1
        self.state, self.info = self.env.reset(seed=self.seed)
        self.ep_return = 0.0
        self.last_action = "-"
        self.terminated = False
        self.truncated = False
        self.step_timer = 0.0
        start = (float(self.env.agent_pos[0]), float(self.env.agent_pos[1]))
        self.visual_agent_from = start
        self.visual_agent_to = start
        self.move_progress = 1.0
        self.agent_facing_left = False
        self.move_tilt_sign = 0.0
        self.agent_trail.clear()
        self.bump_timer = 0.0
        self.visual_oxygen = float(self.env.oxygen)
        # Pre-age initial fire cells so they appear active immediately at step 0.
        self.fire_ages = {cell: 1.0 for cell in self.env.fire}
        self.shake_timer = 0.0
        self.shake_strength = 0.0
        self.episode_end_age = 0.0
        self.popups.clear()
        self.rings.clear()
        self.particles.clear()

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

    def _local_cell_center(self, row: float, col: float) -> tuple[float, float]:
        """Convert (possibly interpolated) grid coordinates to board pixel center."""
        return ((col + 0.5) * CELL_SIZE, (row + 0.5) * CELL_SIZE)

    def _current_visual_pos(self) -> tuple[float, float]:
        """Return smoothly eased (row, col) position of the agent sprite."""
        eased = _ease_out_cubic(self.move_progress)
        r = self.visual_agent_from[0] + (self.visual_agent_to[0] - self.visual_agent_from[0]) * eased
        c = self.visual_agent_from[1] + (self.visual_agent_to[1] - self.visual_agent_from[1]) * eased
        return r, c

    def _spawn_burst(self, row: int, col: int, color: Color, count: int = 8) -> None:
        """Spawn short radial spark particles centered on a grid cell."""
        cx, cy = self._local_cell_center(row, col)
        for _ in range(count):
            ang = float(self.vfx_rng.uniform(0.0, 2.0 * math.pi))
            spd = float(self.vfx_rng.uniform(28.0, 82.0))
            self.particles.append(
                Particle(
                    x=cx,
                    y=cy,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    size=float(self.vfx_rng.uniform(2.0, 3.8)),
                    color=color,
                    duration=float(self.vfx_rng.uniform(0.35, 0.65)),
                )
            )

    def _record_step_effects(
        self,
        action: int,
        reward: float,
        prev_pos: tuple[int, int],
        prev_carrying: int | None,
        prev_delivered: int,
        prev_oxygen: int,
        prev_fire: set[tuple[int, int]],
        prev_statuses: list[str],
    ) -> None:
        """Trigger smooth movement, popups, rings, and particles for one step."""
        cur_pos = self.env.agent_pos
        if cur_pos != prev_pos:
            self.agent_trail.append(prev_pos)
            self.visual_agent_from = self._current_visual_pos()
            self.visual_agent_to = (float(cur_pos[0]), float(cur_pos[1]))
            self.move_progress = 0.0
            self.move_duration = max(0.05, min(0.24, 0.85 / float(self.step_fps)))
            if cur_pos[1] < prev_pos[1]:
                self.agent_facing_left = True
                self.move_tilt_sign = 1.0
            elif cur_pos[1] > prev_pos[1]:
                self.agent_facing_left = False
                self.move_tilt_sign = -1.0
            else:
                self.move_tilt_sign = 0.0
            # Light dust puff on steps; heavier debris puff when entering rubble.
            on_rubble = cur_pos in self.env.layout.rubble
            dust_col = (190, 152, 118) if on_rubble else (150, 162, 178)
            self._spawn_burst(prev_pos[0], prev_pos[1], dust_col, count=7 if on_rubble else 3)
        elif action in ACTION_DELTAS:
            self.bump_dir = ACTION_DELTAS[action]
            self.bump_timer = 0.16

        ax, ay = self._local_cell_center(*cur_pos)
        if self.env.carrying is not None and prev_carrying is None:
            v = self.env.victims[self.env.carrying]
            c = INJURED_COLOR if v["injured"] else NON_INJURED_COLOR
            self.rings.append(RingEffect(ax, ay, c, 10.0, 38.0, duration=0.45))
            self.popups.append(FloatingText(ax, ay - 14, f"+{config.R_RESCUE} RESCUE", c))
            self._spawn_burst(cur_pos[0], cur_pos[1], c, count=10)

        new_delivered = int(self.info.get("delivered", 0))
        if new_delivered > prev_delivered:
            self.rings.append(RingEffect(ax, ay, SUCCESS_COLOR, 10.0, 48.0, duration=0.55, width=4))
            self.popups.append(FloatingText(ax, ay - 16, f"+{int(round(reward))} SAVED!", SUCCESS_COLOR))
            self._spawn_burst(cur_pos[0], cur_pos[1], SUCCESS_COLOR, count=14)

        if self.env.oxygen > prev_oxygen:
            self.rings.append(RingEffect(ax, ay, (110, 235, 165), 8.0, 36.0, duration=0.5))
            o2_y = ay - 32 if new_delivered > prev_delivered else ay - 18
            self.popups.append(FloatingText(ax, o2_y, "O2 FULL", (140, 250, 185)))

        for idx, v in enumerate(self.env.victims):
            if v["status"] == "dead" and prev_statuses[idx] != "dead":
                vx, vy = self._local_cell_center(*v["pos"])
                self.rings.append(RingEffect(vx, vy, FIRE_OUTER_COLOR, 8.0, 44.0, duration=0.6))
                self.popups.append(FloatingText(vx, vy - 14, f"{config.R_VICTIM_DIED} LOST", FAIL_COLOR))
                self._spawn_burst(v["pos"][0], v["pos"][1], FIRE_INNER_COLOR, count=12)
                self.shake_timer, self.shake_strength = 0.22, 4.0

        for cell in self.env.fire:
            if cell not in prev_fire:
                self.fire_ages[cell] = 0.0
                fx, fy = self._local_cell_center(*cell)
                self.rings.append(RingEffect(fx, fy, FIRE_INNER_COLOR, 6.0, 30.0, duration=0.45, width=2))
        for cell in list(self.fire_ages):
            if cell not in self.env.fire:
                del self.fire_ages[cell]

        if self.terminated and self.info.get("death_cause") is not None:
            self.rings.append(RingEffect(ax, ay, FAIL_COLOR, 10.0, 56.0, duration=0.7, width=4))
            self._spawn_burst(cur_pos[0], cur_pos[1], FAIL_COLOR, count=18)
            self.shake_timer, self.shake_strength = 0.35, 6.0

    def update_animations(self, dt: float) -> None:
        """Advance smooth interpolation, fire flicker, particles, and popups."""
        self.anim_time += dt
        if self.move_progress < 1.0:
            self.move_progress = min(1.0, self.move_progress + dt / max(0.01, self.move_duration))
        if self.bump_timer > 0.0:
            self.bump_timer = max(0.0, self.bump_timer - dt)
        if self.shake_timer > 0.0:
            self.shake_timer = max(0.0, self.shake_timer - dt)
        if self.done:
            self.episode_end_age = min(1.0, self.episode_end_age + dt * 2.4)

        # Smooth oxygen bar interpolation.
        diff = float(self.env.oxygen) - self.visual_oxygen
        self.visual_oxygen += diff * min(1.0, dt * 10.0)

        for cell in self.fire_ages:
            if self.fire_ages[cell] < 1.0:
                self.fire_ages[cell] = min(1.0, self.fire_ages[cell] + dt * 2.8)

        # Ambient rising embers over active fire cells (capped for steady 60 FPS).
        if self.active_tab == "sim" and self.env.fire and len(self.particles) < 90:
            self.ember_acc += dt * min(12.0, len(self.env.fire) * 1.4)
            fire_list = list(self.env.fire)
            while self.ember_acc >= 1.0:
                self.ember_acc -= 1.0
                cell = fire_list[int(self.vfx_rng.integers(0, len(fire_list)))]
                fx, fy = self._local_cell_center(*cell)
                col = FIRE_INNER_COLOR if self.vfx_rng.random() < 0.7 else (255, 110, 45)
                self.particles.append(
                    Particle(
                        x=fx + float(self.vfx_rng.uniform(-12.0, 12.0)),
                        y=fy + float(self.vfx_rng.uniform(-4.0, 10.0)),
                        vx=float(self.vfx_rng.uniform(-10.0, 10.0)),
                        vy=float(self.vfx_rng.uniform(-34.0, -16.0)),
                        size=float(self.vfx_rng.uniform(1.5, 2.8)),
                        color=col,
                        duration=float(self.vfx_rng.uniform(0.55, 0.95)),
                    )
                )

        for p in self.particles:
            p.age += dt
            p.x += p.vx * dt
            p.y += p.vy * dt
        self.particles = [p for p in self.particles if p.age < p.duration]

        for r in self.rings:
            r.age += dt
        self.rings = [r for r in self.rings if r.age < r.duration]

        for pop in self.popups:
            pop.age += dt
            pop.y -= 28.0 * dt
        self.popups = [pop for pop in self.popups if pop.age < pop.duration]

    def step_once(self) -> None:
        """Query active agent greedily and advance the environment one step."""
        if self.done or self.agent is None:
            return
        prev_pos = self.env.agent_pos
        prev_carrying = self.env.carrying
        prev_delivered = int(self.info.get("delivered", 0))
        prev_oxygen = self.env.oxygen
        prev_fire = set(self.env.fire)
        prev_statuses = [v["status"] for v in self.env.victims]

        # DESIGN 11: replay policy greedily through the unified act interface
        action = self.agent.act(self.state, env=self.env, explore=False)
        self.last_action = ACTION_NAMES.get(action, str(action))
        self.state, reward, self.terminated, self.truncated, self.info = self.env.step(action)
        self.ep_return += reward
        self._record_step_effects(
            action, reward, prev_pos, prev_carrying, prev_delivered,
            prev_oxygen, prev_fire, prev_statuses,
        )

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
        if key == pygame.K_m:
            self.toggle_mute()
        elif key == pygame.K_1:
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
        elif action == "audio:toggle_mute":
            self.toggle_mute()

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
        mute_rect = pygame.Rect(WIN_W - 104, 8, 88, 32)
        self.screen.blit(badge, (mute_rect.x - badge.get_width() - 14, 17))
        self._draw_mute_button(mute_rect, mouse_pos)

    def _draw_mute_button(self, rect: pygame.Rect, mouse_pos: tuple[int, int]) -> None:
        """Draw top-right corner audio toggle button with crisp vector speaker icon."""
        btn = Button(
            rect=rect,
            label="",
            action="audio:toggle_mute",
            active=not self.music_muted and self.music_available,
            enabled=self.music_available,
        )
        self.buttons.append(btn)
        hovered = btn.enabled and rect.collidepoint(mouse_pos)
        if not btn.enabled:
            bg, fg, border = BTN_DISABLED, DIM_COLOR, PANEL_BORDER
        elif self.music_muted:
            bg, fg, border = (72, 42, 48) if hovered else (56, 36, 42), FAIL_COLOR, FAIL_COLOR
        elif hovered:
            bg, fg, border = BTN_HOVER, SUCCESS_COLOR, SUCCESS_COLOR
        else:
            bg, fg, border = (36, 58, 52), SUCCESS_COLOR, (78, 138, 108)

        pygame.draw.rect(self.screen, bg, rect, border_radius=5)
        pygame.draw.rect(self.screen, border, rect, 1, border_radius=5)
        # Vector speaker cone inside left half of button.
        cx, cy = rect.x + 15, rect.centery
        cone = [(cx - 6, cy - 3), (cx - 2, cy - 3), (cx + 2, cy - 7), (cx + 2, cy + 7), (cx - 2, cy + 3), (cx - 6, cy + 3)]
        pygame.draw.polygon(self.screen, fg, cone)
        if not btn.enabled or self.music_muted:
            pygame.draw.line(self.screen, fg, (cx + 5, cy - 4), (cx + 11, cy + 4), 2)
            pygame.draw.line(self.screen, fg, (cx + 11, cy - 4), (cx + 5, cy + 4), 2)
            label = "Muted" if btn.enabled else "No SFX"
        else:
            pygame.draw.arc(self.screen, fg, pygame.Rect(cx + 1, cy - 5, 7, 10), -0.9, 0.9, 2)
            pygame.draw.arc(self.screen, fg, pygame.Rect(cx + 2, cy - 8, 10, 16), -0.9, 0.9, 2)
            label = "Sound"
        lbl_surf = self.font_small.render(label, True, fg)
        self.screen.blit(lbl_surf, (rect.x + 36, rect.centery - lbl_surf.get_height() // 2))

    def _cell_rect(self, row: int, col: int) -> pygame.Rect:
        """Compute local pixel rectangle inside board_surf for grid cell (row, col)."""
        return pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)

    def _draw_shadow(self, target: pygame.Surface, cx: int, cy: int, rx: int, ry: int, alpha: int = 110) -> None:
        """Draw a soft elliptical ground shadow beneath sprites."""
        sh = pygame.Surface((rx * 2 + 2, ry * 2 + 2), pygame.SRCALPHA)
        pygame.draw.ellipse(sh, (0, 0, 0, alpha), (1, 1, rx * 2, ry * 2))
        target.blit(sh, (cx - rx - 1, cy - ry - 1))

    def _draw_fire_cell(self, rect: pygame.Rect, pos: tuple[int, int]) -> None:
        """Render scorched glow and animated flickering flame sprite in a cell."""
        age = self.fire_ages.get(pos, 1.0)
        appear = _ease_out_cubic(age)
        phase = (pos[0] * 1.7 + pos[1] * 2.9) + self.anim_time * 7.5
        flicker = 1.0 + 0.055 * math.sin(phase) + 0.025 * math.cos(phase * 1.9)

        # Warm soft radial glow beneath the flame for realistic contact lighting.
        glow = self.assets["fire_glow"].copy()
        glow.set_alpha(int(225 * appear * (0.85 + 0.15 * math.sin(phase * 1.3))))
        self.board_surf.blit(glow, rect.topleft)

        fire_sprite = self.assets["sprites"]["fire"]
        if fire_sprite is not None:
            sc = appear * flicker
            w = max(2, int(round(CELL_SIZE * sc)))
            h = max(2, int(round(CELL_SIZE * (sc * (1.0 + 0.03 * math.cos(phase * 1.4))))))
            scaled = pygame.transform.smoothscale(fire_sprite, (w, h))
            # Slight horizontal sway anchored near bottom center.
            sway_x = int(round(math.sin(phase * 0.8) * 1.5))
            blit_x = rect.centerx - w // 2 + sway_x
            blit_y = rect.bottom - h + 2
            self.board_surf.blit(scaled, (blit_x, blit_y))
        else:
            pad = max(3, int(8 * (1.0 - appear * 0.4)))
            pygame.draw.rect(self.board_surf, FIRE_OUTER_COLOR, rect.inflate(-pad, -pad))
            pygame.draw.rect(self.board_surf, FIRE_INNER_COLOR, rect.inflate(-pad * 2, -pad * 2))

    def _draw_grid(self) -> None:
        """Draw cohesive textured 10x10 terrain tiles, S/A zones, rubble, and fire."""
        layout = self.env.layout
        sprites = self.assets["sprites"]
        for r in range(layout.rows):
            for c in range(layout.cols):
                pos = (r, c)
                rect = self._cell_rect(r, c)
                if pos in layout.walls:
                    self.board_surf.blit(self.assets["tile_wall"], rect.topleft)
                elif pos in layout.rubble:
                    rubble_surf = sprites["rubble"]
                    if rubble_surf is not None:
                        self.board_surf.blit(rubble_surf, rect.topleft)
                    else:
                        pygame.draw.rect(self.board_surf, RUBBLE_COLOR, rect)
                    # Subtle corner tag showing oxygen cost without cluttering the texture.
                    badge = pygame.Rect(rect.right - 16, rect.y + 3, 13, 12)
                    pygame.draw.rect(self.board_surf, (20, 22, 28), badge, border_radius=3)
                    cost_txt = self.font_tiny.render(str(config.RUBBLE_COST), True, (240, 204, 152))
                    self.board_surf.blit(cost_txt, cost_txt.get_rect(center=badge.center))
                elif pos == layout.S:
                    self.board_surf.blit(self.assets["tile_safe"], rect.topleft)
                    # Gentle emerald breathing pulse marks the refill/drop zone.
                    s_pulse = 0.5 + 0.5 * math.sin(self.anim_time * 3.8)
                    s_glow = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
                    pygame.draw.rect(
                        s_glow, (110, 245, 165, int(45 + 65 * s_pulse)),
                        (3, 3, CELL_SIZE - 6, CELL_SIZE - 6), 2, border_radius=6,
                    )
                    self.board_surf.blit(s_glow, rect.topleft)
                elif pos == layout.A:
                    self.board_surf.blit(self.assets["tile_amb_bay"], rect.topleft)
                    amb_surf = sprites["ambulance"]
                    if amb_surf is not None:
                        self._draw_shadow(self.board_surf, rect.centerx, rect.bottom - 10, 19, 5, alpha=110)
                        self.board_surf.blit(amb_surf, rect.topleft)
                    else:
                        tag = self.font_cell.render("A", True, AGENT_OUTLINE_COLOR)
                        self.board_surf.blit(tag, tag.get_rect(center=rect.center))
                    # Twin soft radial red/blue lightbar strobe above cab roof.
                    phase = math.sin(self.anim_time * 10.0)
                    strobe = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
                    red_strength = 0.25 + 0.75 * max(0.0, phase)
                    blue_strength = 0.25 + 0.75 * max(0.0, -phase)
                    for rad, base_a in ((11, 22), (7, 45), (3, 120)):
                        pygame.draw.circle(strobe, (255, 64, 72, int(base_a * red_strength)), (rect.width // 2 + 4, 17), rad)
                        pygame.draw.circle(strobe, (64, 172, 255, int(base_a * blue_strength)), (rect.width // 2 + 12, 17), rad)
                    self.board_surf.blit(strobe, rect.topleft)
                else:
                    tile = self.assets["tile_free"] if (r + c) % 2 == 0 else self.assets["tile_free_alt"]
                    self.board_surf.blit(tile, rect.topleft)

                if pos in self.env.fire:
                    self._draw_fire_cell(rect, pos)

    def _draw_victims_and_agent(self) -> None:
        """Draw waiting victim sprites, smoothly interpolated agent, and carry badge."""
        sprites = self.assets["sprites"]
        for idx, v in enumerate(self.env.victims):
            if v["status"] != "waiting":
                continue
            rect = self._cell_rect(*v["pos"])
            is_inj = bool(v["injured"])
            accent = INJURED_COLOR if is_inj else NON_INJURED_COLOR
            phase = self.anim_time * 4.2 + idx * 1.4
            bob_y = int(round(math.sin(phase) * 1.6))

            # Subtle pulsing status ring under each waiting victim for clear triage reading.
            pulse_r = int(CELL_SIZE * (0.31 + 0.03 * math.sin(phase)))
            ring = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            pygame.draw.ellipse(ring, (*accent, 115), (CELL_SIZE // 2 - pulse_r, CELL_SIZE - 17, pulse_r * 2, 12), 2)
            self.board_surf.blit(ring, rect.topleft)
            self._draw_shadow(self.board_surf, rect.centerx, rect.bottom - 9, 12, 4, alpha=110)

            key = "victim_injured" if is_inj else "victim_non_injured"
            v_surf = sprites[key]
            if v_surf is not None:
                self.board_surf.blit(v_surf, (rect.x, rect.y + bob_y))
            else:
                cx, cy = rect.center
                half = CELL_SIZE // 4
                diamond = [(cx, cy - half), (cx + half, cy), (cx, cy + half), (cx - half, cy)]
                pygame.draw.polygon(self.board_surf, accent, diamond)
                pygame.draw.polygon(self.board_surf, WALL_COLOR, diamond, 2)

            # Small crisp corner badge so injured (+ -> A) vs non-injured (S) reads instantly.
            bx, by = rect.right - 10, rect.y + 10
            pygame.draw.circle(self.board_surf, accent, (bx, by), 7)
            pygame.draw.circle(self.board_surf, AGENT_OUTLINE_COLOR, (bx, by), 7, 1)
            if is_inj:
                pygame.draw.line(self.board_surf, AGENT_OUTLINE_COLOR, (bx - 3, by), (bx + 3, by), 2)
                pygame.draw.line(self.board_surf, AGENT_OUTLINE_COLOR, (bx, by - 3), (bx, by + 3), 2)
            else:
                s_ch = self.font_tiny.render("S", True, WALL_COLOR)
                self.board_surf.blit(s_ch, s_ch.get_rect(center=(bx, by)))

        # Subtle fading breadcrumb trail showing the agent's most recent steps.
        n_trail = len(self.agent_trail)
        for idx, (tr, tc) in enumerate(self.agent_trail):
            frac = (idx + 1) / float(n_trail + 1)
            tx, ty = self._local_cell_center(tr, tc)
            rad = max(2, int(round(3 + 3 * frac)))
            dot = pygame.Surface((rad * 2 + 2, rad * 2 + 2), pygame.SRCALPHA)
            pygame.draw.circle(dot, (100, 200, 255, int(115 * frac)), (rad + 1, rad + 1), rad)
            self.board_surf.blit(dot, (int(tx) - rad - 1, int(ty) - rad - 1))

        # Smoothly interpolated agent position plus quick hop/tilt and bump rebound.
        vr, vc = self._current_visual_pos()
        cx, cy = self._local_cell_center(vr, vc)
        hop_y = 0.0
        tilt_deg = 0.0
        if self.move_progress < 1.0:
            arc = math.sin(self.move_progress * math.pi)
            hop_y = -arc * 4.5
            tilt_deg = self.move_tilt_sign * arc * 7.0
        if self.bump_timer > 0.0:
            ratio = self.bump_timer / 0.16
            nudge = math.sin(ratio * math.pi) * 8.0
            cx += self.bump_dir[1] * nudge
            cy += self.bump_dir[0] * nudge
        bob_y = int(round(math.sin(self.anim_time * 5.0) * 1.5 + hop_y))

        ax, ay = int(round(cx)), int(round(cy))
        self._draw_shadow(self.board_surf, ax, ay + CELL_SIZE // 2 - 9, 15, 5, alpha=130)
        # Soft cyan/blue locator halo helps the agent pop against rubble and dark asphalt.
        halo = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
        pygame.draw.ellipse(halo, (90, 195, 255, 85), (7, CELL_SIZE - 18, CELL_SIZE - 14, 14), 2)
        self.board_surf.blit(halo, (ax - CELL_SIZE // 2, ay - CELL_SIZE // 2))

        agent_surf = self.assets["agent_left"] if self.agent_facing_left else self.assets["agent_right"]
        if agent_surf is not None:
            if abs(tilt_deg) > 0.2:
                tilted = pygame.transform.rotozoom(agent_surf, tilt_deg, 1.0)
                t_rect = tilted.get_rect(center=(ax, ay + bob_y))
                self.board_surf.blit(tilted, t_rect.topleft)
            else:
                self.board_surf.blit(agent_surf, (ax - CELL_SIZE // 2, ay - CELL_SIZE // 2 + bob_y))
        else:
            radius = int(CELL_SIZE * 0.32)
            pygame.draw.circle(self.board_surf, AGENT_COLOR, (ax, ay), radius)
            pygame.draw.circle(self.board_surf, AGENT_OUTLINE_COLOR, (ax, ay), radius, 2)

        if self.env.carrying is not None:
            carried = self.env.victims[self.env.carrying]
            is_inj = bool(carried["injured"])
            badge_c = INJURED_COLOR if is_inj else NON_INJURED_COLOR
            badge_pos = (ax + 15, ay - 16 + bob_y)
            pygame.draw.circle(self.board_surf, (24, 28, 36), badge_pos, 12)
            pygame.draw.circle(self.board_surf, badge_c, badge_pos, 12, 2)
            mini = self.assets["carry_injured"] if is_inj else self.assets["carry_non_injured"]
            if mini is not None:
                self.board_surf.blit(mini, mini.get_rect(center=badge_pos))
            else:
                pygame.draw.circle(self.board_surf, badge_c, badge_pos, 6)

    def _draw_board_effects(self) -> None:
        """Render expanding rings, ember/spark particles, popups, and end banner."""
        for r in self.rings:
            t = r.age / r.duration
            radius = int(round(r.start_r + (r.end_r - r.start_r) * _ease_out_cubic(t)))
            alpha = max(0, int(230 * (1.0 - t)))
            surf = pygame.Surface((radius * 2 + 6, radius * 2 + 6), pygame.SRCALPHA)
            pygame.draw.circle(surf, (*r.color, alpha), (radius + 3, radius + 3), max(1, radius), r.width)
            self.board_surf.blit(surf, (int(r.x) - radius - 3, int(r.y) - radius - 3))

        for p in self.particles:
            t = p.age / p.duration
            alpha = max(0, int(235 * (1.0 - t)))
            rad = max(1, int(round(p.size * (1.0 - 0.5 * t))))
            ps = pygame.Surface((rad * 2 + 2, rad * 2 + 2), pygame.SRCALPHA)
            pygame.draw.circle(ps, (*p.color, alpha), (rad + 1, rad + 1), rad)
            self.board_surf.blit(ps, (int(p.x) - rad - 1, int(p.y) - rad - 1))

        for pop in self.popups:
            t = pop.age / pop.duration
            alpha = max(0, int(255 * (1.0 - t * t)))
            txt = self.font_small.render(pop.text, True, pop.color)
            shadow = self.font_small.render(pop.text, True, (10, 12, 16))
            txt.set_alpha(alpha)
            shadow.set_alpha(alpha)
            # Clamp inside board bounds so edge-cell popups (e.g. Ambulance A) never clip.
            half_w = txt.get_width() // 2 + 6
            px = max(half_w, min(self.board_surf.get_width() - half_w, int(pop.x)))
            py = max(12, int(pop.y))
            rect = txt.get_rect(center=(px, py))
            self.board_surf.blit(shadow, (rect.x + 1, rect.y + 1))
            self.board_surf.blit(txt, rect)

        if self.done and self.episode_end_age > 0.0:
            label, color = self.outcome_text()
            fade = _ease_out_cubic(self.episode_end_age)
            overlay = pygame.Surface((self.board_surf.get_width(), 54), pygame.SRCALPHA)
            overlay.fill((14, 18, 26, int(205 * fade)))
            pygame.draw.line(overlay, (*color, int(230 * fade)), (0, 0), (overlay.get_width(), 0), 2)
            pygame.draw.line(overlay, (*color, int(230 * fade)), (0, 52), (overlay.get_width(), 52), 2)
            txt = self.font_title.render(label, True, color)
            txt.set_alpha(int(255 * fade))
            hint = self.font_small.render("Press [R] or Sd+ for next episode", True, MUTED_COLOR)
            hint.set_alpha(int(240 * fade))
            overlay.blit(txt, txt.get_rect(center=(overlay.get_width() // 2, 19)))
            overlay.blit(hint, hint.get_rect(center=(overlay.get_width() // 2, 39)))
            self.board_surf.blit(overlay, (0, (self.board_surf.get_height() - 54) // 2))

    def _draw_board_to_screen(self) -> None:
        """Blit composited 10x10 board surface with frame border and optional shake."""
        bw, bh = self.board_surf.get_size()
        frame = pygame.Rect(GRID_X - 3, GRID_Y - 3, bw + 6, bh + 6)
        pygame.draw.rect(self.screen, (14, 16, 22), frame, border_radius=5)
        sx, sy = 0, 0
        if self.shake_timer > 0.0:
            mag = self.shake_strength * (self.shake_timer / 0.35)
            sx = int(round(self.vfx_rng.uniform(-mag, mag)))
            sy = int(round(self.vfx_rng.uniform(-mag, mag)))
        self.screen.blit(self.board_surf, (GRID_X + sx, GRID_Y + sy))
        border_col = PANEL_BORDER
        if not self.done and self.env.oxygen <= LOW_OXYGEN_THRESHOLD:
            warn_pulse = 0.5 + 0.5 * math.sin(self.anim_time * 8.0)
            border_col = (
                int(PANEL_BORDER[0] + (FAIL_COLOR[0] - PANEL_BORDER[0]) * warn_pulse),
                int(PANEL_BORDER[1] + (FAIL_COLOR[1] - PANEL_BORDER[1]) * warn_pulse),
                int(PANEL_BORDER[2] + (FAIL_COLOR[2] - PANEL_BORDER[2]) * warn_pulse),
            )
            vign = pygame.Surface((bw, bh), pygame.SRCALPHA)
            pygame.draw.rect(vign, (*FAIL_COLOR, int(45 + 95 * warn_pulse)), vign.get_rect(), 6)
            self.screen.blit(vign, (GRID_X + sx, GRID_Y + sy))
        pygame.draw.rect(self.screen, border_col, frame, 2, border_radius=5)

    def _draw_victim_strip(self) -> None:
        """Draw compact V1-V4 status cards with matching sprite thumbnails below grid."""
        strip_y = GRID_Y + self.env.layout.rows * CELL_SIZE + 12
        card_w = (self.env.layout.cols * CELL_SIZE - 18) // 4
        status_colors = {
            "waiting": TEXT_COLOR,
            "carried": WARN_COLOR,
            "delivered": SUCCESS_COLOR,
            "dead": FAIL_COLOR,
        }
        strip_icons = self.assets["strip_icons"]
        for idx, v in enumerate(self.env.victims):
            x = GRID_X + idx * (card_w + 6)
            rect = pygame.Rect(x, strip_y, card_w, 44)
            pygame.draw.rect(self.screen, PANEL_BG, rect, border_radius=5)
            pygame.draw.rect(self.screen, PANEL_BORDER, rect, 1, border_radius=5)
            icon = strip_icons[bool(v["injured"])]
            text_x = x + 8
            if icon is not None:
                self.screen.blit(icon, (x + 6, strip_y + 8))
                text_x = x + 38
            kind = "Inj->A" if v["injured"] else "Non->S"
            kind_c = INJURED_COLOR if v["injured"] else NON_INJURED_COLOR
            st = v["status"].upper()
            top = self.font_small.render(f"V{idx + 1} {kind}", True, kind_c)
            bot = self.font_small.render(st, True, status_colors.get(v["status"], TEXT_COLOR))
            self.screen.blit(top, (text_x, strip_y + 6))
            self.screen.blit(bot, (text_x, strip_y + 23))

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
        """Draw smoothly animated color-coded oxygen progress bar."""
        ratio = max(0.0, min(1.0, self.visual_oxygen / float(config.OXYGEN_MAX)))
        bar_rect = pygame.Rect(x, y, width, 16)
        pygame.draw.rect(self.screen, BG_COLOR, bar_rect, border_radius=4)
        fill_color = SUCCESS_COLOR if ratio > 0.5 else (WARN_COLOR if ratio > 0.2 else FAIL_COLOR)
        fill_w = int(round(width * ratio))
        if fill_w > 0:
            pygame.draw.rect(self.screen, fill_color, pygame.Rect(x, y, fill_w, 16), border_radius=4)
        border_col = FAIL_COLOR if (not self.done and self.env.oxygen <= LOW_OXYGEN_THRESHOLD and math.sin(self.anim_time * 8.0) > 0) else PANEL_BORDER
        pygame.draw.rect(self.screen, border_col, bar_rect, 1, border_radius=4)
        return y + 24

    def _draw_legend_and_keys(self, x: int, y: int) -> None:
        """Draw two-column sprite-thumbnail legend and keyboard shortcuts."""
        y = self._draw_text("Legend & Shortcuts:", x, y, MUTED_COLOR, self.font_small)
        legend_icons = self.assets["legend"]
        items = (
            ("agent", "Agent (rescue bot)"),
            ("victim_injured", "Injured V (+ -> A)"),
            ("victim_non_injured", "Non-inj V (-> S)"),
            ("fire", "Fire (fatal)"),
            ("rubble", "Rubble (5 O2)"),
            ("safe", "Safe S (refill)"),
            ("ambulance", "Ambulance A"),
            ("wall", "Wall (blocked)"),
        )
        for idx, (icon_key, label) in enumerate(items):
            col_x = x + (idx % 2) * 246
            row_y = y + (idx // 2) * 21
            icon = legend_icons[icon_key]
            self.screen.blit(icon, (col_x, row_y))
            surf = self.font_small.render(label, True, MUTED_COLOR)
            self.screen.blit(surf, (col_x + 22, row_y + 1))

        fy = y + 4 * 21 + 8
        fy = self._draw_text(
            "[Space] Pause  [N] Step  [R] New Seed  [M] Mute/Unmute",
            x, fy, DIM_COLOR, self.font_small,
        )
        self._draw_text(
            "[Up/Down] Speed   [Left/Right] Model   [1-3] Tabs   [Esc] Quit",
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
        """Render the Live Simulation tab (grid, effects, victim strip, controls, HUD)."""
        self._draw_grid()
        self._draw_victims_and_agent()
        self._draw_board_effects()
        self._draw_board_to_screen()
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

            self.update_animations(dt)
            self.render()

        if self.music_available:
            try:
                pygame.mixer.music.stop()
            except pygame.error:
                pass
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
