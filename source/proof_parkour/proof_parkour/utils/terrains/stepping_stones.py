"""Go2 stepping stones, crossed stake lanes and stone bridges adapted from AME_Locomotion."""

import numpy as np

from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.utils import height_field_to_mesh, to_discrete_units


HORIZONTAL_SCALE = 0.05
VERTICAL_SCALE = 0.005
STAKES = ("stakes1", "stakes2", "stakes3")
NARROW_TERRAINS = (*STAKES, "stonebridge")
PIT_TERMINATION_TERRAINS = ("hf_steppingstones", *STAKES)


def _fine_grid(cfg, difficulty):
    # LocoLab overwrites all height-field scales with the map defaults before calling the generator.
    grid = cfg.replace(horizontal_scale=HORIZONTAL_SCALE, vertical_scale=VERTICAL_SCALE)
    seed = getattr(cfg, "seed", None)
    if seed is None:
        seed = np.random.randint(2**32)
    grid.seed = np.random.SeedSequence([seed, round(difficulty * 1_000_000)]).generate_state(1)[0]
    return grid


def stepping_stones_terrain(difficulty: float, cfg):
    grid = _fine_grid(cfg, difficulty)
    # Isaac Lab's generator samples through the legacy global RNG.
    state = np.random.get_state()
    try:
        np.random.seed(grid.seed)
        return hf_terrains.stepping_stones_terrain(difficulty, grid)
    finally:
        np.random.set_state(state)


def crossing_terrain(difficulty: float, cfg):
    return _crossing(difficulty, _fine_grid(cfg, difficulty))


@height_field_to_mesh
def _crossing(difficulty: float, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Lay the same pattern along both axes, then clear the spawn platform."""
    rng = np.random.default_rng(cfg.seed)
    scale = cfg.horizontal_scale
    shape = tuple(to_discrete_units(size, scale) for size in cfg.size)
    floor = to_discrete_units(cfg.holes_depth, cfg.vertical_scale)
    field = np.full(shape, floor, dtype=np.int16)
    max_height = to_discrete_units(cfg.height_max, cfg.vertical_scale)
    width = max(1, round(np.interp(difficulty, (0, 1), cfg.width_range[::-1]) / scale))
    gap = round(np.interp(difficulty, (0, 1), cfg.gap_range) / scale)
    if gap < 0 or floor >= -max_height - 1:
        raise ValueError("Crossings require a non-negative gap and a pit below the lowest foothold.")

    for lane in (field, field.T):
        center = lane.shape[1] // 2
        if cfg.layout == "straight":
            left = center - width // 2
            lane[:, left : left + width + 1] = 0
            continue
        if cfg.layout == "bridge":
            length = round(np.interp(difficulty, (0, 1), cfg.length_range[::-1]) / scale)
            left = center - length // 2
            for x in range(gap, lane.shape[0], width + gap):
                lane[x : x + width + 1, left : left + length + 1] = rng.integers(-max_height, max_height + 1)
            continue

        spacing = round(cfg.column_spacing / scale)
        jitter = round(cfg.column_jitter / scale)
        for i, x in enumerate(range(0, lane.shape[0], width + gap)):
            if cfg.layout == "paired":
                # Anchor the inner edges so odd widths preserve the clear gap.
                starts = (center - spacing // 2 - width, center + spacing // 2)
            else:
                offset = spacing // 2 if i % 2 == 0 else -(spacing // 2)
                starts = (center + offset - width // 2,)
            x0 = x - width // 2
            for start in starts:
                y0 = start + rng.integers(-jitter, jitter + 1)
                # A square spanning N grid intervals needs N + 1 height samples.
                height = rng.integers(-max_height, max_height + 1)
                lane[max(0, x0) : x0 + width + 1, max(0, y0) : y0 + width + 1] = height

    half = round(cfg.platform_width / (2 * scale))
    cx, cy = (n // 2 for n in shape)
    field[cx - half : cx + half + 1, cy - half : cy + half + 1] = 0
    return field, np.array([cx * scale, cy * scale, 0.0])
