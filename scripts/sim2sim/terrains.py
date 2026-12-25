"""Continuous +X course with flat landings and centered Go2 training tiles."""

import mujoco as mj
import numpy as np

from sensors import DOWN, TERRAIN

TILES = ("stakes1", "stakes2", "stakes3", "stonebridge", "rails", "hf_steppingstones")
SECTIONS = ("flat", "stairs_up", "stairs_down", "slope", "discrete", "hurdle", "gap", "climb", "drop", *TILES)
FLOOR = (0.42, 0.51, 0.57, 1)
LANDING = (0.32, 0.49, 0.52, 1)
STEP = (0.66, 0.73, 0.76, 1)
WALL = (0.86, 0.53, 0.24, 1)
PIT = (0.15, 0.20, 0.26, 1)


# Match the height-field grid in proof_parkour/utils/terrains/stepping_stones.py.
CELL = 0.05
EDGE = round((4.0 - 0.25) / CELL)  # Inner edge of the 25 cm border, in cells.


def _footholds(section, difficulty, rng):
    """Yield X and Y bounds in grid cells and the top height in meters for one lane."""
    def cells(easy, hard):
        return round(np.interp(difficulty, (0, 1), (easy, hard)) / CELL)

    if section == "hf_steppingstones":
        width, gap = cells(0.40, 0.20), cells(0.05, 0.15)
        for y in range(-EDGE, EDGE, width + gap):
            start = -EDGE + rng.integers(width)
            for x in range(start - width - gap, EDGE, width + gap):
                yield max(-EDGE, x), min(EDGE, x + width), y, min(EDGE, y + width), rng.integers(-4, 5) * 0.005
    elif section == "stakes2":
        width = cells(0.40, 0.20)
        left = -(width // 2)
        yield -EDGE, EDGE, left, left + width, 0
    elif section == "stonebridge":
        width, gap, span = cells(0.35, 0.25), cells(0.30, 0.50), cells(1.0, 0.60)
        left = -(span // 2)
        for x in range(1 - EDGE + gap, EDGE, width + gap):
            yield x, min(EDGE, x + width), left, left + span, rng.integers(-6, 7) * 0.005
    else:
        paired = section == "stakes1"
        width = cells(0.30, 0.15)
        gap = cells(0.10, 0.30) if paired else cells(0.0, 0.10)
        # Paired columns have a 30 cm inner gap. Alternating centers are 40 cm apart.
        offset = round((0.15 if paired else 0.20) / CELL)
        for i, x in enumerate(range(1 - EDGE, EDGE, width + gap)):
            if paired:
                starts = (-offset - width, offset)
            else:
                starts = ((offset if i % 2 == 0 else -offset) - width // 2,)
            x0 = x - width // 2
            for start in starts:
                left = start + rng.integers(-1, 2)
                yield max(-EDGE, x0), min(EDGE, x0 + width), left, left + width, rng.integers(-4, 5) * 0.005


def _add_tile(box, section, cx, z, difficulty):
    """Use solid boxes so contacts and sensor rays see the same vertical edges."""
    def ring(inner, thickness, top, bottom, color):
        outer = inner + thickness
        for side in (-1, 1):
            center = side * (inner + thickness / 2)
            box(cx - outer, 2 * outer, top, color, y=center, width=thickness, bottom=bottom)
            box(cx + center - thickness / 2, thickness, top, color, width=2 * inner, bottom=bottom)

    if section == "rails":
        box(cx - 4, 8, z, FLOOR, width=8)
        for inner, thickness in ((1.0, 0.08), (2.8, 0.15)):
            ring(inner, thickness, z + 0.05 + 0.30 * difficulty, z, WALL)
        return

    floor = z - (0.30 if section == "stonebridge" else 0.20)
    box(cx - 4, 8, floor, PIT, width=8, name=f"pit_{section}")
    ring(3.75, 0.25, z, floor, LANDING)
    stones = section == "hf_steppingstones"
    half = round((0.5 if stones else 1.0) / CELL)
    box(cx - half * CELL, 2 * half * CELL, z, LANDING, width=2 * half * CELL, bottom=floor)

    seed = np.random.SeedSequence([42, round(difficulty * 1_000_000)]).generate_state(1)[0]
    rng = np.random.default_rng(seed)
    for axis in range(1 if stones else 2):
        for x0, x1, y0, y1, height in _footholds(section, difficulty, rng):
            if axis:
                x0, x1, y0, y1 = y0, y1, x0, x1
            # Clip blocks at the central platform to keep the spawn level.
            for left, right, low, high in (
                (x0, min(x1, -half), y0, y1), (max(x0, half), x1, y0, y1),
                (max(x0, -half), min(x1, half), y0, min(y1, -half)),
                (max(x0, -half), min(x1, half), max(y0, half), y1),
            ):
                if right > left and high > low:
                    box(cx + left * CELL, (right - left) * CELL, z + height, STEP,
                        y=(low + high) * CELL / 2, width=(high - low) * CELL, bottom=floor)


def build_course(spec, terrain, difficulty):
    """Return spawn names mapped to (x, y, yaw_degrees). Heights come from collision geometry."""
    if not 0 <= difficulty <= 1:
        raise ValueError("--difficulty must be between 0 and 1")
    if terrain not in ("parkour", *SECTIONS):
        raise ValueError(f"Unknown terrain {terrain}")
    sections = SECTIONS if terrain == "parkour" else (terrain,)
    spawns = {}
    x, z = -4., 0.
    d = difficulty

    def box(start, length, top, color=FLOOR, *, y=0., width=6., bottom=-5., name=""):
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, name=name, rgba=color,
                                pos=[start + length / 2, y, (top + bottom) / 2],
                                size=[length / 2, width / 2, (top - bottom) / 2])

    def ramp(start, base, rise):
        # Rotate around the top face's midpoint so both ends meet their landings.
        angle = -np.arctan2(rise, 2.)
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, rgba=STEP,
                                pos=[start + 1 - 0.1 * np.sin(angle), 0, base + rise / 2 - 0.1 * np.cos(angle)],
                                size=[np.hypot(2., rise) / 2, 3., 0.1],
                                quat=[np.cos(angle / 2), 0, np.sin(angle / 2), 0])

    if terrain == "flat":
        box(-50, 100, 0, width=100)
        return {"flat": (0., 0., 0.)}

    for i, section in enumerate(sections):
        if section in TILES:
            if i:
                box(x, 3., z, LANDING, width=8.)
                x += 3.
            spawns[section] = (x + 4., 0., 0.)
            _add_tile(box, section, x + 4., z, d)
            x += 8.
            continue
        # The first spawn is at the world origin, with space to back up.
        spawns[section] = (0. if i == 0 else x + 1.1, 0., 0.)
        start = spawns[section][0] + 1.8
        box(x, start - x, z, LANDING)
        x = start
        if section == "flat":
            box(x, 2.2, z)
            x += 2.2
        elif section in ("stairs_up", "stairs_down", "drop"):
            count, width = (3, 1.) if section == "drop" else (10, 0.30)
            height = 0.25 + 0.30 * d if section == "drop" else 0.08 + 0.12 * d
            for j in range(count):
                z += height if section == "stairs_up" else -height
                box(x, width, z, STEP if j % 2 == 0 else FLOOR)
                x += width
        elif section == "slope":
            rise = 2 * 0.45 * d
            ramp(x, z, rise)
            box(x + 2, 1.5, z + rise)
            ramp(x + 3.5, z + rise, -rise)
            x += 5.5
        elif section == "discrete":
            box(x, 5.4, z)
            for j in range(3):
                for k in range(3):
                    if (j + k) % 3 != 2:
                        h = 0.05 + (0.15 if j == 1 else 0.12) * d
                        box(x + j * 1.8, 1.3, z + h, STEP, y=(k - 1) * 1.7, width=1.6, bottom=z)
            x += 5.4
        elif section == "gap":
            for j in range(2):
                width = 0.15 + 0.65 * d
                box(x, width, z - 0.4 - 0.4 * d, PIT, name=f"pit_{j}")
                x += width
                box(x, 1.5, z, STEP)
                x += 1.5
        else:  # Hurdles and wider climbing platforms.
            width, height = (0.3, 0.2 + 0.25 * d) if section == "hurdle" else (1., 0.3 + 0.4 * d)
            for _ in range(2):
                box(x, width, z + height, WALL)
                box(x + width, 1.5, z)
                x += width + 1.5
    box(x, 8., z, LANDING, width=8. if sections[-1] in TILES else 6.)
    return spawns


def spawn_position(model, data, pose):
    """Check the center and corners of the neutral stance before dropping onto the surface."""
    if not np.isfinite(pose).all():
        raise ValueError("Spawn coordinates must be finite")
    x, y, yaw = pose
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    heights = []
    hit = np.empty(1, dtype=np.int32)
    for dx, dy in ((0, 0), (0.24, 0.18), (0.24, -0.18), (-0.24, 0.18), (-0.24, -0.18)):
        origin = np.array([x + c * dx - s * dy, y + s * dx + c * dy, 10.])
        dist = mj.mj_ray(model, data, origin, DOWN, TERRAIN, True, -1, hit)
        if dist < 0 or model.geom(hit[0]).name.startswith("pit_"):
            raise ValueError("Spawn is outside the course or over a gap")
        heights.append(origin[2] - dist)
    if np.ptp(heights) > 0.15:
        raise ValueError("Uneven spawn support. Choose a more level landing.")
    return x, y, max(heights), yaw
