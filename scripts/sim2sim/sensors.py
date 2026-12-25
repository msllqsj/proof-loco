"""Terrain-only ray sensors matching the PROOF training observation groups."""

import mujoco as mj
import numpy as np

from robot import DT

TERRAIN = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
DOWN = np.array([0., 0., -1.])
x, y = np.meshgrid(np.linspace(-0.85, 0.85, 18) + 0.6, np.linspace(-0.4, 0.4, 9))
GRID = np.column_stack([x.ravel(), y.ravel()])
CAMERA_PERIOD = round(0.05 / DT)
CAMERA_POS = np.array([0.334, 0.017, 0.089])


def height_scan(robot):
    """X changes fastest. Only the ray origins follow the robot's yaw."""
    r = robot.rotation
    yaw = np.arctan2(r[1, 0], r[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    base = robot.base.xpos
    points = np.empty((len(GRID), 3))
    points[:, :2] = GRID @ np.array([[c, s], [-s, c]]) + base[:2]
    points[:, 2] = base[2] + 5
    for point in points:
        distance = mj.mj_ray(robot.model, robot.data, point, DOWN, TERRAIN, True, -1, None)
        point[2] -= distance if distance >= 0 else 15.0
    heights = (base[2] - points[:, 2] - 0.25).clip(-10, 10).astype(np.float32)
    return heights, points


def _camera_rays():
    # Pixel centers in the +X forward, +Y left, +Z up camera frame.
    u, v = np.meshgrid(np.arange(48) + 0.5, np.arange(27) + 0.5)
    y = (24 - u) / 24 * np.tan(np.deg2rad(87 / 2))
    z = (13.5 - v) / 13.5 * np.tan(np.deg2rad(58 / 2))
    directions = np.column_stack((np.ones(u.size), y.ravel(), z.ravel()))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    pitch = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return directions @ pitch.T, directions[:, 0]


RAYS, OPTICAL_COS = _camera_rays()


def depth_image(robot):
    origin = robot.base.xpos + robot.rotation @ CAMERA_POS
    directions = (RAYS @ robot.rotation.T).ravel()
    distances = np.empty(len(RAYS))
    ids = np.empty(len(RAYS), dtype=np.int32)
    mj.mj_multiRay(robot.model, robot.data, origin, directions, TERRAIN, True, -1, ids, distances,
                   None, len(RAYS), 4.0)
    # Project ray length onto the optical axis before cropping and blurring.
    depth = np.where(distances < 0, 2.0, np.minimum(distances * OPTICAL_COS, 2.0))
    image = depth.reshape(27, 48)[2:-2, 2:-2]
    # Separable 3x3 Gaussian, sigma=1, reflect padding as in torchvision.
    k = np.exp(-0.5)
    for _ in range(2):
        padded = np.pad(image, ((1, 1), (0, 0)), mode="reflect")
        image = ((image + k * (padded[:-2] + padded[2:])) / (1 + 2 * k)).T
    return ((image.clip(0.1, 2.0) - 0.1) / 1.9).astype(np.float32)


class DepthCamera:
    """20 Hz, zero delay, with two frames separated by 100 ms."""

    def __init__(self, robot):
        self.frames = np.repeat(depth_image(robot)[None], 3, axis=0)

    def capture(self, robot):
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = depth_image(robot)

    def sample(self):
        return self.frames[::2].copy()
