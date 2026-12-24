"""Terrain-specific failure conditions for Go2."""

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.terrains.height_field.utils import to_discrete_units

from proof_parkour.utils.terrains.stepping_stones import PIT_TERMINATION_TERRAINS, VERTICAL_SCALE


class illegal_stake_ground_contact(ManagerTermBase):
    """Detect a loaded foot at the pit floor, including after crossing into a neighboring tile."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        self.tile_x, self.tile_y = generator.size
        floors = [
            to_discrete_units(sub.holes_depth, VERTICAL_SCALE) * VERTICAL_SCALE
            if name in PIT_TERMINATION_TERRAINS else float("nan")
            for name, sub in generator.sub_terrains.items()
        ]
        # LocoLab centers the mesh in XY only. Non-stake cells never pass the height comparison.
        self.floor_z = torch.tensor(floors, device=env.device)[terrain.terrain_origin_indices]
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        feet, names = self.robot.find_bodies(cfg.params["foot_names"])
        sensors, _ = self.sensor.find_sensors(names, preserve_order=True)
        self.feet = torch.tensor(feet, device=env.device)
        self.sensors = torch.tensor(sensors, device=env.device)

    def __call__(
        self, env, foot_names: str, foot_radius: float, force_threshold: float, height_tolerance: float
    ) -> torch.Tensor:
        # The Go2 foot COM coincides with its collision sphere center.
        # shortcut: control steps can miss brief impacts. Use substep contact reports if these must count.
        pos = self.robot.data.body_com_pos_w.torch[:, self.feet]
        load = self.sensor.data.net_normal_forces_w.torch[:, self.sensors, 2]
        rows, cols = self.floor_z.shape
        row = torch.floor(pos[..., 0] / self.tile_x + rows / 2).long()
        col = torch.floor(pos[..., 1] / self.tile_y + cols / 2).long()
        inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        floor = self.floor_z[row.clamp(0, rows - 1), col.clamp(0, cols - 1)]
        at_floor = (pos[..., 2] - foot_radius - floor).abs() <= height_tolerance
        return (inside & at_floor & (load > force_threshold)).any(dim=1)
