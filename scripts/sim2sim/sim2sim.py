#!/usr/bin/env python3
"""Run the PROOF Go2 teacher or student in native MuJoCo."""

import argparse
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from observations import Proprioception
from robot import CONTROL_DT, DECIMATION, UNITREE_XML, URDF, Robot, go2_spec
from sensors import CAMERA_PERIOD, DepthCamera, height_scan
from terrains import SECTIONS, build_course, spawn_position


class Simulation:
    def __init__(self, args):
        self.kind, self.terrain = args.policy, args.terrain
        self.graphics = not (args.headless or args.list_spawns)
        print(f"[robot] {URDF if args.urdf else UNITREE_XML}", flush=True)
        self.robot_spec = go2_spec(visuals=self.graphics, use_urdf=args.urdf)
        self.custom_pose = args.spawn_pose
        self.spawn = "custom" if self.custom_pose is not None else args.spawn
        self._load_course(args.difficulty, initial=True)
        self.spawn = self.spawn or next(iter(self.starts))
        if self.spawn not in self.starts:
            raise ValueError(f"Unknown spawn '{self.spawn}' for {self.terrain}. Choose from {', '.join(self.starts)}.")
        if args.list_spawns:
            return

        import torch
        from policy import Policy

        torch.set_num_threads(1)
        self.policy = Policy(self.kind, args.checkpoint)
        self.push_speed = args.push_speed
        self.push_seed = args.push_seed
        self.push_every = round(args.push_interval / CONTROL_DT) if args.push_interval else 0
        self.pushes = {}
        for time_s, dx, dy in args.push_at:
            delta = self.pushes.setdefault(round(time_s / CONTROL_DT), np.zeros(2))
            delta += (dx, dy)
        self.reset()

    def _load_course(self, difficulty, *, initial=False):
        # The number of footholds can change. Recompile from the original robot meshes.
        spec = self.robot_spec.copy()
        self.spawns = build_course(spec, self.terrain, difficulty)
        if self.graphics:
            from viewer import add_lighting

            add_lighting(spec)
        robot = Robot(spec.compile())
        mj.mj_forward(robot.model, robot.data)
        starts = {name: spawn_position(robot.model, robot.data, pose) for name, pose in self.spawns.items()}
        if self.custom_pose is not None:
            try:
                custom = spawn_position(robot.model, robot.data, self.custom_pose)
                robot.reset(*custom)  # A taller obstacle can intersect the initial stance.
                starts["custom"] = custom
            except ValueError as exc:
                if initial:
                    raise
                if self.spawn == "custom":
                    self.spawn = min(starts, key=lambda name: abs(starts[name][0] - self.custom_pose[0]))
                print(f"[terrain] custom spawn unavailable at {difficulty:g}: {exc}", flush=True)
        self.robot, self.starts, self.difficulty = robot, starts, difficulty

    def adjust_difficulty(self, steps):
        difficulty = min(1., max(0., round(self.difficulty + steps * 0.1, 12)))
        if self.terrain == "flat" or difficulty == self.difficulty:
            return False
        self.robot.end_drag()
        self._load_course(difficulty)
        print(f"[terrain] difficulty={difficulty:g}", flush=True)
        self.reset()
        return True

    def reset(self, offset=0):
        names = list(self.starts)
        self.spawn = names[(names.index(self.spawn) + offset) % len(names)]
        self.robot.reset(*self.starts[self.spawn])
        self.policy.reset()
        self.history = Proprioception()
        self.camera = DepthCamera(self.robot) if self.policy.student else None
        self.sensor = self.points = None
        self.ticks = 0
        self.push_rng = np.random.default_rng(self.push_seed)
        self.last_push = None
        print(f"[spawn] {self.spawn}  xyz={self.robot.base.xpos.round(3)}  yaw={self.starts[self.spawn][3]:g} deg",
              flush=True)

    def _apply_push(self, manual):
        step = self.ticks // DECIMATION
        delta = np.zeros(2)
        if step in self.pushes:
            delta += self.pushes[step]
        if self.push_every and step and step % self.push_every == 0:
            delta += self.push_rng.uniform(-self.push_speed, self.push_speed, 2)
        if manual is not None:
            # Use heading only so a tilted robot still gets a horizontal push.
            r = self.robot.rotation
            yaw = np.arctan2(r[1, 0], r[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            delta += self.push_speed * (np.array([[c, -s], [s, c]]) @ manual)
        if delta.any():
            self.robot.push(delta)
            self.last_push = self.robot.data.time, delta
            print(f"[push] t={self.robot.data.time:.2f}s  world dv=({delta[0]:+.3f}, {delta[1]:+.3f}) m/s",
                  flush=True)

    def step(self, command, manual_push=None):
        if self.pushes or self.push_every or manual_push is not None:
            self._apply_push(manual_push)
        prop = self.history.sample(self.robot, command)
        if self.camera is None:
            self.sensor, self.points = height_scan(self.robot)
        else:
            self.sensor = self.camera.sample()
        self.robot.set_action(self.policy.act(prop, self.sensor))
        # 20 Hz camera and 50 Hz policy share a 200 Hz physics clock.
        remaining = DECIMATION
        while remaining:
            steps = min(remaining, CAMERA_PERIOD - self.ticks % CAMERA_PERIOD) if self.camera else remaining
            self.robot.advance(steps)
            self.ticks += steps
            remaining -= steps
            if self.camera and self.ticks % CAMERA_PERIOD == 0:
                self.camera.capture(self.robot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("student", "teacher"), default="student")
    parser.add_argument("--checkpoint", type=Path, help="Training .pt with adjacent params/agent.yaml")
    parser.add_argument("--urdf", action="store_true", help="Use the PROOF training URDF instead of Unitree's go2.xml")
    parser.add_argument("--terrain", choices=("parkour", *SECTIONS), default="parkour")
    parser.add_argument("--difficulty", type=float, default=0.2, help="Initial difficulty in [0, 1] (adjust with -/+)")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--spawn", help="Named landing in the selected course")
    start.add_argument("--spawn-pose", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--list-spawns", action="store_true", help="Print available landings and exit")
    parser.add_argument("--headless", action="store_true", help="Run without rendering or wall-clock pacing")
    parser.add_argument("--duration", type=float, help="Simulation seconds (headless default: 10)")
    parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "WZ"),
                        help="Constant headless command in m/s, m/s, rad/s (default: stand)")
    parser.add_argument("--push-at", type=float, nargs=3, action="append", default=[], metavar=("SEC", "DVX", "DVY"),
                        help="Add a world XY velocity increment in m/s at simulation time SEC (repeatable)")
    parser.add_argument("--push-interval", type=float, nargs="?", const=10.0, metavar="SEC",
                        help="Enable random XY pushes every SEC seconds (default when enabled: 10)")
    parser.add_argument("--push-speed", type=float, default=0.5, metavar="M/S",
                        help="Keyboard push speed and random per-axis limit in m/s (default: 0.5)")
    parser.add_argument("--push-seed", type=int, default=42, help="Random push seed (default: 42)")
    args = parser.parse_args(argv)
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    if any(t < 0 or not np.isfinite([t / CONTROL_DT, dx, dy]).all() for t, dx, dy in args.push_at):
        parser.error("--push-at requires finite values and a non-negative time")
    if args.push_interval is not None and (not np.isfinite(args.push_interval / CONTROL_DT) or args.push_interval < CONTROL_DT):
        parser.error(f"--push-interval must be finite and at least {CONTROL_DT} s")
    if not np.isfinite(args.push_speed) or args.push_speed <= 0:
        parser.error("--push-speed must be finite and positive")
    if args.push_seed < 0:
        parser.error("--push-seed must be non-negative")
    if args.command is not None:
        if not args.headless:
            parser.error("--command is for --headless only")
        vx, vy, wz = args.command
        if not (-0.5 <= vx <= 1.1 and abs(vy) <= 0.5 and abs(wz) <= 1.5):
            parser.error("Command outside training ranges: vx [-0.5,1.1], vy +/-0.5, wz +/-1.5")
    return args


def run(args):
    sim = Simulation(args)
    if args.list_spawns:
        print("Spawn               X (m)    Y (m)   Ground (m)   Yaw (deg)")
        for name, (x, y, z, yaw) in sim.starts.items():
            print(f"{name:17} {x:7.2f}  {y:7.2f}  {z:11.2f}  {yaw:10.1f}")
        return
    duration = args.duration or (10.0 if args.headless else float("inf"))
    command = np.array(args.command or [0., 0., 0.])
    viewer = None
    if not args.headless:
        from viewer import Viewer

        viewer = Viewer(sim.robot)
    elapsed = 0
    try:
        deadline = time.monotonic()
        while elapsed * CONTROL_DT < duration:
            if viewer:
                if not viewer.poll():
                    break
                keys = viewer.keys
                if keys.difficulty_steps:
                    if sim.adjust_difficulty(keys.difficulty_steps):
                        viewer.set_robot(sim.robot)
                        keys.clear()
                        deadline = time.monotonic()
                    keys.difficulty_steps = 0
                if keys.respawn is not None:
                    sim.reset(keys.respawn)
                    keys.respawn = None
                command = keys.command()
                if keys.paused:
                    viewer.render(sim, command)
                    time.sleep(0.03)
                    deadline = time.monotonic()
                    continue
            sim.step(command, viewer.keys.take_push() if viewer else None)
            elapsed += 1
            if viewer:
                now = time.monotonic()
                # Catch up at the fixed physics rate when a WSLg frame takes >20 ms.
                deadline += CONTROL_DT
                if deadline >= now or now - deadline > 0.2:
                    viewer.render(sim, command)
                    deadline = max(deadline, time.monotonic() - 0.2)
                time.sleep(max(0, deadline - time.monotonic()))
    finally:
        if viewer:
            viewer.close()
    print(f"[done] simulated={elapsed * CONTROL_DT:.2f}s  xyz={sim.robot.base.xpos.round(3)}  "
          f"up={sim.robot.rotation[2, 2]:.3f}")


if __name__ == "__main__":
    try:
        run(parse_args())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Sim2Sim: {exc}") from exc
