"""Drive Unitree's Go2 MJCF or the training URDF in PROOF policy order."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
XML_PATH = Path("unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml")
if "UNITREE_GO2_XML" in os.environ:
    UNITREE_XML = Path(os.environ["UNITREE_GO2_XML"]).expanduser().resolve()
else:
    UNITREE_XML = next((p / XML_PATH for p in ROOT.parents if (p / XML_PATH).is_file()), ROOT.parent / XML_PATH)
ASSETS = ROOT / "source/proof_parkour/proof_parkour/assets/robots/unitree/Go2/urdf/go2_description"
URDF = ASSETS / "urdf/go2_description_with_camera_30_bottom_collision_iit_inertia.urdf"
JOINTS = tuple(f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf"))
HOME = np.array([-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5])
SCALE = np.tile([0.125, 0.25, 0.25], 4)
DT = 0.005
DECIMATION = 4
CONTROL_DT = DT * DECIMATION


def _add_visuals(spec, visuals):
    """Preserve DAE node transforms and material colors, sharing meshes across legs."""
    import trimesh

    spec.compiler.discardvisual = False
    meshes = {}
    for link, visual in visuals:
        mesh = visual.find("geometry/mesh")
        if mesh is None:  # Tiny URDF sensor origin markers.
            continue
        path = ASSETS / mesh.get("filename").removeprefix("package://go2_description/")
        if path not in meshes:
            meshes[path] = []
            for i, part in enumerate(trimesh.load_scene(path, process=False).dump()):
                name = f"{path.stem}_{i}"
                color = part.visual.main_color if path.suffix.lower() == ".stl" else part.visual.material.main_color
                # Reduce WSLg draw cost. Contacts and inertias come only from the URDF.
                if len(part.faces) > 1000:
                    part.merge_vertices(merge_tex=True, merge_norm=True)
                    part = part.simplify_quadric_decimation(face_count=max(len(part.faces) // 8, 600))
                spec.add_mesh(name=name, uservert=part.vertices.ravel(), userface=part.faces.ravel(),
                              inertia=mj.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
                meshes[path].append((name, np.maximum(color / 255.0, 0.08)))
        origin = visual.find("origin")
        quat = np.empty(4)
        mj.mju_euler2Quat(quat, np.fromstring(origin.get("rpy"), sep=" "), "XYZ")
        for name, color in meshes[path]:
            spec.body(link).add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name, group=2, rgba=color,
                                     pos=np.fromstring(origin.get("xyz"), sep=" "), quat=quat,
                                     contype=0, conaffinity=0, density=0)


def _urdf_spec(visuals):
    # The URDF contains multiple material elements per visual, unsupported by MuJoCo.
    root = ET.parse(URDF).getroot()
    shapes = []
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            shapes.append((link.get("name"), visual))
            link.remove(visual)
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.body("base").add_freejoint()
    if visuals:
        _add_visuals(spec, shapes)
    return spec


def go2_spec(visuals=False, use_urdf=False):
    if use_urdf:
        spec = _urdf_spec(visuals)
    else:
        if not UNITREE_XML.is_file():
            raise FileNotFoundError(
                f"Go2 XML not found: {UNITREE_XML}. Set UNITREE_GO2_XML to go2.xml or use --urdf."
            )
        spec = mj.MjSpec.from_file(str(UNITREE_XML))
        if spec.actuators or spec.worldbody.geoms:
            raise ValueError("Use Unitree's robot-only go2.xml without motors or ground, not scene_go2.xml")
        if (len(spec.joints) != 13 or spec.joints[0].type != mj.mjtJoint.mjJNT_FREE
                or {joint.name for joint in spec.joints[1:]} != set(JOINTS)):
            raise ValueError("Go2 XML must contain a floating base and the 12 PROOF joints")
        spec.compiler.discardvisual = not visuals
    spec.option.timestep = DT
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    for geom in spec.geoms:
        geom.group = 1 if geom.contype or geom.conaffinity else 2  # Reserve group 0 for terrain.
    for name in JOINTS:
        joint = spec.joint(name)
        joint.actfrcrange = [-30, 30]
        if use_urdf:
            # Isaac Lab sets these actuator parameters outside the URDF.
            calf = name.endswith("_calf_joint")
            joint.armature = 0.035 if calf else 0.02
            joint.frictionloss = 0.5 if calf else 0.2
            joint.damping[0] = 0.2
        actuator = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=25, kv=0.5)
    return spec


class Robot:
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.perturb = mj.MjvPerturb()
        ids = [model.joint(name).id for name in JOINTS]
        self.qadr = model.jnt_qposadr[ids]
        self.vadr = model.jnt_dofadr[ids]
        self.motors = [model.actuator(name).id for name in JOINTS]
        self.base = self.data.body(model.jnt_bodyid[0])  # URDF "base" or MJCF "base_link".
        self.last_action = np.zeros(12, dtype=np.float32)

    @property
    def rotation(self):
        return self.base.xmat.reshape(3, 3)

    def reset(self, x, y, ground_z, yaw_deg):
        d = self.data
        mj.mjv_defaultPerturb(self.perturb)
        mj.mj_resetData(self.model, d)
        d.qpos[:3] = [x, y, ground_z + 0.4]
        half = np.deg2rad(yaw_deg) / 2
        d.qpos[3:7] = [np.cos(half), 0, 0, np.sin(half)]
        d.qpos[self.qadr] = HOME
        d.ctrl[self.motors] = HOME
        self.last_action.fill(0)
        mj.mj_forward(self.model, d)
        if any(c.dist < -1e-5 and 0 in self.model.geom_bodyid[c.geom] for c in d.contact):
            raise ValueError("Spawn intersects the terrain. Choose a clear landing.")

    def push(self, delta_xy):
        """Match push_by_setting_velocity on the free joint's world-frame linear velocity."""
        if np.shape(delta_xy) != (2,) or not np.isfinite(delta_xy).all():
            raise ValueError("Expected two finite horizontal velocity increments")
        self.data.qvel[:2] += delta_xy
        mj.mj_forward(self.model, self.data)

    def end_drag(self):
        if self.perturb.active:
            self.data.xfrc_applied[self.perturb.select] = 0
            self.perturb.active = 0

    def set_action(self, action):
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("Expected 12 finite joint actions")
        self.last_action[:] = action
        self.data.ctrl[self.motors] = np.clip(HOME + SCALE * action, -10, 10)

    def advance(self, steps):
        # MuJoCo's mouse spring depends on the current pose and velocity at each physics step.
        dragging = self.perturb.active
        for _ in range(steps if dragging else 1):
            if dragging:
                self.data.xfrc_applied[self.perturb.select] = 0
                mj.mjv_applyPerturbForce(self.model, self.data, self.perturb)
            mj.mj_step(self.model, self.data, nstep=1 if dragging else steps)
            # Keep body transforms and ray geometry at the same instant as qpos/qvel.
            mj.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):
            raise RuntimeError(f"Unstable MuJoCo state at t={self.data.time:.3f}s")
