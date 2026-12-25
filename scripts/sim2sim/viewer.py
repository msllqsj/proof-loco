"""A small MuJoCo/GLFW viewer with key release events and no built-in key bindings."""

import os

import glfw
import mujoco as mj
import numpy as np

from sensors import GRID


def add_lighting(spec):
    # Keep the near plane local to Go2 even on the full course.
    spec.stat.extent = 5.
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 30
    spec.visual.quality.offsamples = 0
    spec.visual.headlight.ambient = [0.48, 0.48, 0.48]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[-0.5, 0.25, -1],
                             diffuse=[0.55, 0.54, 0.52], castshadow=False)
    spec.add_texture(type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.22, 0.38, 0.56], rgb2=[0.76, 0.85, 0.91], width=256, height=1536)
    spec.add_texture(name="tiles", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.96] * 3, rgb2=[0.87] * 3, width=128, height=128)
    material = spec.add_material(name="track", texuniform=True, texrepeat=[1, 1], specular=0.05)
    material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    for geom in spec.geoms:
        if geom.group == 0:
            geom.material = "track"


class Keyboard:
    # Label, forward speed, reverse/strafe speed (m/s).
    SPEEDS = (("Normal", 0.9, 0.4), ("Fast", 1.1, 0.5), ("Slow", 0.5, 0.25))
    PUSHES = {glfw.KEY_W: (1, 0), glfw.KEY_S: (-1, 0), glfw.KEY_A: (0, 1), glfw.KEY_D: (0, -1)}

    def __init__(self):
        self.held = set()
        self.speed_index = 0
        self.paused = False
        self.preview = True
        self.respawn = None
        self.difficulty_steps = 0
        self.pending_push = None

    def clear(self):
        self.held.clear()
        self.pending_push = None

    def take_push(self):
        push = self.pending_push
        self.pending_push = None
        return push

    def key(self, window, key, scancode, action, mods):
        if action == glfw.RELEASE:
            self.held.discard(key)
        elif action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif key == glfw.KEY_F:
                self.speed_index = (self.speed_index + 1) % len(self.SPEEDS)
            elif key == glfw.KEY_V:
                self.preview = not self.preview
            elif key == glfw.KEY_P:
                self.paused = not self.paused
                self.clear()
            elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
                self.difficulty_steps -= 1
            elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
                self.difficulty_steps += 1
            elif key in (glfw.KEY_R, glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                self.respawn = {glfw.KEY_R: 0, glfw.KEY_LEFT_BRACKET: -1, glfw.KEY_RIGHT_BRACKET: 1}[key]
                self.clear()
            elif key == glfw.KEY_SPACE:
                self.clear()
            elif key in self.PUSHES:
                if not self.paused and self.respawn is None:
                    if self.pending_push is None:
                        self.pending_push = np.zeros(2)
                    self.pending_push += self.PUSHES[key]
            elif not self.paused:
                self.held.add(key)

    def focus(self, window, focused):
        if not focused:
            self.clear()

    @property
    def speed(self):
        return self.SPEEDS[self.speed_index]

    def command(self):
        _, forward, other = self.speed
        up = (glfw.KEY_UP in self.held) - (glfw.KEY_DOWN in self.held)
        left = (glfw.KEY_LEFT in self.held) - (glfw.KEY_RIGHT in self.held)
        turn = (glfw.KEY_Q in self.held) - (glfw.KEY_E in self.held)
        return np.array([up * (forward if up > 0 else other), left * other, turn * 1.0])


class Viewer:
    def __init__(self, robot):
        # Mesa's WSLg D3D12 compatibility path stalls on MuJoCo's many small draws.
        if "WSL_DISTRO_NAME" in os.environ:
            os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        if not glfw.init():
            raise RuntimeError("GLFW could not initialize. Check WSLg/DISPLAY or use --headless.")
        self.window = glfw.create_window(1280, 800, "PROOF  |  Go2 Sim2Sim", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not open an OpenGL window. Check WSLg or use --headless.")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.options = mj.MjvOption()
        self.options.geomgroup[1] = 0  # Hide collision primitives.
        self.options.flags[mj.mjtVisFlag.mjVIS_SELECT] = True
        self.options.flags[mj.mjtVisFlag.mjVIS_PERTFORCE] = True
        self.camera = mj.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 32, -22, 2.5
        self.context = None
        self.set_robot(robot)
        self.keys = Keyboard()
        glfw.set_key_callback(self.window, self.keys.key)
        glfw.set_window_focus_callback(self.window, self._focus)
        self.cursor = glfw.get_cursor_pos(self.window)
        glfw.set_mouse_button_callback(self.window, self._mouse_button)
        glfw.set_cursor_pos_callback(self.window, self._drag)
        glfw.set_scroll_callback(self.window, self._zoom)

    def set_robot(self, robot):
        if self.context is not None:
            self.context.free()
        self.robot = robot
        self.model = model = robot.model
        self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        # Reserve space for sensor points, the push arrow and MuJoCo's perturbation markers.
        self.scene = mj.MjvScene(model, maxgeom=model.ngeom + model.nsite + len(GRID) + 16)
        self.camera.lookat[:] = robot.base.xpos
        self.last_click = None

    def _focus(self, window, focused):
        self.keys.focus(window, focused)
        if not focused:
            self.robot.end_drag()
            self.last_click = None

    def _select(self, window):
        robot = self.robot
        pert = robot.perturb
        mj.mjv_defaultPerturb(pert)
        w, h = glfw.get_window_size(window)
        fw, fh = glfw.get_framebuffer_size(window)
        if min(w, h, fw, fh) <= 0:
            return
        x, y = self.cursor
        point = np.empty(3)
        ids = np.empty((3, 1), dtype=np.int32)
        mj.mjv_updateCamera(self.model, robot.data, self.camera, self.scene)
        body = mj.mjv_select(self.model, robot.data, self.options, fw / fh, x / w, 1 - y / h,
                             self.scene, point, *ids)
        if body > 0:  # The terrain is fixed to the world body.
            pert.select = body
            rotation = robot.data.xmat[body].reshape(3, 3)
            pert.localpos[:] = rotation.T @ (point - robot.data.xpos[body])

    def _mouse_button(self, window, button, action, mods):
        if button not in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            return
        pert = self.robot.perturb
        right = button == glfw.MOUSE_BUTTON_RIGHT
        mode = mj.mjtPertBit.mjPERT_TRANSLATE if right else mj.mjtPertBit.mjPERT_ROTATE
        if action == glfw.RELEASE:
            if pert.active == mode:
                self.robot.end_drag()
            return
        if self.keys.paused or self.keys.respawn is not None or pert.active:
            return
        self.cursor = glfw.get_cursor_pos(window)
        ctrl = mods & glfw.MOD_CONTROL
        if not right and not ctrl:
            now = glfw.get_time()
            if self.last_click is not None:
                last_time, (x, y) = self.last_click
                if now - last_time < 0.3 and np.hypot(self.cursor[0] - x, self.cursor[1] - y) < 5:
                    self._select(window)
                    self.last_click = None
                    return
            self.last_click = now, self.cursor
            return

        self.last_click = None
        # Ctrl reuses a double-click selection. A plain right drag grabs the point under the cursor.
        if not ctrl or not pert.select:
            self._select(window)
        if pert.select:
            mj.mjv_initPerturb(self.model, self.robot.data, self.scene, pert)
            pert.active = mode

    def _drag(self, window, x, y):
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = x, y
        pert = self.robot.perturb
        if pert.active:
            height = glfw.get_window_size(window)[1]
            if not height:
                return
            shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT)
            if pert.active == mj.mjtPertBit.mjPERT_TRANSLATE:
                action = mj.mjtMouse.mjMOUSE_MOVE_H if shift else mj.mjtMouse.mjMOUSE_MOVE_V
            else:
                action = mj.mjtMouse.mjMOUSE_ROTATE_H if shift else mj.mjtMouse.mjMOUSE_ROTATE_V
            mj.mjv_movePerturb(self.model, self.robot.data, action, dx / height, dy / height, self.scene, pert)
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            self.camera.azimuth -= dx * 0.25
            self.camera.elevation = np.clip(self.camera.elevation - dy * 0.25, -89, 5)

    def _zoom(self, window, dx, dy):
        self.camera.distance = np.clip(self.camera.distance * 0.9**dy, 0.6, 15)

    def poll(self):
        glfw.poll_events()
        if self.keys.paused or self.keys.respawn is not None:
            self.robot.end_drag()
            self.last_click = None
        return not glfw.window_should_close(self.window)

    def render(self, sim, command):
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        robot = sim.robot
        pert = robot.perturb
        if not pert.active:
            self.camera.lookat[:] = robot.base.xpos
        mj.mjv_updateScene(self.model, robot.data, self.options, pert, self.camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
        if self.keys.preview and sim.points is not None:
            for point in sim.points:
                mj.mjv_initGeom(self.scene.geoms[self.scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                                np.full(3, 0.014), point, np.eye(3).ravel(), np.array([1., 0.8, 0.1, 1.], np.float32))
                self.scene.ngeom += 1

        push_info = ""
        if sim.last_push is not None and robot.data.time - sim.last_push[0] < 0.6:
            _, delta = sim.last_push
            push_info = f"\nPush dV (world)  {delta[0]:+.2f}   {delta[1]:+.2f} m/s"
            tip = robot.base.xpos + [0., 0., 0.15]
            speed = np.hypot(*delta)
            tail = tip - np.r_[delta / speed, 0.] * np.clip(speed, 0.25, 1.0)
            arrow = self.scene.geoms[self.scene.ngeom]
            mj.mjv_initGeom(arrow, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), tip, np.eye(3).ravel(),
                            np.array([1., 0.25, 0.05, 1.], np.float32))
            mj.mjv_connector(arrow, mj.mjtGeom.mjGEOM_ARROW, 0.025, tail, tip)
            self.scene.ngeom += 1

        if pert.select:
            push_info += f"\nSelected  {self.model.body(pert.select).name}"
            if pert.active:
                wrench = robot.data.xfrc_applied[pert.select]
                push_info += f"   {np.linalg.norm(wrench[:3]):.1f} N   {np.linalg.norm(wrench[3:]):.1f} Nm"

        vp = mj.MjrRect(0, 0, width, height)
        mj.mjr_render(vp, self.scene, self.context)
        local = robot.rotation.T @ robot.data.qvel[:3]
        state = "PAUSED" if self.keys.paused else f"{robot.data.time:.1f} s"
        speed_label, forward, other = self.keys.speed
        info = (f"PROOF   /   {sim.kind.upper()}     {state}\n"
                f"{sim.terrain}   /   difficulty {sim.difficulty:.2f}   /   spawn {sim.spawn}\n"
                f"Speed   {speed_label}    Fwd {forward:.1f}   Back/side {other:.2f} m/s\n"
                f"Command   {command[0]:+.2f}   {command[1]:+.2f}   {command[2]:+.2f}\n"
                f"Actual        {local[0]:+.2f}   {local[1]:+.2f}   {robot.data.qvel[5]:+.2f}{push_info}")
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, vp, info, "", self.context)
        help_text = ("Arrows  move     Q/E  turn     F  speed     Space  stop     P  pause\n"
                     "W/A/S/D  push     R  reset     [ / ]  spawn     - / +  difficulty     V  sensors     Esc  exit\n"
                     "Right drag  pull     Ctrl + left drag  twist     Shift  switch plane")
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, vp, help_text, "", self.context)
        if self.keys.preview and sim.camera is not None and sim.sensor is not None:
            raw, opened = sim.policy.gate
            title = f"Depth   -100 ms   /   latest       Gate {raw:.3f}  {'OPEN' if opened else 'CLOSED'}"
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPRIGHT, vp, title, "", self.context)
            scale = min(5, width // 190, (height - 55) // 23)
            if scale > 0:
                pair = np.hstack([sim.sensor[0], np.zeros((23, 1)), sim.sensor[1]])
                pixels = np.repeat(np.repeat(pair[::-1], scale, 0), scale, 1)
                rgb = np.repeat((255 * pixels).astype(np.uint8)[:, :, None], 3, axis=2)
                h, w = pixels.shape
                mj.mjr_drawPixels(rgb.ravel(), None, mj.MjrRect(width - w - 8, height - h - 45, w, h), self.context)
        glfw.swap_buffers(self.window)

    def close(self):
        self.robot.end_drag()
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()
