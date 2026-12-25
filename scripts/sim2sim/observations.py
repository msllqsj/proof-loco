"""Isaac Lab term-major history used by both PROOF actors."""

import numpy as np

from robot import HOME

HISTORY = 10
WIDTHS = (3, 3, 3, 12, 12, 12)
PROP_SIZE = HISTORY * sum(WIDTHS)
# Each term has its own history. The newest 45 values are not contiguous.
LAST_INDICES = np.concatenate([np.arange(end - width, end)
                               for end, width in zip(np.cumsum(WIDTHS) * HISTORY, WIDTHS)])


class Proprioception:
    def __init__(self):
        self.terms = [np.empty((HISTORY, width), dtype=np.float32) for width in WIDTHS]
        self.fresh = True

    def sample(self, robot, command):
        d = robot.data
        # For the free joint MuJoCo stores angular velocity in the body frame.
        values = (d.qvel[3:6].clip(-100, 100), -robot.rotation[2], command,
                  (d.qpos[robot.qadr] - HOME).clip(-100, 100), d.qvel[robot.vadr].clip(-100, 100),
                  robot.last_action.clip(-10, 10))
        for history, value in zip(self.terms, values):
            if self.fresh:
                history[:] = value
            else:
                history[:-1] = history[1:]
                history[-1] = value
        self.fresh = False
        return np.concatenate([term.ravel() for term in self.terms])
