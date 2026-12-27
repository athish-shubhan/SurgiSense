"""Two-link arm. MuJoCo when it imports, otherwise a kinematic hold/track step. The log records which one ran."""

from __future__ import annotations

import numpy as np

# Without angle="radian" MuJoCo reads the joint ranges as degrees, which pins the arm near zero.
# dampratio="1" gives each position servo critical damping. The links are light, so that damping is stiff:
# with the default explicit integrator the simulation diverges at this timestep.
XML = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="base">
      <joint name="j1" type="hinge" axis="0 0 1" range="-2 2" limited="true"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>
      <body pos="0.3 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" range="-2.5 2.5" limited="true"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.018"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="20" dampratio="1" ctrlrange="-2 2"/>
    <position name="a2" joint="j2" kp="20" dampratio="1" ctrlrange="-2.5 2.5"/>
  </actuator>
</mujoco>
"""


class ArmSim:
    timestep = 0.01  # seconds per step, matches <option timestep> above

    def __init__(self, backend: str = "auto"):
        self.q = np.zeros(2, dtype=np.float64)
        self.backend = "kinematic"
        self._held: np.ndarray | None = None  # where the current hold began
        if backend == "kinematic":
            return
        try:
            import mujoco
        except ImportError:
            if backend == "mujoco":
                raise
            return
        self._mujoco = mujoco
        self._model = mujoco.MjModel.from_xml_string(XML)
        self._data = mujoco.MjData(self._model)
        self.backend = "mujoco"

    def step(self, target: list[float] | None, n: int = 8) -> np.ndarray:
        """Advance n timesteps towards `target`, or hold the position the arm had when the hold began.

        In MuJoCo a hold is a servo command like any other: a moving arm needs a moment to brake.
        """
        if target is None:
            if self._held is None:
                self._held = self.q.copy()
            goal = self._held
        else:
            self._held = None
            goal = np.asarray(target, dtype=np.float64)
        if self.backend == "mujoco":
            self._data.ctrl[:] = goal
            self._mujoco.mj_step(self._model, self._data, n)
            self.q = self._data.qpos[:2].copy()
        else:
            self.q = goal + (self.q - goal) * 0.75**n
        return self.q.copy()
