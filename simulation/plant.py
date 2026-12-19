from pathlib import Path

import mujoco as mj
import mujoco_menagerie as mm
import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"


def is_half_cheetah(model):
    return model.nq == 9 and model.nu == 6 and model.joint(0).name == "rootx"


def scene_path(scene: str) -> Path:
    """Resolve local XML or a pinned Menagerie robot and optional entry point."""
    if scene.startswith("menagerie:"):
        robot, _, entry = scene.removeprefix("menagerie:").partition("/")
        return mm.get(robot).xml(entry or None)
    return MODELS / scene


class MujocoPlant:
    # Optional controller sampling scale for plotting unbounded inputs.
    input_std: np.ndarray | None = None

    def __init__(self, model, key="home", mocap=None):
        self.mocap = mocap
        self.model = model
        self.data = mj.MjData(model)
        if key is not None:
            mj.mj_resetDataKeyframe(model, self.data, model.key(key).id)
        if mocap is not None:
            self.data.mocap_pos[:] = mocap(0.0)
        mj.mj_forward(model, self.data)
        self.nominal = mj.MjData(model)
        limited = model.actuator_ctrllimited.astype(bool)
        lo, hi = model.actuator_ctrlrange.T
        self.bounds = (np.where(limited, lo, -np.inf), np.where(limited, hi, np.inf))

    def _observe(self, data):
        return np.concatenate((data.qpos, data.qvel))

    def state(self) -> np.ndarray:
        return self._observe(self.data)

    def reset_nominal(self) -> None:
        mj.mj_copyData(self.nominal, self.model, self.data)

    def nominal_state(self) -> np.ndarray:
        return self._observe(self.nominal)

    def _actuator_controls(self, data, u):
        return u

    def _advance(self, data, u):
        data.ctrl[:] = self._actuator_controls(data, u)
        mj.mj_step(self.model, data)

    def advance_nominal(self, u: np.ndarray) -> None:
        self._advance(self.nominal, u)

    def step(self, u: np.ndarray, t: float) -> np.ndarray | None:
        if self.mocap is not None:
            self.data.mocap_pos[:] = self.mocap(t)
        self._advance(self.data, u)
        return None


class PandaPlant(MujocoPlant):
    """Seven joint position servos with the native Panda dynamics."""

    def __init__(self, scene, command_tau=0.0):
        if not np.isfinite(command_tau) or command_tau < 0:
            raise ValueError("command_tau must be finite and nonnegative")
        spec = (
            scene
            if isinstance(scene, mj.MjSpec)
            else mj.MjSpec.from_file(str(scene_path(scene)))
        )
        # Menagerie's seven-axis arm entry contains just the robot.
        if not spec.worldbody.geoms:
            spec.worldbody.add_geom(
                name="floor",
                type=mj.mjtGeom.mjGEOM_PLANE,
                size=[0, 0, 0.05],
                rgba=[0.2, 0.28, 0.35, 1],
            )
            spec.worldbody.add_light(pos=[0, 0, 2])
            spec.visual.global_.azimuth = 120
            spec.visual.global_.elevation = -40
        super().__init__(spec.compile())
        # Update the filter at the MuJoCo timestep, including between solves.
        self.alpha = (
            -np.expm1(-self.model.opt.timestep / command_tau) if command_tau else 1.0
        )

    def _actuator_controls(self, data, u):
        # Each MuJoCo data buffer holds its own previous servo setpoint.
        if self.alpha == 1.0:
            return u
        return data.ctrl + self.alpha * (u - data.ctrl)

    def step(self, u: np.ndarray, t: float) -> np.ndarray:
        super().step(u, t)
        return self.data.ctrl.copy()


class UnicyclePlant(MujocoPlant):
    """Resolve forward speed and yaw rate into planar velocity servo targets."""

    def __init__(self, model, limits):
        super().__init__(model, key=None)
        limits = np.asarray(limits, dtype=float)
        self.bounds = (-limits, limits)

    def _observe(self, data):
        return data.qpos.copy()

    def _actuator_controls(self, data, u):
        speed, yaw_rate = u
        yaw = data.qpos[2]
        return speed * np.cos(yaw), speed * np.sin(yaw), yaw_rate
