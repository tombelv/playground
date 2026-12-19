"""Panda reaching with full MuJoCo dynamics and joint position commands."""

import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from sbmpc import QuadraticCost, QuadraticObjective, WarpRollout

from simulation.plant import PandaPlant, scene_path
from simulation.runner import prediction_steps


class Objective(QuadraticObjective):
    """Serial Panda chain. Each hinge rotates about its local z axis at the body origin."""

    def __init__(self, m, speed_limit, position_error, velocity, overspeed, terminal):
        nq = m.nq
        ids = m.jnt_bodyid
        self.offset = jnp.array(m.body_pos[ids])
        self.tip = jnp.array(m.body("attachment").pos)
        rotations = np.empty((m.nq, 9))
        for rot, idx in zip(rotations, ids):
            mj.mju_quat2Mat(rot, m.body_quat[idx])
        self.rot = jnp.array(rotations.reshape(-1, 3, 3))

        def excess_speed(x):
            return jax.nn.relu(jnp.abs(x[nq:]) - speed_limit)

        # position_error penalizes the servo error u - q. The Cartesian
        # tracking term has unit weight along the horizon.
        super().__init__(
            running=[
                QuadraticCost(lambda x, u, r: self.ee(x[:nq]) - r),
                QuadraticCost(lambda x, u, r: u - x[:nq], position_error),
                QuadraticCost(lambda x, u, r: x[nq:], velocity),
                QuadraticCost(lambda x, u, r: excess_speed(x), overspeed),
            ],
            terminal=[
                QuadraticCost(lambda x, r: self.ee(x[:nq]) - r, terminal),
                QuadraticCost(lambda x, r: excess_speed(x), overspeed),
            ],
        )

    def ee(self, q):
        def transform(p, row):
            angle, offset, rot = row
            c, s = jnp.cos(angle), jnp.sin(angle)
            return offset + rot @ jnp.array(
                [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
            ), None

        return jax.lax.scan(
            transform, self.tip, (q, self.offset, self.rot), reverse=True
        )[0]


def _prediction_model(
    spec, sim, *, substeps=None, integrator=None, contacts=True, armature_scale=1.0
):
    substeps = prediction_steps(sim, substeps)
    if (
        type(armature_scale) not in (float, int)
        or not np.isfinite(armature_scale)
        or armature_scale <= 0
    ):
        raise ValueError("Prediction armature_scale must be finite and positive")
    if type(contacts) is not bool:
        raise ValueError("Prediction contacts must be a boolean")
    # The native model is already compiled. These options affect Warp only.
    if integrator is not None:
        methods = {
            "euler": mj.mjtIntegrator.mjINT_EULER,
            "implicitfast": mj.mjtIntegrator.mjINT_IMPLICITFAST,
        }
        if integrator not in methods:
            raise ValueError("Prediction integrator must be euler or implicitfast")
        spec.option.integrator = methods[integrator]
    if not contacts:
        spec.option.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    spec.compiler.discardvisual = True
    spec.option.timestep = sim.control_dt / substeps
    # Limit velocity jumps when a servo saturates over a coarse prediction step.
    for joint in spec.joints:
        joint.armature *= armature_scale
    return spec.compile(), substeps


def build(
    sim,
    controller,
    *,
    scene,
    target,
    speed_limit,
    weights,
    prediction=None,
    command_tau=0.0,
):
    spec = mj.MjSpec.from_file(str(scene_path(scene)))
    # Warp uses the joint targets directly. Only PandaPlant filters them.
    plant = PandaPlant(spec, command_tau)
    home = plant.data.body("attachment").xpos
    plant.model.stat.center[:] = (home + target) / 2
    dynamics, substeps = _prediction_model(spec, sim, **(prediction or {}))
    rollout = WarpRollout(
        dynamics,
        Objective(plant.model, speed_limit, **weights),
        controller.num_samples,
        substeps,
        controller.use_gains,
    )
    return plant, rollout, lambda i: target
