"""HalfCheetah position and velocity tracking with Warp predictions."""

import copy

import jax.numpy as jnp
import mujoco as mj
import numpy as np
from sbmpc import QuadraticCost, QuadraticObjective

from simulation.plant import MujocoPlant, scene_path

from .warp_rollout import WarpRollout, prediction_steps


class Tracking(QuadraticObjective):
    def __init__(self, output, tracking, terminal, effort):
        super().__init__(
            running=[
                QuadraticCost(lambda x, u, r: output(x) - r, tracking),
                QuadraticCost(lambda x, u, r: u, effort),
            ],
            terminal=QuadraticCost(lambda x, r: output(x) - r, terminal),
        )


def _reset_cheetah(plant, seed):
    """Match dm_control's Cheetah.initialize_episode, including the settling period."""
    model, data = plant.model, plant.data
    limited = model.jnt_limited.astype(bool)
    lower, upper = model.jnt_range[limited].T
    data.qpos[limited] = np.random.RandomState(seed).uniform(lower, upper)
    # Recording starts at the settled state. Keep the resulting velocities.
    mj.mj_step(model, data, nstep=200)
    data.time = 0.0
    mj.mj_forward(model, data)


def _prediction_model(model, sim, *, substeps=None, iterations=8, ls_iterations=32):
    substeps = prediction_steps(sim, substeps)
    if not all(type(v) is int and v > 0 for v in (iterations, ls_iterations)):
        raise ValueError("Prediction solver limits must be positive integers")
    # Keep the XML solver settings for the simulated robot. These limits
    # control the cost of resolving contacts in the sampled trajectories.
    prediction = copy.copy(model)
    prediction.opt.timestep = sim.control_dt / substeps
    prediction.opt.iterations = iterations
    prediction.opt.ls_iterations = ls_iterations
    return prediction, substeps


def build(
    sim,
    controller,
    *,
    scene,
    target,
    objective,
    weights,
    prediction=None,
    cheetah_reset_seed=None,
):
    model = mj.MjModel.from_xml_path(str(scene_path(scene)))
    if sim.dt != model.opt.timestep:
        raise ValueError(
            f"{scene} uses dt={model.opt.timestep}. Set simulation.dt to match the XML and change task.prediction.substeps for MPPI."
        )
    plant = MujocoPlant(model, key="home" if model.nkey else None)
    if cheetah_reset_seed is not None:
        _reset_cheetah(plant, cheetah_reset_seed)
    # dm_control packs nine positions before the velocities. x[9] is
    # forward speed and x[1] is root slide displacement relative to the XML pose.
    # Both tracking and terminal weights follow the selected output order.
    output = {
        "position": lambda x: x[:3],
        "velocity": lambda x: jnp.array([x[9], x[1], x[2]]),
    }[objective]
    cost = Tracking(output, **weights)
    dynamics, substeps = _prediction_model(model, sim, **(prediction or {}))
    rollout = WarpRollout(
        dynamics, cost, controller.num_samples, substeps, controller.use_gains
    )
    return plant, rollout, lambda i: target
