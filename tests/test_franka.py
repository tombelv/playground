from dataclasses import replace

import jax
import jax.numpy as jnp
import mujoco as mj
import mujoco_menagerie as mm
import numpy as np
import pytest

from mppi import franka
from mppi.experiment import build, load
from mppi.warp_rollout import WarpRollout
from simulation.runner import run


def test_panda_prediction_preserves_native_physics(monkeypatch):
    task, sim, cfg = load("franka")
    task.pop("kind")
    monkeypatch.setattr(
        franka, "WarpRollout", lambda model, cost, n, steps, gains: (model, steps)
    )
    plant, (model, steps), _ = franka.build(sim, cfg, **task)
    native = plant.model
    assert native.opt.timestep == sim.dt == 0.002
    assert native.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    assert not native.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT
    assert steps == 1
    assert model.opt.timestep == 0.02
    assert model.opt.timestep * steps == sim.control_dt
    assert model.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    assert (
        model.opt.disableflags
        == native.opt.disableflags | mj.mjtDisableBit.mjDSBL_CONTACT
    )
    assert model.nmesh < native.nmesh
    assert model.geom("floor").contype[0] != 0
    collision = (native.geom_contype | native.geom_conaffinity) != 0
    np.testing.assert_array_equal(model.geom_bodyid, native.geom_bodyid[collision])
    np.testing.assert_array_equal(model.body_inertia, native.body_inertia)
    np.testing.assert_allclose(native.dof_armature, 0.1)
    np.testing.assert_allclose(
        model.dof_armature, native.dof_armature * task["prediction"]["armature_scale"]
    )
    np.testing.assert_array_equal(model.actuator_gainprm, native.actuator_gainprm)
    np.testing.assert_array_equal(model.actuator_forcerange, native.actuator_forcerange)
    task["prediction"] = {"contacts": True, "integrator": "implicitfast"}
    _, (model, steps), _ = franka.build(sim, cfg, **task)
    assert steps == sim.substeps
    assert model.opt == native.opt
    np.testing.assert_array_equal(model.dof_armature, native.dof_armature)


@pytest.mark.parametrize(
    "option,value",
    [
        ("substeps", 0),
        ("armature_scale", 0.0),
        ("integrator", "bad"),
        ("contacts", "false"),
    ],
)
def test_panda_invalid_prediction_options(option, value):
    sim = load("franka").simulation
    with pytest.raises(ValueError, match=option):
        franka._prediction_model(mj.MjSpec(), sim, **{option: value})


def test_panda_position_rollouts_match_native_dynamics():
    task, sim, cfg = load("franka")
    task.pop("kind")
    # Compare the two engines with the native timestep and joint armatures.
    task["prediction"] = {"substeps": sim.substeps}
    task["command_tau"] = 0.0
    cfg = replace(cfg, num_samples=2)
    plant, rollout, _ = franka.build(sim, cfg, **task)
    native = mm.load("franka_emika_panda", "panda_nohand")
    assert plant.model.opt == native.opt
    np.testing.assert_array_equal(plant.model.actuator_gainprm, native.actuator_gainprm)
    np.testing.assert_array_equal(plant.bounds, native.actuator_ctrlrange.T)
    np.testing.assert_allclose(cfg.initial_guess, plant.data.qpos)
    assert isinstance(rollout, WarpRollout)
    assert rollout.dt == sim.control_dt

    plant.data.qvel[:] = np.linspace(-0.2, 0.2, 7)
    x = plant.state()
    np.testing.assert_array_equal(x, np.r_[plant.data.qpos, plant.data.qvel])
    commands = x[:7] + np.array([[0.05], [-0.03]])
    q, v = jax.jit(rollout.forward)(
        jnp.tile(x[:7], (2, 1)), jnp.tile(x[7:], (2, 1)), jnp.asarray(commands)
    )
    objective = franka.Objective(plant.model, task["speed_limit"], **task["weights"])
    for i, command in enumerate(commands):
        plant.reset_nominal()
        for _ in range(sim.substeps):
            plant.advance_nominal(command)
        np.testing.assert_array_equal(plant.nominal.ctrl, command)
        np.testing.assert_allclose(q[i], plant.nominal.qpos, atol=2e-6)
        np.testing.assert_allclose(v[i], plant.nominal.qvel, atol=3e-5)
        mj.mj_kinematics(plant.model, plant.nominal)
        np.testing.assert_allclose(
            objective.ee(q[i]), plant.nominal.body("attachment").xpos, atol=2e-6
        )
    np.testing.assert_array_equal(plant.state(), x)


@pytest.mark.parametrize("seed", [420, 2])
def test_panda_smooth_reach_and_hold(seed):
    task, sim, cfg = load("franka")
    sim = replace(sim, steps=200)
    cfg = replace(cfg, seed=seed)
    plant, policy = build(task, sim, cfg)
    result = run(plant, policy, sim)
    assert result.states.shape == (sim.steps * sim.substeps + 1, 14)
    np.testing.assert_array_equal(plant.data.ctrl, result.controls[-1])
    # Use the actual 2 ms physics ticks to catch chatter between MPC updates.
    velocity = result.states[:, 7:]
    acceleration = np.diff(velocity, axis=0) / sim.dt
    assert np.sqrt(np.mean(acceleration[: round(2 / sim.dt)] ** 2)) < 5.0
    assert np.sqrt(np.mean(velocity[-round(0.5 / sim.dt) :] ** 2)) < 0.03
    assert np.max(np.abs(np.diff(result.controls, axis=0))) < 0.01
    # Measure the final half second independently of the JAX forward kinematics.
    data = mj.MjData(plant.model)
    errors = []
    for x in result.states[-round(0.5 / sim.dt) :]:
        data.qpos[:] = x[:7]
        mj.mj_kinematics(plant.model, data)
        errors.append(data.body("attachment").xpos - task["target"])
    assert np.sqrt(np.mean(np.sum(np.square(errors), axis=1))) < 0.015
