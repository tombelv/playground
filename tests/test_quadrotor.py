from dataclasses import replace

import jax.numpy as jnp
import mujoco as mj
import mujoco_menagerie as mm
import numpy as np
import pytest

from mppi import quadrotor
from mppi.experiment import build, load
from simulation.runner import Command, SimulationConfig, run


def test_crazyflie_rotors_preserve_native_body_and_hover():
    task, sim, cfg = load("quadrotor")
    plant, _ = build(task, sim, cfg)
    native = mm.load("bitcraze_crazyflie_2")
    assert plant.model.opt == native.opt
    np.testing.assert_array_equal(plant.model.body_mass, native.body_mass)
    np.testing.assert_array_equal(plant.model.body_inertia, native.body_inertia)
    np.testing.assert_allclose(plant.model.actuator_ctrlrange, [[0, 0.14]] * 4)
    np.testing.assert_allclose(plant.data.ctrl, [0.26487 / 4] * 4)
    initial = plant.state()
    plant.step(plant.hover, sim.dt)
    np.testing.assert_allclose(plant.state(), initial, atol=1e-12)


@pytest.mark.parametrize(
    "command",
    [
        [0.3, 0.5, -0.4, 0.3],  # feasible
        [0.55, 6.0, -2.0, 1.0],  # one rotor exceeds maximum thrust
        [0.01, -1.0, 2.0, 0.1],  # some rotors would need negative thrust
    ],
)
def test_crazyflie_allocation_matches_prediction(command):
    task, sim, cfg = load("quadrotor")
    task.pop("kind")
    plant, rollout, _ = quadrotor.build(sim, cfg, **task)
    # Independent inverse of the Crazyswarm2 allocation in SI units.
    t, roll, pitch, yaw = np.asarray(command) / [4, 4e3, 4e3, 4e3]
    a = 0.046 / np.sqrt(2)
    r, p, y = roll / a, pitch / a, yaw / 0.006
    expected = np.clip(
        [t - r - p - y, t - r + p + y, t + r + p - y, t + r - p + y], 0, 0.14
    )
    # At rest, the analytical predictor and native acceleration must agree
    # even for commands inside the box that saturate individual motors.
    plant.data.ctrl[:] = expected
    mj.mj_forward(plant.model, plant.data)
    state = jnp.asarray(plant.state())
    predicted = rollout.step(state, jnp.asarray(command), sim.control_dt)
    np.testing.assert_allclose(
        predicted[7:], sim.control_dt * plant.data.qacc, atol=2e-6
    )

    plant.reset_nominal()
    plant.advance_nominal(np.array(command))
    plant.step(np.array(command), sim.dt)
    np.testing.assert_allclose(plant.data.ctrl, expected)
    np.testing.assert_allclose(plant.nominal.ctrl, expected)


def test_crazyflie_tracks_point_with_short_horizon():
    task, sim, cfg = load("quadrotor")
    sim = replace(sim, steps=500)
    assert cfg.horizon == 25
    plant, policy = build(task, sim, cfg)
    result = run(plant, policy, sim)
    pos = result.states[int(5 / sim.dt) :, :3]
    errors = np.linalg.norm(pos - task["target"], axis=1)
    assert np.sqrt(np.mean(errors**2)) < 0.01


def test_feedback_corrects_perturbations_at_physics_rate():
    task, _, cfg = load("quadrotor")
    sim = SimulationConfig(0.002, 1, substeps=4, velocity_noise=0.002)
    plant, _ = build(task, sim, cfg)
    u = np.array([0.26487, 0.0, 0.0, 0.0])
    k = np.zeros((4, 13))
    k[0, 9] = -1
    result = run(plant, lambda x, i: Command(u, k), sim)
    np.testing.assert_allclose(
        result.controls[:, 0], u[0] - result.states[:-1, 9], atol=1e-9
    )
