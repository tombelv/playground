from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from mppi import quadrotor_obstacles
from mppi.experiment import build, load
from simulation.runner import run


def test_obstacles_share_reference_clock():
    task, sim, cfg = load("quadrotor_obstacles")
    task.pop("kind")
    plant, rollout, ref = quadrotor_obstacles.build(sim, cfg, **task)
    np.testing.assert_allclose(plant.state()[:3], ref(0)[0, :3])
    np.testing.assert_allclose(ref(0)[0, 7:10], 0.0)
    # Include the speed ramp, steady flight and the first lap boundary.
    for i in (10, 125, 450):
        np.testing.assert_allclose(ref(i)[1:], ref(i + 1)[:-1])
        r = ref(i)[0]
        plant.step(np.zeros(4), i * sim.control_dt)
        np.testing.assert_allclose(plant.data.mocap_pos[0], r[:3])
        np.testing.assert_allclose(plant.data.mocap_pos[1:].ravel(), r[17:])
        velocity = (ref(i + 1)[0, :3] - ref(i - 1)[0, :3]) / (2 * sim.control_dt)
        np.testing.assert_allclose(r[7:10], velocity, atol=1e-4)

    # At the reference state, only obstacle proximity should incur a cost.
    objective = rollout.objective
    for i, approaching in [(0, False), (100, True)]:
        r = ref(i)[0]
        running = objective.running_cost(r[:13], r[13:17], r)
        terminal = objective.final_cost(r[:13], r)
        assert bool(running > 0) == approaching
        np.testing.assert_allclose(running, terminal)


def test_obstacle_cost_and_gradient_with_overlapping_spheres():
    weights = load("quadrotor_obstacles").task["weights"]
    objective = quadrotor_obstacles.MovingObstacles(distance=0.2, **weights)
    state = jnp.zeros(13).at[3].set(1.0)
    command = jnp.zeros(4)
    # One exact centre, two active neighbours and one outside the penalty band.
    centers = jnp.array([[0, 0, 0], [0.1, 0, 0], [0, -0.15, 0], [0, 0, 0.8]])
    ref = jnp.concatenate([state, command, centers.ravel()])
    weight = weights["avoidance"]
    expected = weight * ((0.2 - 1e-5) ** 2 + 0.1**2 + 0.05**2)
    gradient = 2 * weight * np.array([0.1, -0.05, 0])
    for cost, args in (
        (objective.running_cost, (command, ref)),
        (objective.final_cost, (ref,)),
    ):
        value, grad = jax.value_and_grad(cost)(state, *args)
        np.testing.assert_allclose(value, expected, rtol=1e-6)
        np.testing.assert_allclose(grad[:3], gradient, rtol=1e-6)


def test_quadrotor_avoids_four_encounters_per_lap():
    task, sim, cfg = load("quadrotor_obstacles")
    circle = task["circle"]
    duration = circle["period"] + 0.5 * circle["ramp_time"]
    sim = replace(sim, steps=round(duration / sim.control_dt))
    plant, policy = build(task, sim, cfg)
    positions = run(plant, policy, sim).states[:, :3]
    markers = plant.mocap(sim.dt * np.arange(len(positions)))
    target, obstacles = markers[:, 0], markers[:, 1:]
    radius = task["obstacles"]["radius"]

    def clearance(path):
        return np.linalg.norm(path[:, None] - obstacles, axis=-1).min(axis=1) - radius

    # The unmodified reference crosses the spheres. The drone must get close,
    # avoid all of them and recover tracking between passes.
    crossings = clearance(target) < 0
    assert np.count_nonzero(np.diff(crossings.astype(int)) == 1) == 4
    gap = clearance(positions)
    assert gap.min() > 0.10
    assert gap[crossings].max() < 0.16
    errors = np.linalg.norm(positions - target, axis=1)
    assert errors[clearance(target) > 0.35].max() < 0.04
