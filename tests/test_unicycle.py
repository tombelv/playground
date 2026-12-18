import jax.numpy as jnp
import numpy as np

from mppi import unicycle
from mppi.experiment import build, load


def test_unicycle_discrete_turn():
    # Unit speed and unit yaw rate trace a quarter circle in pi/2 seconds.
    predicted = unicycle.step(jnp.zeros(3), jnp.ones(2), np.pi / 2)
    np.testing.assert_allclose(predicted, [1.0, 1.0, np.pi / 2], atol=1e-6)


def test_unicycle_velocity_servos():
    task, sim, cfg = load("unicycle")
    task["initial"] = [0.0, 0.0, np.pi / 2]
    plant, _ = build(task, sim, cfg)
    command = np.array([0.5, 0.0])
    plant.step(command, sim.dt)
    assert 0 < plant.data.qvel[1] < 0.5
    for i in range(1, 100):
        plant.step(command, (i + 1) * sim.dt)
    np.testing.assert_allclose(plant.data.qvel, [0, 0.5, 0], atol=1e-6)
    np.testing.assert_allclose(plant.state(), [0, 0.1, np.pi / 2], atol=0.003)
