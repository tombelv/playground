import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from sbmpc import BaseObjective, JaxRollout

from simulation.plant import UnicyclePlant, scene_path


@jax.jit
def step(x: jax.Array, u: jax.Array, dt: float) -> jax.Array:
    """Exact discrete transition for a constant body speed and turn rate."""
    half_turn = 0.5 * dt * u[1]
    heading = x[2] + half_turn
    distance = dt * u[0] * jnp.sinc(half_turn / jnp.pi)
    return x + jnp.array(
        [distance * jnp.cos(heading), distance * jnp.sin(heading), 2 * half_turn]
    )


class Objective(BaseObjective):
    def __init__(self, effort, terminal):
        self.effort = effort
        self.terminal = terminal

    def running_cost(self, x, u, r):
        return jnp.linalg.norm(x[:2] - r[:2]) + self.effort * jnp.linalg.norm(u)

    def final_cost(self, x, r):
        return self.terminal * jnp.linalg.norm(x - r)


def build(sim, controller, *, initial, target, limits, weights, scene="unicycle.xml"):
    model = mj.MjModel.from_xml_path(str(scene_path(scene)))
    goal = model.body("goal")
    goal.pos[:2] = target[:2]
    goal.quat[:] = [np.cos(target[2] / 2), 0.0, 0.0, np.sin(target[2] / 2)]
    plant = UnicyclePlant(model, limits)
    plant.data.qpos[:] = initial
    mj.mj_forward(model, plant.data)
    return (
        plant,
        JaxRollout(step, Objective(**weights), sim.control_dt),
        lambda i: target,
    )
