import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from sbmpc import BaseObjective, JaxRollout

from simulation.plant import UnicyclePlant, scene_path


@jax.jit
def step(x: jax.Array, u: jax.Array, dt: float) -> jax.Array:
    """Exact discrete transition for a constant body speed and turn rate."""
    # Integrate the commanded body twist over one control period. The MuJoCo
    # plant resolves forward speed into world-frame servo targets at each tick.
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

    # Both costs use unsquared norms. Yaw enters only at the terminal
    # state. The difference is unwrapped, so yaw targets 0 and 2π differ.
    def running_cost(
        self, state: jax.Array, inputs: jax.Array, reference: jax.Array
    ) -> jax.Array:
        return jnp.linalg.norm(
            state[:2] - reference[:2]
        ) + self.effort * jnp.linalg.norm(inputs)

    def final_cost(self, state: jax.Array, reference: jax.Array) -> jax.Array:
        return self.terminal * jnp.linalg.norm(state - reference)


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
