import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
import pytest
from sbmpc import ControllerConfig, QuadraticCost, QuadraticObjective

from mppi.warp_rollout import WarpRollout


@pytest.fixture(scope="module")
def system():
    m = mj.MjModel.from_xml_string("""<mujoco><option timestep=".02" gravity="0 0 0"/>
    <worldbody><body><joint name="x" type="slide"/><geom size=".1" mass="2" contype="0" conaffinity="0"/></body></worldbody>
    <actuator><motor joint="x"/></actuator></mujoco>""")

    objective = QuadraticObjective(
        running=[QuadraticCost(lambda x, u, r: x), QuadraticCost(lambda x, u, r: u)],
        terminal=QuadraticCost(lambda x, r: x, 5.0),
    )
    w = WarpRollout(m, objective, 3, 3, True)
    return m, w


def test_warp_rejects_mismatched_buffers(system):
    _, w = system
    x, u, r = jnp.zeros(2), jnp.zeros((3, 4, 1)), jnp.zeros((5, 1))
    with pytest.raises(ValueError, match="state"):
        w.evaluate(x[:1], u, r, gradients=False)
    with pytest.raises(ValueError, match="controls"):
        w.evaluate(x, u[:2], r, gradients=False)
    with pytest.raises(ValueError, match="controls"):
        w.evaluate(x, u[:, :, :0], r, gradients=False)
    with pytest.raises(ValueError, match="reference"):
        w.evaluate(x, u, r[:-1], gradients=False)


def test_warp_independent_costs_and_adjoints(system):
    m, w = system
    u = jnp.arange(12, dtype=jnp.float32).reshape(3, 4, 1) / 5
    f = jax.jit(lambda x: w.evaluate(x, u, jnp.zeros((5, 1)), gradients=True))
    x = jnp.array([0.2, -0.5])
    cost, grad = f(x)
    expected = []
    for plan in np.asarray(u):
        d = mj.MjData(m)
        d.qpos[0], d.qvel[0] = x
        c = 0
        for action in plan:
            c += d.qpos @ d.qpos + d.qvel @ d.qvel + action @ action
            d.ctrl[:] = action
            mj.mj_step(m, d, nstep=3)
        expected.append(0.06 * (c + 5 * (d.qpos @ d.qpos + d.qvel @ d.qvel)))
    np.testing.assert_allclose(cost, expected, rtol=1e-5)
    for i in range(2):
        delta = jnp.eye(2)[i] * 0.001
        fd = (f(x + delta)[0] - f(x - delta)[0]) / 0.002
        np.testing.assert_allclose(grad[:, i], fd, atol=1e-4, rtol=0.001)
    np.testing.assert_array_equal(cost, f(x)[0])

    # Keep proposals fixed when checking the analytic MPPI contraction.
    from sbmpc import MPCController

    controller = MPCController(
        ControllerConfig(4, [1.0], num_samples=3, use_gains=True), w
    )

    def solve(state):
        controller.reset()
        return controller.solve(state, [0.0])

    gain = solve(x).gains
    for i in range(2):
        delta = jnp.eye(2)[i] * 0.001
        fd = (solve(x + delta).controls[0] - solve(x - delta).controls[0]) / 0.002
        np.testing.assert_allclose(gain[:, i], fd, atol=1e-4, rtol=0.003)
