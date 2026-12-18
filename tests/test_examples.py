from dataclasses import replace

import jax
import jax.numpy as jnp
import mujoco as mj
import mujoco_menagerie as mm
import numpy as np
import pytest
from sbmpc import ControllerConfig, QuadraticCost, QuadraticObjective

from mppi import franka, locomotion, quadrotor, quadrotor_obstacles, unicycle
from mppi.__main__ import CONFIGS, build, load
from mppi.warp_rollout import WarpRollout
from simulation.plant import MODELS, MujocoPlant
from simulation.runner import Command, SimulationConfig, run


@pytest.mark.parametrize("name", sorted(p.stem for p in CONFIGS.glob("*.toml")))
def test_config(name, monkeypatch):
    config = load(name)
    cfg = ControllerConfig.from_mapping(config["controller"])
    task = config["task"]
    sim = replace(SimulationConfig(**config["simulation"]), steps=2)
    cfg = replace(
        cfg,
        num_samples=8,
        num_elites=2 if cfg.solver == "cem" else None,
        horizon=max(5, cfg.num_control_points or 0),
    )
    plant, policy = build(task, sim, cfg)
    assert isinstance(plant, MujocoPlant)
    assert isinstance(plant.model, mj.MjModel)
    assert isinstance(plant.data, mj.MjData)
    native_step = mj.mj_step
    calls = []

    def step(model, data):
        assert model is plant.model
        calls.append(data)
        native_step(model, data)

    monkeypatch.setattr(mj, "mj_step", step)
    result = run(plant, policy, sim)
    assert calls == [plant.data] * (sim.steps * sim.substeps)
    assert len(result.states) == sim.steps * sim.substeps + 1
    assert np.isfinite(result.states).all()
    assert np.all(result.controls >= plant.bounds[0]) and np.all(
        result.controls <= plant.bounds[1]
    )
    assert plant.data.time == pytest.approx(sim.control_dt * sim.steps)

    # Nominal feedback must use an independent data buffer and identical physics.
    plant.reset_nominal()
    plant.advance_nominal(result.controls[-1])
    assert calls[-1] is plant.nominal
    plant.step(result.controls[-1], plant.data.time + sim.dt)
    np.testing.assert_allclose(plant.data.qpos, plant.nominal.qpos)
    np.testing.assert_allclose(plant.data.qvel, plant.nominal.qvel)


@pytest.mark.parametrize("name", ["half_cheetah_vel", "half_cheetah_pos"])
def test_prediction_settings_leave_native_physics_unchanged(name, monkeypatch):
    spec = load(name)
    task = spec["task"]
    task.pop("kind")
    sim = SimulationConfig(**spec["simulation"])
    cfg = ControllerConfig.from_mapping(spec["controller"])
    native = mj.MjModel.from_xml_path(str(MODELS / task["scene"]))
    task["prediction"] = {"substeps": 3, "iterations": 5, "ls_iterations": 7}
    monkeypatch.setattr(
        locomotion, "WarpRollout", lambda model, cost, n, steps, gains: (model, steps)
    )
    plant, (prediction, steps), _ = locomotion.build(sim, cfg, **task)
    assert plant.model.opt == native.opt
    assert plant.data.time == 0
    assert sim.dt == sim.control_dt == 0.01
    assert sim.velocity_noise == 0.0
    assert plant.model.body_mass.sum() == pytest.approx(14.0)
    assert plant.model.actuator("fthigh").gear[0] == 90
    # A second reset with the same seed must reproduce the settled state.
    again, _, _ = locomotion.build(sim, cfg, **task)
    np.testing.assert_array_equal(plant.state(), again.state())
    assert plant.data.qpos[1] < 0.0
    assert prediction is not plant.model
    assert steps == 3
    assert prediction.opt.timestep * steps == pytest.approx(sim.control_dt)
    assert (prediction.opt.iterations, prediction.opt.ls_iterations) == (5, 7)
    with pytest.raises(ValueError, match="simulation.dt"):
        locomotion.build(replace(sim, dt=sim.dt * 2), cfg, **task)


def test_half_cheetah_tracks_velocity_upright():
    """Run the actual preset long enough to catch the previous forward fall."""
    spec = load("half_cheetah_vel")
    sim = replace(SimulationConfig(**spec["simulation"]), steps=600)
    cfg = ControllerConfig.from_mapping(spec["controller"])
    plant, policy = build(spec["task"], sim, cfg)
    result = run(plant, policy, sim)
    # Allow half a second to accelerate after the dm_control reset.
    settled = result.states[round(0.5 / sim.dt) :]
    speed_error = settled[:, plant.model.nq] - spec["task"]["target"][0]
    assert np.sqrt(np.mean(speed_error**2)) < 0.12
    assert np.max(np.abs(result.states[:, 2])) < 0.3

    # Speed alone can reward sliding on the head. Check the actual contact pairs.
    model = plant.model
    data = mj.MjData(model)
    floor = model.geom("ground").id
    head = model.geom("head").id
    feet = {model.geom(name).id for name in ("bfoot", "ffoot")}
    for q in settled[:, : model.nq]:
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        for pair in data.contact.geom:
            if floor in pair:
                assert head not in pair
                feet.difference_update(pair)
    assert not feet, "Both feet should make contact during the run"


def test_crazyflie_rotors_preserve_native_body_and_hover():
    spec = load("quadrotor")
    sim = SimulationConfig(**spec["simulation"])
    plant, _ = build(
        spec["task"], sim, ControllerConfig.from_mapping(spec["controller"])
    )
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
    spec = load("quadrotor")
    spec["task"].pop("kind")
    sim = SimulationConfig(**spec["simulation"])
    plant, rollout, _ = quadrotor.build(
        sim, ControllerConfig.from_mapping(spec["controller"]), **spec["task"]
    )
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
    spec = load("quadrotor")
    sim = replace(SimulationConfig(**spec["simulation"]), steps=500)
    cfg = ControllerConfig.from_mapping(spec["controller"])
    assert cfg.horizon == 25
    plant, policy = build(spec["task"], sim, cfg)
    result = run(plant, policy, sim)
    pos = result.states[int(5 / sim.dt) :, :3]
    errors = np.linalg.norm(pos - spec["task"]["target"], axis=1)
    assert np.sqrt(np.mean(errors**2)) < 0.01


def test_feedback_corrects_perturbations_at_physics_rate():
    config = load("quadrotor")
    sim = SimulationConfig(0.002, 1, substeps=4, velocity_noise=0.002)
    plant, _ = build(
        config["task"], sim, ControllerConfig.from_mapping(config["controller"])
    )
    u = np.array([0.26487, 0.0, 0.0, 0.0])
    k = np.zeros((4, 13))
    k[0, 9] = -1
    result = run(plant, lambda x, i: Command(u, k), sim)
    np.testing.assert_allclose(
        result.controls[:, 0], u[0] - result.states[:-1, 9], atol=1e-9
    )


def test_obstacles_share_reference_clock():
    spec = load("quadrotor_obstacles")
    spec["task"].pop("kind")
    sim = SimulationConfig(**spec["simulation"])
    plant, rollout, ref = quadrotor_obstacles.build(
        sim, ControllerConfig.from_mapping(spec["controller"]), **spec["task"]
    )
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
    weights = load("quadrotor_obstacles")["task"]["weights"]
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
    spec = load("quadrotor_obstacles")
    task = spec["task"]
    sim = SimulationConfig(**spec["simulation"])
    circle = task["circle"]
    duration = circle["period"] + 0.5 * circle["ramp_time"]
    sim = replace(sim, steps=round(duration / sim.control_dt))
    cfg = ControllerConfig.from_mapping(spec["controller"])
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


def test_unicycle_discrete_turn():
    # Unit speed and unit yaw rate trace a quarter circle in pi/2 seconds.
    predicted = unicycle.step(jnp.zeros(3), jnp.ones(2), np.pi / 2)
    np.testing.assert_allclose(predicted, [1.0, 1.0, np.pi / 2], atol=1e-6)


def test_unicycle_velocity_servos():
    spec = load("unicycle")
    spec["task"]["initial"] = [0.0, 0.0, np.pi / 2]
    sim = SimulationConfig(**spec["simulation"])
    plant, _ = build(
        spec["task"], sim, ControllerConfig.from_mapping(spec["controller"])
    )
    command = np.array([0.5, 0.0])
    plant.step(command, sim.dt)
    assert 0 < plant.data.qvel[1] < 0.5
    for i in range(1, 100):
        plant.step(command, (i + 1) * sim.dt)
    np.testing.assert_allclose(plant.data.qvel, [0, 0.5, 0], atol=1e-6)
    np.testing.assert_allclose(plant.state(), [0, 0.1, np.pi / 2], atol=0.003)


def test_panda_prediction_preserves_native_physics(monkeypatch):
    spec = load("franka")
    task = spec["task"]
    task.pop("kind")
    sim = SimulationConfig(**spec["simulation"])
    cfg = ControllerConfig.from_mapping(spec["controller"])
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
    sim = SimulationConfig(**load("franka")["simulation"])
    with pytest.raises(ValueError, match=option):
        franka._prediction_model(mj.MjSpec(), sim, **{option: value})


def test_panda_position_rollouts_match_native_dynamics():
    spec = load("franka")
    task = spec["task"]
    task.pop("kind")
    sim = SimulationConfig(**spec["simulation"])
    # Compare the two engines with the native timestep and joint armatures.
    task["prediction"] = {"substeps": sim.substeps}
    task["command_tau"] = 0.0
    cfg = replace(ControllerConfig.from_mapping(spec["controller"]), num_samples=2)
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
    spec = load("franka")
    sim = replace(SimulationConfig(**spec["simulation"]), steps=200)
    cfg = replace(ControllerConfig.from_mapping(spec["controller"]), seed=seed)
    plant, policy = build(spec["task"], sim, cfg)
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
        errors.append(data.body("attachment").xpos - spec["task"]["target"])
    assert np.sqrt(np.mean(np.sum(np.square(errors), axis=1))) < 0.015


def test_warp_independent_costs_and_adjoints():
    m = mj.MjModel.from_xml_string("""<mujoco><option timestep=".02" gravity="0 0 0"/>
    <worldbody><body><joint name="x" type="slide"/><geom size=".1" mass="2" contype="0" conaffinity="0"/></body></worldbody>
    <actuator><motor joint="x"/></actuator></mujoco>""")

    objective = QuadraticObjective(
        running=[QuadraticCost(lambda x, u, r: x), QuadraticCost(lambda x, u, r: u)],
        terminal=QuadraticCost(lambda x, r: x, 5.0),
    )
    w = WarpRollout(m, objective, 3, 3, True)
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
