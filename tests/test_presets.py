from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest
from sbmpc import ControllerConfig

from mppi.experiment import CONFIGS, build, load
from simulation.plant import MujocoPlant
from simulation.runner import SimulationConfig, run


@pytest.mark.parametrize("name", sorted(p.stem for p in CONFIGS.glob("*.toml")))
def test_config(name, monkeypatch):
    task, sim, cfg = load(name)
    sim = replace(sim, steps=2)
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


@pytest.mark.parametrize("task", [{}, {"kind": "unknown"}, {"kind": "os.path"}])
def test_bad_task_kind(task):
    with pytest.raises(ValueError, match=r"task\.kind"):
        build(task, SimulationConfig(0.01), ControllerConfig(4, [1.0]))


def test_load_custom_file(tmp_path):
    path = tmp_path / "custom.toml"
    path.write_text("""
[task]
kind = "unicycle"
[simulation]
dt = 0.02
[controller]
horizon = 4
std_dev = [1.0, 0.5]
""")
    task, sim, cfg = load(path)
    assert task == {"kind": "unicycle"}
    assert sim == SimulationConfig(0.02)
    assert cfg == ControllerConfig(4, [1.0, 0.5])
