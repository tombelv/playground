from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from mppi import locomotion
from mppi.experiment import build, load
from simulation.plant import MODELS
from simulation.runner import run


@pytest.mark.parametrize("name", ["half_cheetah_vel", "half_cheetah_pos"])
def test_prediction_settings_leave_native_physics_unchanged(name, monkeypatch):
    task, sim, cfg = load(name)
    task.pop("kind")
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
    task, sim, cfg = load("half_cheetah_vel")
    sim = replace(sim, steps=600)
    plant, policy = build(task, sim, cfg)
    result = run(plant, policy, sim)
    # Allow half a second to accelerate after the dm_control reset.
    settled = result.states[round(0.5 / sim.dt) :]
    speed_error = settled[:, plant.model.nq] - task["target"][0]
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
