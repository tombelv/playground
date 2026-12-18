from contextlib import contextmanager
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from mppi.__main__ import ControllerConfig, build, load
from simulation import runner
from simulation.plant import MODELS, MujocoPlant
from simulation.plots import PlotHistory, native_figures


def example(name):
    config = load(name)
    sim = runner.SimulationConfig(**config["simulation"])
    plant, _ = build(
        config["task"], sim, ControllerConfig.from_mapping(config["controller"])
    )
    return plant


def test_plots_distinguish_controller_commands_and_rotor_thrust():
    plant = example("quadrotor")
    history = PlotHistory(plant, 5, 0.002)
    u = np.array([0.55, 6.0, -2.0, 1.0])
    plant.step(u, 0.002)
    history.sample(plant.data, u, 0.8)
    history.publish()
    traces = {c.title: c.values(history.frame)[:, 0] for c in history.charts}
    np.testing.assert_allclose(traces["Position (m)"], plant.data.qpos[:3])
    np.testing.assert_allclose(traces["Thrust command (N)"], u[:1])
    np.testing.assert_allclose(traces["Moments (mN m)"], u[1:])
    np.testing.assert_allclose(traces["Rotor thrust (N)"], plant.data.ctrl)
    np.testing.assert_allclose(traces["Solve time (ms)"], [0.8])


@pytest.mark.parametrize(
    "name", ["quadrotor_obstacles", "unicycle", "franka", "cheetah"]
)
def test_plot_history_and_native_layout(name):
    if name == "cheetah":
        model = mj.MjModel.from_xml_path(str(MODELS / "dm_control/cheetah.xml"))
        plant = MujocoPlant(model, key=None)
    else:
        plant = example(name)
    dt = plant.model.opt.timestep
    history = PlotHistory(plant, 30, dt)
    for i in range(1100):
        plant.data.time = i * history.stride * dt
        history.sample(plant.data, np.zeros_like(plant.bounds[0]), 1)
        if i == 0:
            history.publish()
            first = history.frame
    history.publish()
    assert first.shape[1] == 1 and first[0, 0] == 0
    assert history.frame.shape[1] <= 1000
    assert history.frame[0, -1] - history.frame[0, 0] <= history.seconds
    for chart in history.charts:
        assert len(chart.values(history.frame)) == len(chart.labels)
    figures = native_figures(mj.MjrRect(10, 20, 900, 660), history)
    assert figures
    for box, fig in figures:
        assert box.left + box.width == 910
        assert 20 <= box.bottom < box.bottom + box.height <= 680
        assert fig.linepnt[0] == history.frame.shape[1]
        assert fig.range[1, 0] < fig.range[1, 1]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("window", [0, 1])
def test_viewer_plots_without_recording(monkeypatch, mode, window):
    plant = example("unicycle")
    snapshots = []

    @contextmanager
    def open_viewer(mode, plant, *, plots):
        assert (plots is None) == (window == 0)

        def sync():
            if plots:
                snapshots.append(plots.frame)

        yield SimpleNamespace(is_running=lambda: True, sync=sync)

    monkeypatch.setattr(runner, "open_viewer", open_viewer)
    config = runner.SimulationConfig(
        0.002, steps=3, substeps=10, viewer="web", mode=mode, plot_seconds=window
    )
    runner.run(
        plant, lambda x, i: runner.Command(np.array([0.5, 0.2])), config, record=False
    )
    if window:
        assert len(snapshots) == 2
        assert snapshots[0].shape[1] == 1
        assert snapshots[1].shape[1] > 1
        assert snapshots[1][-1, -1] >= 0
    else:
        assert not snapshots
