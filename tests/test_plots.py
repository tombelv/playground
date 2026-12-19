from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from mppi.experiment import build, load
from simulation import runner
from simulation.plant import MODELS, MujocoPlant
from simulation.plots import PlotHistory, native_figures
from simulation.viewer import open_viewer


def example(name):
    task, sim, cfg = load(name)
    plant, _ = build(task, sim, cfg)
    return plant


@pytest.mark.parametrize("name", ["quadrotor", "quadrotor_obstacles"])
def test_drone_plots_four_applied_rotor_thrusts_together(name):
    plant = example(name)
    history = PlotHistory(plant, 5, 0.002)
    u = np.array([0.55, 6.0, -2.0, 1.0])
    plant.step(u, 0.002)
    history.sample(plant.data, u, 0.8)
    history.publish()
    traces = {c.title: c.values(history.frame)[:, 0] for c in history.charts}
    np.testing.assert_allclose(traces["Position (m)"], plant.data.qpos[:3])
    assert "Thrust command (N)" not in traces
    assert "Moments (mN m)" not in traces
    np.testing.assert_allclose(traces["Rotor thrust (N)"], plant.data.ctrl)
    np.testing.assert_allclose(traces["Solve time (ms)"], [0.8])
    figures = native_figures(mj.MjrRect(0, 0, 900, 600), history)
    assert [fig.title for _, fig in figures] == ["Position (m)", "Rotor thrust (N)"]
    _, rotors = figures[1]
    assert rotors.range[1] == pytest.approx([0, plant.max_thrust])
    assert rotors.linename[:4].tolist() == [b"M1", b"M2", b"M3", b"M4"]
    np.testing.assert_allclose(rotors.linedata[:4, 1], plant.data.ctrl)


def test_position_minimum_span_and_native_command_ranges():
    plant = example("unicycle")
    plant.bounds = (np.array([-1, -2]), np.array([1, 3]))
    history = PlotHistory(plant, 5, 0.002)
    plant.data.qpos[:2] = [-0.01, 0.01]
    history.sample(plant.data, [0, 0], 1)
    history.publish()
    figures = native_figures(mj.MjrRect(0, 0, 900, 600), history)
    limits = {fig.title: fig.range[1] for _, fig in figures}
    assert limits["Position (m)"] == pytest.approx([-0.05, 0.05])
    assert limits["Speed command (m/s)"] == pytest.approx([-1, 1])
    assert limits["Turn command (rad/s)"] == pytest.approx([-2, 3])

    plant.data.qpos[:2] = [-2, 1]
    history.sample(plant.data, [0, 0], 1)
    history.publish()
    assert history.charts[0].limits(history.frame) == pytest.approx((-2.3, 1.3))


def test_unbounded_input_uses_configured_and_observed_deviation():
    task, sim, cfg = load("unicycle")
    cfg = replace(cfg, std_dev=[0.1, 0.25])
    plant, _ = build({**task, "limits": [0, np.inf]}, sim, cfg)
    history = PlotHistory(plant, 5, sim.dt)
    charts = {c.title: c for c in history.charts}
    turn = charts["Turn command (rad/s)"]
    history.sample(plant.data, [0, 2], 1)
    history.publish()
    lo, hi = charts["Speed command (m/s)"].limits(history.frame)
    assert lo < 0 < hi
    radius = 3 * cfg.std_dev[1]
    assert turn.limits(history.frame) == pytest.approx((2 - radius, 2 + radius))

    history.sample(plant.data, [0, 4], 1)
    history.publish()
    assert turn.limits(history.frame) == pytest.approx((0, 6))

    for _ in range(20):
        history.sample(plant.data, [0, 2], 1)
    history.publish()
    assert turn.limits(history.frame)[1] >= 4  # Keep the peak beyond 3 sigma.


def test_generic_plot_combines_limited_and_unlimited_inputs():
    model = mj.MjModel.from_xml_string("""
        <mujoco>
          <worldbody><body><joint name="x" type="slide"/><geom size=".1"/></body></worldbody>
          <actuator>
            <motor joint="x" ctrlrange="-5 1"/>
            <motor joint="x"/>
          </actuator>
        </mujoco>
    """)
    plant = MujocoPlant(model, key=None)
    history = PlotHistory(plant, 5, model.opt.timestep)
    for value in (1, 3):
        history.sample(plant.data, [0, value], 1)
    history.publish()
    limits = {c.title: c.limits(history.frame) for c in history.charts}
    assert limits["Control"] == pytest.approx((-5, 5))
    assert limits["Position"] == pytest.approx((-0.05, 0.05))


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
    figures = native_figures(mj.MjrRect(910, 20, 270, 661), history)
    assert figures
    assert sum(box.height for box, _ in figures) == 661
    for box, fig in figures:
        assert (box.left, box.width) == (910, 270)
        assert 20 <= box.bottom < box.bottom + box.height <= 681
        assert fig.figurergba[3] == fig.panergba[3] == 1
        assert fig.linepnt[0] == history.frame.shape[1]
        assert fig.range[1, 0] < fig.range[1, 1]


def test_native_plots_stay_outside_scene_on_resize_and_panel_toggle(monkeypatch):
    import glfw
    import mujoco.viewer

    plant = example("quadrotor")
    history = PlotHistory(plant, 5, 0.002)
    history.sample(plant.data, plant.hover, 1)
    history.publish()
    frames = []
    native = SimpleNamespace(
        viewport=mj.MjrRect(270, 0, 660, 700),
        cam=mj.MjvCamera(),
        lock=nullcontext,
        set_figures=frames.append,
        clear_figures=lambda: frames.append([]),
        sync=lambda: None,
        close=lambda: None,
    )

    def launch(model, data, *, key_callback, show_right_ui=True):
        assert show_right_ui
        native.on_key = key_callback
        return native

    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch)
    with open_viewer("native", plant, plots=history) as viewer:
        np.testing.assert_allclose(native.cam.lookat, [0.25, 0.25, 0.5])
        for left, width, expected in [(270, 660, 270), (0, 930, 270), (320, 800, 320)]:
            native.viewport = mj.MjrRect(left, 0, width, 700)
            viewer.sync()
            assert len(frames[-1]) == 2
            for box, _ in frames[-1]:
                assert box.left == left + width
                assert box.width == expected
        native.on_key(glfw.KEY_F8)
        viewer.sync()
        assert frames[-1] == []
        native.on_key(glfw.KEY_F8)
        viewer.sync()
        assert len(frames[-1]) == 2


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
