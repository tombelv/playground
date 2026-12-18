from threading import Event, current_thread

import numpy as np
import pytest

from simulation.runner import Command, SimulationConfig, run


class Integrator:
    """Intentionally expose a mutable state buffer to check snapshot isolation."""

    bounds = (-100, 100)

    def __init__(self):
        self.x = np.zeros(1)

    def state(self):
        return self.x

    def step(self, u, t):
        self.x += u


def test_sync_waits_at_every_boundary():
    result = run(
        Integrator(),
        lambda x, i: Command(np.array([i + 1.0])),
        SimulationConfig(0.001, 3, substeps=2),
    )
    np.testing.assert_array_equal(result.solve_ticks, [0, 1, 2])
    np.testing.assert_array_equal(result.command_ticks, [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(result.states[:, 0], [0, 1, 2, 4, 6, 9, 12])


def test_async_busy_controller_skips_ticks_and_keeps_last_action():
    # The worker can't return until physics has advanced through the entire run.
    # A blocking controller or a queue of stale requests would fail this test.
    finished = Event()
    started = Event()
    owner = current_thread()
    calls = []
    buffer = np.ones(1)

    def policy(x, i):
        assert current_thread() is not owner
        calls.append(i)
        if i == 1:
            buffer[:] = 20
            started.set()
            assert finished.wait(3)
            np.testing.assert_array_equal(x, [2.0])
        return Command(buffer)

    class Plant(Integrator):
        def step(self, u, t):
            assert current_thread() is owner
            if t >= 0.003:
                assert started.wait(3)
            super().step(u, t)
            if t >= 0.008:
                finished.set()

    result = run(Plant(), policy, SimulationConfig(0.001, 4, substeps=2, mode="async"))
    assert calls == [0, 1]
    np.testing.assert_array_equal(result.solve_ticks, calls)
    np.testing.assert_array_equal(result.command_ticks, 0)
    np.testing.assert_array_equal(result.states[:, 0], np.arange(9))
    assert len(result.solve_ms) == 2


def test_async_picks_up_gains_with_action_mid_period():
    # Coordinate with the worker instead of assuming a particular solve latency.
    from concurrent.futures import ThreadPoolExecutor

    from simulation.runner import _Controller

    def policy(x, i):
        return Command(np.array([i]), np.array([[i]]))

    with ThreadPoolExecutor(max_workers=1) as worker:
        controller = _Controller(policy, worker)
        x = np.zeros(1)
        assert controller.poll(x, 0, 0).action[0] == 0
        assert controller.poll(x, 1, 0) is None
        controller.pending.result(timeout=3)
        fresh = controller.poll(x, 1, 1)
        assert fresh.action[0] == fresh.gains[0, 0] == 1
        assert controller.poll(x, 1, 2) is None
        assert controller.active_tick == 1


def test_worker_errors_are_raised_even_on_shutdown():
    def policy(state, i):
        if i:
            raise RuntimeError("solve failed")
        return Command(np.zeros(1))

    with pytest.raises(RuntimeError, match="solve failed"):
        run(Integrator(), policy, SimulationConfig(0.001, 2, mode="async"))


def test_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        SimulationConfig(0.01, 2, mode="typo")


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_open_ended_run_stops_mid_period(mode):
    plant = Integrator()
    result = run(
        plant,
        lambda x, i: Command(np.ones(1)),
        SimulationConfig(0.001, substeps=3, mode=mode),
        should_stop=lambda: plant.x[0] >= 5,
    )
    np.testing.assert_array_equal(result.states[:, 0], np.arange(6))
    assert len(result.command_ticks) == len(result.controls) == 5
    assert len(result.solve_ticks) == len(result.solve_ms) == 2


def test_live_summary_retains_bounded_history():
    plant = Integrator()
    summary = run(
        plant,
        lambda x, i: Command(np.ones(1)),
        SimulationConfig(0.001),
        should_stop=lambda: plant.x[0] >= 4096,
        record=False,
    )
    assert summary.solves == summary.physics_steps == 4096
    assert len(summary.solve_ms) == 1024
    np.testing.assert_array_equal(summary.final_state, [4096])


@pytest.mark.parametrize("steps", [0, -1, 0.5, True])
def test_bad_limit(steps):
    with pytest.raises(ValueError, match="steps"):
        SimulationConfig(0.01, steps=steps)
