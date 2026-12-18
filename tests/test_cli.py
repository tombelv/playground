import os
import signal
import sys
import termios

import numpy as np
import pytest

from mppi import __main__ as cli
from simulation.runner import Command


@pytest.fixture
def terminal(monkeypatch):
    master, slave = os.openpty()
    with (
        os.fdopen(master, "wb", buffering=0) as keyboard,
        os.fdopen(slave, "r") as stdin,
    ):
        monkeypatch.setattr(sys, "stdin", stdin)
        original = termios.tcgetattr(slave)
        yield keyboard
        assert termios.tcgetattr(slave) == original


def test_escape_stops_without_enter(terminal, monkeypatch):
    now = 0.0
    monkeypatch.setattr(cli, "monotonic", lambda: now)
    with cli.terminal_stop() as stop:
        terminal.write(b"stop\nq\n")
        assert not stop()
        # A split arrow sequence should leave the simulation running.
        for chunk in (b"\x1b", b"[A", b"", b"\x1b"):
            now += 0.05
            terminal.write(chunk)
            assert not stop()
        now += 0.05
        assert stop()


def test_terminal_restored_on_error(terminal):
    with pytest.raises(RuntimeError, match="solve failed"), cli.terminal_stop():
        raise RuntimeError("solve failed")


def test_interrupt_saves_partial_run_and_restores_handler(tmp_path, monkeypatch):
    path = tmp_path / "run.npz"
    previous = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(sys, "argv", ["mppi", "quadrotor", "--output", str(path)])
    original_build = cli.build

    def build(task, sim, cfg):
        assert sim.steps is None
        plant, _ = original_build(task, sim, cfg)

        def policy(state, tick):
            signal.raise_signal(signal.SIGINT)
            return Command(np.array([0.26487, 0, 0, 0]))

        return plant, policy

    monkeypatch.setattr(cli, "build", build)
    cli.main()
    assert signal.getsignal(signal.SIGINT) is previous
    with np.load(path) as result:
        assert result["states"].shape == (2, 13)
        assert result["controls"].shape == (1, 4)
        np.testing.assert_allclose(result["rotor_thrusts"], [[0.26487 / 4] * 4])
        np.testing.assert_array_equal(result["solve_ticks"], [0])
        np.testing.assert_array_equal(result["command_ticks"], [0])
