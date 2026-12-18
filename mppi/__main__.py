"""Run a named TOML configuration or a user-supplied file."""

import argparse
import os
import select
import signal
import sys
import termios
import tty
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from simulation.crazyflie import CrazyfliePlant
from simulation.runner import Trajectory, run

from .experiment import CONFIGS, build, load


@contextmanager
def terminal_stop():
    """Read Esc without Enter while preserving the terminal's Ctrl+C handling."""
    interrupted = False
    fd = sys.stdin.fileno() if sys.stdin is not None and sys.stdin.isatty() else None
    pending_escape = False
    next_poll = 0.0

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    def should_stop():
        nonlocal next_poll, pending_escape
        if interrupted:
            return True
        if fd is not None and (now := monotonic()) >= next_poll:
            next_poll = now + 0.025
            # Arrow keys also start with Esc. Allow a split sequence to finish.
            if select.select([fd], [], [], 0)[0]:
                pending_escape = os.read(fd, 256).endswith(b"\x1b")
            elif pending_escape:
                return True
        return False

    with ExitStack() as cleanup:
        previous = signal.signal(signal.SIGINT, interrupt)
        cleanup.callback(signal.signal, signal.SIGINT, previous)
        if fd is not None:
            settings = tty.setcbreak(fd, termios.TCSANOW)
            cleanup.callback(termios.tcsetattr, fd, termios.TCSAFLUSH, settings)
        keys = "Esc or Ctrl+C" if fd is not None else "Ctrl+C"
        print(f"Press {keys} in this terminal to stop.", flush=True)
        yield should_stop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", help=", ".join(sorted(p.stem for p in CONFIGS.glob("*.toml")))
    )
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, help="Stop after N control periods")
    duration.add_argument(
        "--forever", action="store_true", help="Ignore the TOML step limit"
    )
    parser.add_argument(
        "--mode",
        choices=["sync", "async"],
        help="Wait for each solve or run physics concurrently",
    )
    parser.add_argument("--viewer", choices=["native", "web", "none"])
    parser.add_argument(
        "--plot-seconds",
        type=float,
        help="Show this many seconds of live plots (0 disables)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.plot_seconds is not None and (
        not np.isfinite(args.plot_seconds) or args.plot_seconds < 0
    ):
        parser.error("--plot-seconds must be finite and nonnegative")
    return args


def main() -> None:
    args = parse_args()
    task, sim, cfg = load(args.config)
    if args.steps is not None or args.forever:
        sim = replace(sim, steps=args.steps)
    if args.mode:
        sim = replace(sim, mode=args.mode)
    if args.viewer:
        sim = replace(sim, viewer=args.viewer)
    if args.plot_seconds is not None:
        sim = replace(sim, plot_seconds=args.plot_seconds)
    plant, policy = build(task, sim, cfg)
    with terminal_stop() as should_stop:
        result = run(
            plant,
            policy,
            sim,
            should_stop=should_stop,
            record=args.output is not None or sim.steps is not None,
        )
    if isinstance(result, Trajectory) and args.output:
        arrays = result._asdict()
        if isinstance(plant, CrazyfliePlant):
            arrays["rotor_thrusts"] = plant.rotor_thrusts(
                result.controls.reshape(-1, 4)
            )
        np.savez(
            args.output,
            **arrays,
            dt=sim.dt,
            substeps=sim.substeps,
            mode=sim.mode,
        )
        print(f"Saved trajectory to {args.output}")
    summary = result.summary() if isinstance(result, Trajectory) else result
    if summary.solves > 1:
        if summary.solves > len(summary.solve_ms):
            times = summary.solve_ms
            window = f"last {len(times)}"
        else:
            times = summary.solve_ms[1:]
            window = "excluding first"
        print(f"Median solve ({window}) {np.median(times):.3f} ms")
    print(
        f"{sim.mode}, {summary.solves} solves, {summary.physics_steps} physics steps, final state {summary.final_state.round(4)}"
    )


if __name__ == "__main__":
    main()
