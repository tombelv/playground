"""Fixed-rate control with optional corrections at every physics tick."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import count
from time import perf_counter, sleep
from typing import NamedTuple

import numpy as np

from .plant import MujocoPlant
from .plots import PlotHistory
from .viewer import open_viewer


@dataclass(frozen=True)
class SimulationConfig:
    dt: float
    steps: int | None = None
    substeps: int = 1
    viewer: str = "none"
    fps: float = 30
    velocity_noise: float = 0.0
    noise_seed: int = 0
    mode: str = "sync"
    plot_seconds: float = 5.0

    def __post_init__(self):
        if not np.isfinite(self.plot_seconds) or self.plot_seconds < 0:
            raise ValueError("plot_seconds must be finite and nonnegative")
        if (
            not np.isfinite([self.dt, self.fps, self.velocity_noise]).all()
            or self.dt <= 0
            or self.fps <= 0
            or self.velocity_noise < 0
        ):
            raise ValueError("Invalid timestep, viewer rate or noise")
        if type(self.substeps) is not int or self.substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if self.steps is not None and (type(self.steps) is not int or self.steps < 1):
            raise ValueError("steps must be a positive integer or omitted")
        if self.mode not in ("sync", "async"):
            raise ValueError("mode must be sync or async")
        if self.viewer not in ("none", "web", "native"):
            raise ValueError("Unknown viewer")

    @property
    def control_dt(self) -> float:
        return self.dt * self.substeps


def prediction_steps(sim: SimulationConfig, substeps: int | None) -> int:
    """Use the plant rate unless the task sets a different prediction rate."""
    if substeps is None:
        return sim.substeps
    if type(substeps) is not int or substeps < 1:
        raise ValueError("Prediction substeps must be a positive integer")
    return substeps


class Command(NamedTuple):
    action: np.ndarray
    gains: np.ndarray | None = None


Policy = Callable[[np.ndarray, int], Command]


class RunSummary(NamedTuple):
    final_state: np.ndarray
    physics_steps: int
    solves: int
    solve_ms: np.ndarray


class Trajectory(NamedTuple):
    states: np.ndarray
    controls: np.ndarray
    solve_ms: np.ndarray
    solve_ticks: np.ndarray
    command_ticks: np.ndarray

    def summary(self) -> RunSummary:
        return RunSummary(
            self.states[-1], len(self.controls), len(self.solve_ms), self.solve_ms
        )


def _solve(policy: Policy, state: np.ndarray, tick: int) -> tuple[Command, float]:
    start = perf_counter()
    command = policy(state, tick)
    # A policy may reuse its output buffers on the next call.
    snapshot = Command(
        np.array(command.action, copy=True),
        None if command.gains is None else np.array(command.gains, copy=True),
    )
    return snapshot, 1000 * (perf_counter() - start)


class _Controller:
    """One outstanding solve at most, with state and command ownership by copy."""

    def __init__(self, policy, worker, record=True):
        self.policy = policy
        self.worker = worker
        self.pending = None
        self.solve_ticks = deque(maxlen=None if record else 1)
        self.solve_ms = deque(maxlen=None if record else 1024)
        self.solves = 0
        self.active_tick = None

    def _accept(self, result):
        command, elapsed = result
        self.solves += 1
        self.solve_ms.append(elapsed)
        self.active_tick = self.solve_ticks[-1]
        return command

    def poll(self, state, tick, offset):
        """Return a new command only when it becomes available."""
        if self.worker is None:
            if offset:
                return None
            self.solve_ticks.append(tick)
            return self._accept(_solve(self.policy, state.copy(), tick))

        ready = None
        if self.pending is not None and self.pending.done():
            ready = self._accept(self.pending.result())
            self.pending = None
        if not offset and self.pending is None:
            self.solve_ticks.append(tick)
            self.pending = self.worker.submit(_solve, self.policy, state.copy(), tick)
            if tick == 0:
                # Obtain a valid first action before starting the physics clock.
                ready = self._accept(self.pending.result())
                self.pending = None
        return ready

    def finish(self):
        if self.pending is not None:
            # The worker has joined. Propagate errors even on the last tick.
            self._accept(self.pending.result())


def run(
    plant: MujocoPlant,
    policy: Policy,
    config: SimulationConfig,
    *,
    should_stop: Callable[[], bool] | None = None,
    record: bool = True,
) -> Trajectory | RunSummary:
    """Run until stopped, the viewer exits or the optional step limit is reached.

    Poll should_stop between physics ticks. For long live sessions, record=False
    returns only the final state, total counts and the last 1024 solve times.

    In async mode only the worker touches the policy. The simulation thread owns
    the plant and viewer. Skip busy control ticks instead of queueing stale states.
    """
    state = plant.state().copy()
    states = [state]
    controls = []
    command_ticks = []
    rng = np.random.default_rng(config.noise_seed)
    asynchronous = config.mode == "async"
    pool = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="controller")
        if asynchronous
        else nullcontext()
    )
    next_frame = 0.0
    physics_steps = 0
    steps = count() if config.steps is None else range(config.steps * config.substeps)
    plots = None
    if config.viewer != "none" and config.plot_seconds:
        plots = PlotHistory(plant, config.plot_seconds, config.dt)
    with pool as worker, open_viewer(config.viewer, plant, plots=plots) as viewer:
        controller = _Controller(policy, worker, record)
        for step in steps:
            if (should_stop and should_stop()) or (viewer and not viewer.is_running()):
                break
            tick, offset = divmod(step, config.substeps)
            if offset == 0 and viewer and not asynchronous:
                start = perf_counter()
            fresh = controller.poll(state, tick, offset)
            if step == 0:
                deadline = perf_counter()
            if fresh is not None:
                command = fresh
                feedback = command.gains is not None and (
                    config.substeps > 1 or asynchronous
                )
                if feedback:
                    plant.reset_nominal()
            t = step * config.dt
            u = command.action
            if feedback:
                u = u + command.gains @ (state - plant.nominal_state())
                plant.advance_nominal(command.action)
            applied = np.clip(u, *plant.bounds)
            # A plant may smooth the command and report the actual applied setpoint.
            setpoint = plant.step(applied, t + config.dt)
            if setpoint is not None:
                applied = setpoint
            if config.velocity_noise:
                plant.data.qvel[:] += rng.normal(
                    0, config.velocity_noise, plant.model.nv
                )
            physics_steps = step + 1
            state = plant.state().copy()
            if record:
                command_ticks.append(controller.active_tick)
                controls.append(applied)
                states.append(state)
            if plots and step % plots.stride == 0:
                plots.sample(plant.data, applied, controller.solve_ms[-1])
            if viewer and t >= next_frame:
                if plots:
                    plots.publish()
                viewer.sync()
                next_frame += 1 / config.fps
            if asynchronous:
                # Use absolute deadlines, but don't race through a backlog after a stall.
                now = perf_counter()
                deadline = max(deadline + config.dt, now)
                sleep(deadline - now)
            elif viewer and offset + 1 == config.substeps:
                sleep(max(0, config.control_dt - (perf_counter() - start)))
    controller.finish()
    if not record:
        return RunSummary(
            state, physics_steps, controller.solves, np.asarray(controller.solve_ms)
        )
    return Trajectory(
        np.asarray(states),
        np.asarray(controls),
        np.asarray(controller.solve_ms),
        np.asarray(controller.solve_ticks, dtype=int),
        np.asarray(command_ticks, dtype=int),
    )
