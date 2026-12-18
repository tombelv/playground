"""Bounded plot history shared by Studio and the classic passive viewer."""

from collections import deque
from math import ceil
from typing import NamedTuple

import mujoco as mj
import numpy as np

from .crazyflie import CrazyfliePlant
from .plant import PandaPlant, UnicyclePlant


class Chart(NamedTuple):
    title: str
    labels: tuple[str, ...]
    start: int
    expanded: bool = True

    def values(self, frame):
        return frame[self.start : self.start + len(self.labels)]

    def limits(self, frame):
        values = self.values(frame)
        lo, hi = values.min(), values.max()
        pad = max(0.001, (hi - lo) * 0.1)
        return lo - pad, hi + pad


def charts(plant):
    """Column offsets in [time, qpos, qvel, command, ctrl, solve_ms]."""
    m = plant.model
    q = 1
    v = q + m.nq
    u = v + m.nv
    ctrl = u + len(plant.bounds[0])
    xyz = ("X", "Y", "Z")
    if isinstance(plant, CrazyfliePlant):
        yield Chart("Position (m)", xyz, q)
        yield Chart("Thrust command (N)", ("Thrust",), u)
        yield Chart("Moments (mN m)", ("Roll", "Pitch", "Yaw"), u + 1)
        yield Chart("Velocity (m/s)", xyz, v, False)
        yield Chart("Angular velocity (rad/s)", xyz, v + 3, False)
        yield Chart("Rotor thrust (N)", ("M1", "M2", "M3", "M4"), ctrl, False)
    elif isinstance(plant, UnicyclePlant):
        yield Chart("Position (m)", ("X", "Y"), q)
        yield Chart("Speed command (m/s)", ("Speed",), u)
        yield Chart("Turn command (rad/s)", ("Turn",), u + 1)
        yield Chart("Heading (rad)", ("Yaw",), q + 2, False)
        yield Chart("Velocity (m/s)", ("X", "Y"), v, False)
    elif isinstance(plant, PandaPlant):
        joints = tuple(f"J{i + 1}" for i in range(m.nq))
        yield Chart("Joint position (rad)", joints, q)
        yield Chart("Position command (rad)", joints, u)
        yield Chart("Joint velocity (rad/s)", joints, v)
    elif m.nq == 9 and m.nu == 6 and m.joint(0).name == "rootx":
        # HalfCheetah has two sliding root joints followed by the pitch hinge.
        yield Chart("Root position (m)", ("X", "Z"), q)
        yield Chart("Root velocity (m/s)", ("X", "Z"), v)
        for leg, offset in (("Back", 0), ("Front", 3)):
            yield Chart(f"{leg} leg control", ("Thigh", "Shin", "Foot"), u + offset)
        yield Chart("Pitch (rad)", ("Pitch",), q + 2, False)
    else:
        for title, prefix, start, count in (
            ("Position", "q", q, m.nq),
            ("Control", "u", u, ctrl - u),
            ("Velocity", "v", v, m.nv),
        ):
            if count:
                labels = tuple(f"{prefix}{i}" for i in range(min(count, 8)))
                yield Chart(title, labels, start)
    yield Chart("Solve time (ms)", ("MPC",), ctrl + m.nu, False)


class PlotHistory:
    """Only the simulation thread writes samples. Publish a fresh array per frame."""

    def __init__(self, plant, seconds, dt):
        self.seconds = seconds
        self.charts = tuple(charts(plant))
        # Sample at up to 100 Hz and fit within MuJoCo's 1000-point figure limit.
        self.stride = max(1, ceil(0.01 / dt), ceil(seconds / (1000 * dt)))
        self.samples = deque(maxlen=max(2, ceil(seconds / (self.stride * dt))))
        self.frame = None

    def sample(self, data, command, solve_ms):
        self.samples.append(
            np.concatenate(
                ([data.time], data.qpos, data.qvel, command, data.ctrl, [solve_ms])
            )
        )

    def publish(self):
        self.frame = np.asarray(self.samples).T.copy()


def native_figures(viewport, history):
    """Place plots down the right edge of the classic MuJoCo viewport."""
    visible = [chart for chart in history.charts if chart.expanded]
    if not visible:
        return []
    width, height = viewport.width // 3, viewport.height // len(visible)
    if width <= 0 or height <= 0:
        return []
    frame = history.frame
    t = frame[0]
    end = max(t[-1], history.seconds)
    figures = []
    for row, chart in enumerate(visible):
        fig = mj.MjvFigure()
        mj.mjv_defaultFigure(fig)
        fig.title = chart.title
        fig.xlabel = "Time (s)"
        fig.figurergba[:] = [0.08, 0.10, 0.14, 0.85]
        fig.panergba[:] = [0.05, 0.07, 0.10, 0.85]
        fig.gridsize[:] = [5, 4]
        fig.range[0] = [end - history.seconds, end]
        values = chart.values(frame)
        fig.range[1] = chart.limits(frame)
        for i, label in enumerate(chart.labels):
            fig.linename[i] = label
            fig.linepnt[i] = len(t)
            fig.linedata[i, : 2 * len(t) : 2] = t
            fig.linedata[i, 1 : 2 * len(t) : 2] = values[i]
        rect = mj.MjrRect(
            viewport.left + viewport.width - width,
            viewport.bottom + viewport.height - (row + 1) * height,
            width,
            height,
        )
        figures.append((rect, fig))
    return figures
