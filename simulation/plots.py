"""Bounded plot history shared by Studio and the classic passive viewer."""

from collections import deque
from math import ceil
from typing import NamedTuple

import mujoco as mj
import numpy as np

from .crazyflie import CrazyfliePlant
from .plant import PandaPlant, UnicyclePlant, is_half_cheetah

MIN_POSITION_SPAN_M = 0.1


class Chart(NamedTuple):
    title: str
    labels: tuple[str, ...]
    start: int
    expanded: bool = True
    min_span: float = 0.0
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    input_std: np.ndarray | None = None

    def values(self, frame):
        return frame[self.start : self.start + len(self.labels)]

    def limits(self, frame):
        values = self.values(frame)
        if self.bounds is None:
            lo, hi = values.min(), values.max()
            span = hi - lo
            pad = max(0.001, span * 0.1, (self.min_span - span) / 2)
            return lo - pad, hi + pad

        lower, upper = self.bounds
        lo, hi = lower.min(), upper.max()
        if np.isfinite(lo) and np.isfinite(hi):
            if lo == hi:  # A locked input still needs a nonzero plot range.
                return lo - 0.001, hi + 0.001
            return lo, hi

        # Resolve missing endpoints per input before combining traces.
        mean = values.mean(axis=1)
        std = values.std(axis=1)
        if self.input_std is not None:
            std = np.maximum(std, self.input_std)
        radius = np.maximum(3 * std, 0.001)
        low = np.minimum(mean - radius, values.min(axis=1))
        high = np.maximum(mean + radius, values.max(axis=1))
        return (
            np.where(np.isfinite(lower), lower, low).min(),
            np.where(np.isfinite(upper), upper, high).max(),
        )


def charts(plant):
    """Column offsets in [time, qpos, qvel, command, ctrl, solve_ms]."""
    m = plant.model
    q = 1
    v = q + m.nq
    u = v + m.nv
    lower, upper = plant.bounds
    ctrl = u + len(lower)

    def command(title, labels, offset=0):
        channels = slice(offset, offset + len(labels))
        return Chart(
            title,
            labels,
            u + offset,
            bounds=(lower[channels], upper[channels]),
            input_std=None if plant.input_std is None else plant.input_std[channels],
        )

    xyz = ("X", "Y", "Z")
    if isinstance(plant, CrazyfliePlant):
        yield Chart("Position (m)", xyz, q, min_span=MIN_POSITION_SPAN_M)
        yield Chart(
            "Rotor thrust (N)",
            ("M1", "M2", "M3", "M4"),
            ctrl,
            bounds=(m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]),
        )
        yield Chart("Velocity (m/s)", xyz, v, False)
        yield Chart("Angular velocity (rad/s)", xyz, v + 3, False)
    elif isinstance(plant, UnicyclePlant):
        yield Chart("Position (m)", ("X", "Y"), q, min_span=MIN_POSITION_SPAN_M)
        yield command("Speed command (m/s)", ("Speed",))
        yield command("Turn command (rad/s)", ("Turn",), 1)
        yield Chart("Heading (rad)", ("Yaw",), q + 2, False)
        yield Chart("Velocity (m/s)", ("X", "Y"), v, False)
    elif isinstance(plant, PandaPlant):
        joints = tuple(f"J{i + 1}" for i in range(m.nq))
        yield Chart("Joint position (rad)", joints, q)
        yield command("Position command (rad)", joints)
        yield Chart("Joint velocity (rad/s)", joints, v)
    elif is_half_cheetah(m):
        # HalfCheetah has two sliding root joints followed by the pitch hinge.
        yield Chart("Root position (m)", ("X", "Z"), q, min_span=MIN_POSITION_SPAN_M)
        yield Chart("Root velocity (m/s)", ("X", "Z"), v)
        for leg, offset in (("Back", 0), ("Front", 3)):
            yield command(f"{leg} leg control", ("Thigh", "Shin", "Foot"), offset)
        yield Chart("Pitch (rad)", ("Pitch",), q + 2, False)
    else:

        def labels(prefix, count):
            return tuple(f"{prefix}{i}" for i in range(min(count, 8)))

        if m.nq:
            linear = (mj.mjtJoint.mjJNT_SLIDE, mj.mjtJoint.mjJNT_FREE)
            positions = labels("q", m.nq)
            joints = m.jnt_type[m.jnt_qposadr < len(positions)]
            span = MIN_POSITION_SPAN_M if np.isin(joints, linear).any() else 0
            yield Chart("Position", positions, q, min_span=span)
        if ctrl > u:
            yield command("Control", labels("u", ctrl - u))
        if m.nv:
            yield Chart("Velocity", labels("v", m.nv), v)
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


def native_figures(panel, history):
    """Stack opaque plots within the native viewer's right panel."""
    visible = [chart for chart in history.charts if chart.expanded]
    if not visible:
        return []
    if panel.width <= 0 or panel.height < len(visible):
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
        fig.figurergba[:] = [0.08, 0.10, 0.14, 1]
        fig.panergba[:] = [0.05, 0.07, 0.10, 1]
        fig.gridsize[:] = [5, 4]
        fig.flg_extend = 0
        fig.range[0] = [end - history.seconds, end]
        values = chart.values(frame)
        fig.range[1] = chart.limits(frame)
        for i, label in enumerate(chart.labels):
            fig.linename[i] = label
            fig.linepnt[i] = len(t)
            fig.linedata[i, : 2 * len(t) : 2] = t
            fig.linedata[i, 1 : 2 * len(t) : 2] = values[i]
        top = panel.bottom + panel.height - row * panel.height // len(visible)
        bottom = panel.bottom + panel.height - (row + 1) * panel.height // len(visible)
        rect = mj.MjrRect(panel.left, bottom, panel.width, top - bottom)
        figures.append((rect, fig))
    return figures
