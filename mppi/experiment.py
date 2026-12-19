"""Load an experiment and connect the controller to its simulated robot."""

import tomllib
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from sbmpc import ControllerConfig, MPCController

from simulation.plant import MujocoPlant
from simulation.runner import Command, Policy, SimulationConfig

CONFIGS = Path(__file__).with_name("configs")

# Resolve only registered tasks. JAX-only examples need no Warp imports.
TASKS = {
    "franka": ".franka",
    "locomotion": ".locomotion",
    "quadrotor": ".quadrotor",
    "quadrotor_obstacles": ".quadrotor_obstacles",
    "unicycle": ".unicycle",
}


class Experiment(NamedTuple):
    task: dict[str, Any]
    simulation: SimulationConfig
    controller: ControllerConfig


def load(name: str | Path) -> Experiment:
    """Read a TOML file or a named preset."""
    path = Path(name)
    if not path.is_file():
        path = CONFIGS / f"{name}.toml"
    with path.open("rb") as file:
        spec = tomllib.load(file)
    return Experiment(
        spec["task"],
        SimulationConfig(**spec["simulation"]),
        ControllerConfig.from_mapping(spec["controller"]),
    )


def build(
    task: Mapping[str, Any], sim: SimulationConfig, cfg: ControllerConfig
) -> tuple[MujocoPlant, Policy]:
    """Build the plant and a policy that returns the first command and optional gain."""
    kind = task.get("kind")
    if not isinstance(kind, str) or kind not in TASKS:
        raise ValueError(f"Unknown task.kind {kind!r}. Choose from {', '.join(TASKS)}")
    example = import_module(TASKS[kind], package=__package__)
    plant, rollout, reference = example.build(
        sim, cfg, **{k: v for k, v in task.items() if k != "kind"}
    )
    if not isinstance(plant, MujocoPlant):
        raise TypeError("Simulation requires a native MuJoCo plant")
    if len(cfg.std_dev) != len(plant.bounds[0]):
        raise ValueError("Expected one std_dev entry per input")
    if plant.model.opt.timestep != sim.dt:
        raise ValueError("simulation.dt must match the MuJoCo timestep")
    plant.input_std = np.asarray(cfg.std_dev)
    controller = MPCController(cfg, rollout, plant.bounds)

    def policy(state: np.ndarray, i: int) -> Command:
        sol = controller.solve(state, reference(i))
        return Command(
            np.asarray(sol.controls[0]),
            None if sol.gains is None else np.asarray(sol.gains),
        )

    return plant, policy
