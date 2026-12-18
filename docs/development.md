# Playground development

[Quick start](../README.md) · [Robot tasks](tasks.md) · [Configuration](configuration.md)

## Run a preset from Python

Use [`mppi.experiment`](../mppi/experiment.py) to load a preset and
build the plant and controller. This example runs 100 control periods
without a viewer.

```python
from dataclasses import replace

from mppi.experiment import build, load
from simulation.runner import run

task, sim, cfg = load("unicycle")
sim = replace(sim, steps=100, viewer="none")
plant, policy = build(task, sim, cfg)
trajectory = run(plant, policy, sim)
```

## Add a task

1. Create a module in [`mppi/`](../mppi) and a [TOML preset](../mppi/configs).
2. Implement `build(sim, controller, **task)` in the module. Return
   `(plant, rollout, reference)` as described below.
3. Register the task name and relative module path in
   [`TASKS`](../mppi/experiment.py). Set `task.kind` to that name.
4. Run `pixi run test tests/test_presets.py` to exercise the preset.

| Return value | Interface |
| --- | --- |
| `plant` | A [`MujocoPlant`](../simulation/plant.py) with the model, state and input limits |
| `rollout` | An [sbmpc rollout](https://github.com/tombelv/sbmpc/blob/main/docs/rollouts.md#custom-rollouts) that evaluates candidate control sequences |
| `reference` | A function of the control step index returning a target vector or a window of `horizon + 1` targets |

The experiment loader passes the fields under `[task]` as keyword arguments,
excluding `kind`. Provide one `std_dev` value per input and set
`simulation.dt` to the MuJoCo timestep.

## Prediction models

For JAX prediction, pass a function `step(x, u, dt)` to `JaxRollout`.
It predicts the next state after one control period (`sim.control_dt`).
The [unicycle](../mppi/unicycle.py) uses a kinematic model. The
[quadrotor](../mppi/quadrotor.py) integrates the rigid-body equations of
motion. [Franka](../mppi/franka.py) and [HalfCheetah](../mppi/locomotion.py)
use MuJoCo Warp to simulate the dynamics.

`WarpRollout` simulates a fixed number of trajectories in parallel. It
assumes that the dynamics do not depend explicitly on time, that the state
is `[qpos, qvel]` and that the actuators have no internal state. Give each
controller its own [WarpRollout](../mppi/warp_rollout.py) if several
controllers run at the same time. The [Warp functions](../mppi/_warp.py)
advance the model and, when feedback is enabled, compute derivatives
over one control interval. `WarpRollout` sums costs over the horizon.

## Costs and feedback

The quadrotor, Franka and HalfCheetah examples use `sbmpc.QuadraticCost`.
A scalar weight penalizes all components of an error equally. A vector
assigns a separate weight to each component. The unicycle uses
`BaseObjective` because it penalizes distance directly.

The [simulation loop](../simulation/runner.py) accepts a plant and a function
that returns the control command and an optional feedback gain matrix.
With `use_gains = true`, the rollout computes the gradient of each trajectory
cost with respect to the initial state. Feedback-MPPI uses these gradients
to compute the gain for the first command. Between updates, the simulator
corrects the command using the difference between measured and nominal states.

## Development environment

The [Pixi manifest](../pixi.toml) defines the dependencies for each
environment. `pixi install` reuses compatible versions from
[`pixi.lock`](../pixi.lock) and resolves changes to the manifest.
Run these commands from the repository root.

| Task | Command |
| --- | --- |
| Install the CPU environment | `pixi install` |
| Install the [CUDA environment](running.md#cuda-setup-and-troubleshooting) on Linux x86-64 | `pixi install -e cuda` |
| Check formatting, lint, types and simulations | `pixi run check` |
| Run all tests | `pixi run test` |
| Run the Franka tests | `pixi run test tests/test_franka.py` |

## Credits and licenses

See [the code license](../mppi/LICENSE.txt) and the model
licenses for [Crazyflie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/bitcraze_crazyflie_2/LICENSE),
[Panda](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/LICENSE)
and [Cheetah](../models/dm_control/LICENSE).
