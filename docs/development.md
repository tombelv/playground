# Playground development

[Quick start](../README.md) · [Task index](tasks.md) · [Configuration](configuration.md)

## Run a preset from Python

```python
from dataclasses import replace

from mppi.experiment import build, load
from simulation.runner import run

task, sim, cfg = load("unicycle")
sim = replace(sim, steps=100, viewer="none")
plant, policy = build(task, sim, cfg)
trajectory = run(plant, policy, sim)
```

[`run`](../simulation/runner.py) returns a `Trajectory` by default.
For open-ended runs, use `steps=None`, `should_stop=event.is_set` and
`record=False` to retain only a `RunSummary`.

## Add a task

Register `task.kind` and the relative module path in
[`TASKS`](../mppi/experiment.py). The module's
`build(sim, controller, **task)` receives the remaining `[task]` fields
and returns three objects.

| Return value | Contract |
| --- | --- |
| `plant` | A [`MujocoPlant`](../simulation/plant.py) with one pair of bounds per controller input. Override `_observe` or `_actuator_controls` for task-specific coordinates. |
| `rollout` | An [sbmpc rollout](https://github.com/tombelv/sbmpc/blob/main/docs/rollouts.md#custom-rollouts) using the plant's observed state and controller inputs. |
| `reference(i)` | A target vector or `horizon + 1` rows starting at control period `i`. In async mode `i` can skip periods. |

For JAX dynamics, `step(x, u, dt)` advances by `sim.control_dt`.
[`WarpRollout`](../mppi/warp_rollout.py) requires a fixed batch size,
autonomous dynamics, state `[qpos, qvel]` and stateless actuators. Each
controller needs its own [Warp buffers](../mppi/_warp.py). Feedback
requires derivatives of trajectory costs with respect to the initial state.

Document model assumptions beside the code and units in the
[preset](../mppi/configs). Link both from the [task index](tasks.md).
The [preset tests](../tests/test_presets.py) discover TOML files automatically.

```bash
pixi run test tests/test_presets.py
pixi run check
```

## Licenses

[Code](../mppi/LICENSE.txt) · [Crazyflie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/bitcraze_crazyflie_2/LICENSE) · [Panda](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/LICENSE) · [Cheetah](../models/dm_control/LICENSE)
