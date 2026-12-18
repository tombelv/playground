# Running from Python

```python
from dataclasses import replace

from mppi.experiment import build, load
from simulation.runner import run

task, sim, cfg = load("unicycle")
sim = replace(sim, steps=100, viewer="none")
plant, policy = build(task, sim, cfg)
trajectory = run(plant, policy, sim)
```

[`run`](../simulation/runner.py) records the full trajectory by default.
For long runs, `record=False` keeps the final state, step counts and the
last 1,024 solve times. With `steps=None`, a callback such as
`should_stop=event.is_set` can stop the simulation between physics steps.

## Adding a task

The [unicycle](../mppi/unicycle.py) is the smallest example. Each task
module defines `build(sim, controller, **task)` and returns
`(plant, rollout, reference)`. The [experiment loader](../mppi/experiment.py)
then constructs the controller and wraps it in the policy passed to `run`.

The plant and rollout must agree on the state and input coordinates.
If they differ from the MuJoCo coordinates, define the conversions in
[`MujocoPlant`](../simulation/plant.py) by overriding `_observe` and
`_actuator_controls`. Set `plant.bounds` in controller units.

For a JAX model, `step` advances the state by `sim.control_dt`.
[`WarpRollout`](../mppi/warp_rollout.py) assumes autonomous dynamics with
state `[qpos, qvel]` and no actuator state. The [Warp graphs](../mppi/_warp.py)
capture the buffer addresses, so each controller needs a separate rollout
with a fixed number of samples.

`reference(i)` returns a target vector or a window of `horizon + 1` rows.
The index `i` counts control periods. In async mode consecutive calls can
skip indices.

Add the module to `TASKS` in [`mppi/experiment.py`](../mppi/experiment.py)
and put its TOML file in [`mppi/configs/`](../mppi/configs). The
[preset tests](../tests/test_presets.py) pick it up automatically.

```bash
pixi run test tests/test_presets.py
pixi run check
```

## Licenses

[Code](../mppi/LICENSE.txt), [Crazyflie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/bitcraze_crazyflie_2/LICENSE),
[Panda](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/LICENSE)
and [Cheetah](../models/dm_control/LICENSE).
