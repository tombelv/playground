# Extend the playground

[Quick start](../README.md) · [Robot tasks](tasks.md) · [Configuration](configuration.md)

## Adding a task

Start with a [task module](../mppi) and a [TOML preset](../mppi/configs).
The task's `build` function returns three objects.

- The plant simulates the robot in MuJoCo.
- The rollout predicts the motion and cost for each control sequence.
- The reference function returns the target for a given control step.

Register the task's `kind` in [the command-line program](../mppi/__main__.py).
Check that `std_dev` and the input limits have one entry per control input
and that the MuJoCo timestep matches `simulation.dt`.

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
controllers run at the same time.

## Costs and feedback

The quadrotor, Franka and HalfCheetah examples use `sbmpc.QuadraticCost`.
A scalar weight penalizes all components of an error equally. A vector
assigns a separate weight to each component. The unicycle uses
`BaseObjective` because it penalizes distance directly.

The [simulation loop](../simulation/runner.py) accepts a plant and a function
that returns the control command and an optional feedback gain matrix.
For Feedback-MPPI, Warp computes how the cost of each trajectory changes
with the initial state. The controller uses these gradients to compute the
gain for the first command. The simulator then corrects that command at
each simulation step using the measured state error.

## Development environment

[Pixi](../pixi.toml) installs [sbmpc](https://github.com/tombelv/sbmpc)
from `main` and [this MuJoCo Warp fork](https://github.com/tombelv/mujoco_warp/tree/differentiability)
from `differentiability`, with MuJoCo Core and Studio 4.2.0.

Run `pixi install --locked` from the `playground` directory to install the
exact commits recorded in [pixi.lock](../pixi.lock). Run `pixi run test`
to check the installation.

## Credits and licenses

See [the original code license](../mppi/LICENSE.txt) and the model
licenses for [Crazyflie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/bitcraze_crazyflie_2/LICENSE),
[Panda](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/LICENSE)
and [Cheetah](../models/dm_control/LICENSE).
