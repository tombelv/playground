# Robot tasks

[Quick start](../README.md) · [Configuration](configuration.md) · [Running and recording](running.md)

Start from a preset in [mppi/configs](../mppi/configs). MuJoCo simulates the robot.
The controller predicts trajectories with either a discrete-time model
written in JAX or a physics simulation in MuJoCo Warp.

| Preset | Task | Prediction |
| --- | --- | --- |
| [franka](../mppi/configs/franka.toml) | [Reach a Cartesian target](#franka-position-control) | Warp |
| [unicycle](../mppi/configs/unicycle.toml), [unicycle_cem](../mppi/configs/unicycle_cem.toml) | [Reach a planar pose](#unicycle-velocity-control) with MPPI or CEM | JAX |
| [quadrotor](../mppi/configs/quadrotor.toml) | [Fly to a fixed point](#crazyflie-rotor-allocation) | JAX |
| [quadrotor_obstacles](../mppi/configs/quadrotor_obstacles.toml) | [Follow a circle with moving obstacles](#fly-two-laps-with-moving-obstacles) | JAX |
| [half_cheetah_pos](../mppi/configs/half_cheetah_pos.toml), [half_cheetah_vel](../mppi/configs/half_cheetah_vel.toml) | [Track position or speed](#halfcheetah) | Warp |

## Robot models

The playground uses [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/python/DOC.md)
version 2026.12.0. The Crazyflie and Panda models download on first use,
including during tests.
To cache both models before going offline, run `pixi run prefetch-models`.
To use an existing Menagerie checkout, set `MENAGERIE_ROOT` to its root.

The TOML `task.scene` selects a local XML file under `models/` or a
Menagerie robot with an optional model name. The task must support the
model's state and actuators.

| Preset | Scene |
| --- | --- |
| Both quadrotors | `menagerie:bitcraze_crazyflie_2` |
| Franka | `menagerie:franka_emika_panda/panda_nohand` |
| HalfCheetah | `dm_control/cheetah.xml` |
| Unicycle | `unicycle.xml` |

The Panda model includes the seven-axis arm without the gripper. The
simulator adds a floor and lights without changing the model files.

## Franka position control

```bash
pixi run mppi franka --steps 200 --output franka.npz
```

MPPI commands seven joint angles in radians. The initial command holds
the arm at its home configuration. Every 20 ms, MPPI evaluates 128
trajectories over a 0.4 s horizon and runs one optimization iteration.

With `antithetic = 1.0`, the controller evaluates the nominal sequence,
63 pairs of opposite perturbations and one unpaired perturbation.
For each joint, `horizon_annealing = 0.95` sets the noise standard
deviation to 0.00125 rad at the first spline point and 0.025 rad at the
last. The controller interpolates the two perturbations linearly.

MuJoCo smooths the commanded joint positions $q_{\mathrm{cmd}}$ with a
first-order low-pass filter. Every $\Delta t = 2\,\mathrm{ms}$, it updates
the target $q_{\mathrm{ref}}$ sent to the position servos.

$$
q_{\mathrm{ref},k+1} = q_{\mathrm{ref},k}
+ \alpha \left(q_{\mathrm{cmd}} - q_{\mathrm{ref},k}\right),
\qquad \alpha = 1 - e^{-\Delta t/\tau}.
$$

The preset sets the time constant $\tau$ (`task.command_tau`) to
0.035 s. Set it to zero to bypass the filter. Warp predicts motion using
the unfiltered commands. The recorded commands and live plots show the
filtered targets. Each recorded state contains seven joint angles followed
by seven joint velocities.

The playground compiles the Panda XML twice in memory. Both models keep
the position servos, torque limits and joint limits.

| Model | Integration per command | Contacts | Joint armature |
| --- | --- | --- | --- |
| Native MuJoCo simulation | Ten 2 ms implicitfast steps | Enabled | 0.1 kg·m² |
| MuJoCo Warp prediction | One 20 ms Euler step | Disabled | 5.0 kg·m² |

The predictor uses a larger joint armature (reflected inertia) to reduce
velocity jumps when a servo saturates over the coarse Euler step. This
approximation is tuned for reaching in free space. MPPI ignores floor and
self-contacts in this preset. Native MuJoCo still resolves them.

The prediction timestep is the control period divided by
`task.prediction.substeps`. For tasks where contact matters, set
`contacts = true` under `[task.prediction]`. To match the native physics
settings, remove the entire `[task.prediction]` table and set
`task.command_tau = 0.0`.

The cost tracks the attachment point in world coordinates. It penalizes the
difference between commanded and measured joint angles (`position_error`),
joint velocities and joint speeds above `task.speed_limit` at each control step.
The arm can exceed this speed at a cost. The terminal cost includes tracking and excess speed.
For older velocity-based TOML files, copy the task and controller tables from
[the position preset](../mppi/configs/franka.toml) and set your target in metres.

## Unicycle velocity control

The [unicycle](../models/unicycle.xml) resolves forward speed and yaw rate into
world-frame x, y and yaw servo commands. Both presets use ten native 2 ms steps
per 20 ms control update. Saved states contain the observed pose and saved
controls contain the bounded speed and yaw rate. The green marker shows the
goal pose. Both MPPI and CEM support the web and native viewers.

Set `initial` and `target` to `[x, y, yaw]` in metres and radians, and
`limits` to the speed and yaw-rate bounds in m/s and rad/s. The running
cost adds planar distance to the command norm scaled by `weights.effort`.
`weights.terminal` scales the final pose error, including yaw.

## Crazyflie rotor allocation

The Crazyflie keeps Menagerie's 27 g body, inertia, collision meshes, RK4
integrator and air drag. In memory, the playground replaces its four body
controls with four independent rotor thrust actuators. Each applies a force
and its equivalent moment at the body centre. The X layout follows
[Crazyswarm2's allocation matrix](https://github.com/IMRCLab/crazyswarm2/blob/71c633c0ca00e89574e53ea3455f7209bbb55aa7/crazyflie_sim/crazyflie_sim/backend/np.py#L65-L74).
The `[task.rotors]` table sets arm length (0.046 m), reaction torque per
unit thrust (0.006 m) and maximum thrust (0.14 N per rotor).

MPPI requests collective thrust in N and roll, pitch and yaw moments in
mN·m. Both simulation and prediction invert the allocation matrix and clip
each rotor to its thrust range. At saturation, changing a moment can change
the delivered thrust. Hover requires 0.0662175 N per rotor. The analytical
JAX predictor omits drag and contacts. Both models assume instantaneous
thrust response and omit motor speed and battery dynamics.

Both presets plan 25 steps ahead (0.5 s) using five spline control points.
When migrating a custom TOML that used Menagerie's signed moment commands,
copy the rotor settings, weights and controller tables from the corresponding
new preset to account for the change in units.

For point tracking, `initial` and `target` are world positions in metres.
Under `[task.weights]`, `position_gain` (default 1.0) converts position
error into a velocity correction. `velocity` weights the corrected velocity
error, `angular_velocity` penalizes spin, and `effort` penalizes deviations
from hover in command order. `terminal` weights position, attitude, linear
velocity and angular velocity, in that order.

## Fly two laps with moving obstacles

```bash
pixi run mppi quadrotor_obstacles --viewer web --steps 850
```

The cyan dots mark a 0.55 m radius circle. The green target accelerates from
hover for two seconds, then completes a lap every eight seconds. Three red
spheres travel the other way, passing the target every two seconds. The drone
can detour above, below or beside them before returning to the route.

In [the preset](../mppi/configs/quadrotor_obstacles.toml), edit `circle` to change
the path and `obstacles.offsets` to move each sphere radially or vertically.
`turns` is the number of obstacle revolutions per target lap. The controller
tracks the target velocity with a position correction scaled by `position_gain`.
At every prediction step, including the terminal state, it penalizes squared
intrusion into a 12 cm band around each sphere, measured from the drone center.
This is a soft cost. The spheres have no physical contacts. Set `avoidance = 0.0`
to see the same controller track the circle through the spheres.

## HalfCheetah

```bash
pixi run mppi half_cheetah_vel --steps 600 --output cheetah.npz
pixi run test -k half_cheetah_tracks_velocity_upright
```

Both presets use the [original dm_control Cheetah](../models/dm_control/README.md).
At reset, the simulator uses `task.cheetah_reset_seed` to sample initial
joint angles within their limits. It lets the robot settle for 200 steps
and resets simulation time to zero. The native model has a 10 ms
timestep and the default MuJoCo solver settings. Both presets update the
command every 10 ms and leave velocity disturbances off.
Warp uses a separate model for prediction. Under `[task.prediction]`, set
`substeps` to choose the number of steps per command. The solver limits
`iterations` and `ls_iterations` are 12 and 32 in both presets.

MuJoCo 4.2 warns about the upstream XML's deprecated `settotalmass` attribute,
which still sets total mass to 14 kg.

With `objective = "position"`, the first target component is root x position
in metres. With `"velocity"`, it is forward speed in m/s. In both cases the
other two entries are height displacement in metres and pitch in radians.
`weights.tracking` and `weights.terminal` follow that order. `weights.effort`
can be a scalar or one weight for each of the six actuators.

The [velocity preset](../mppi/configs/half_cheetah_vel.toml) samples 500
plans with six spline knots over 15 intervals. The test checks six seconds
of synchronous control, allowing half a second to accelerate. Use sync mode
if your solves exceed the 10 ms control period.
