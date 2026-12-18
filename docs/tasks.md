# Robot tasks

[Quick start](../README.md) · [Configuration](configuration.md) · [Running and recording](running.md)

MuJoCo simulates the robot in every preset. The controller predicts
motion with a discrete-time model in JAX or a MuJoCo Warp simulation.
The horizon is the number of control intervals per trajectory.

| Preset | Task | Prediction | Control period | Horizon | Samples |
| --- | --- | --- | --- | --- | --- |
| [franka](../mppi/configs/franka.toml) | [Cartesian reaching](#franka-position-control) | Warp | 20 ms | 20 | 128 |
| [unicycle](../mppi/configs/unicycle.toml) | [Pose tracking with MPPI](#unicycle-velocity-control) | JAX | 20 ms | 100 | 2,000 |
| [unicycle_cem](../mppi/configs/unicycle_cem.toml) | [Pose tracking with CEM](#unicycle-velocity-control) | JAX | 20 ms | 100 | 512 |
| [quadrotor](../mppi/configs/quadrotor.toml) | [Position tracking](#crazyflie-rotor-allocation) | JAX | 20 ms | 25 | 512 |
| [quadrotor_obstacles](../mppi/configs/quadrotor_obstacles.toml) | [Circular flight with moving obstacles](#fly-two-laps-with-moving-obstacles) | JAX | 20 ms | 25 | 1,024 |
| [half_cheetah_pos](../mppi/configs/half_cheetah_pos.toml) | [Position tracking](#halfcheetah) | Warp | 10 ms | 30 | 64 |
| [half_cheetah_vel](../mppi/configs/half_cheetah_vel.toml) | [Speed tracking](#halfcheetah) | Warp | 10 ms | 15 | 500 |

Sample counts are per iteration and include the nominal trajectory.
The CEM preset runs four iterations per update. Each MPPI preset runs one.

## Robot models

`task.scene` selects a file under [models](../models) or a robot from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
The Crazyflie and Panda models download on first use. Run
`pixi run prefetch-models` to cache both models for offline use, or set
`MENAGERIE_ROOT` to the root of a local Menagerie checkout.

| Robot | Scene |
| --- | --- |
| Franka Panda | `menagerie:franka_emika_panda/panda_nohand` |
| Unicycle | [`unicycle.xml`](../models/unicycle.xml) |
| Crazyflie | `menagerie:bitcraze_crazyflie_2` |
| HalfCheetah | [`dm_control/cheetah.xml`](../models/dm_control/cheetah.xml) |

## Franka position control

```bash
pixi run mppi franka --steps 200 --output franka.npz
```

Set `task.target` to the desired position of the Panda's attachment point
in world coordinates, in metres. The preset targets $[-0.5,-0.5,0.3]$.
MPPI commands seven joint angles in radians, starting from the home
configuration. Each recorded state contains seven joint angles followed
by seven joint velocities.

### Sampling and command filtering

Every 20 ms, MPPI plans 0.4 s ahead. With `antithetic = 1.0`, the 128
trajectories consist of the nominal sequence, 63 pairs of opposite
perturbations and one independent perturbation. For each joint,
`horizon_annealing = 0.95` sets the noise standard deviation to
0.00125 rad at the first spline knot and 0.025 rad at the last. The
controller interpolates linearly between these two knots.

The simulator filters the commanded joint positions $q_{\mathrm{cmd}}$
before sending them to the position servos. Every $\Delta t=2\,\mathrm{ms}$,
it updates the servo targets $q_{\mathrm{ref}}$.

$$
q_{\mathrm{ref},k+1} = q_{\mathrm{ref},k}
+ \alpha \left(q_{\mathrm{cmd}} - q_{\mathrm{ref},k}\right),
\qquad \alpha = 1 - e^{-\Delta t/\tau}.
$$

The time constant $\tau$ (`task.command_tau`) is 0.035 s. Set it to zero
to bypass the filter. Warp predicts motion from the unfiltered commands.
The live plots and saved controls show the filtered targets.

### Dynamics and costs

Both models use the seven-axis Panda arm without a gripper and include
position servos, torque limits and joint limits.

| Model | Integration per command | Contacts | Joint armature |
| --- | --- | --- | --- |
| MuJoCo simulation | Ten 2 ms `implicitfast` steps | Enabled | 0.1 kg·m² |
| MuJoCo Warp prediction | One 20 ms Euler step | Disabled | 5.0 kg·m² |

The prediction model is tuned for free-space reaching. Its joint armature
limits velocity changes when a servo saturates during a 20 ms step.
MuJoCo resolves floor and self-contacts in the simulation. To include
contacts in the prediction, set `contacts = true` under `[task.prediction]`.
See [prediction settings](configuration.md#task-and-model) for the timestep,
integrator and armature parameters.

The running cost includes the squared Cartesian tracking error with unit
weight. The following weights set the remaining running and terminal
penalties. The speed threshold is a soft constraint.

| Field in `[task.weights]` | Quantity penalized |
| --- | --- |
| `position_error` | Difference between commanded and predicted joint angles |
| `velocity` | Joint velocities |
| `overspeed` | Joint speed above `task.speed_limit` (1.5 rad/s), including at the terminal state |
| `terminal` | Cartesian tracking error at the end of the horizon |

## Unicycle velocity control

```bash
pixi run mppi unicycle --steps 100
pixi run mppi unicycle_cem --steps 100
```

Set `initial` and `target` to `[x, y, yaw]` in metres and radians.
The green marker shows the target pose. The two entries in `limits`
bound the magnitude of the forward speed in m/s and yaw rate in rad/s.

The controller predicts motion with a kinematic model. The simulator
converts forward speed into world-frame velocity components and sends
them to the planar velocity servos along with the yaw rate. Saved states
contain the pose, and saved controls contain the bounded forward speed
and yaw rate.

The running cost adds the planar distance to the goal and the command
norm scaled by `weights.effort`. The terminal cost is the norm of the
final pose error, including yaw, scaled by `weights.terminal`.

## Crazyflie rotor allocation

```bash
pixi run mppi quadrotor --steps 200
```

For point tracking, `initial` and `target` are world positions in metres.
Both Crazyflie presets plan 0.5 s ahead using five spline knots. The four
command components are collective thrust in N followed by roll, pitch and
yaw moments in mN·m. Use this order for `initial_guess`, `std_dev` and
`task.weights.effort`.

The 27 g Crazyflie has four independent thrust actuators in an X layout.
Both models use the inverse of [Crazyswarm2's allocation matrix](https://github.com/IMRCLab/crazyswarm2/blob/71c633c0ca00e89574e53ea3455f7209bbb55aa7/crazyflie_sim/crazyflie_sim/backend/np.py#L65-L74)
to compute rotor forces and clip each force to its limits. At saturation,
a change in requested moment can affect the total thrust. Hover requires
approximately 0.0662 N per rotor.

| Field in `[task.rotors]` | Value | Meaning |
| --- | --- | --- |
| `arm_length` | 0.046 m | Distance from the body centre to a rotor |
| `thrust_to_torque` | 0.006 m | Reaction torque per unit thrust |
| `max_thrust` | 0.14 N | Maximum thrust per rotor |

MuJoCo uses RK4 integration with air drag and contacts. The JAX predictor
uses semi-implicit Euler integration for free flight and omits drag and
contacts. Both models assume instantaneous thrust response.

Under `[task.weights]`, `position_gain` converts position error into a
velocity correction. The gain is 1.0 for point tracking and 4.0 for the
circular path. The `velocity`, `angular_velocity` and `effort` weights
penalize corrected velocity error, angular velocity and deviations from
the hover command. The four `terminal` weights apply to position,
attitude, linear velocity and angular velocity, in that order.

## Fly two laps with moving obstacles

```bash
pixi run mppi quadrotor_obstacles --viewer web --steps 850
```

The cyan dots mark a circle of radius 0.55 m. The green target accelerates
from hover for two seconds, then completes a lap every eight seconds.
Three red spheres move in the opposite direction. At cruising speed, the
target passes a sphere every two seconds.

Set the path in `[task.circle]`. Under `[task.obstacles]`, each row of
`offsets` specifies a radial and vertical displacement in metres. The
signed value `turns` sets the number of obstacle revolutions per target lap.

At each prediction step and at the terminal state, `weights.avoidance`
penalizes squared intrusion into a 12 cm clearance around each sphere.
The distance is measured from the drone centre to the sphere's surface.
The spheres have no physical contacts, so the penalty does not guarantee
clearance.

## HalfCheetah

```bash
pixi run mppi half_cheetah_pos --steps 600
pixi run mppi half_cheetah_vel --steps 600 --output cheetah.npz
```

Both presets use the [dm_control Cheetah](../models/dm_control/README.md).
The simulator samples initial joint angles within their limits using
`task.cheetah_reset_seed`, lets the robot settle for 200 steps and resets
simulation time to zero. The six motor commands range from −1 to 1.

The `objective` field determines the first component of `target`.

| Objective | First component | Second component | Third component |
| --- | --- | --- | --- |
| `"position"` | Root x position (m) | Height displacement (m) | Pitch (rad) |
| `"velocity"` | Forward speed (m/s) | Height displacement (m) | Pitch (rad) |

`weights.tracking` and `weights.terminal` follow the target order.
`weights.effort` accepts a scalar or one weight per motor, ordered by
thigh, shin and foot for the rear leg, then the front leg.

MuJoCo and Warp each integrate one 10 ms step per command. The prediction
model allows 12 solver iterations and 32 line-search iterations. Use
[synchronous control](running.md#synchronous-and-asynchronous-control)
to apply every command when solve times exceed 10 ms.
