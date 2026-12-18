# Experiment configuration

[Quick start](../README.md) · [Robot tasks](tasks.md) · [Running and recording](running.md)

## Customize a preset

Copy a [preset](../mppi/configs) to keep the original available for comparison.

```bash
cp mppi/configs/franka.toml reach.toml
pixi run mppi reach.toml --steps 200
```

Edit `reach.toml` and run the second command again. For example, change
`target` under `[task]` to `[-0.4, -0.5, 0.3]` to move the goal 10 cm
along the world x axis. Command-line options apply to one run only.

| Table | What to change |
| --- | --- |
| [`[task]`](#task-and-model) | Robot, scene, goal, cost weights and prediction model |
| [`[simulation]`](#simulation) | Simulation timestep, control rate, viewer and disturbances |
| [`[controller]`](#controller) | Horizon, solver, sampling, smoothing and feedback |

## Task and model

`kind` selects the robot and control task. `scene` selects an XML file under
[models](../models) or a model from MuJoCo Menagerie. Choose a scene with the state
and actuators the task expects. The [robot guide](tasks.md) gives the units,
target layouts and `[task.weights]` for each preset.

Franka and HalfCheetah use `[task.prediction]` to adjust the MuJoCo Warp
prediction model independently of the MuJoCo simulation. Both models cover
one control period $T$ per command, even when their integration steps differ.

If MuJoCo takes $n$ simulation steps (`simulation.substeps`) of duration
$\Delta t$ (`simulation.dt`) and Warp takes $m$ prediction steps
(`task.prediction.substeps`), then

$$
T = n\,\Delta t,
\qquad
\Delta t_{\mathrm{pred}} = \frac{T}{m}.
$$

By default, $m=n$. The Franka preset uses $n=10$, $\Delta t=2\,\mathrm{ms}$
and $m=1$, so Warp takes one $20\,\mathrm{ms}$ step per command.

| Task | Prediction settings |
| --- | --- |
| [Franka](tasks.md#franka-position-control) | Set `integrator` to `"euler"` or `"implicitfast"`, or omit it to inherit the XML setting. `contacts` defaults to `true`. `armature_scale` multiplies joint armature and defaults to `1.0`. |
| [HalfCheetah](tasks.md#halfcheetah) | `iterations` and `ls_iterations` limit solver and line-search iterations. Defaults are 8 and 32. Both presets explicitly select 12 and 32. |

## Simulation

These are the defaults from [SimulationConfig](../simulation/runner.py).
Individual presets can supply other values.

| Field | Default | Meaning |
| --- | --- | --- |
| `dt` | Required | Seconds per MuJoCo simulation step. Must match the model timestep. |
| `substeps` | `1` | Simulation steps per control period. |
| `steps` | Until stopped | Positive number of control periods. |
| `mode` | `"sync"` | Wait for each solve or use `"async"` to continue the simulation while the controller computes. See [timing](running.md#synchronous-and-asynchronous-control). |
| `viewer` | `"none"` | Set `"web"` or `"native"` for a [viewer](running.md#viewers-and-cuda). |
| `fps` | `30` | Viewer refresh rate in frames per second. |
| `plot_seconds` | `5.0` | Live plot window in simulated seconds. Zero hides plots. |
| `velocity_noise` | `0.0` | Standard deviation of the Gaussian noise added independently to each joint velocity after each simulation step. |
| `noise_seed` | `0` | Seed for velocity disturbances, independent of the controller seed. |

The prediction horizon lasts $HT$ seconds, where $H$ is `horizon`.
For Franka, $H=20$ and $T=20\,\mathrm{ms}$ give a 0.4 s horizon. A run of
`steps = 200` covers 4 s of simulated time, or 2,000 simulation steps.

## Controller

The program passes `[controller]` to `sbmpc.ControllerConfig.from_mapping`.
The defaults below apply when you omit a field. See the sbmpc guides for
the [Python API](https://github.com/tombelv/sbmpc/blob/main/docs/controller.md)
and [feedback gains](https://github.com/tombelv/sbmpc/blob/main/docs/rollouts.md#feedback-gains).

| Field | Default | Meaning |
| --- | --- | --- |
| `horizon` | Required | Number of control periods in the prediction horizon. |
| `std_dev` | Required | Standard deviation of the noise added to each input. For Franka, enter seven nonnegative values in radians. |
| `solver` | `"mppi"` | Choose MPPI or `"cem"` for the cross-entropy method. |
| `num_samples` | `1000` | Trajectories per iteration, including the nominal trajectory. Minimum 2. |
| `num_iterations` | `1` | Optimization iterations per control update. |
| `initial_guess` | Zeros | Initial command repeated over the horizon. |
| `num_control_points` | Omitted | Number of spline knots from 2 through `horizon`. Omit to disable interpolation. |
| `seed` | `420` | Random seed for sampling the control inputs. |

### MPPI options

| Field | Default | Meaning |
| --- | --- | --- |
| `temperature` | `1.0` | Positive cost scale. Smaller values give more weight to trajectories with lower cost. An old inverse temperature of 50 becomes `0.02`. |
| `use_gains` | `false` | Enable Feedback-MPPI. The simulator uses the error between measured and nominal states to correct the command before applying input limits. |
| `antithetic` | `0.0` | Fraction of control sequences sampled in symmetric pairs around the nominal sequence, before applying input limits. The nominal sequence is excluded from this fraction. |
| `horizon_annealing` | `0.0` | Reduce the noise on the first commands in the prediction horizon. |
| `iteration_annealing` | `0.0` | Reduce the noise with each optimization iteration. |

**Disable splines** by removing `num_control_points` or setting it equal
to `horizon`. With fewer knots, the sampler interpolates the perturbations
before adding them to the nominal control sequence. Two knots give a straight line.

**Mix paired and independent samples** by setting `antithetic` between 0 and
1. The controller always includes the nominal sequence and rounds down to complete pairs.
At `num_samples = 129` and `antithetic = 0.75`, it generates 48 pairs and
32 unpaired sequences. The values `true` and `false` still work
as 1 and 0.

**Tune exploration** with `horizon_annealing` ($a$) and
`iteration_annealing` ($b$). Use values from 0 up to but excluding 1. The first scales
the noise linearly from $1-a$ to 1 across knots or time steps. The
second scales it from 1 to $1-b$ across iterations and resets at the
next solve. The controller multiplies `std_dev` by both factors before
interpolation. With one iteration, `iteration_annealing` has no effect.

### CEM options

Use [unicycle_cem.toml](../mppi/configs/unicycle_cem.toml) as a starting
point. Set `solver = "cem"` and choose `num_elites` between 1 and
`num_samples - 1`. At each iteration, CEM selects the `num_elites` trajectories
with the lowest costs. It uses their control inputs to calculate the mean
and variance for the next iteration. With only one valid elite, CEM keeps the
previous variance. Leave feedback, pairing and annealing disabled.
