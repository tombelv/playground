# Experiment configuration

[Quick start](../README.md) · [Task index](tasks.md) · [Running and recording](running.md)

`mppi` accepts a [preset name](../mppi/configs) or a TOML path. A file in
the working directory takes precedence over a preset with the same name.
CLI flags override `[simulation]` for one run.

```bash
cp mppi/configs/franka.toml reach.toml
pixi run mppi reach.toml --steps 200
```

## Task and model

`task.kind` selects a [registered module](../mppi/experiment.py).
The loader passes the remaining fields to its `build` function.
The [task index](tasks.md) links each implementation to its presets.

`scene` resolves relative to [`models/`](../models), including for custom
TOML files. A `menagerie:robot/entry` scene uses MuJoCo Menagerie.
Run `pixi run prefetch-models` to cache the Panda and Crazyflie models
or set `MENAGERIE_ROOT` to a local Menagerie checkout.

## Simulation

| Field | Default | Convention |
| --- | --- | --- |
| `dt` | Required | Physics timestep in seconds. Must match the XML. |
| `substeps` | `1` | Physics steps per control period. |
| `steps` | Unlimited | Control periods, including skipped updates in async mode. |
| `mode` | `"sync"` | [Scheduling](running.md#synchronous-and-asynchronous-control) with `"sync"` or `"async"`. |
| `viewer` | `"none"` | [Viewer](running.md#viewers) options include `"web"` and `"native"`. |
| `fps` | `30` | Viewer refresh rate in Hz. |
| `plot_seconds` | `5.0` | Simulation time shown in live plots. Zero disables plots. |
| `velocity_noise` | `0.0` | Gaussian standard deviation per velocity coordinate, applied after every physics step. |
| `noise_seed` | `0` | Disturbance seed independent of `controller.seed`. |

For `simulation.substeps` $n$ and `task.prediction.substeps` $m$,
the control period and Warp integration step are

$$
T = n\,\Delta t,\qquad \Delta t_{\mathrm{pred}} = T/m.
$$

By default $m=n$. Set `task.prediction.substeps` to change the prediction
timestep independently of the simulation rate.

## Controller

`[controller]` maps directly to [`sbmpc.ControllerConfig`](https://github.com/tombelv/sbmpc/blob/main/docs/controller.md).
`horizon` counts control periods. `std_dev` and `initial_guess` use
the task's command order and units, which can differ from MuJoCo's
`ctrl` array. See [Crazyflie allocation](../simulation/crazyflie.py).

With `use_gains = true`, the simulator applies feedback at each physics
step. Synchronous execution with `simulation.substeps = 1` has no
intermediate correction.
