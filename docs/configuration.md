# Configuration

`pixi run mppi franka` reads [`mppi/configs/franka.toml`](../mppi/configs/franka.toml).
To try a different setup, pass a path to the file.

```bash
cp mppi/configs/franka.toml reach.toml
pixi run mppi reach.toml --steps 200
```

If a file and a preset have the same name, the file takes precedence.
Command-line arguments override the corresponding entries in `[simulation]`.

## Task

The [loader](../mppi/experiment.py) looks up `task.kind` in `TASKS` and
passes the rest of `[task]` to the module's `build` function. The
[task index](tasks.md) lists the modules and their presets.

Relative paths in `task.scene` always start at [`models/`](../models),
even if the TOML file is elsewhere. The `menagerie:` prefix selects a
MuJoCo Menagerie model. For offline use, run `pixi run prefetch-models`
once or point `MENAGERIE_ROOT` to a local checkout.

## Simulation

There are two `substeps` settings. For example, the Panda runs at 50 Hz
with a 2 ms MuJoCo timestep. Each command spans ten simulation steps
and a single 20 ms integration step in Warp.

```toml
[simulation]
dt = 0.002
substeps = 10

[task.prediction]
substeps = 1
```

For $n$ simulation steps and $m$ prediction steps, the two models cover
the same control period $T$.

$$
T = n\,\Delta t,\qquad \Delta t_{\mathrm{pred}} = T/m.
$$

Omitting `task.prediction.substeps` gives $m=n$.

| `[simulation]` | Default | Description |
| --- | --- | --- |
| `dt` | Required | Must match the XML timestep in seconds |
| `substeps` | `1` | MuJoCo steps per control period |
| `steps` | Unlimited | Control periods, including skipped updates in async mode |
| `mode` | `"sync"` | [Synchronous or asynchronous control](running.md#synchronous-and-asynchronous-control) |
| `viewer` | `"none"` | [`"web"` or `"native"`](running.md#viewers) |
| `fps` | `30` | Viewer refresh rate in Hz |
| `plot_seconds` | `5.0` | Plot duration in simulation time, 0 to disable |
| `velocity_noise` | `0.0` | Standard deviation of independent Gaussian noise added to each velocity after every MuJoCo step |
| `noise_seed` | `0` | Independent of `controller.seed` |

## Controller

`[controller]` takes the arguments of [`sbmpc.ControllerConfig`](https://github.com/tombelv/sbmpc/blob/main/docs/controller.md).
Specify `std_dev` and `initial_guess` in the controller's input coordinates.
For instance, the [Crazyflie](../simulation/crazyflie.py) takes collective
thrust and three moments, while MuJoCo takes four rotor thrusts.

With `use_gains = true`, the simulator corrects the command at each physics
step. In synchronous mode this only has an effect if `simulation.substeps`
is greater than one.
