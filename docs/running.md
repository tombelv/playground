# Run and inspect a simulation

[Quick start](../README.md) · [Configuration](configuration.md) · [Robot tasks](tasks.md)

## Command line

Run commands from the `playground` repository root. Supply a preset name
or a path to a TOML file. Command-line options override the file for that run.

```bash
pixi run mppi --help
pixi run mppi unicycle --steps 100
pixi run mppi mppi/configs/unicycle_cem.toml --steps 100
```

| Option | Effect |
| --- | --- |
| `--steps N` | Stop after N control periods. N must be positive. |
| `--forever` | Ignore the step limit in the TOML file. Mutually exclusive with `--steps`. |
| `--mode sync` or `--mode async` | Choose [when the simulator waits for a new command](#synchronous-and-asynchronous-control). |
| `--viewer none`, `web` or `native` | Run headless, open MuJoCo Studio in a browser or open a native window. |
| `--plot-seconds S` | Show S seconds of live history. Zero hides plots. |
| `--output PATH` | Save the run as a NumPy archive. Use a filename ending in `.npz`. |

All presets run until stopped by default. Press **Esc** or **Ctrl+C** in
the terminal to stop a run, including when a viewer is open. Closing the
browser tab can leave the web server running.

A stop request takes effect between simulation steps. The simulator waits for the
current control update to finish, closes the viewer and saves the recorded steps.
Open-ended runs without `--output` retain the last 1,024 solve times and a
bounded plot history. Recording keeps the full trajectory in memory, so set
a step limit for long recordings.

## Viewers and CUDA

The web viewer opens MuJoCo Studio in a local browser. On macOS, launch
the native viewer with `mjpython`. The CUDA environment is available on Linux.

| Platform | Command |
| --- | --- |
| macOS or Linux, web | `pixi run mppi franka --viewer web` |
| macOS, native | `pixi run mjpython -m mppi franka --viewer native` |
| Linux, native | `pixi run mppi franka --viewer native` |
| Linux, CUDA | `pixi run -e cuda mppi half_cheetah_vel --steps 600` |

## Live plots

```bash
pixi run mppi quadrotor_obstacles --viewer web
pixi run mppi franka --viewer web --plot-seconds 10
```

In MuJoCo Studio, **Live plots** opens on the right beside **Inspector**.
Click a heading to expand or collapse a chart, or click a legend label to
hide a trace. Reopen the tab from **Plugins → Live plots**. The left Options
panel starts hidden to leave room for the scene. Toggle it with **Tab**.
The native viewer overlays the main charts on the right edge.

Plots use simulation time in both sync and async modes. Commands include
feedback corrections and input limits. On the Crazyflie, expand **Rotor
thrust** to see the four forces after allocation and clipping. **Solve time**
shows the most recently completed control update, including compilation on
the first call.

The default history spans five seconds. Set `plot_seconds` under
`[simulation]` to change the window, or use `--plot-seconds 0` to hide
the plots. The viewer stores up to 1,000 samples at up to 100 Hz and
refreshes at the viewer frame rate. Headless runs skip plotting.

## Synchronous and asynchronous control

Set `mode = "sync"` or `mode = "async"` in the preset's `[simulation]` table.
The command-line option takes precedence over the file.

```bash
pixi run mppi quadrotor --mode sync --steps 200 --output sync.npz
pixi run mppi quadrotor --mode async --steps 200 --output async.npz
```

**Synchronous control** is the default. At the start of each control
period, MuJoCo waits for the controller to finish. It then applies the
new command for `substeps` simulation steps. Without a viewer, the
simulation runs as fast as possible. With a viewer, it waits as needed
to match real time.

**Asynchronous control** waits for the first command so that compilation
finishes before the simulation starts. After that, MuJoCo aims to run in
real time, even without a viewer. It keeps applying the previous command
and feedback gain while the controller computes the next ones.

At each simulation step, the simulator checks for a completed solve.
When a result is available, it applies the command and gain and restarts
the nominal trajectory from the measured state. After the first solve,
each command arrives at least one simulation step after sampling the state.

If a solve is in progress at the start of a control period, the simulator
skips that update. The next solve uses the latest state and reference.
Variations in solve time can affect the trajectory even with a fixed seed.

In both modes, reaching the step limit gives `steps * substeps` simulation steps.
Stopping early can leave a partial control period. The displayed median omits
the first solve. For open-ended runs without recording, the median
uses the most recent 1,024 solves once the history fills.

From Python, omit `SimulationConfig.steps` for an open-ended run. For example,
pass `should_stop=event.is_set` to `run` and call `event.set()` from another
thread. Use `record=False` to keep only a summary. The Python API
returns the full trajectory by default.

## Inspect a saved trajectory

The async example above writes `async.npz`. Each simulation step uses one
command. The archive includes the initial state, so `states` has one more
row than `controls`.

| Key | Contents |
| --- | --- |
| `dt`, `substeps`, `mode` | Seconds per simulation step, simulation steps per control period and scheduling mode |
| `states` | Initial state and the state after each simulation step |
| `controls` | Commands after feedback and input limits. Franka records filtered servo targets. |
| `rotor_thrusts` | Crazyflie only. Four rotor forces in newtons after allocation and clipping. |
| `solve_ms` | Time to compute each command in milliseconds. The first value includes compilation. |
| `solve_ticks` | Zero-based control period when each solve started |
| `command_ticks` | Index of the control period that produced each applied command |

An asynchronous solve can finish after the final simulation step. Use
`command_ticks` to calculate the age of the applied command in simulation time.

```python
import numpy as np

run = np.load("async.npz")
physics_ticks = np.arange(len(run["controls"]))
age = (physics_ticks - run["command_ticks"] * run["substeps"]) * run["dt"]
```
