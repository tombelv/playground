# Running and recording

[Quick start](../README.md) · [Configuration](configuration.md) · [Task index](tasks.md)

```bash
pixi run mppi --help
pixi run mppi unicycle --steps 100
pixi run mppi mppi/configs/quadrotor.toml --mode async --steps 200 --output async.npz
```

`--steps` counts control periods. `--forever` overrides a TOML step limit.
Press **Esc** or **Ctrl+C** in the terminal to finish the active solve
and save a partial recording. Closing the browser tab can leave the
simulation running.

## CUDA setup and troubleshooting

Install the `cuda` environment in `playground`. A separate `sbmpc`
checkout has its own Pixi environments. The GPU runs prediction and
optimization. Native MuJoCo simulation runs on the CPU.

| Linux x86-64 component | Required hardware and driver |
| --- | --- |
| [JAX CUDA 12](https://docs.jax.dev/en/latest/installation.html) for all tasks | Compute capability ≥ 5.2, driver ≥ 525 |
| [Warp 1.20.1 CUDA 13](https://github.com/NVIDIA/warp/tree/v1.20.1#installing) for Franka and HalfCheetah | Compute capability ≥ 7.5, driver ≥ 580 |

```bash
nvidia-smi
pixi install -e cuda
pixi run -e cuda python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
pixi run -e cuda python -c "import jax, warp as wp; print(wp.device_from_jax(jax.devices()[0]))"
pixi run -e cuda mppi franka --steps 200
```

[JAX and Warp](../mppi/_warp.py) use the same device. Expect `gpu` and
the model name from JAX, then a device such as `cuda:0` from Warp.

- **CPU selected** — use `-e cuda` on every run or select
  `.pixi/envs/cuda/bin/python` in the IDE. Check GPU visibility in the
  same container or compute job, including `CUDA_VISIBLE_DEVICES`.
- **JAX initialization** — check `JAX_PLATFORMS` and conflicting libraries
  in `LD_LIBRARY_PATH`. To surface initialization errors, run
  `JAX_PLATFORMS=cuda pixi run -e cuda python -c "import jax; print(jax.devices())"`.
- **Only Warp fails** — verify the driver against the Warp row above and
  run `pixi run -e cuda test tests/test_warp_rollout.py`.

## Viewers

| Viewer | Command |
| --- | --- |
| Web | `pixi run mppi franka --viewer web --plot-seconds 10` |
| Native on macOS | `pixi run mjpython -m mppi franka --viewer native` |
| Native on Linux | `pixi run mppi franka --viewer native` |

`--plot-seconds` uses simulation time. Zero disables plotting. The
history is capped at 1,000 points and 100 Hz, independent of viewer FPS.

## Synchronous and asynchronous control

Both modes wait for the first solve, including compilation.

| Behaviour | `sync` (default) | `async` |
| --- | --- | --- |
| Simulation clock | Unpaced headless, real-time target with a viewer | Real-time target in both cases |
| Solve in progress | Physics waits | Physics continues with the active command and gain |
| Next control period | Always solve | Skip the update if the worker is busy |
| Command application | Start of the control period | First physics step after completion |

In `async` mode, each solve after the first incurs at least one physics
step of delay. On receipt of a gain, the simulator initializes the nominal
trajectory from the state at **application time**. Feedback corrections
precede input clipping and any task-specific filtering.

## Inspect a saved trajectory

`--output` retains the full trajectory in memory until the run ends.
For $P$ physics steps and $S$ solves, the NumPy archive uses the following indexing.

| Key | Rows | Convention |
| --- | --- | --- |
| `states` | $P+1$ | Includes the initial observation |
| `controls` | $P$ | Applied commands, after clipping and any plant filtering |
| `rotor_thrusts` | $P$ | Crazyflie only, four clipped forces in N |
| `solve_ms` | $S$ | Includes compilation on the first solve |
| `solve_ticks` | $S$ | Control period when each solve started |
| `command_ticks` | $P$ | Source control period for each applied command |
| `dt`, `substeps`, `mode` | Scalars | Physics timestep, steps per period and scheduling mode |

An async solve can finish after the final physics step. Use `command_ticks`
to recover command age in seconds for the recording above.

```python
import numpy as np

run = np.load("async.npz")
physics_ticks = np.arange(len(run["controls"]))
age = (physics_ticks - run["command_ticks"] * run["substeps"]) * run["dt"]
```

The terminal median excludes the first solve. Open-ended runs without
`--output` retain at most 1,024 solve times.
