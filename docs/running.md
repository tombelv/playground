# Running and recording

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

The playground has its own Pixi environment, even if you have already
installed `sbmpc`. With CUDA enabled, the controller runs on the GPU
and MuJoCo simulates the robot on the CPU.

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

The playground [selects the Warp device](../mppi/_warp.py) from the first
JAX device. On a single GPU, the two checks should print the GPU model
and `cuda:0`.

If JAX reports `cpu`, check which Python interpreter you are running.
The CUDA environment uses `.pixi/envs/cuda/bin/python`. On a cluster,
run `nvidia-smi` inside the job and check `CUDA_VISIBLE_DEVICES`.
A system CUDA installation on `LD_LIBRARY_PATH` can also override the
libraries installed by Pixi.

To see why JAX failed to initialize CUDA, request it explicitly.

```bash
JAX_PLATFORMS=cuda pixi run -e cuda python -c "import jax; print(jax.devices())"
```

If JAX finds the GPU but Warp fails, check the driver version. The
Warp wheel requires a newer driver than the JAX CUDA 12 plugin.
`pixi run -e cuda test tests/test_warp_rollout.py` tests both together.

## Viewers

| Viewer | Command |
| --- | --- |
| Web | `pixi run mppi franka --viewer web --plot-seconds 10` |
| Native on macOS | `pixi run mjpython -m mppi franka --viewer native` |
| Native on Linux | `pixi run mppi franka --viewer native` |

`--plot-seconds` uses simulation time. Zero disables plotting. The
history is capped at 1,000 points and 100 Hz, independent of viewer FPS.

## Synchronous and asynchronous control

In `sync` mode MuJoCo waits for each solve. With the viewer open, the
simulation tries to keep up with real time. Headless runs go as fast as
the controller and physics allow.

In `async` mode MuJoCo waits for the first solve so that compilation
finishes before the clock starts. It then runs in real time, even
without a viewer. If a solve takes longer than one control period, the
simulator keeps the current command and skips the next update. It never
queues solves.

The simulator checks for a result before each physics step. This adds
at least one step of delay after the first solve. When the result includes
a feedback gain, the nominal trajectory starts from the measured state
at the time the command takes effect. The simulator applies the feedback
correction before clipping and filtering the command.

## Inspect a saved trajectory

With `--output`, the simulator keeps the trajectory in memory and writes
the NumPy archive when the run ends. Here $P$ counts physics steps and
$S$ counts solves.

| Key | Rows | Contents |
| --- | --- | --- |
| `states` | $P+1$ | Includes the initial observation |
| `controls` | $P$ | Applied commands, after clipping and any plant filtering |
| `rotor_thrusts` | $P$ | Crazyflie only, four clipped forces in N |
| `solve_ms` | $S$ | Includes compilation on the first solve |
| `solve_ticks` | $S$ | Control period when each solve started |
| `command_ticks` | $P$ | Source control period for each applied command |
| `dt`, `substeps`, `mode` | Scalars | Physics timestep, steps per period and scheduling mode |

In async mode the last solve may finish too late to apply its command.
The difference between the physics step and the start of the corresponding
solve gives the command age. For the `async.npz` example above, `age` is
in seconds.

```python
import numpy as np

run = np.load("async.npz")
physics_ticks = np.arange(len(run["controls"]))
age = (physics_ticks - run["command_ticks"] * run["substeps"]) * run["dt"]
```

The median printed in the terminal excludes the first solve. For an
unlimited run without `--output`, it covers at most the last 1,024 solves.
