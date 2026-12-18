# MuJoCo control playground

Run robot simulations with [sbmpc](https://github.com/tombelv/sbmpc)
using MPPI, Feedback-MPPI or the cross-entropy method (CEM). The
[seven presets](docs/tasks.md) cover planar motion, arm reaching,
quadrotor flight and locomotion.

## Quick start

Install [Pixi](https://pixi.sh/) and Git, then choose an environment
from the `playground` directory. **The default environment uses the CPU,
even on a machine with an NVIDIA GPU.**

### NVIDIA GPU on Linux x86-64

Use `-e cuda` for both installation and execution. Installing the CUDA
environment leaves the default environment unchanged.

```bash
nvidia-smi
pixi install --locked -e cuda
pixi run -e cuda python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
pixi run -e cuda mppi unicycle --steps 100
```

The Python command should print `gpu` and the NVIDIA device name.
See [CUDA setup and troubleshooting](docs/running.md#cuda-setup-and-troubleshooting)
for driver requirements and device checks.

### CPU on Linux x86-64 or Apple silicon

```bash
pixi install --locked
pixi run mppi unicycle --steps 100
```

The unicycle tracks a target pose for 100 control periods. The simulation
runs without a viewer and prints the median solve time and final state.

## Run a simulation

For GPU execution, use `pixi run -e cuda mppi` in the examples below.

To watch a Crazyflie track a circular path among moving obstacles, open
the web viewer.

```bash
pixi run mppi quadrotor_obstacles --viewer web
```

Press **Esc** or **Ctrl+C** in the terminal to stop. All presets run
until stopped unless you specify `--steps`.

To record four seconds of Franka Panda motion, save the trajectory as a
NumPy archive.

```bash
pixi run mppi franka --steps 200 --output franka.npz
```

To run the unicycle with CEM, select the `unicycle_cem` preset.

```bash
pixi run mppi unicycle_cem --steps 100
```

## Documentation

- [Robot tasks](docs/tasks.md) — presets, robot models, commands and cost weights
- [Configuration](docs/configuration.md) — TOML settings, control rates and sampling
- [Running and recording](docs/running.md) — command-line options, viewers, CUDA and saved trajectories
- [Development](docs/development.md) — Python examples, custom tasks, tests and licenses
