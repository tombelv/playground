# MuJoCo control playground

[Robot tasks](docs/tasks.md) for [sbmpc](https://github.com/tombelv/sbmpc)
with JAX or MuJoCo Warp prediction and native MuJoCo simulation.

## Quick start

Run from the repository root with [Pixi](https://pixi.sh/) and Git.
**The default environment uses the CPU.** For GPU execution, select
`-e cuda` on both `install` and `run`.

### NVIDIA GPU on Linux x86-64

```bash
nvidia-smi
pixi install -e cuda
pixi run -e cuda python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
pixi run -e cuda mppi franka --steps 200
```

Expect `gpu` and the NVIDIA device name. Franka and HalfCheetah also
require [Warp GPU support](docs/running.md#cuda-setup-and-troubleshooting).

### CPU on Linux x86-64 or Apple silicon

```bash
pixi install
pixi run mppi unicycle --steps 100
```

## Examples

```bash
pixi run mppi quadrotor_obstacles --viewer web
pixi run mppi franka --steps 200 --output franka.npz
pixi run mppi unicycle_cem --steps 100
```

Presets run until **Esc** or **Ctrl+C** in the terminal unless you set
`--steps`. Each step is one control period.

## Documentation

- [Task index](docs/tasks.md) — implementations, presets and MuJoCo interfaces
- [Configuration](docs/configuration.md) — TOML settings and prediction rates
- [Running and recording](docs/running.md) — CUDA, viewers, scheduling and saved arrays
- [Development](docs/development.md) — Python API, task registration and tests
