# MuJoCo playground

MuJoCo examples for [sbmpc](https://github.com/tombelv/sbmpc).
We use MuJoCo Warp for the Panda and HalfCheetah predictions and
JAX models for the Crazyflie and the unicycle.

## Installation

You'll need [Pixi](https://pixi.sh/) and Git. Run the commands below
from the `playground` directory.

### CPU (Linux x86-64 or Apple silicon)

```bash
pixi install
pixi run mppi unicycle --steps 100
```

### CUDA (Linux x86-64)

Pixi uses the CPU environment by default, even with an NVIDIA GPU.
Include `-e cuda` each time you run an example.

```bash
pixi install -e cuda
pixi run -e cuda python -c "import jax; print(jax.devices())"
pixi run -e cuda mppi franka --steps 200
```

If JAX lists only CPU devices, or if the unicycle runs on the GPU but
Franka fails, check the [JAX and Warp driver requirements](docs/running.md#cuda-setup-and-troubleshooting).

## Examples

```bash
pixi run mppi quadrotor_obstacles --viewer web
pixi run mppi franka --steps 200 --output franka.npz
pixi run mppi unicycle_cem --steps 100
```

`--steps` counts control periods (4 s for the Panda example).
Without a step limit, press Esc or Ctrl+C in the terminal to stop.

The [task index](docs/tasks.md) links the presets to their implementations.
To run a local copy, use `pixi run mppi path/to/config.toml`.

- [Configuration](docs/configuration.md)
- [Viewers, control timing and recordings](docs/running.md)
- [Python interface and adding a task](docs/development.md)
