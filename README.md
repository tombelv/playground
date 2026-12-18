# Control playground

Run MPPI, Feedback-MPPI and CEM experiments in MuJoCo. Start with a
unicycle, fly a Crazyflie, move a Franka arm or control HalfCheetah.

## First run

Install [Pixi](https://pixi.sh/) and Git. You only need to clone this
repository. Pixi downloads [sbmpc](https://github.com/tombelv/sbmpc)
and the [MuJoCo Warp fork](https://github.com/tombelv/mujoco_warp/tree/differentiability)
from GitHub.

From the `playground` directory, run the unicycle without a viewer.
The model is included in the repository.

```bash
pixi install --locked
pixi run mppi unicycle --steps 100
```

The terminal prints the median solve time and final state. The first
solve includes compilation. Crazyflie and Franka download their models
on first use.

## Try another experiment

Watch the Crazyflie avoid moving obstacles in MuJoCo Studio.

```bash
pixi run mppi quadrotor_obstacles --viewer web
```

Press **Esc** or **Ctrl+C** in the terminal where you started the simulation to stop. Presets
run until stopped unless you pass `--steps`.

Record four seconds of Franka reaching, or run the unicycle with CEM.

```bash
pixi run mppi franka --steps 200 --output franka.npz
pixi run mppi unicycle_cem --steps 100
```

## Documentation

- [Configuration](docs/configuration.md) explains the TOML tables, controller parameters and simulation timing.
- [Robot tasks](docs/tasks.md) lists all presets, model files, targets and cost weights.
- [Running and recording](docs/running.md) covers CLI flags, viewers, CUDA, live plots and saved arrays.
- [Development](docs/development.md) covers custom tasks, prediction models, tests and licenses.
