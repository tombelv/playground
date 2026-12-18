# Control playground

Run MPPI, Feedback-MPPI and CEM experiments in MuJoCo. Start with a
unicycle, fly a Crazyflie, move a Franka arm or control HalfCheetah.

## First run

With [Pixi](https://pixi.sh/) and Git installed, run the unicycle
from the `playground` directory.

```bash
pixi install --locked
pixi run mppi unicycle --steps 100
```

The terminal prints the median solve time and final state.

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
