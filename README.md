# MuJoCo control playground

Run robot simulations with [sbmpc](https://github.com/tombelv/sbmpc)
using MPPI, Feedback-MPPI or the cross-entropy method (CEM). The
[seven presets](docs/tasks.md) cover planar motion, arm reaching,
quadrotor flight and locomotion.

## Quick start

Install [Pixi](https://pixi.sh/) and Git, then run these commands from
the `playground` directory.

```bash
pixi install --locked
pixi run mppi unicycle --steps 100
```

The unicycle tracks a target pose for 100 control periods. The simulation
runs without a viewer and prints the median solve time and final state.

## Run a simulation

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
