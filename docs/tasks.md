# Task index

[Quick start](../README.md) · [Configuration](configuration.md) · [Running and recording](running.md)

| Task implementation | TOML presets | MuJoCo interface |
| --- | --- | --- |
| [Panda reaching](../mppi/franka.py) | [franka](../mppi/configs/franka.toml) | [Joint position servos](../simulation/plant.py) |
| [Unicycle pose tracking](../mppi/unicycle.py) | [unicycle](../mppi/configs/unicycle.toml), [unicycle_cem](../mppi/configs/unicycle_cem.toml) | [Planar velocity servos](../simulation/plant.py) |
| [Crazyflie position tracking](../mppi/quadrotor.py) | [quadrotor](../mppi/configs/quadrotor.toml) | [Rotor allocation](../simulation/crazyflie.py) |
| [Crazyflie obstacle avoidance](../mppi/quadrotor_obstacles.py) | [quadrotor_obstacles](../mppi/configs/quadrotor_obstacles.toml) | [Rotor allocation](../simulation/crazyflie.py) |
| [HalfCheetah tracking](../mppi/locomotion.py) | [half_cheetah_pos](../mppi/configs/half_cheetah_pos.toml), [half_cheetah_vel](../mppi/configs/half_cheetah_vel.toml) | [Joint motors](../models/dm_control/cheetah.xml) |
