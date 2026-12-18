import jax.numpy as jnp
import mujoco as mj
import numpy as np
from sbmpc import DiscreteModel, JaxRollout, QuadraticCost, QuadraticObjective

from simulation.crazyflie import CrazyfliePlant
from simulation.plant import scene_path

from .geometry import quat2rotm, quat_inverse, quat_product


def prediction_step(plant) -> DiscreteModel:
    """Free-flight predictor with the native robot's body-frame actuator gears."""
    model = plant.model
    allocation = jnp.asarray(plant.allocation)
    max_thrust = plant.max_thrust
    body = model.body("cf2")
    mass = float(body.mass[0])
    inertia = jnp.asarray(body.inertia)
    gravity = jnp.asarray(model.opt.gravity)
    gear = jnp.asarray(model.actuator_gear)

    # One free-flight step per command. MuJoCo integrates drag and contacts
    # at the physics rate. Both models apply the same rotor saturation.
    def step(x, u, dt):
        q, omega = x[3:7], x[10:13]
        forces = jnp.clip(allocation @ u, 0, max_thrust)
        wrench = forces @ gear
        acceleration = gravity + quat2rotm(q) @ wrench[:3] / mass
        alpha = (wrench[3:] - jnp.cross(omega, inertia * omega)) / inertia
        # Semi-implicit Euler with a normalized scalar-first quaternion.
        velocity = x[7:10] + dt * acceleration
        omega = omega + dt * alpha
        q = q + 0.5 * dt * quat_product(q, jnp.r_[0.0, omega])
        return jnp.concatenate(
            (x[:3] + dt * velocity, q / jnp.linalg.norm(q), velocity, omega)
        )

    return step


class Objective(QuadraticObjective):
    """Track the reference velocity with a proportional position correction."""

    def __init__(self, velocity, angular_velocity, effort, terminal, position_gain=1.0):
        # Reference rows start with the 13-state target (world position,
        # wxyz quaternion, world velocity, body rates) and four hover inputs.
        # The obstacle task appends sphere centres to this same layout.
        position, attitude, speed, spin = terminal
        super().__init__(
            running=[
                QuadraticCost(
                    lambda x, u, r: x[7:10] - r[7:10] + position_gain * (x[:3] - r[:3]),
                    velocity,
                ),
                QuadraticCost(lambda x, u, r: x[10:13] - r[10:13], angular_velocity),
                QuadraticCost(lambda x, u, r: u - r[13:17], effort),
            ],
            terminal=[
                QuadraticCost(lambda x, r: x[:3] - r[:3], position),
                # Use the vector part of the relative quaternion so the
                # quadratic attitude cost is invariant to quaternion sign.
                QuadraticCost(
                    lambda x, r: quat_product(quat_inverse(x[3:7]), r[3:7])[1:],
                    attitude,
                ),
                QuadraticCost(lambda x, r: x[7:10] - r[7:10], speed),
                QuadraticCost(lambda x, r: x[10:13] - r[10:13], spin),
            ],
        )


def make_plant(spec, initial, center, rotors, extent=1.5, mocap=None):
    plant = CrazyfliePlant(spec, **rotors, mocap=mocap)
    model = plant.model
    model.stat.extent = extent
    model.stat.center[:] = center
    plant.data.qpos[:3] = initial
    mj.mj_forward(model, plant.data)
    return plant


def build(sim, controller, *, scene, initial, target, rotors, weights):
    spec = mj.MjSpec.from_file(str(scene_path(scene)))
    plant = make_plant(spec, initial, np.array(target) / 2, rotors)
    goal = np.r_[target, 1.0, np.zeros(9), plant.hover]
    return (
        plant,
        JaxRollout(prediction_step(plant), Objective(**weights), sim.control_dt),
        lambda i: goal,
    )
