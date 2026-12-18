"""Circular tracking with oncoming obstacles driven by the same simulation clock."""

import jax.numpy as jnp
import mujoco as mj
import numpy as np
from sbmpc import JaxRollout, QuadraticCost

from simulation.plant import scene_path

from . import quadrotor


class MovingObstacles(quadrotor.Objective):
    def __init__(self, distance, avoidance, **weights):
        super().__init__(**weights)

        def proximity(x, r):
            def intrusion(center):
                squared = sum((x[i] - center[i]) ** 2 for i in range(3))
                # Keep the derivative finite at the center of a sphere.
                return jnp.maximum(distance - jnp.sqrt(squared + 1e-10), 0.0)

            # JAX unrolls the fixed set of spheres at trace time. This avoids
            # a batched (samples, spheres, 3) reduction and its pullback.
            return jnp.stack([intrusion(center) for center in r[17:].reshape(-1, 3)])

        self.running += (QuadraticCost(lambda x, u, r: proximity(x, r), avoidance),)
        self.terminal += (QuadraticCost(proximity, avoidance),)


def radial(angle):
    return np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=-1)


class Course:
    def __init__(self, *, center, radius, period, ramp_time, turns, offsets):
        if radius <= 0 or period <= 0 or ramp_time <= 0:
            raise ValueError("Circle radius, period and ramp_time must be positive")
        if len(offsets) == 0 or np.shape(offsets) != (len(offsets), 2):
            raise ValueError("Provide a radial and vertical offset per obstacle")
        self.center = np.asarray(center)
        self.radius = radius
        self.rate = 2 * np.pi / period
        self.ramp_time = ramp_time
        self.turns = turns
        radial_offsets, self.heights = np.vstack(([0.0, 0.0], offsets)).T
        self.radii = radius + radial_offsets
        n = len(offsets)
        self.phases = 2 * np.pi * (np.arange(n) + 0.5) / n

    def angle(self, t):
        # Integrate a linear speed ramp so the drone starts from hover.
        return self.rate * (
            np.maximum(t - self.ramp_time, 0)
            + np.minimum(t, self.ramp_time) ** 2 / (2 * self.ramp_time)
        )

    def positions(self, t):
        """Mocap order is the target followed by the moving spheres."""
        angle = self.angle(t)[..., None]
        angles = np.concatenate((angle, self.phases + self.turns * angle), axis=-1)
        pos = self.center + self.radii[:, None] * radial(angles)
        pos[..., 2] += self.heights
        return pos

    def velocity(self, t):
        speed = self.radius * self.rate * np.minimum(t / self.ramp_time, 1.0)
        return speed[..., None] * radial(self.angle(t) + np.pi / 2)

    def add_visuals(self, spec, radius):
        def sphere(body, pos, size, rgba):
            body.add_geom(
                type=mj.mjtGeom.mjGEOM_SPHERE,
                pos=pos,
                size=[size, 0, 0],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )

        for point in self.center + self.radius * radial(
            np.linspace(0, 2 * np.pi, 64, endpoint=False)
        ):
            sphere(spec.worldbody, point, 0.006, [0.2, 0.9, 1, 1])
        target = spec.worldbody.add_body(name="target", mocap=True)
        sphere(target, [0, 0, 0], 0.018, [0.1, 1, 0.4, 1])
        for i in range(len(self.phases)):
            body = spec.worldbody.add_body(name=f"obstacle{i}", mocap=True)
            sphere(body, [0, 0, 0], radius, [1, 0.1, 0.2, 1])


def build(sim, controller, *, scene, circle, obstacles, rotors, weights):
    course = Course(**circle, turns=obstacles["turns"], offsets=obstacles["offsets"])
    spec = mj.MjSpec.from_file(str(scene_path(scene)))
    course.add_visuals(spec, obstacles["radius"])
    plant = quadrotor.make_plant(
        spec,
        course.positions(0.0)[0],
        course.center,
        rotors,
        extent=3 * course.radius,
        mocap=course.positions,
    )
    # The spheres have no MuJoCo contacts. The cost measures clearance
    # from the drone centre to the sphere surface and omits the drone radius.
    objective = MovingObstacles(
        obstacles["radius"] + obstacles["penalty_range"], **weights
    )

    def reference(i):
        # Anchor the window to the simulation clock, including skipped
        # control periods in async mode. The last row is the terminal target.
        t = sim.control_dt * (i + np.arange(controller.horizon + 1))
        positions = course.positions(t)
        ref = np.zeros((len(t), 17 + 3 * len(course.phases)))
        ref[:, :3] = positions[:, 0]
        ref[:, 3] = 1.0
        ref[:, 7:10] = course.velocity(t)
        ref[:, 13:17] = plant.hover
        ref[:, 17:] = positions[:, 1:].reshape(len(t), -1)
        return ref

    return (
        plant,
        JaxRollout(quadrotor.prediction_step(plant), objective, sim.control_dt),
        reference,
    )
