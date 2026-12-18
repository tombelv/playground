"""Crazyflie rotor actuation for the Menagerie rigid body."""

import numpy as np

from .plant import MujocoPlant


class CrazyfliePlant(MujocoPlant):
    """Accept collective thrust (N) and body moments (mN m), drive four rotors (N)."""

    def __init__(self, spec, *, arm_length, thrust_to_torque, max_thrust, mocap=None):
        params = np.array([arm_length, thrust_to_torque, max_thrust])
        if not np.all(np.isfinite(params) & (params > 0)):
            raise ValueError("Rotor parameters must be finite and positive")

        # Crazyswarm2 X layout and rotor order. Each actuator applies its
        # force and moment at the body centre, including reaction torque.
        # https://github.com/IMRCLab/crazyswarm2/blob/71c633c0ca00e89574e53ea3455f7209bbb55aa7/crazyflie_sim/crazyflie_sim/backend/np.py#L65-L74
        a = arm_length / np.sqrt(2)
        k = thrust_to_torque
        moments = [(-a, -a, -k), (-a, a, k), (a, a, -k), (a, -a, k)]
        for i, (motor, moment) in enumerate(zip(spec.actuators, moments, strict=True)):
            motor.name = f"rotor{i + 1}"
            motor.gear = [0, 0, 1, *moment]
            motor.ctrlrange = [0, max_thrust]

        weight = -spec.body("cf2").mass * spec.option.gravity[2]
        if weight > 4 * max_thrust:
            raise ValueError("Insufficient rotor thrust to hover")
        spec.key("hover").ctrl = [weight / 4] * 4
        super().__init__(spec.compile(), key="hover", mocap=mocap)

        # Map rotor forces to controller units. The box bounds are the extrema
        # of individual channels. Simultaneous requests also need motor clipping.
        self.hover = np.array([weight, 0, 0, 0])
        self.max_thrust = max_thrust
        self.mixer = self.model.actuator_gear[:, 2:].T.copy()
        # The controller and recorded controls use N and mN·m. The MuJoCo
        # gears use SI units and the recorded rotor_thrusts are in N.
        self.mixer[1:] *= 1000
        self.allocation = np.linalg.inv(self.mixer)
        self.bounds = (
            np.minimum(self.mixer, 0).sum(axis=1) * max_thrust,
            np.maximum(self.mixer, 0).sum(axis=1) * max_thrust,
        )

    def rotor_thrusts(self, commands):
        return np.clip(commands @ self.allocation.T, 0, self.max_thrust)

    def _actuator_controls(self, data, u):
        return self.rotor_thrusts(u)
