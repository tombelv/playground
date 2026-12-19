"""Frame the task in the native viewer's available 3D viewport."""

from math import atan, radians, sin, tan

import mujoco as mj
import numpy as np

from .crazyflie import CrazyfliePlant
from .plant import is_half_cheetah


class SceneCamera:
    def __init__(self, plant):
        model = plant.model
        self.data = plant.data
        self.center = model.stat.center.copy()
        self.radius = model.stat.extent / 2
        view = model.vis.global_
        self.tan_half_fovy = tan(radians(view.fovy) / 2)
        self.angles = (view.azimuth, view.elevation)
        self.distance = None
        self.track_x = is_half_cheetah(model)
        self.drone = isinstance(plant, CrazyfliePlant)
        if self.track_x:
            # Keep the ground level and leave room for fully extended legs.
            self.center[2] *= 0.5
            self.angles = (90, -8)
            self.radius *= 1.2
        elif self.drone:
            # Both flight paths start at their outer edge.
            self.radius = max(
                0.4, 1.5 * np.linalg.norm(self.data.qpos[:3] - self.center)
            )
            self.angles = (90, -45)

        # Exclude scenery such as the ground plane from the robot's bounds.
        self.geoms = np.flatnonzero(model.geom_bodyid != 0)
        self.sizes = model.geom_rbound[self.geoms]

    def _required_radius(self):
        if self.drone:
            return np.linalg.norm(self.data.qpos[:3] - self.center) + 0.1
        offsets = self.data.geom_xpos[self.geoms] - self.center
        edges = np.linalg.norm(offsets, axis=1) + self.sizes
        return 1.1 * edges.max(initial=0)

    def fit(self, cam, scene):
        if cam.type != mj.mjtCamera.mjCAMERA_FREE:
            return
        if self.distance is None:
            cam.azimuth, cam.elevation = self.angles
            cam.lookat[:] = self.center
        if self.track_x:
            # Follow translation without bobbing with every stride. Preserve
            # any manual camera offset and keep tracking after a manual zoom.
            x = self.data.qpos[0]
            cam.lookat[0] += x - self.center[0]
            self.center[0] = x
        if self.distance is not None and (
            cam.distance != self.distance or not np.allclose(cam.lookat, self.center)
        ):
            return
        # Keep the widest framing needed so far as the robot changes pose.
        self.radius = max(self.radius, self._required_radius())
        aspect = scene.width / scene.height
        half_angle = atan(self.tan_half_fovy * min(aspect, 1.0))
        self.distance = self.radius / sin(half_angle)
        cam.distance = self.distance
