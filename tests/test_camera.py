import mujoco as mj
import numpy as np
import pytest

from mppi.experiment import build, load
from simulation.camera import SceneCamera


@pytest.mark.parametrize("name", ["quadrotor", "quadrotor_obstacles"])
def test_flight_camera_frames_route_and_respects_manual_zoom(name):
    task, sim, cfg = load(name)
    if name == "quadrotor":
        task.update(initial=[-2, 1, 0.5], target=[1, 3, 1.5])
        route = np.array([task["initial"], task["target"]])
    plant, _ = build(task, sim, cfg)
    if name == "quadrotor_obstacles":
        route = plant.mocap(np.linspace(0, 10, 501))[:, 0]
    flight = SceneCamera(plant)
    cam = mj.MjvCamera()
    for width in (320, 1200):
        scene = mj.MjrRect(270, 0, width, 750)
        flight.fit(cam, scene)
        half_fov = np.deg2rad(plant.model.vis.global_.fovy / 2)
        angle = np.arctan(np.tan(half_fov) * min(1, width / scene.height))
        clearance = cam.distance * np.sin(angle) - np.linalg.norm(
            route - cam.lookat, axis=1
        )
        assert clearance.min() >= 0.099

    distance = cam.distance
    plant.data.qpos[0] += 5
    flight.fit(cam, scene)
    assert cam.distance > distance
    cam.distance = 1.0
    flight.fit(cam, scene)
    assert cam.distance == 1.0


@pytest.mark.parametrize("name", ["franka", "unicycle", "unicycle_cem"])
def test_camera_includes_robot_and_goal(name):
    task, sim, cfg = load(name)
    if name != "franka":
        task.update(initial=[-3, 5, 0], target=[2, 1, 3.14])
    plant, _ = build(task, sim, cfg)
    model, data = plant.model, plant.data
    if name == "franka":
        start = data.body("attachment").xpos
        goal = np.array(task["target"])
    else:
        start = np.r_[task["initial"][:2], 0]
        goal = np.r_[task["target"][:2], 0]
    camera = SceneCamera(plant)
    cam = mj.MjvCamera()
    scene = mj.MjrRect(0, 0, 360, 720)
    camera.fit(cam, scene)
    np.testing.assert_allclose(cam.lookat, (start + goal) / 2)
    half_angle = np.arctan(0.5 * np.tan(np.deg2rad(model.vis.global_.fovy / 2)))
    radius = cam.distance * np.sin(half_angle)
    robot = model.geom_bodyid != 0
    edges = np.linalg.norm(data.geom_xpos[robot] - cam.lookat, axis=1)
    assert (edges + model.geom_rbound[robot]).max() < radius
    assert np.linalg.norm(goal - cam.lookat) < radius


@pytest.mark.parametrize("name", ["half_cheetah_pos", "half_cheetah_vel"])
def test_cheetah_camera_follows_horizontal_motion(name):
    plant, _ = build(*load(name))
    model, data = plant.model, plant.data
    assert model.vis.global_.cameraid == model.camera("side").id
    camera = SceneCamera(plant)
    cam = mj.MjvCamera()
    scene = mj.MjrRect(0, 0, 660, 780)
    camera.fit(cam, scene)
    height, distance = cam.lookat[2], cam.distance
    for x, z in [(3, -0.1), (12, 0), (-1, -0.2)]:
        data.qpos[:2] = [x, z]
        mj.mj_forward(model, data)
        camera.fit(cam, scene)
        np.testing.assert_allclose(cam.lookat, [x, 0, height])
        assert cam.distance == distance

    cam.lookat[0] += 0.3
    cam.distance = 2
    data.qpos[0] = 20
    mj.mj_forward(model, data)
    camera.fit(cam, scene)
    assert cam.lookat[0] == pytest.approx(20.3)
    assert cam.distance == 2
