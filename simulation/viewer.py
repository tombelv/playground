from contextlib import closing, contextmanager


@contextmanager
def open_viewer(mode, plant, *, open_browser=True, plots=None):
    if mode == "none":
        yield None
        return
    if plant.model is None:
        raise ValueError("This example has no MuJoCo scene")
    if mode == "web":
        from mujoco.studio import app, launch_web, viewer_protocol

        config = viewer_protocol.ViewerConfig(
            title="Sampling-based MPC",
            gfx="web",
            private=True,
            open_browser=open_browser,
        )
        # Leave room for the scene between the two sidebars. Tab toggles Options.
        plugins = [app.App(app.Config(show_options=plots is None))]
        if plots:
            from .studio import LivePlots

            plugins.append(LivePlots(plots))
        with launch_web.launch(config, plugins=plugins) as viewer:
            viewer.set_model(plant.model, data=plant.data)
            yield viewer
    elif mode == "native":
        with closing(_NativeViewer(plant, plots)) as viewer:
            yield viewer
    else:
        raise ValueError(f"Unknown viewer: {mode}")


class _NativeViewer:
    def __init__(self, plant, plots):
        import mujoco.viewer

        from .camera import SceneCamera

        self.plots = plots
        self.panel_width = 0
        self.visible = True
        self.camera = SceneCamera(plant)
        self.viewer = mujoco.viewer.launch_passive(
            plant.model, plant.data, key_callback=self._on_key if plots else None
        )
        self._fit_camera(self.viewer.viewport)

    def _fit_camera(self, scene):
        if scene is not None and scene.width > 0 and scene.height > 0:
            with self.viewer.lock():
                self.camera.fit(self.viewer.cam, scene)

    def _on_key(self, key):
        import glfw

        if key == glfw.KEY_F8:
            self.visible = not self.visible

    def close(self):
        self.viewer.close()

    def is_running(self):
        return self.viewer.is_running()

    def sync(self):
        import mujoco as mj

        from .plots import native_figures

        scene = self.viewer.viewport
        self._fit_camera(scene)
        if self.plots is None:
            return self.viewer.sync()
        if not self.visible:
            self.viewer.clear_figures()
        elif scene is not None:
            # MuJoCo gives both panels the same width. Remember it when Tab
            # hides the left panel. With the right panel hidden, this rectangle
            # starts outside the window, so the scene always stays clear.
            self.panel_width = scene.left or self.panel_width
            panel = mj.MjrRect(
                scene.left + scene.width, scene.bottom, self.panel_width, scene.height
            )
            self.viewer.set_figures(native_figures(panel, self.plots))
        self.viewer.sync()
