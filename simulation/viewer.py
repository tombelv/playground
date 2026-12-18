from contextlib import contextmanager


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
        import mujoco.viewer

        with mujoco.viewer.launch_passive(
            plant.model, plant.data, show_right_ui=plots is None
        ) as viewer:
            yield _NativePlots(viewer, plots) if plots else viewer
    else:
        raise ValueError(f"Unknown viewer: {mode}")


class _NativePlots:
    def __init__(self, viewer, plots):
        self.viewer = viewer
        self.plots = plots

    def is_running(self):
        return self.viewer.is_running()

    def sync(self):
        from .plots import native_figures

        viewport = self.viewer.viewport
        if viewport is not None:
            self.viewer.set_figures(native_figures(viewport, self.plots))
        self.viewer.sync()
