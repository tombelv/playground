"""MuJoCo Studio plugin, imported only for the web viewer."""

from mujoco.studio import messages, plugin
from mujoco.studio.dear_imgui import dear_imgui as ui
from mujoco.studio.implot import implot as plot


class LivePlots(plugin.ViewerPlugin):
    def __init__(self, history):
        self.history = history

    @messages.handler
    def on_gui(self, event: messages.BuildGuiEvent):
        self.submit_hosted_gui(
            "Live plots", self.draw, shape_hint=plugin.GuiShapeHint.TALL
        )

    def draw(self):
        frame = self.history.frame
        if frame is None:
            ui.TextDisabled("Waiting for the first control input")
            return
        time = frame[0]
        end = max(time[-1], self.history.seconds)
        ui.TextDisabled(f"Simulation time   {time[-1]:.2f} s")
        for chart in self.history.charts:
            flags = ui.TreeNodeFlags.DefaultOpen if chart.expanded else 0
            if not ui.CollapsingHeader(chart.title, flags):
                continue
            if plot.BeginPlot(
                "##" + chart.title, ui.Vec2(-1, 10 * ui.GetTextLineHeight())
            ):
                plot.SetupAxisLimits(
                    plot.Axis.Y1, *chart.limits(frame), plot.Cond.Always
                )
                plot.SetupAxisLimits(
                    plot.Axis.X1, end - self.history.seconds, end, plot.Cond.Always
                )
                plot.SetupAxisFormat(plot.Axis.X1, "%.1fs")
                plot.SetupLegend(
                    plot.Location.South,
                    int(plot.LegendFlags.Outside) | int(plot.LegendFlags.Horizontal),
                )
                for i, label in enumerate(chart.labels):
                    plot.PlotLine(label, time, frame[chart.start + i])
                plot.EndPlot()
