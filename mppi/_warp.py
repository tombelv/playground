"""Bind a control interval and its state derivative to JAX via Warp."""

import jax
import mujoco as mj
import mujoco_warp as mjw
import warp as wp

Matrix = wp.array2d[wp.float32]


def make_operators(model: mj.MjModel, n: int, substeps: int, feedback: bool):
    """Capture physics once. Only (q,v,u) vary for these autonomous, stateless actuators."""
    if model.na:
        raise ValueError("The rollout state needs actuator activation for this model")
    wp.init()
    device = wp.device_from_jax(jax.devices()[0])
    with wp.ScopedDevice(device):
        m = mjw.put_model(model)
        d, out = (mjw.make_data(model, nworld=n) for _ in range(2))
        bc = mjw.create_backward_context(m, d) if feedback else None

        # Graph replay uses fixed addresses, so retain the backing allocations.
        buffers = (m, d, out, bc)

        def advance():
            mjw.step(m, d, out, bc=bc)

        def capture(fn):
            fn()
            with wp.ScopedCapture(device=device) as cap:
                fn()
            return cap.graph

        # Cross the JAX/Warp boundary once per control interval. Store only
        # q and v at substep boundaries when the reverse sweep will need them.
        rows = n * (substeps + 1) if feedback else n
        qs = wp.empty((rows, model.nq), dtype=float)
        vs = wp.empty((rows, model.nv), dtype=float)

        def interval():
            for j in range(substeps):
                if feedback:
                    wp.copy(qs[j * n : (j + 1) * n], d.qpos)
                    wp.copy(vs[j * n : (j + 1) * n], d.qvel)
                advance()
                if j + 1 < substeps:
                    wp.copy(d.qpos, out.qpos)
                    wp.copy(d.qvel, out.qvel)
            wp.copy(qs[rows - n :], out.qpos)
            wp.copy(vs[rows - n :], out.qvel)

        graph = capture(interval)

        def forward(q: Matrix, v: Matrix, u: Matrix, y: Matrix, z: Matrix):
            wp.copy(d.qpos, q)
            wp.copy(d.qvel, v)
            wp.copy(d.ctrl, u)
            wp.capture_launch(graph)
            wp.copy(y, qs)
            wp.copy(z, vs)

        def bind(fn, outputs):
            return wp.jax_callable(
                fn,
                num_outputs=2,
                output_dims=outputs,
                graph_mode=wp.JaxCallableGraphMode.NONE,
            )

        primal = bind(forward, {"y": (rows, model.nq), "z": (rows, model.nv)})
        if not feedback:
            return primal, None, buffers

        gq = wp.zeros_like(d.qpos, requires_grad=False)
        gv = wp.zeros_like(d.qvel, requires_grad=False)

        def adjoint():
            with wp.Tape() as tape:
                advance()
            tape.backward(grads={out.qpos: wp.clone(gq), out.qvel: wp.clone(gv)})
            wp.copy(gq, d.qpos.grad)
            wp.copy(gv, d.qvel.grad)
            tape.zero()

        def reverse_interval():
            for j in reversed(range(substeps)):
                wp.copy(d.qpos, qs[j * n : (j + 1) * n])
                wp.copy(d.qvel, vs[j * n : (j + 1) * n])
                adjoint()

        backward_graph = capture(reverse_interval)

        def backward(
            q: Matrix,
            v: Matrix,
            u: Matrix,
            dy: Matrix,
            dz: Matrix,
            dq: Matrix,
            dv: Matrix,
        ):
            wp.copy(qs, q)
            wp.copy(vs, v)
            wp.copy(d.ctrl, u)
            wp.copy(gq, dy)
            wp.copy(gv, dz)
            wp.capture_launch(backward_graph)
            wp.copy(dq, gq)
            wp.copy(dv, gv)

        return (
            primal,
            bind(backward, {"dq": (n, model.nq), "dv": (n, model.nv)}),
            buffers,
        )
