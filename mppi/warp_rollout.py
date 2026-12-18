"""Fixed-size MuJoCo Warp worlds, driven from JAX through Warp FFI."""

import jax
import jax.numpy as jnp
import mujoco_warp as mjw
import warp as wp

Matrix = wp.array2d[wp.float32]


def _operators(model, n, substeps, feedback):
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


class WarpRollout:
    """Evaluate a plan per world. Scratch buffers belong to one controller."""

    def __init__(self, model, objective, num_samples, substeps, use_gains=False):
        if use_gains and (model.opt.density or model.opt.viscosity):
            raise ValueError(
                "The Warp fork does not support fluid adjoints. Disable use_gains."
            )
        self.forward, self.backward, self._buffers = _operators(
            model, num_samples, substeps, use_gains
        )
        self.nq = model.nq
        self.n = num_samples
        self.dt = model.opt.timestep * substeps
        self.stage = jax.vmap(objective.cost_and_constraints, in_axes=(0, 0, None))
        self.terminal = jax.vmap(
            objective.final_cost_and_constraints, in_axes=(0, None)
        )
        self.stage_grad = jax.vmap(
            jax.grad(objective.cost_and_constraints), in_axes=(0, 0, None)
        )
        self.terminal_grad = jax.vmap(
            jax.grad(objective.final_cost_and_constraints), in_axes=(0, None)
        )

    def evaluate(self, state, controls, reference, *, gradients):
        if controls.shape[0] != self.n:
            raise ValueError("Warp world count must equal num_samples")
        if gradients and self.backward is None:
            raise ValueError("Construct WarpRollout with use_gains=True")

        def split(x):
            return x[:, : self.nq], x[:, self.nq :]

        def advance(x, ur):
            u, r = ur

            y, z = self.forward(*split(x), u)
            end = jnp.concatenate([y[-self.n :], z[-self.n :]], axis=1)
            return end, (self.stage(x, u, r), (y, z) if gradients else None)

        initial = jnp.broadcast_to(state, (self.n, state.size))
        actions = controls.swapaxes(0, 1)
        final, (stages, history) = jax.lax.scan(
            advance, initial, (actions, reference[:-1])
        )
        costs = self.dt * (stages.sum(axis=0) + self.terminal(final, reference[-1]))
        if not gradients:
            return costs, None

        # One independent cotangent per world. Never materialize a batch Jacobian.
        def reverse(g, row):
            states, u, r = row

            dq, dv = self.backward(*states, u, *split(g))
            x = jnp.concatenate([a[: self.n] for a in states], axis=1)
            dx = jnp.concatenate([dq, dv], axis=1)
            return dx + self.stage_grad(x, u, r), None

        g0, _ = jax.lax.scan(
            reverse,
            self.terminal_grad(final, reference[-1]),
            (history, actions, reference[:-1]),
            reverse=True,
        )
        return costs, self.dt * g0
