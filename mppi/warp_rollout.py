"""Evaluate sampled control sequences with MuJoCo Warp dynamics."""

import jax
import jax.numpy as jnp
import mujoco as mj
from sbmpc import BaseObjective

from simulation.runner import SimulationConfig


def prediction_steps(sim: SimulationConfig, substeps: int | None) -> int:
    """Use the plant rate unless the task sets a different prediction rate."""
    if substeps is None:
        return sim.substeps
    if type(substeps) is not int or substeps < 1:
        raise ValueError("Prediction substeps must be a positive integer")
    return substeps


class WarpRollout:
    """Evaluate a plan per world. Scratch buffers belong to one controller."""

    def __init__(
        self,
        model: mj.MjModel,
        objective: BaseObjective,
        num_samples: int,
        substeps: int,
        use_gains: bool = False,
    ) -> None:
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if type(substeps) is not int or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if use_gains and (model.opt.density or model.opt.viscosity):
            raise ValueError(
                "The Warp fork does not support fluid adjoints. Disable use_gains."
            )
        from ._warp import make_operators

        self.forward, self.backward, self._buffers = make_operators(
            model, num_samples, substeps, use_gains
        )
        self.nq = model.nq
        self.nx = model.nq + model.nv
        self.nu = model.nu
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

    def evaluate(
        self,
        state: jax.Array,
        controls: jax.Array,
        reference: jax.Array,
        *,
        gradients: bool,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Return (N,) costs and optional (N,nq+nv) gradients for a shared [q, v]."""
        if state.shape != (self.nx,):
            raise ValueError(f"Expected state [qpos, qvel] of length {self.nx}")
        if (
            controls.ndim != 3
            or controls.shape[0] != self.n
            or controls.shape[2] != self.nu
        ):
            raise ValueError(f"Expected controls of shape ({self.n}, H, {self.nu})")
        if reference.ndim != 2 or reference.shape[0] != controls.shape[1] + 1:
            raise ValueError("Expected H+1 reference rows")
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
