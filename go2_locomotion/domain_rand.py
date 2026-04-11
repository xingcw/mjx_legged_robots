"""Domain randomization for sim-to-real transfer.

Randomizes physics parameters at episode reset and adds per-step noise
to observations and actions. All operations are pure JAX for TPU compatibility.
"""

from typing import Any

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx


def create_randomizer(
    mj_model: mujoco.MjModel,
    config: dict[str, Any],
) -> callable:
    """Create a domain randomization function from config.

    Returns a function: (mjx_model, rng) -> mjx_model with randomized parameters.
    """
    nominal_body_mass = jnp.array(mj_model.body_mass)
    nominal_body_ipos = jnp.array(mj_model.body_ipos)
    nominal_dof_damping = jnp.array(mj_model.dof_damping)
    nominal_geom_friction = jnp.array(mj_model.geom_friction)
    nominal_actuator_gainprm = jnp.array(mj_model.actuator_gainprm)
    n_bodies = mj_model.nbody
    n_dof = mj_model.nv
    n_geom = mj_model.ngeom
    n_actuator = mj_model.nu

    on_reset = config.get("on_reset", {})
    enabled = config.get("enabled", True)

    def randomize_model(model: mjx.Model, rng: jax.Array) -> mjx.Model:
        """Randomize physics parameters of an MJX model."""
        if not enabled:
            return model

        # Split RNG for each randomization source
        keys = jax.random.split(rng, 8)

        # --- Body mass ---
        if on_reset.get("body_mass", {}).get("enabled", False):
            mass_cfg = on_reset["body_mass"]
            lo, hi = mass_cfg["scale_range"]
            mass_scale = jax.random.uniform(keys[0], (n_bodies,), minval=lo, maxval=hi)
            new_mass = nominal_body_mass * mass_scale
            # Add extra mass to base (index 1, since 0 is world)
            base_offset_lo, base_offset_hi = mass_cfg.get("base_mass_offset", [0.0, 0.0])
            base_extra = jax.random.uniform(
                keys[0], (), minval=base_offset_lo, maxval=base_offset_hi
            )
            new_mass = new_mass.at[1].add(base_extra)
            model = model.replace(body_mass=new_mass)

        # --- Center of mass offset ---
        if on_reset.get("center_of_mass", {}).get("enabled", False):
            com_cfg = on_reset["center_of_mass"]
            lo, hi = com_cfg["offset_range"]
            com_offset = jax.random.uniform(keys[1], (n_bodies, 3), minval=lo, maxval=hi)
            model = model.replace(body_ipos=nominal_body_ipos + com_offset)

        # --- Ground friction ---
        if on_reset.get("friction", {}).get("enabled", False):
            fric_cfg = on_reset["friction"]
            lo, hi = fric_cfg["range"]
            # Randomize the first friction dimension (sliding) for all geoms
            fric_scale = jax.random.uniform(keys[2], (n_geom, 1), minval=lo, maxval=hi)
            new_friction = nominal_geom_friction.at[:, 0:1].set(
                nominal_geom_friction[:, 0:1] * fric_scale
            )
            model = model.replace(geom_friction=new_friction)

        # --- Joint damping ---
        if on_reset.get("joint_damping", {}).get("enabled", False):
            damp_cfg = on_reset["joint_damping"]
            lo, hi = damp_cfg["scale_range"]
            damp_scale = jax.random.uniform(keys[3], (n_dof,), minval=lo, maxval=hi)
            model = model.replace(dof_damping=nominal_dof_damping * damp_scale)

        # --- Motor strength ---
        if on_reset.get("motor_strength", {}).get("enabled", False):
            motor_cfg = on_reset["motor_strength"]
            lo, hi = motor_cfg["scale_range"]
            motor_scale = jax.random.uniform(keys[4], (n_actuator, 1), minval=lo, maxval=hi)
            new_gainprm = nominal_actuator_gainprm.copy()
            # Scale the gain (first column of gainprm)
            new_gainprm = new_gainprm.at[:, 0:1].set(
                nominal_actuator_gainprm[:, 0:1] * motor_scale
            )
            model = model.replace(actuator_gainprm=new_gainprm)

        return model

    return randomize_model


def apply_obs_noise(
    obs: jax.Array,
    rng: jax.Array,
    config: dict[str, Any],
) -> jax.Array:
    """Add noise to observations (simulates sensor noise)."""
    per_step = config.get("per_step", {})
    obs_noise_cfg = per_step.get("obs_noise", {})
    if not obs_noise_cfg.get("enabled", False):
        return obs

    noise = jax.random.normal(rng, obs.shape)
    # Build per-dimension noise scales matching the observation vector:
    # [lin_vel(3), ang_vel(3), gravity(3), joint_pos(12), joint_vel(12), last_action(12), command(3)]
    scales = jnp.concatenate([
        jnp.full(3, obs_noise_cfg.get("linear_vel_std", 0.1)),
        jnp.full(3, obs_noise_cfg.get("angular_vel_std", 0.2)),
        jnp.full(3, obs_noise_cfg.get("gravity_std", 0.05)),
        jnp.full(12, obs_noise_cfg.get("joint_pos_std", 0.01)),
        jnp.full(12, obs_noise_cfg.get("joint_vel_std", 1.5)),
        jnp.zeros(12),  # last_action: no noise
        jnp.zeros(3),   # command: no noise
    ])
    return obs + noise * scales


def apply_action_noise(
    action: jax.Array,
    rng: jax.Array,
    config: dict[str, Any],
) -> jax.Array:
    """Add noise to actions (simulates actuator imprecision)."""
    per_step = config.get("per_step", {})
    action_noise_cfg = per_step.get("action_noise", {})
    if not action_noise_cfg.get("enabled", False):
        return action

    std = action_noise_cfg.get("std", 0.02)
    noise = jax.random.normal(rng, action.shape) * std
    return action + noise


def sample_push_force(
    rng: jax.Array,
    step_count: int,
    config: dict[str, Any],
) -> jax.Array:
    """Sample an external push force to apply to the robot base.

    Returns a 3D force vector (zero most of the time).
    """
    per_step = config.get("per_step", {})
    push_cfg = per_step.get("push_robots", {})
    if not push_cfg.get("enabled", False):
        return jnp.zeros(3)

    interval = push_cfg.get("interval", 200)
    max_force = jnp.array(push_cfg.get("max_force", [40.0, 40.0, 20.0]))

    rng_trigger, rng_force = jax.random.split(rng)
    # Bernoulli trigger: push happens with probability 1/interval per step
    should_push = jax.random.uniform(rng_trigger) < (1.0 / interval)
    force = jax.random.uniform(rng_force, (3,), minval=-max_force, maxval=max_force)
    return force * should_push


def randomize_initial_state(
    rng: jax.Array,
    default_joint_pos: jax.Array,
    config: dict[str, Any],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Randomize initial joint positions, velocities, and base velocity.

    Returns: (joint_pos, joint_vel, base_vel)
    """
    on_reset = config.get("on_reset", {})
    rng_pos, rng_jvel, rng_bvel = jax.random.split(rng, 3)

    pos_noise = on_reset.get("initial_joint_pos_noise", 0.0)
    jvel_noise = on_reset.get("initial_joint_vel_noise", 0.0)
    bvel_noise = on_reset.get("initial_base_vel_noise", 0.0)

    joint_pos = default_joint_pos + jax.random.normal(rng_pos, default_joint_pos.shape) * pos_noise
    joint_vel = jax.random.normal(rng_jvel, default_joint_pos.shape) * jvel_noise
    base_vel = jax.random.normal(rng_bvel, (3,)) * bvel_noise

    return joint_pos, joint_vel, base_vel
