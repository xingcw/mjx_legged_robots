"""Reward function components for Go2 locomotion.

Each reward term is a pure JAX function: (state, action, config) -> scalar.
They are composed in the environment's step() via weighted sum.
"""

import jax
import jax.numpy as jnp


def tracking_lin_vel(
    command_vel: jax.Array,
    base_lin_vel: jax.Array,
    sigma: float = 0.25,
) -> jax.Array:
    """Exponential reward for tracking commanded linear velocity (xy)."""
    error = jnp.sum(jnp.square(command_vel[:2] - base_lin_vel[:2]))
    sigma = jnp.maximum(sigma, 1e-6)
    return jnp.exp(-error / sigma)


def tracking_ang_vel(
    command_yaw: jax.Array,
    base_ang_vel_z: jax.Array,
    sigma: float = 0.25,
) -> jax.Array:
    """Exponential reward for tracking commanded yaw rate."""
    error = jnp.square(command_yaw - base_ang_vel_z)
    sigma = jnp.maximum(sigma, 1e-6)
    return jnp.exp(-error / sigma)


def lin_vel_z(base_lin_vel_z: jax.Array) -> jax.Array:
    """Penalize vertical body velocity (bouncing)."""
    return jnp.square(base_lin_vel_z)


def ang_vel_xy(base_ang_vel: jax.Array) -> jax.Array:
    """Penalize roll/pitch angular velocity."""
    return jnp.sum(jnp.square(base_ang_vel[:2]))


def orientation(projected_gravity: jax.Array) -> jax.Array:
    """Penalize body tilt — projected_gravity should be [0, 0, -1] when upright."""
    return jnp.sum(jnp.square(projected_gravity[:2]))


def base_height(
    body_height: jax.Array,
    target_height: float = 0.34,
) -> jax.Array:
    """Penalize deviation from target standing height."""
    return jnp.square(body_height - target_height)


def torques(joint_torques: jax.Array) -> jax.Array:
    """Penalize joint torques (energy efficiency)."""
    return jnp.sum(jnp.square(joint_torques))


def action_rate(action: jax.Array, last_action: jax.Array) -> jax.Array:
    """Penalize change in actions between steps (smoothness)."""
    return jnp.sum(jnp.square(action - last_action))


def action_rate_2nd(
    action: jax.Array,
    last_action: jax.Array,
    last_last_action: jax.Array,
) -> jax.Array:
    """Penalize second derivative of actions (jerk)."""
    return jnp.sum(jnp.square(action - 2.0 * last_action + last_last_action))


def feet_air_time(
    air_time: jax.Array,
    contact: jax.Array,
    target_air_time: float = 0.25,
    dt: float = 0.02,
    command_norm: float = 0.0,
    deadband: float = 0.1,
) -> jax.Array:
    """Reward feet being in the air for a target duration.

    Encourages a trotting/walking gait rather than shuffling.
    Only active when command velocity exceeds a deadband so the robot
    learns to stand still at zero command instead of oscillating.
    """
    # Reward given at the moment of first contact after airborne
    first_contact = contact * (air_time > 0)
    reward = jnp.sum((air_time - target_air_time) * first_contact)
    # Gate on command magnitude: zero reward when command is near-zero
    reward = reward * (command_norm > deadband)
    return reward


def foot_slip(
    foot_vel: jax.Array,
    contact: jax.Array,
) -> jax.Array:
    """Penalize foot velocity while in contact (sliding)."""
    return jnp.sum(jnp.square(foot_vel[:, :2]) * contact[:, None])


def feet_clearance(
    foot_height: jax.Array,
    swing_mask: jax.Array,
    target_clearance: float = 0.03,
) -> jax.Array:
    """Penalize feet too close to ground during swing phase."""
    clearance_error = target_clearance - foot_height
    return jnp.sum(jnp.maximum(clearance_error, 0.0) * swing_mask)


def dof_pos_limits(
    joint_pos: jax.Array,
    lower_limits: jax.Array,
    upper_limits: jax.Array,
    soft_margin: float = 0.1,
) -> jax.Array:
    """Penalize joints approaching position limits."""
    below = jnp.maximum(lower_limits + soft_margin - joint_pos, 0.0)
    above = jnp.maximum(joint_pos - upper_limits + soft_margin, 0.0)
    return jnp.sum(jnp.square(below) + jnp.square(above))


def dof_vel_limits(
    joint_vel: jax.Array,
    vel_limit: float = 30.0,
) -> jax.Array:
    """Penalize joint velocities exceeding limits."""
    excess = jnp.maximum(jnp.abs(joint_vel) - vel_limit, 0.0)
    return jnp.sum(jnp.square(excess))


def collision(contact_forces: jax.Array) -> jax.Array:
    """Penalize body collisions (thighs, base hitting ground)."""
    return jnp.sum(jnp.maximum(jnp.linalg.norm(contact_forces, axis=-1) - 0.1, 0.0))


def termination_penalty(done: jax.Array) -> jax.Array:
    """Large penalty when the episode terminates (robot falls)."""
    return done.astype(jnp.float32)


def compute_total_reward(
    reward_terms: dict[str, jax.Array],
    reward_config: dict,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute weighted sum of all reward terms.

    Returns:
        total_reward: scalar
        weighted_terms: dict of individual weighted rewards (for logging)
    """
    total = jnp.float32(0.0)
    weighted_terms = {}
    for name, value in reward_terms.items():
        weight = reward_config["rewards"].get(name, {}).get("weight", 0.0)
        weighted = weight * value
        # Replace NaN terms with zero to prevent gradient poisoning
        weighted = jnp.where(jnp.isnan(weighted), jnp.float32(0.0), weighted)
        weighted_terms[name] = weighted
        total += weighted

    # Clip total reward (also handles any remaining NaN via the clip bounds)
    clip_range = reward_config.get("normalize", {}).get("clip_range", [-10.0, 10.0])
    total = jnp.clip(total, clip_range[0], clip_range[1])
    return total, weighted_terms
