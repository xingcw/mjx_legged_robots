"""Go2 Joystick Locomotion Environment.

Adapts the MuJoCo Playground Go1 locomotion environment for the Unitree Go2.
Wraps MJX for hardware-accelerated parallel simulation on GPU/TPU.
"""

from typing import Any

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from go2_locomotion import domain_rand, rewards
from go2_locomotion.utils import load_config


class Go2JoystickEnv:
    """Go2 joystick locomotion environment built on MJX.

    This environment can be used standalone or registered with MuJoCo Playground.
    For Playground integration, see `register_with_playground()`.

    Observation (48D):
        [0:3]   body-frame linear velocity
        [3:6]   base angular velocity (body frame)
        [6:9]   projected gravity vector (body frame)
        [9:21]  joint positions (relative to default)
        [21:33] joint velocities
        [33:45] last action
        [45:48] velocity command (vx, vy, yaw_rate)

    Action (12D): target joint position offsets from default standing pose.
    """

    def __init__(
        self,
        env_config: dict[str, Any],
        reward_config: dict[str, Any],
        domain_rand_config: dict[str, Any],
    ):
        self.env_cfg = env_config
        self.reward_cfg = reward_config
        self.dr_cfg = domain_rand_config

        # Control parameters
        ctrl = env_config.get("control", {})
        self.dt = ctrl.get("control_dt", 0.02)
        self.sim_dt = ctrl.get("sim_dt", 0.002)
        self.decimation = ctrl.get("decimation", 10)
        self.action_scale = ctrl.get("action_scale", 0.25)

        # Command ranges
        cmd = env_config.get("commands", {})
        self.cmd_ranges = {
            "lin_vel_x": cmd.get("lin_vel_x", [-1.0, 1.5]),
            "lin_vel_y": cmd.get("lin_vel_y", [-0.5, 0.5]),
            "yaw_rate": cmd.get("yaw_rate", [-1.5, 1.5]),
        }
        self.cmd_resample_interval = cmd.get("resample_interval", 500)

        # Termination
        term = env_config.get("termination", {})
        self.max_body_tilt = term.get("max_body_tilt", 1.0)
        self.min_body_height = term.get("min_body_height", 0.15)
        self.max_body_height = term.get("max_body_height", 0.6)

        # Default joint positions
        joints = env_config.get("joints", {})
        default_pos = joints.get("default_positions", {})
        self.default_joint_pos = jnp.array([
            default_pos.get("FR_hip", 0.0),
            default_pos.get("FR_thigh", 0.8),
            default_pos.get("FR_calf", -1.5),
            default_pos.get("FL_hip", 0.0),
            default_pos.get("FL_thigh", 0.8),
            default_pos.get("FL_calf", -1.5),
            default_pos.get("RR_hip", 0.0),
            default_pos.get("RR_thigh", 1.0),
            default_pos.get("RR_calf", -1.5),
            default_pos.get("RL_hip", 0.0),
            default_pos.get("RL_thigh", 1.0),
            default_pos.get("RL_calf", -1.5),
        ])

        self._mj_model = None
        self._mjx_model = None
        self._randomize_fn = None

        # Model indices (populated by load_model)
        self._foot_site_ids = None     # [FL, FR, RL, RR] site indices
        self._foot_body_ids = None     # calf body indices for subtree_linvel
        self._collision_body_ids = None  # base + hip + thigh body indices

    @property
    def observation_size(self) -> int:
        return 48

    @property
    def action_size(self) -> int:
        return 12

    def load_model(self, mjcf_path: str | None = None):
        """Load the Go2 MuJoCo model.

        Args:
            mjcf_path: Path to Go2 MJCF file. If None, attempts to load from
                       mujoco_menagerie (must be installed).
        """
        if mjcf_path is None:
            from pathlib import Path

            # First check third_party/ directory (cloned mujoco_menagerie repo)
            repo_root = Path(__file__).resolve().parent.parent
            # Use scene_mjx.xml which has MJX-compatible collision geometry
            local_path = repo_root / "third_party" / "mujoco_menagerie" / "unitree_go2" / "scene_mjx.xml"
            if local_path.exists():
                mjcf_path = str(local_path)
            else:
                # Fallback: try loading from pip-installed mujoco_menagerie
                try:
                    import mujoco_menagerie

                    menagerie_path = Path(mujoco_menagerie.__file__).parent
                    mjcf_path = str(menagerie_path / "unitree_go2" / "scene.xml")
                except ImportError:
                    raise RuntimeError(
                        "Go2 MJCF not found. Either provide mjcf_path, clone mujoco_menagerie "
                        "into third_party/, or install mujoco_menagerie."
                    )

        self._mj_model = mujoco.MjModel.from_xml_path(mjcf_path)
        # Set simulation timestep
        self._mj_model.opt.timestep = self.sim_dt
        # Compile to MJX
        self._mjx_model = mjx.put_model(self._mj_model)
        # Create domain randomizer
        self._randomize_fn = domain_rand.create_randomizer(self._mj_model, self.dr_cfg)

        # Look up model indices for foot/contact reward terms
        _id = lambda typ, name: mujoco.mj_name2id(self._mj_model, typ, name)
        self._foot_site_ids = jnp.array([
            _id(mujoco.mjtObj.mjOBJ_SITE, "FL_foot"),
            _id(mujoco.mjtObj.mjOBJ_SITE, "FR_foot"),
            _id(mujoco.mjtObj.mjOBJ_SITE, "RL_foot"),
            _id(mujoco.mjtObj.mjOBJ_SITE, "RR_foot"),
        ])
        self._foot_body_ids = jnp.array([
            _id(mujoco.mjtObj.mjOBJ_BODY, "FL_calf"),
            _id(mujoco.mjtObj.mjOBJ_BODY, "FR_calf"),
            _id(mujoco.mjtObj.mjOBJ_BODY, "RL_calf"),
            _id(mujoco.mjtObj.mjOBJ_BODY, "RR_calf"),
        ])
        self._collision_body_ids = jnp.array([
            _id(mujoco.mjtObj.mjOBJ_BODY, name) for name in [
                "base",
                "FL_hip", "FR_hip", "RL_hip", "RR_hip",
                "FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh",
            ]
        ])

    def reset(self, rng: jax.Array) -> tuple[mjx.Data, jax.Array, dict]:
        """Reset environment and return initial (data, obs, info).

        Args:
            rng: JAX PRNG key

        Returns:
            data: MJX simulation data
            obs: initial observation vector
            info: dict with command, step_count, etc.
        """
        rng_reset, rng_cmd, rng_dr, rng_state = jax.random.split(rng, 4)

        # Randomize model parameters
        model = self._randomize_fn(self._mjx_model, rng_dr)

        # Initialize simulation data
        data = mjx.make_data(model)

        # Randomize initial state
        joint_pos, joint_vel, base_vel = domain_rand.randomize_initial_state(
            rng_state, self.default_joint_pos, self.dr_cfg
        )

        # Set initial qpos: [base_pos(3), base_quat(4), joint_pos(12)]
        qpos = jnp.concatenate([
            jnp.array([0.0, 0.0, 0.35]),  # base position
            jnp.array([1.0, 0.0, 0.0, 0.0]),  # base quaternion (upright)
            joint_pos,
        ])
        # Set initial qvel: [base_vel(3), base_angvel(3), joint_vel(12)]
        qvel = jnp.concatenate([
            base_vel,
            jnp.zeros(3),  # base angular velocity
            joint_vel,
        ])

        data = data.replace(qpos=qpos, qvel=qvel)
        data = mjx.forward(model, data)

        # Sample initial command
        command = self._sample_command(rng_cmd)

        info = {
            "command": command,
            "step_count": jnp.int32(0),
            "last_action": jnp.zeros(self.action_size),
            "last_last_action": jnp.zeros(self.action_size),
            "feet_air_time": jnp.zeros(4),
            "model": model,
            "rng": rng_reset,
        }

        obs = self._get_obs(data, info)
        return data, obs, info

    def step(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict,
    ) -> tuple[mjx.Data, jax.Array, jax.Array, jax.Array, dict]:
        """Take one environment step.

        Args:
            data: current MJX simulation data
            action: 12D action (joint position offsets)
            info: environment info dict

        Returns:
            data: updated simulation data
            obs: observation vector
            reward: scalar reward
            done: termination flag
            info: updated info dict
        """
        model = info["model"]
        rng, rng_noise, rng_push, rng_cmd = jax.random.split(info["rng"], 4)

        # Apply action noise
        action = domain_rand.apply_action_noise(action, rng_noise, self.dr_cfg)

        # Convert action to joint position targets
        target_pos = self.default_joint_pos + action * self.action_scale

        # Step simulation with decimation
        def sim_step(data, _):
            data = data.replace(ctrl=target_pos)
            data = mjx.step(model, data)
            return data, None

        data, _ = jax.lax.scan(sim_step, data, None, length=self.decimation)

        # Apply external push forces
        push_force = domain_rand.sample_push_force(rng_push, info["step_count"], self.dr_cfg)

        # Extract state for reward computation
        base_lin_vel_world = data.qvel[:3]
        base_ang_vel = data.qvel[3:6]
        joint_pos = data.qpos[7:]
        joint_vel = data.qvel[6:]
        body_height = data.qpos[2]

        # Projected gravity (rotate world gravity into body frame)
        base_quat = data.qpos[3:7]
        projected_gravity = _rotate_vec_by_quat_inv(
            jnp.array([0.0, 0.0, -1.0]), base_quat
        )

        # Body-frame velocities (commands are in body frame)
        base_lin_vel = _rotate_vec_by_quat_inv(base_lin_vel_world, base_quat)
        base_ang_vel_body = _rotate_vec_by_quat_inv(base_ang_vel, base_quat)

        # --- Foot contact state ---
        # Foot z-positions from site_xpos (sites: FL_foot, FR_foot, RL_foot, RR_foot)
        foot_pos = data.site_xpos[self._foot_site_ids]  # (4, 3)
        foot_heights = foot_pos[:, 2]                    # (4,)
        contact_threshold = 0.02  # meters — foot is in contact if below this
        foot_contact = foot_heights < contact_threshold  # (4,) bool

        # Foot velocities from subtree_linvel of calf bodies
        foot_vel = data.subtree_linvel[self._foot_body_ids]  # (4, 3)

        # Update feet air time tracking
        prev_air_time = info["feet_air_time"]
        # Increment air time for airborne feet, reset on contact
        feet_air_time = (prev_air_time + self.dt) * ~foot_contact  # (4,)

        # Swing mask: foot is in swing phase (not in contact)
        swing_mask = ~foot_contact  # (4,)

        # External contact forces on collision bodies (base, hips, thighs)
        # cfrc_ext is (nbody, 6): [torque(3), force(3)]
        collision_forces = data.cfrc_ext[self._collision_body_ids, 3:]  # (9, 3)

        # Compute reward terms
        command = info["command"]
        reward_terms = {
            "tracking_lin_vel": rewards.tracking_lin_vel(
                command[:2], base_lin_vel[:2],
                sigma=self.reward_cfg["rewards"]["tracking_lin_vel"].get("tracking_sigma", 0.25),
            ),
            "tracking_ang_vel": rewards.tracking_ang_vel(
                command[2], base_ang_vel_body[2],
                sigma=self.reward_cfg["rewards"]["tracking_ang_vel"].get("tracking_sigma", 0.25),
            ),
            "lin_vel_z": rewards.lin_vel_z(base_lin_vel[2]),
            "ang_vel_xy": rewards.ang_vel_xy(base_ang_vel_body),
            "orientation": rewards.orientation(projected_gravity),
            "base_height": rewards.base_height(
                body_height,
                target_height=self.reward_cfg["rewards"]["base_height"].get("target_height", 0.34),
            ),
            "torques": rewards.torques(data.actuator_force),
            "action_rate": rewards.action_rate(action, info["last_action"]),
            "action_rate_2nd": rewards.action_rate_2nd(
                action, info["last_action"], info["last_last_action"]
            ),
            "dof_pos_limits": rewards.dof_pos_limits(
                joint_pos,
                lower_limits=jnp.array([-0.863, -0.686, -2.82] * 4),
                upper_limits=jnp.array([0.863, 3.48, -0.888] * 4),
                soft_margin=self.reward_cfg["rewards"]["dof_pos_limits"].get("soft_margin", 0.1),
            ),
            "feet_air_time": rewards.feet_air_time(
                prev_air_time,
                foot_contact.astype(jnp.float32),
                target_air_time=self.reward_cfg["rewards"]["feet_air_time"].get("target_air_time", 0.25),
                command_norm=jnp.linalg.norm(command),
                deadband=self.reward_cfg["rewards"]["feet_air_time"].get("deadband", 0.1),
            ),
            "foot_slip": rewards.foot_slip(
                foot_vel,
                foot_contact.astype(jnp.float32),
            ),
            "feet_clearance": rewards.feet_clearance(
                foot_heights,
                swing_mask.astype(jnp.float32),
                target_clearance=self.reward_cfg["rewards"]["feet_clearance"].get("target_clearance", 0.03),
            ),
            "dof_vel_limits": rewards.dof_vel_limits(joint_vel),
            "collision": rewards.collision(collision_forces),
        }

        total_reward, weighted_terms = rewards.compute_total_reward(reward_terms, self.reward_cfg)

        # Detect NaN in simulation state (physics blowup) and force-terminate
        state_has_nan = jnp.logical_or(
            jnp.any(jnp.isnan(data.qpos)),
            jnp.any(jnp.isnan(data.qvel)),
        )

        # Check termination
        tilt = jnp.sqrt(projected_gravity[0] ** 2 + projected_gravity[1] ** 2)
        done = jnp.logical_or(
            state_has_nan,
            jnp.logical_or(
                tilt > jnp.sin(self.max_body_tilt),
                jnp.logical_or(body_height < self.min_body_height, body_height > self.max_body_height),
            ),
        )

        # Replace NaN reward with zero (NaN poisons gradient computation)
        total_reward = jnp.where(jnp.isnan(total_reward), jnp.float32(0.0), total_reward)

        # Add termination penalty
        total_reward += (
            self.reward_cfg["rewards"]["termination"]["weight"]
            * rewards.termination_penalty(done)
        )

        # Update info
        step_count = info["step_count"] + 1
        # Resample command periodically
        resample = (step_count % self.cmd_resample_interval) == 0
        new_command = self._sample_command(rng_cmd)
        command = jax.lax.cond(resample, lambda: new_command, lambda: command)

        info = {
            **info,
            "command": command,
            "step_count": step_count,
            "last_action": action,
            "last_last_action": info["last_action"],
            "feet_air_time": feet_air_time,
            "rng": rng,
            "reward_terms": weighted_terms,
        }

        # Build observation (with noise)
        obs = self._get_obs(data, info)
        rng_obs_noise = jax.random.fold_in(rng, 1)
        obs = domain_rand.apply_obs_noise(obs, rng_obs_noise, self.dr_cfg)

        # Replace NaN in observations with zero so the policy network stays stable
        obs = jnp.where(jnp.isnan(obs), jnp.float32(0.0), obs)

        return data, obs, total_reward, done, info

    def _get_obs(self, data: mjx.Data, info: dict) -> jax.Array:
        """Build the observation vector from simulation state."""
        base_quat = data.qpos[3:7]
        base_lin_vel_world = data.qvel[:3]
        base_ang_vel = data.qvel[3:6]
        joint_pos = data.qpos[7:]
        joint_vel = data.qvel[6:]

        # Rotate velocities to body frame
        body_lin_vel = _rotate_vec_by_quat_inv(base_lin_vel_world, base_quat)
        body_ang_vel = _rotate_vec_by_quat_inv(base_ang_vel, base_quat)

        # Projected gravity in body frame
        projected_gravity = _rotate_vec_by_quat_inv(
            jnp.array([0.0, 0.0, -1.0]), base_quat
        )

        obs = jnp.concatenate([
            body_lin_vel,                              # 3
            body_ang_vel,                              # 3
            projected_gravity,                         # 3
            joint_pos - self.default_joint_pos,        # 12
            joint_vel,                                 # 12
            info["last_action"],                       # 12
            info["command"],                           # 3
        ])
        return obs

    def _sample_command(self, rng: jax.Array) -> jax.Array:
        """Sample a random velocity command."""
        rng_x, rng_y, rng_yaw = jax.random.split(rng, 3)
        vx = jax.random.uniform(rng_x, minval=self.cmd_ranges["lin_vel_x"][0],
                                maxval=self.cmd_ranges["lin_vel_x"][1])
        vy = jax.random.uniform(rng_y, minval=self.cmd_ranges["lin_vel_y"][0],
                                maxval=self.cmd_ranges["lin_vel_y"][1])
        yaw = jax.random.uniform(rng_yaw, minval=self.cmd_ranges["yaw_rate"][0],
                                 maxval=self.cmd_ranges["yaw_rate"][1])
        return jnp.array([vx, vy, yaw])

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model


def _rotate_vec_by_quat(vec: jax.Array, quat: jax.Array) -> jax.Array:
    """Rotate a 3D vector by a quaternion (w, x, y, z)."""
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    # Quaternion rotation: q * v * q_inv
    t = 2.0 * jnp.cross(jnp.array([x, y, z]), vec)
    return vec + w * t + jnp.cross(jnp.array([x, y, z]), t)


def _rotate_vec_by_quat_inv(vec: jax.Array, quat: jax.Array) -> jax.Array:
    """Rotate a 3D vector by the inverse of a quaternion (w, x, y, z)."""
    inv_quat = jnp.array([quat[0], -quat[1], -quat[2], -quat[3]])
    return _rotate_vec_by_quat(vec, inv_quat)
