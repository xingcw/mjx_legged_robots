"""Main training script: PPO + WandB logging + video rendering.

Usage:
    python -m go2_locomotion.train
    python -m go2_locomotion.train --config_dir configs --overrides ppo.learning_rate=1e-4
"""

import argparse
import datetime
import functools
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo import train as ppo_train

from go2_locomotion.env import Go2JoystickEnv
from go2_locomotion.networks import make_ppo_networks
from go2_locomotion.utils import load_all_configs, merge_config_overrides, flatten_config


def make_wandb_progress_fn(train_cfg: dict, viz_cfg: dict, env: Go2JoystickEnv):
    """Create a progress callback for WandB logging and video rendering."""
    import wandb

    video_interval = train_cfg.get("logging", {}).get("video_interval", 5_000_000)
    video_cfg = viz_cfg.get("training_video", {})
    video_enabled = video_cfg.get("enabled", True)
    num_video_frames = video_cfg.get("num_frames", 200)
    last_video_step = {"value": 0}

    def progress_fn(num_steps: int, metrics: dict):
        """Called by Brax PPO trainer with metrics at each update."""
        log_data = {
            "train/num_steps": num_steps,
            "train/epoch_time": metrics.get("epoch_time", 0),
        }

        # Log scalar metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                log_data[f"train/{key}"] = value
            elif hasattr(value, "item"):
                log_data[f"train/{key}"] = value.item()

        # Log reward breakdown if available
        if "reward_terms" in metrics:
            for name, value in metrics["reward_terms"].items():
                if hasattr(value, "item"):
                    log_data[f"reward/{name}"] = value.item()

        wandb.log(log_data, step=num_steps)

        # Record video at intervals
        if video_enabled and (num_steps - last_video_step["value"]) >= video_interval:
            last_video_step["value"] = num_steps
            try:
                _record_and_log_video(env, metrics, num_steps, num_video_frames, viz_cfg)
            except Exception as e:
                print(f"Warning: video recording failed at step {num_steps}: {e}")

    return progress_fn


def _record_and_log_video(
    env: Go2JoystickEnv,
    metrics: dict,
    num_steps: int,
    num_frames: int,
    viz_cfg: dict,
):
    """Record a rollout video and log to WandB."""
    import wandb
    import mediapy

    height = viz_cfg.get("video", {}).get("height", 480)
    width = viz_cfg.get("video", {}).get("width", 640)
    fps = viz_cfg.get("video", {}).get("fps", 50)

    if "make_policy" not in metrics or env.mj_model is None:
        return

    make_policy = metrics["make_policy"]
    inference_fn = make_policy(metrics["params"])

    # Run a rollout
    rng = jax.random.PRNGKey(num_steps)
    data, obs, info = env.reset(rng)

    frames = []
    mj_data = mujoco.MjData(env.mj_model)

    for _ in range(num_frames):
        action, _ = inference_fn(obs, rng)
        data, obs, reward, done, info = env.step(data, action, info)
        rng = jax.random.fold_in(rng, 1)

        # Render frame
        mj_data.qpos[:] = np.array(data.qpos)
        mj_data.qvel[:] = np.array(data.qvel)
        mujoco.mj_forward(env.mj_model, mj_data)

        renderer = mujoco.Renderer(env.mj_model, height=height, width=width)
        renderer.update_scene(mj_data)
        frames.append(renderer.render())
        renderer.close()

    # Log video to WandB
    video_array = np.stack(frames)  # (T, H, W, 3)
    wandb.log(
        {"video/rollout": wandb.Video(video_array.transpose(0, 3, 1, 2), fps=fps)},
        step=num_steps,
    )

    # Also save locally
    video_dir = Path(viz_cfg.get("video", {}).get("output_dir", "videos"))
    video_dir.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(str(video_dir / f"step_{num_steps}.mp4"), frames, fps=fps)


def make_tensorboard_progress_fn():
    """Create a simple print-based progress function (no WandB)."""
    start_time = time.time()

    def progress_fn(num_steps: int, metrics: dict):
        elapsed = time.time() - start_time
        reward = metrics.get("eval/episode_reward", 0)
        if hasattr(reward, "item"):
            reward = reward.item()
        sps = num_steps / max(elapsed, 1)
        print(f"Step {num_steps:>12,} | Reward: {reward:>8.2f} | SPS: {sps:>10,.0f}")

    return progress_fn


def train(configs: dict, overrides: dict | None = None):
    """Run PPO training."""
    if overrides:
        configs["train"] = merge_config_overrides(configs["train"], overrides)

    train_cfg = configs["train"]
    env_cfg = configs["env"]
    reward_cfg = configs["reward"]
    dr_cfg = configs["domain_rand"]
    viz_cfg = configs["viz"]
    ppo_cfg = train_cfg["ppo"]
    log_cfg = train_cfg.get("logging", {})

    # --- Initialize environment ---
    env = Go2JoystickEnv(
        env_config=env_cfg,
        reward_config=reward_cfg,
        domain_rand_config=dr_cfg,
    )
    env.load_model()
    print(f"Environment loaded: obs_size={env.observation_size}, act_size={env.action_size}")

    # --- Initialize WandB ---
    use_wandb = log_cfg.get("use_wandb", False)
    if use_wandb:
        import wandb

        run_name = f"go2-ppo-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        wandb.init(
            project=log_cfg.get("wandb_project", "go2-locomotion"),
            entity=log_cfg.get("wandb_entity", None),
            group=log_cfg.get("wandb_group", "ppo-training"),
            name=run_name,
            config=flatten_config(configs),
        )
        progress_fn = make_wandb_progress_fn(train_cfg, viz_cfg, env)
    else:
        progress_fn = make_tensorboard_progress_fn()

    # --- Create network factory ---
    network_factory = make_ppo_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        config=train_cfg,
    )

    # --- Create Brax-compatible environment wrapper ---
    # MuJoCo Playground wraps the env for Brax PPO training.
    # Here we build the wrapper manually for our custom env.
    from brax.envs.wrappers import training as training_wrappers

    class BraxEnvAdapter:
        """Minimal adapter to make Go2JoystickEnv compatible with Brax PPO."""

        def __init__(self, go2_env: Go2JoystickEnv):
            self._env = go2_env
            self.observation_size = go2_env.observation_size
            self.action_size = go2_env.action_size

        @property
        def sys(self):
            return self._env._mjx_model

        def reset(self, rng):
            data, obs, info = self._env.reset(rng)
            from brax.envs.base import State
            return State(
                pipeline_state=data,
                obs=obs,
                reward=jnp.float32(0.0),
                done=jnp.float32(0.0),
                metrics={},
                info=info,
            )

        def step(self, state, action):
            data, obs, reward, done, info = self._env.step(
                state.pipeline_state, action, state.info
            )
            from brax.envs.base import State
            return State(
                pipeline_state=data,
                obs=obs,
                reward=reward,
                done=done.astype(jnp.float32),
                metrics=info.get("reward_terms", {}),
                info=info,
            )

    brax_env = BraxEnvAdapter(env)

    # --- Run PPO training ---
    print(f"Starting PPO training: {train_cfg['num_timesteps']:,} steps, "
          f"{train_cfg['num_envs']:,} parallel envs")
    print(f"Device: {jax.devices()}")

    make_inference_fn, params, _ = ppo_train(
        environment=brax_env,
        num_timesteps=train_cfg["num_timesteps"],
        episode_length=train_cfg["episode_length"],
        num_envs=train_cfg["num_envs"],
        learning_rate=ppo_cfg["learning_rate"],
        entropy_cost=ppo_cfg["entropy_cost"],
        discounting=ppo_cfg["discounting"],
        unroll_length=ppo_cfg["unroll_length"],
        batch_size=ppo_cfg["batch_size"],
        num_minibatches=ppo_cfg["num_minibatches"],
        num_updates_per_batch=ppo_cfg["num_updates_per_batch"],
        seed=train_cfg["seed"],
        network_factory=network_factory,
        progress_fn=progress_fn,
    )

    # --- Save final checkpoint ---
    ckpt_dir = Path(train_cfg.get("checkpoint", {}).get("save_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "final_params.pkl"

    import pickle
    with open(ckpt_path, "wb") as f:
        pickle.dump({"params": jax.device_get(params)}, f)
    print(f"Final checkpoint saved to {ckpt_path}")

    if use_wandb:
        import wandb
        wandb.save(str(ckpt_path))
        wandb.finish()

    return make_inference_fn, params


def parse_args():
    parser = argparse.ArgumentParser(description="Train Go2 locomotion policy with PPO")
    parser.add_argument("--config_dir", type=str, default="configs", help="Config directory")
    parser.add_argument("--mjcf_path", type=str, default=None, help="Path to Go2 MJCF")
    parser.add_argument(
        "--overrides", nargs="*", default=[],
        help="Config overrides in key=value format (e.g., ppo.learning_rate=1e-4)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    configs = load_all_configs(args.config_dir)

    # Parse overrides
    overrides = {}
    for override in args.overrides:
        key, value = override.split("=", 1)
        # Try to parse as number
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() in ("true", "false"):
                    value = value.lower() == "true"
        overrides[key] = value

    train(configs, overrides)
