"""Evaluation script: run trained policies with metrics and video recording.

Usage:
    python -m go2_locomotion.eval --checkpoint checkpoints/final_params.pkl
    python -m go2_locomotion.eval --checkpoint checkpoints/final_params.pkl --record_video
"""

import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from go2_locomotion.env import Go2JoystickEnv
from go2_locomotion.networks import make_ppo_networks
from go2_locomotion.utils import load_all_configs


def evaluate(
    env: Go2JoystickEnv,
    inference_fn,
    eval_cfg: dict,
    viz_cfg: dict,
    record_video: bool = False,
) -> dict:
    """Run evaluation episodes and compute metrics.

    Returns a dict of metrics per command profile and aggregated.
    """
    eval_commands = eval_cfg.get("eval_commands", [])
    num_episodes = eval_cfg.get("eval", {}).get("num_episodes", 100)
    deterministic = eval_cfg.get("eval", {}).get("deterministic", True)

    all_results = {}

    for cmd_profile in eval_commands:
        name = cmd_profile["name"]
        command = jnp.array([
            cmd_profile["lin_vel_x"],
            cmd_profile["lin_vel_y"],
            cmd_profile["yaw_rate"],
        ])

        print(f"Evaluating profile: {name} (vx={command[0]:.1f}, vy={command[1]:.1f}, "
              f"yaw={command[2]:.1f})")

        episode_rewards = []
        episode_lengths = []
        tracking_errors_lin = []
        tracking_errors_ang = []
        energy_costs = []

        for ep in range(num_episodes):
            rng = jax.random.PRNGKey(ep)
            data, obs, info = env.reset(rng)
            # Override command with the evaluation command
            info["command"] = command

            ep_reward = 0.0
            ep_length = 0
            ep_tracking_lin = []
            ep_tracking_ang = []
            ep_energy = []
            frames = []

            for step_i in range(1000):  # max episode length
                action, _ = inference_fn(obs, rng)
                data, obs, reward, done, info = env.step(data, action, info)
                # Keep the fixed command
                info["command"] = command
                rng = jax.random.fold_in(rng, step_i)

                ep_reward += float(reward)
                ep_length += 1

                # Track metrics
                base_vel = data.qvel[:3]
                base_ang_vel_z = data.qvel[5]
                ep_tracking_lin.append(float(jnp.linalg.norm(command[:2] - base_vel[:2])))
                ep_tracking_ang.append(float(jnp.abs(command[2] - base_ang_vel_z)))
                ep_energy.append(float(jnp.sum(jnp.abs(data.actuator_force * data.qvel[6:]))))

                # Record video frames
                if record_video and ep < viz_cfg.get("eval_video", {}).get("num_episodes", 5):
                    mj_data = mujoco.MjData(env.mj_model)
                    mj_data.qpos[:] = np.array(data.qpos)
                    mj_data.qvel[:] = np.array(data.qvel)
                    mujoco.mj_forward(env.mj_model, mj_data)
                    height = viz_cfg.get("video", {}).get("height", 480)
                    width = viz_cfg.get("video", {}).get("width", 640)
                    renderer = mujoco.Renderer(env.mj_model, height=height, width=width)
                    renderer.update_scene(mj_data)
                    frames.append(renderer.render())
                    renderer.close()

                if done:
                    break

            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_length)
            tracking_errors_lin.append(np.mean(ep_tracking_lin))
            tracking_errors_ang.append(np.mean(ep_tracking_ang))
            energy_costs.append(np.mean(ep_energy))

            # Save video
            if record_video and frames:
                _save_eval_video(frames, name, ep, viz_cfg)

        results = {
            "episode_reward_mean": float(np.mean(episode_rewards)),
            "episode_reward_std": float(np.std(episode_rewards)),
            "episode_length_mean": float(np.mean(episode_lengths)),
            "survival_rate": float(np.mean([l == 1000 for l in episode_lengths])),
            "tracking_error_lin_vel": float(np.mean(tracking_errors_lin)),
            "tracking_error_ang_vel": float(np.mean(tracking_errors_ang)),
            "energy_consumption": float(np.mean(energy_costs)),
        }
        all_results[name] = results

        print(f"  Reward: {results['episode_reward_mean']:.1f} +/- {results['episode_reward_std']:.1f}")
        print(f"  Survival: {results['survival_rate']:.1%}")
        print(f"  Tracking error (lin): {results['tracking_error_lin_vel']:.3f} m/s")

    return all_results


def _save_eval_video(frames: list, profile_name: str, episode: int, viz_cfg: dict):
    """Save evaluation video to disk."""
    import mediapy

    video_dir = Path(viz_cfg.get("video", {}).get("output_dir", "videos")) / "eval"
    video_dir.mkdir(parents=True, exist_ok=True)
    fps = viz_cfg.get("video", {}).get("fps", 50)
    path = video_dir / f"{profile_name}_ep{episode}.mp4"
    mediapy.write_video(str(path), frames, fps=fps)
    print(f"  Video saved: {path}")


def load_checkpoint(checkpoint_path: str, train_cfg: dict, env: Go2JoystickEnv):
    """Load a trained policy checkpoint and return the inference function."""
    from brax.training.agents.ppo import networks as ppo_networks

    network_factory = make_ppo_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        config=train_cfg,
    )

    with open(checkpoint_path, "rb") as f:
        checkpoint = pickle.load(f)

    ppo_network = network_factory(
        observation_size=env.observation_size,
        action_size=env.action_size,
    )
    make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
    inference_fn = make_inference_fn(checkpoint["params"])

    return inference_fn


def main():
    parser = argparse.ArgumentParser(description="Evaluate Go2 locomotion policy")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--config_dir", type=str, default="configs")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--output_dir", type=str, default="eval_results")
    args = parser.parse_args()

    configs = load_all_configs(args.config_dir)

    # Create environment
    env = Go2JoystickEnv(
        env_config=configs["env"],
        reward_config=configs["reward"],
        domain_rand_config=configs["domain_rand"],
    )
    env.load_model()

    # Load policy
    inference_fn = load_checkpoint(args.checkpoint, configs["train"], env)
    print(f"Loaded checkpoint: {args.checkpoint}")

    # Run evaluation
    results = evaluate(
        env=env,
        inference_fn=inference_fn,
        eval_cfg=configs["eval"],
        viz_cfg=configs["viz"],
        record_video=args.record_video,
    )

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
