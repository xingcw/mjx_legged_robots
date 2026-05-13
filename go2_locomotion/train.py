"""Main training script: PPO + WandB logging + video rendering.

Usage:
    python -m go2_locomotion.train
    python -m go2_locomotion.train --config_dir configs --overrides ppo.learning_rate=1e-4
"""

import argparse
import datetime
import os
import time
from tqdm import tqdm
from pathlib import Path

import jax
jax.distributed.initialize()

# Persist XLA compilation cache to avoid long recompilation times
_xla_cache_dir = str(Path(__file__).resolve().parent.parent / ".xla_cache")
os.makedirs(_xla_cache_dir, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", _xla_cache_dir)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo.train import train as ppo_train

from go2_locomotion.env import Go2JoystickEnv
from go2_locomotion.networks import make_ppo_networks
from go2_locomotion.utils import load_all_configs, merge_config_overrides, flatten_config


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _run_eval_rollouts(
    env: Go2JoystickEnv,
    inference_fn,
    eval_cfg: dict,
    num_steps: int,
    max_episode_steps: int = 1000,
    num_viz_episodes: int = 0,
) -> tuple[dict, list[dict]]:
    """Run evaluation rollouts across command profiles with minimal TPU->CPU transfer.

    Metrics (reward, tracking error, episode length) are reduced on-device so
    only a few scalars per episode are transferred.  Full link geometry (xpos,
    xquat) is only transferred for the first ``num_viz_episodes`` episodes per
    command profile, and only when ``num_viz_episodes > 0``.

    Returns:
        metrics: dict of aggregate eval metrics for wandb logging
        viz_rollouts: list of rollout dicts with xpos/xquat for HTML rendering
    """
    eval_commands = eval_cfg.get("eval_commands", [])
    eval_train_cfg = eval_cfg.get("eval_during_training", {})
    num_episodes = eval_train_cfg.get("num_episodes", 10)

    _reward_term_names = [
        "tracking_lin_vel", "tracking_ang_vel", "lin_vel_z",
        "ang_vel_xy", "orientation", "base_height", "torques",
        "action_rate", "action_rate_2nd", "dof_pos_limits",
        "feet_air_time", "foot_slip", "feet_clearance",
        "dof_vel_limits", "collision",
    ]

    def _init_reward_terms(info):
        if "reward_terms" not in info:
            info["reward_terms"] = {
                k: jnp.float32(0.0) for k in _reward_term_names
            }
        return info

    # ------------------------------------------------------------------
    # Metrics-only rollout: no geometry stored, reduced on-device
    # ------------------------------------------------------------------
    def _metrics_episode(rng, command):
        """Run one episode, return per-episode scalar metrics (reduced on-device)."""
        data, obs, info = env.reset(rng)
        info["command"] = command
        info = _init_reward_terms(info)

        def scan_step(carry, _):
            data, obs, info, rng, terminated = carry
            rng = jax.random.fold_in(rng, 0)
            action, _ = inference_fn(obs, rng)
            next_data, next_obs, reward, done, next_info = env.step(data, action, info)
            next_info["command"] = command

            alive = ~terminated
            masked_reward = reward * alive
            # Body-frame velocity for tracking metric (matches reward computation)
            base_quat = next_data.qpos[3:7]
            w, x, y, z = base_quat[0], -base_quat[1], -base_quat[2], -base_quat[3]
            xyz = jnp.array([x, y, z])
            t = 2.0 * jnp.cross(xyz, next_data.qvel[:3])
            body_vel = next_data.qvel[:3] + w * t + jnp.cross(xyz, t)
            track_lin = jnp.linalg.norm(command[:2] - body_vel[:2]) * alive
            track_ang = jnp.abs(command[2] - next_data.qvel[5]) * alive
            new_terminated = terminated | done.astype(jnp.bool_)

            carry = (next_data, next_obs, next_info, rng, new_terminated)
            return carry, {
                "reward": masked_reward,
                "alive": alive.astype(jnp.float32),
                "track_lin": track_lin,
                "track_ang": track_ang,
            }

        init_carry = (data, obs, info, rng, jnp.bool_(False))
        _, traj = jax.lax.scan(scan_step, init_carry, None, length=max_episode_steps)

        # Reduce per-step arrays to per-episode scalars on-device
        ep_len = traj["alive"].sum()
        ep_reward = traj["reward"].sum()
        alive_steps = jnp.maximum(ep_len, 1)
        return {
            "ep_len": ep_len,
            "ep_reward": ep_reward,
            "track_lin": traj["track_lin"].sum() / alive_steps,
            "track_ang": traj["track_ang"].sum() / alive_steps,
        }

    _metrics_batch = jax.jit(jax.vmap(_metrics_episode, in_axes=(0, None)))

    # ------------------------------------------------------------------
    # Viz rollout: collects only link xpos/xquat for HTML rendering
    # ------------------------------------------------------------------
    def _viz_episode(rng, command):
        """Run one episode, return link geometry for brax HTML visualization."""
        data, obs, info = env.reset(rng)
        info["command"] = command
        info = _init_reward_terms(info)

        def scan_step(carry, _):
            data, obs, info, rng, terminated = carry
            rng = jax.random.fold_in(rng, 0)
            action, _ = inference_fn(obs, rng)
            next_data, next_obs, reward, done, next_info = env.step(data, action, info)
            next_info["command"] = command
            alive = ~terminated
            new_terminated = terminated | done.astype(jnp.bool_)

            carry = (next_data, next_obs, next_info, rng, new_terminated)
            return carry, {
                "alive": alive.astype(jnp.float32),
                "xpos": next_data.xpos[1:],
                "xquat": next_data.xquat[1:],
            }

        init_carry = (data, obs, info, rng, jnp.bool_(False))
        _, traj = jax.lax.scan(scan_step, init_carry, None, length=max_episode_steps)
        return traj

    _viz_batch = jax.jit(jax.vmap(_viz_episode, in_axes=(0, None)))

    metrics = {}
    viz_rollouts = []

    for cmd_profile in tqdm(eval_commands, desc="Eval profiles", leave=False):
        name = cmd_profile["name"]
        command = jnp.array([
            cmd_profile["lin_vel_x"],
            cmd_profile["lin_vel_y"],
            cmd_profile["yaw_rate"],
        ])

        rngs = jax.random.split(jax.random.PRNGKey(num_steps), num_episodes)

        # --- Metrics: run all episodes, transfer only scalar aggregates ---
        batch_scalars = _metrics_batch(rngs, command)
        # Each leaf is (num_episodes,) -- a few scalars per episode
        ep_lens = np.array(batch_scalars["ep_len"])
        ep_rewards = np.array(batch_scalars["ep_reward"])
        track_lins = np.array(batch_scalars["track_lin"])
        track_angs = np.array(batch_scalars["track_ang"])

        metrics[f"eval/{name}/reward_mean"] = float(np.mean(ep_rewards))
        metrics[f"eval/{name}/reward_std"] = float(np.std(ep_rewards))
        metrics[f"eval/{name}/ep_length_mean"] = float(np.mean(ep_lens))
        metrics[f"eval/{name}/survival_rate"] = float(np.mean(ep_lens == max_episode_steps))
        metrics[f"eval/{name}/tracking_lin_vel"] = float(np.mean(track_lins))
        metrics[f"eval/{name}/tracking_ang_vel"] = float(np.mean(track_angs))

        # --- Viz: run only a few episodes, transfer xpos/xquat ---
        if num_viz_episodes > 0:
            viz_count = min(num_viz_episodes, num_episodes)
            viz_rngs = rngs[:viz_count]
            viz_traj = _viz_batch(viz_rngs, command)
            # (viz_count, max_episode_steps, ...)
            alive_all = np.array(viz_traj["alive"])
            xpos_all = np.array(viz_traj["xpos"])
            xquat_all = np.array(viz_traj["xquat"])

            for ep in range(viz_count):
                ep_len = int(alive_all[ep].sum())
                viz_rollouts.append({
                    "profile": name,
                    "episode": ep,
                    "ep_len": ep_len,
                    "xpos": xpos_all[ep, :ep_len],
                    "xquat": xquat_all[ep, :ep_len],
                    "command": np.array(command),
                })

    # Global aggregates
    all_rewards = [metrics[k] for k in metrics if k.endswith("/reward_mean")]
    all_survival = [metrics[k] for k in metrics if k.endswith("/survival_rate")]
    all_tracking_lin = [metrics[k] for k in metrics if k.endswith("/tracking_lin_vel")]
    if all_rewards:
        metrics["eval/reward_mean"] = float(np.mean(all_rewards))
        metrics["eval/survival_rate"] = float(np.mean(all_survival))
        metrics["eval/tracking_lin_vel"] = float(np.mean(all_tracking_lin))

    return metrics, viz_rollouts


# ---------------------------------------------------------------------------
# HTML visualization via Brax's built-in 3D viewer (no GPU/rendering needed)
# ---------------------------------------------------------------------------

def _render_brax_html(
    mj_model,
    xpos: np.ndarray,
    xquat: np.ndarray,
    height: int = 480,
) -> str | None:
    """Build an interactive 3D HTML visualization from link positions/rotations.

    Uses brax.io.html which generates a lightweight WebGL viewer -- no pixel
    rendering or GPU required.

    Args:
        mj_model: mujoco.MjModel instance
        xpos: (T, num_links, 3) link positions (world body excluded)
        xquat: (T, num_links, 4) link quaternions (world body excluded)
        height: viewer height in pixels

    Returns:
        HTML string or None on failure.
    """
    if len(xpos) == 0:
        print("  [video] SKIP: no frames to render", flush=True)
        return None

    try:
        from brax.base import Transform
        from brax.io.html import render as brax_html_render
        from brax.io.mjcf import load_model as brax_load_model

        sys = brax_load_model(mj_model)

        # Subsample for reasonable HTML size (target ~500 frames for slower playback)
        total = len(xpos)
        step = max(1, total // 500)

        # brax.io.html.render expects states with s.x.pos and s.x.rot
        class _VizState:
            __slots__ = ("x",)
            def __init__(self, pos, rot):
                self.x = Transform(pos=pos, rot=rot)

        states = [
            _VizState(pos=xpos[i], rot=xquat[i])
            for i in range(0, total, step)
        ]

        html = brax_html_render(sys, states, height=height, colab=False)
        return html
    except Exception as e:
        print(f"  [video] FAIL: brax HTML render error: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# WandB progress callback with evaluation
# ---------------------------------------------------------------------------

def make_wandb_progress_fn(train_cfg: dict, timing: dict):
    """Create a progress callback that logs scalar metrics to WandB."""
    import wandb

    first_call = {"done": False}

    def progress_fn(num_steps: int, metrics: dict):
        """Called by Brax PPO trainer with training/eval metrics."""
        if not first_call["done"]:
            first_call["done"] = True
            compile_time = time.time() - timing["compile_start"]
            print(f"  Compilation + first epoch took {compile_time:.1f}s", flush=True)

        train_data = {"train/num_steps": num_steps}
        eval_data = {}

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                v = value
            elif hasattr(value, "item"):
                v = value.item()
            else:
                continue

            if key.startswith("eval/"):
                eval_data[key] = v
            elif key.startswith("training/"):
                train_data[f"train/{key[len('training/'):]}"] = v
            else:
                train_data[f"train/{key}"] = v

        wandb.log(train_data, step=num_steps)
        if eval_data:
            wandb.log(eval_data, step=num_steps)

    return progress_fn


def make_policy_params_fn(
    train_cfg: dict,
    eval_cfg: dict,
    viz_cfg: dict,
    env: Go2JoystickEnv,
    use_wandb: bool = False,
    video_dir: str = "videos",
):
    """Create a policy_params callback for evaluation, video rendering, and logging.

    Brax calls policy_params_fn(step, make_policy, params) each eval epoch,
    providing the make_policy function and current params that progress_fn lacks.
    Works with or without wandb -- always saves videos locally.
    """
    wandb_mod = None
    if use_wandb:
        import wandb as wandb_mod

    video_interval = train_cfg.get("logging", {}).get("video_interval", 5_000_000)
    eval_train_cfg = eval_cfg.get("eval_during_training", {})
    eval_interval = eval_train_cfg.get("interval", 10_000_000)
    eval_enabled = eval_train_cfg.get("enabled", True)
    video_enabled = viz_cfg.get("training_video", {}).get("enabled", True)
    num_video_episodes = viz_cfg.get("training_video", {}).get("num_episodes", 3)

    last_video_step = {"value": 0}
    last_eval_step = {"value": 0}

    print(f"  [policy_params_fn] eval_enabled={eval_enabled}, eval_interval={eval_interval:,}, "
          f"video_enabled={video_enabled}, video_interval={video_interval:,}, "
          f"video_dir={video_dir}, use_wandb={use_wandb}", flush=True)

    def policy_params_fn(num_steps: int, make_policy, params):
        """Called by Brax PPO trainer with make_policy and params."""
        # Brax calls this once at step 0 before any training has happened.
        # Evaluating the freshly-initialized (random) policy is not informative,
        # so skip the pre-training call entirely.
        if num_steps == 0:
            print("  [policy_params_fn] skipping initial pre-training evaluation", flush=True)
            return

        print(f"  [policy_params_fn] called at step {num_steps:,}", flush=True)
        eval_data = {}
        video_data = {}

        # --- Run custom evaluation at intervals ---
        should_eval = (
            eval_enabled
            and (num_steps - last_eval_step["value"]) >= eval_interval
        )
        if should_eval:
            last_eval_step["value"] = num_steps
            try:
                inference_fn = make_policy(params)

                print(f"\n{'='*60}")
                print(f"  EVALUATION at step {num_steps:,}")
                print(f"{'='*60}")

                num_viz = num_video_episodes if video_enabled else 0
                eval_metrics, viz_rollouts = _run_eval_rollouts(
                    env, inference_fn, eval_cfg, num_steps,
                    num_viz_episodes=num_viz,
                )

                eval_data.update(eval_metrics)

                # Print eval stats
                print(f"  {'Profile':<20} {'Reward':>10} {'Survival':>10} {'Track Lin':>10}")
                print(f"  {'-'*50}")
                for cmd in eval_cfg.get("eval_commands", []):
                    name = cmd["name"]
                    r = eval_metrics.get(f"eval/{name}/reward_mean", 0)
                    s = eval_metrics.get(f"eval/{name}/survival_rate", 0)
                    t = eval_metrics.get(f"eval/{name}/tracking_lin_vel", 0)
                    print(f"  {name:<20} {r:>10.1f} {s:>10.1%} {t:>10.3f}")
                agg_r = eval_metrics.get("eval/reward_mean", 0)
                agg_s = eval_metrics.get("eval/survival_rate", 0)
                agg_t = eval_metrics.get("eval/tracking_lin_vel", 0)
                print(f"  {'AGGREGATE':<20} {agg_r:>10.1f} {agg_s:>10.1%} {agg_t:>10.3f}")
                print(f"{'='*60}")

                # Render brax HTML visualizations for viz rollouts
                if video_enabled and viz_rollouts:
                    video_count = 0
                    viz_height = viz_cfg.get("video", {}).get("height", 480)
                    html_dir = os.path.join(video_dir, f"step_{num_steps}")
                    os.makedirs(html_dir, exist_ok=True)
                    for r in viz_rollouts:
                        html_str = _render_brax_html(
                            env.mj_model, r["xpos"], r["xquat"],
                            height=viz_height,
                        )
                        if html_str is not None:
                            html_path = os.path.join(
                                html_dir, f"{r['profile']}_ep{r['episode']}.html",
                            )
                            with open(html_path, "w") as f:
                                f.write(html_str)
                            if wandb_mod is not None:
                                key = f"video/{r['profile']}_ep{r['episode']}"
                                video_data[key] = wandb_mod.Html(open(html_path))
                            video_count += 1
                    print(f"  [video] Rendered {video_count} brax HTML visualizations "
                          f"(local: {html_dir}/, wandb: {use_wandb})", flush=True)

            except Exception as e:
                print(f"  [eval] FAILED at step {num_steps:,}: {e}", flush=True)
                import traceback
                traceback.print_exc()

        # --- Render video at video_interval even outside eval ---
        elif (
            video_enabled
            and (num_steps - last_video_step["value"]) >= video_interval
        ):
            last_video_step["value"] = num_steps
            try:
                inference_fn = make_policy(params)

                # JIT-compiled short rollout for visualization
                @jax.jit
                def _quick_rollout(rng):
                    data, obs, info = env.reset(rng)
                    if "reward_terms" not in info:
                        info["reward_terms"] = {
                            k: jnp.float32(0.0)
                            for k in [
                                "tracking_lin_vel", "tracking_ang_vel", "lin_vel_z",
                                "ang_vel_xy", "orientation", "base_height", "torques",
                                "action_rate", "action_rate_2nd", "dof_pos_limits",
                                "feet_air_time", "foot_slip", "feet_clearance",
                                "dof_vel_limits", "collision",
                            ]
                        }

                    def scan_step(carry, _):
                        data, obs, info, rng, terminated = carry
                        rng = jax.random.fold_in(rng, 0)
                        action, _ = inference_fn(obs, rng)
                        data, obs, reward, done, info = env.step(data, action, info)
                        new_terminated = terminated | done.astype(jnp.bool_)
                        carry = (data, obs, info, rng, new_terminated)
                        per_step = {
                            "alive": (~terminated).astype(jnp.float32),
                            "xpos": data.xpos[1:],
                            "xquat": data.xquat[1:],
                        }
                        return carry, per_step

                    init_carry = (data, obs, info, rng, jnp.bool_(False))
                    _, traj = jax.lax.scan(scan_step, init_carry, None, length=200)
                    return traj

                rng = jax.random.PRNGKey(num_steps)
                traj = _quick_rollout(rng)
                alive_mask = np.array(traj["alive"])
                ep_len = max(int(alive_mask.sum()), 1)

                viz_height = viz_cfg.get("video", {}).get("height", 480)
                html_str = _render_brax_html(
                    env.mj_model,
                    np.array(traj["xpos"][:ep_len]),
                    np.array(traj["xquat"][:ep_len]),
                    height=viz_height,
                )
                if html_str is not None:
                    html_dir = os.path.join(video_dir, f"step_{num_steps}")
                    os.makedirs(html_dir, exist_ok=True)
                    html_path = os.path.join(html_dir, "training_rollout.html")
                    with open(html_path, "w") as f:
                        f.write(html_str)
                    if wandb_mod is not None:
                        video_data["video/training_rollout"] = wandb_mod.Html(open(html_path))
            except Exception as e:
                print(f"  [video] FAILED at step {num_steps:,}: {e}", flush=True)
                import traceback
                traceback.print_exc()

        if wandb_mod is not None:
            if eval_data:
                wandb_mod.log(eval_data, step=num_steps)
            if video_data:
                wandb_mod.log(video_data, step=num_steps)

    return policy_params_fn


def make_print_progress_fn(timing: dict):
    """Create a print-based progress function that mirrors wandb logging."""
    start_time = time.time()
    first_call = {"done": False}

    def _scalar(metrics, key, default=0):
        v = metrics.get(key, default)
        return v.item() if hasattr(v, "item") else v

    def progress_fn(num_steps: int, metrics: dict):
        if not first_call["done"]:
            first_call["done"] = True
            compile_time = time.time() - timing["compile_start"]
            print(f"  Compilation + first epoch took {compile_time:.1f}s", flush=True)

        elapsed = time.time() - start_time

        # ---- Header ----
        print(f"\n{'─'*70}")
        print(f"  Step {num_steps:>12,}  |  Elapsed: {elapsed:.0f}s")
        print(f"{'─'*70}")

        # ---- Training metrics (from PPO loss) ----
        total_loss = _scalar(metrics, "training/total_loss")
        policy_loss = _scalar(metrics, "training/policy_loss")
        v_loss = _scalar(metrics, "training/v_loss")
        entropy_loss = _scalar(metrics, "training/entropy_loss")
        kl = _scalar(metrics, "training/kl_mean")
        lr = _scalar(metrics, "training/learning_rate")
        policy_std = _scalar(metrics, "training/policy_dist_mean_std")
        train_sps = _scalar(metrics, "training/sps")
        train_walltime = _scalar(metrics, "training/walltime")

        print(f"  Training:")
        print(f"    loss: {total_loss:>10.4f}  (policy: {policy_loss:.4f}  value: {v_loss:.4f}  entropy: {entropy_loss:.4f})")
        print(f"    kl: {kl:>10.6f}    lr: {lr:.2e}    policy_std: {policy_std:.4f}")
        print(f"    sps: {train_sps:>10,.0f}    walltime: {train_walltime:.1f}s")

        # ---- Eval metrics (from Brax evaluator) ----
        eval_reward = _scalar(metrics, "eval/episode_reward")
        eval_reward_std = _scalar(metrics, "eval/episode_reward_std")
        avg_ep_len = _scalar(metrics, "eval/avg_episode_length")
        std_ep_len = _scalar(metrics, "eval/std_episode_length")
        eval_sps = _scalar(metrics, "eval/sps")
        eval_time = _scalar(metrics, "eval/epoch_eval_time")

        if eval_reward or avg_ep_len:
            print(f"  Eval:")
            print(f"    reward: {eval_reward:>10.2f} +/- {eval_reward_std:.2f}")
            print(f"    ep_length: {avg_ep_len:>7.0f} +/- {std_ep_len:.0f}")
            print(f"    eval_sps: {eval_sps:>7,.0f}    eval_time: {eval_time:.1f}s")

        # ---- Per-reward-term eval breakdown ----
        reward_term_keys = sorted([
            k for k in metrics
            if k.startswith("eval/episode_") and not k.endswith("_std") and k != "eval/episode_reward"
        ])
        if reward_term_keys:
            print(f"  Reward terms (eval episode mean):")
            for key in reward_term_keys:
                name = key.replace("eval/episode_", "")
                val = _scalar(metrics, key)
                std_val = _scalar(metrics, f"{key}_std")
                print(f"    {name:<25s} {val:>10.4f} +/- {std_val:.4f}")

        print(f"{'─'*70}", flush=True)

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
    eval_cfg = configs["eval"]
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

    # --- Run name and video directory (shared by wandb and dashboard) ---
    run_name = f"go2-ppo-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    video_base = viz_cfg.get("video", {}).get("output_dir", "videos")
    video_dir = os.path.join(video_base, run_name)
    os.makedirs(video_dir, exist_ok=True)

    import json as _json
    _run_meta = {
        "name": run_name,
        "created": datetime.datetime.now().isoformat(),
        "config": flatten_config(configs),
    }
    with open(os.path.join(video_dir, "run_meta.json"), "w") as f:
        _json.dump(_run_meta, f, indent=2, default=str)
    print(f"Run: {run_name}  (videos -> {video_dir})")

    # --- Initialize WandB ---
    use_wandb = log_cfg.get("use_wandb", False)
    if use_wandb:
        import wandb

        wandb.init(
            project=log_cfg.get("wandb_project", "go2-locomotion"),
            entity=log_cfg.get("wandb_entity", None),
            group=log_cfg.get("wandb_group", "ppo-training"),
            name=run_name,
            config=flatten_config(configs),
        )

        # Upload training script and configs to wandb
        project_dir = str(Path(__file__).resolve().parent.parent)
        wandb.save(os.path.abspath(__file__), base_path=project_dir, policy="now")
        config_dir = Path("configs")
        if config_dir.exists():
            for cfg_file in config_dir.glob("*.yaml"):
                wandb.save(str(cfg_file.resolve()), base_path=project_dir, policy="now")

        timing = {"compile_start": 0.0}
        progress_fn = make_wandb_progress_fn(train_cfg, timing)
        policy_params_fn = make_policy_params_fn(
            train_cfg, eval_cfg, viz_cfg, env, use_wandb=True, video_dir=video_dir,
        )
    else:
        timing = {"compile_start": 0.0}
        progress_fn = make_print_progress_fn(timing)
        policy_params_fn = make_policy_params_fn(
            train_cfg, eval_cfg, viz_cfg, env, use_wandb=False, video_dir=video_dir,
        )

    # --- Create network factory ---
    network_factory = make_ppo_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        config=train_cfg,
    )

    # --- Create Brax-compatible environment wrapper ---
    from brax.envs.wrappers import training as training_wrappers

    # Reward term names must match env.step() output for consistent pytree structure
    _REWARD_TERM_NAMES = [
        "tracking_lin_vel", "tracking_ang_vel", "lin_vel_z", "ang_vel_xy",
        "orientation", "base_height", "torques", "action_rate",
        "action_rate_2nd", "dof_pos_limits", "feet_air_time", "foot_slip",
        "feet_clearance", "dof_vel_limits", "collision",
    ]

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
            # Initialize reward_terms with zeros so pytree structure matches step()
            zero_terms = {k: jnp.float32(0.0) for k in _REWARD_TERM_NAMES}
            info["reward_terms"] = zero_terms
            metrics = {**zero_terms, "reward": jnp.float32(0.0)}
            return State(
                pipeline_state=data,
                obs=obs,
                reward=jnp.float32(0.0),
                done=jnp.float32(0.0),
                metrics=metrics,
                info=info,
            )

        def step(self, state, action):
            data, obs, reward, done, info = self._env.step(
                state.pipeline_state, action, state.info
            )
            from brax.envs.base import State
            reward_terms = info.get("reward_terms", {})
            metrics = {**reward_terms, "reward": reward}
            return State(
                pipeline_state=data,
                obs=obs,
                reward=reward,
                done=done.astype(jnp.float32),
                metrics=metrics,
                info=info,
            )

    brax_env = BraxEnvAdapter(env)

    # --- Run PPO training ---
    num_evals = train_cfg.get("num_evals", 20)
    devices = jax.devices()
    env_step_per_training = (
        ppo_cfg["batch_size"] * ppo_cfg["unroll_length"] * ppo_cfg["num_minibatches"]
    )
    steps_per_eval = int(
        np.ceil(train_cfg["num_timesteps"] / max(num_evals - 1, 1))
        / env_step_per_training
    ) * env_step_per_training

    print(f"\n{'='*60}")
    print(f"  PPO Training Configuration")
    print(f"{'='*60}")
    print(f"  Timesteps:      {train_cfg['num_timesteps']:>12,}")
    print(f"  Num envs:       {train_cfg['num_envs']:>12,}")
    print(f"  Episode length: {train_cfg['episode_length']:>12,}")
    print(f"  Num evals:      {num_evals:>12,}")
    print(f"  Steps/eval:     {steps_per_eval:>12,}")
    print(f"  Batch size:     {ppo_cfg['batch_size']:>12,}")
    print(f"  Minibatches:    {ppo_cfg['num_minibatches']:>12,}")
    print(f"  Unroll length:  {ppo_cfg['unroll_length']:>12,}")
    print(f"  Learning rate:  {ppo_cfg['learning_rate']:>12}")
    print(f"  Devices:        {len(devices)}x {devices[0].platform.upper()}")
    print(f"{'='*60}")
    print(f"  Compiling training step (this may take a few minutes)...", flush=True)
    timing["compile_start"] = time.time()

    make_inference_fn, params, _ = ppo_train(
        environment=brax_env,
        num_timesteps=train_cfg["num_timesteps"],
        episode_length=train_cfg["episode_length"],
        num_envs=train_cfg["num_envs"],
        action_repeat=ppo_cfg.get("action_repeat", 1),
        learning_rate=ppo_cfg["learning_rate"],
        entropy_cost=ppo_cfg["entropy_cost"],
        discounting=ppo_cfg["discounting"],
        gae_lambda=ppo_cfg.get("gae_lambda", 0.95),
        unroll_length=ppo_cfg["unroll_length"],
        batch_size=ppo_cfg["batch_size"],
        num_minibatches=ppo_cfg["num_minibatches"],
        num_updates_per_batch=ppo_cfg["num_updates_per_batch"],
        clipping_epsilon=ppo_cfg.get("clipping_epsilon", 0.2),
        max_grad_norm=ppo_cfg.get("max_grad_norm", 1.0),
        reward_scaling=ppo_cfg.get("reward_scaling", 1.0),
        normalize_observations=ppo_cfg.get("normalize_observations", True),
        num_evals=num_evals,
        num_eval_envs=ppo_cfg.get("num_eval_envs", 128),
        deterministic_eval=ppo_cfg.get("deterministic_eval", True),
        seed=train_cfg["seed"],
        network_factory=network_factory,
        progress_fn=progress_fn,
        policy_params_fn=policy_params_fn,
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
        wandb.save(str(ckpt_path.resolve()), base_path=str(Path.cwd()), policy="now")
        wandb.finish()

    return make_inference_fn, params


def _apply_debug_overrides(configs: dict, config_dir: str = "configs"):
    """Apply debug config overrides for fast iteration."""
    debug_path = Path(config_dir) / "debug.yaml"
    if debug_path.exists():
        from go2_locomotion.utils import load_config
        debug_cfg = load_config(str(debug_path))
    else:
        debug_cfg = {}

    # Merge debug overrides into each config section
    for section in ("train", "eval"):
        if section in debug_cfg and section in configs:
            configs[section] = merge_config_overrides(
                configs[section], flatten_config(debug_cfg[section])
            )

    print("[DEBUG MODE] Using reduced settings for fast iteration")
    print(f"  num_timesteps: {configs['train']['num_timesteps']:,}")
    print(f"  num_envs: {configs['train']['num_envs']}")
    print(f"  episode_length: {configs['train']['episode_length']}")
    print(f"  wandb: {configs['train'].get('logging', {}).get('use_wandb', False)}")
    return configs


def parse_args():
    parser = argparse.ArgumentParser(description="Train Go2 locomotion policy with PPO")
    parser.add_argument("--config_dir", type=str, default="configs", help="Config directory")
    parser.add_argument("--mjcf_path", type=str, default=None, help="Path to Go2 MJCF")
    parser.add_argument("--debug", action="store_true", help="Use debug settings for fast iteration")
    parser.add_argument(
        "--overrides", nargs="*", default=[],
        help="Config overrides in key=value format (e.g., ppo.learning_rate=1e-4)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    configs = load_all_configs(args.config_dir)

    if args.debug:
        configs = _apply_debug_overrides(configs, args.config_dir)

    # Parse overrides (applied after debug, so CLI overrides win)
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
