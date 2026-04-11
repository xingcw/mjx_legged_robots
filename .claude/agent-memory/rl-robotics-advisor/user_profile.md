---
name: Mr. Xing - Robotics RL Researcher
description: User profile for Mr. Xing who is training Go2 quadruped locomotion policies using PPO with MJX/Brax on TPU
type: user
---

Mr. Xing is training legged robot locomotion policies using:
- Robot: Unitree Go2 quadruped
- Simulator: MuJoCo MJX (JAX-accelerated)
- RL algorithm: PPO via Brax's training pipeline
- Hardware: Google TPUs
- Logging: WandB

The project also involves a hypernetwork that operates on policy weights (two-stage: autoencoder on policy weights, then hypernetwork in latent space).
