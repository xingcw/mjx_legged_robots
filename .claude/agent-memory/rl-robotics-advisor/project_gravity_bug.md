---
name: Projected gravity bug diagnosis
description: Critical bug found in env.py where projected gravity uses wrong rotation direction, causing observation and reward corruption
type: project
---

A critical bug was identified on 2025-04-11 in go2_locomotion/env.py: projected gravity computation uses _rotate_vec_by_quat (body-to-world) instead of _rotate_vec_by_quat_inv (world-to-body). This corrupts the observation, orientation reward, and termination check. Symptoms: oscillating gait, failure to track forward/backward velocity commands, turning partially working.

**Why:** The quaternion in qpos[3:7] represents body-to-world orientation. To project world gravity into body frame, the inverse rotation is needed. Using the forward rotation produces a vector in the wrong frame.

**How to apply:** When debugging locomotion training failures, always verify that observation frame conventions are consistent between obs construction, reward computation, and termination checks.

Additional issues identified in the same session:
- tracking_sigma too tight (0.25 -> 0.5)
- ang_vel_xy penalty too strong (-0.5 -> -0.05, was dominating tracking reward)
- gamma too short (0.97 -> 0.99)
- Angular velocity reward uses world frame but obs uses body frame (inconsistency)
- Rear leg default joint positions (1.0 vs 0.8 for front) may be incorrect
