<div align="center">

# 6-DOF Starship Mechazilla Tower Catch via Batched CUDA Deep Reinforcement Learning

**Autonomous Super Heavy Booster Guidance, Navigation & Control (GNC) using Proximal Policy Optimization (PPO), Continuous Thrust Vector Control (TVC), and Real-Time WebGL Neural Inference**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/Physics-128--Env%20Batched%20CUDA%20Tensors-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL%20Algorithm-PPO%20(MLP%20256x256)-FF6F00?style=flat-square)](https://stable-baselines3.readthedocs.io/)
[![Three.js WebGL](https://img.shields.io/badge/Interactive%20Demo-Three.js%20Live%20Policy-000000?style=flat-square&logo=threedotjs&logoColor=white)](https://threejs.org/)

[Live Interactive 3D Simulator](https://tomar-ashish-singh.github.io/starship-mechazilla-catch-rl/) · [Trained Policy Weights](./models/best_model/best_model.zip) · [Training Telemetry Logs](./logs/training_timeline.csv) · [Standalone Evaluation](./run_agent.py)

</div>

---

## Executive Summary

This repository implements an end-to-end **6-Degree-of-Freedom (6-DOF) rigid-body rocket recovery controller** capable of guiding a returning booster into the Orbital Launch Integration Tower (Mechazilla) catch arms under severe altitude-dependent wind shear and stochastic turbulence gusts.

- **Zero-Copy Batched CUDA Simulation:** Custom vectorized environment (`TorchStarshipVecEnv`) executing **128 parallel 6-DOF physics instances** natively in GPU VRAM, reaching **13,593 FPS** and completing **1,500,000 timesteps in 133.8 seconds (2.23 minutes)** on an NVIDIA Tesla T4.
- **100% Unseen Storm-Wind Reliability:** Evaluated across 30 unseen random seeds with `±5.0 m/s` base crosswinds, `±2.6 m/s` altitude wind gradients, and `±25m` initial lateral offsets—achieving a **100.0% catch rate (30/30)** and **`0.47m` best Stage-4 mean radial error** (with **`0.07m`** radial precision on the featured rollout).
- **Browser-Native Neural GNC Deployment:** Exported PyTorch actor weights (`[256, 256]` Tanh MLP) and running observation normalization statistics (`VecNormalize`) directly into a zero-backend **Three.js WebGL simulator** (`index.html`), allowing real-time interactive wind perturbation and mid-air gust injection at 60 FPS.

---

## 3D Rollout Demonstration (`0.07m` Final Radial Offset)

https://github.com/Tomar-Ashish-Singh/starship-mechazilla-catch-rl/raw/main/starship_catch_demo.mp4

> **Interactive Browser Simulation:** Launch [`index.html`](./index.html) or visit the **[Live GitHub Pages Simulator](https://tomar-ashish-singh.github.io/starship-mechazilla-catch-rl/)** to adjust crosswind vectors, wind shear gradients, turbulence intensity, and initial drop offsets in real time while the trained PPO policy actively gimbals the Raptor engines to capture the booster.

---

## System Architecture & Control Formulation

| Component | Specification | Engineering Details |
| :--- | :--- | :--- |
| **State Observation (`15D`)** | Continuous Normalized Vector | Relative catch-pin position `(Δx, Δy, Δz)`, linear velocity `(vx, vy, vz)`, Euler attitude `(roll, pitch, yaw)`, body angular rates `(ωx, ωy, ωz)`, instantaneous wind `(wx, wy)`, and chopstick arm closure state |
| **Control Action (`4D`)** | Continuous TVC + RCS | Pitch gimbal `[-1, 1]` (`±16°`), yaw gimbal `[-1, 1]` (`±16°`), roll RCS torque `[-1, 1]`, and main engine throttle `[0, 1]` |
| **Aerodynamics & Disturbances** | Quadratic Drag + Shear | Altitude-scaled wind shear `W(z) = W_base + ∇W·(z/100m) + N(0, σ_gust)` coupled with quadratic aerodynamic drag and rotational damping |
| **Curriculum Progression** | 4-Stage Automated Schedule | **Stage 1 (`0–300k`):** Hover-slam & upright attitude → **Stage 2 (`300k–650k`):** Crosswinds (`±2.5 m/s`) → **Stage 3 (`650k–1.05M`):** Wind shear (`±4.0 m/s`) → **Stage 4 (`1.05M–1.5M`):** Storm gusts (`±5.0 m/s`, `0.85m` capture radius) |
| **Policy Optimization** | PPO (`Actor-Critic`) | Separate `[256, 256]` Tanh networks for Actor and Critic, `32,768` transitions/batch (`128 envs × 256 steps`), `batch_size=2048`, cosine learning rate decay (`3e-4 → 2.4e-5`) |

---

## Quantitative Benchmarks & Training Diagnostics

### 1. 30-Episode Unseen Storm Wind Stress Test (`100.0%` Catch Rate)
All 30 unseen evaluation episodes cleared the `0.85m` chopstick capture envelope (`410.6 ± 78.3` mean reward), with bullseye catches down to `0.07m` radial offset:
![30-Episode Evaluation Benchmarks](./assets/starship_eval_benchmarks.png)

### 2. CUDA Wall-Clock Convergence & Radial Precision
The policy reached a 100% extreme-wind catch plateau within **82 seconds** of wall-clock GPU training and converged to sub-half-meter radial guidance accuracy:
![CUDA Time Tracking and Radial Error](./assets/starship_time_tracking.png)

### 3. 4-Stage Curriculum Reward Progression (`1,500,000` Timesteps)
![1.5M-Step Curriculum Learning Curve](./assets/starship_training_curve.png)

---

## Repository Layout

```text
starship-mechazilla-catch-rl/
├── assets/
│   ├── starship_eval_benchmarks.png   # 30-episode unseen storm wind stress test & precision scatter
│   ├── starship_time_tracking.png     # CUDA wall-clock seconds vs. catch rate & radial error
│   └── starship_training_curve.png    # 1.5M-step 4-stage curriculum reward curve
├── models/
│   ├── best_model/best_model.zip      # Best Stage-4 PPO checkpoint
│   ├── ppo_starship_catch_final.zip   # Final 1.5M-step trained policy
│   └── vec_normalize.pkl              # Running observation mean/variance statistics
├── logs/
│   ├── training_timeline.csv          # Checkpoint telemetry (timesteps, stage, FPS, catch rate, radial error)
│   └── train_monitor.monitor.csv      # Episode-level training rewards and lengths
├── starship_catch_demo.mp4            # 1280x720 3D rollout video with hydraulic capture & telemetry HUD
├── index.html                         # GitHub Pages entry for interactive Three.js neural simulator
├── starship_catch_3d.html             # Standalone WebGL simulator with embedded JS policy weights
├── telemetry_trace_3d.json            # Full 6-DOF state-action rollout trace
├── run_agent.py                       # Standalone Python inference and evaluation script
└── requirements.txt                   # Python environment dependencies
```

---

## Quickstart & Local Evaluation

```bash
git clone https://github.com/Tomar-Ashish-Singh/starship-mechazilla-catch-rl.git
cd starship-mechazilla-catch-rl
pip install -r requirements.txt
python run_agent.py
```
