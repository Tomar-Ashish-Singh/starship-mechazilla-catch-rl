<div align="center">

# 🚀 6-DOF Starship Mechazilla Tower Catch via Batched CUDA Deep RL

**Autonomous Super Heavy Booster Guidance, Navigation & Control (GNC) using Proximal Policy Optimization (PPO), Zero-Effort-Miss (ZEM) Trajectory Shaping, Continuous Thrust Vector Control (TVC), and Real-Time WebGL Neural Inference**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/Physics-128--Env%20Batched%20CUDA%20Tensors-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL%20Algorithm-PPO%20(MLP%20256x256)-FF6F00?style=flat-square)](https://stable-baselines3.readthedocs.io/)
[![Three.js WebGL](https://img.shields.io/badge/Interactive%20Demo-Three.js%20Live%20Policy-000000?style=flat-square&logo=threedotjs&logoColor=white)](https://threejs.org/)

[🌐 Live Interactive 3D Neural Simulator](https://tomar-ashish-singh.github.io/starship-mechazilla-catch-rl/) · [📦 Trained PPO Weights](./models/best_model/best_model.zip) · [📊 CUDA Training Logs](./logs/training_timeline.csv) · [🧪 Run 30-Episode Test](./run_agent.py)

</div>

---

## Executive Summary

This repository implements an end-to-end **6-Degree-of-Freedom (6-DOF) rigid-body rocket recovery controller** trained to guide a returning orbital-class booster into the Orbital Launch Integration Tower (Mechazilla) catch arms under severe altitude-dependent wind shear and stochastic turbulence gusts.

- **Zero-Copy Batched CUDA Simulation:** Custom vectorized environment (`TorchStarshipVecEnv`) executing **128 parallel 6-DOF physics instances** natively in GPU VRAM, reaching **`12,190 FPS`** (`~10,672 FPS` average) and completing **`1,966,080` timesteps in `186.6 seconds (3.11 minutes)`** on an NVIDIA Tesla T4.
- **100.0% Unseen Storm-Wind Reliability (`30/30`):** Evaluated across 30 unseen random seeds with `±5.0 m/s` base crosswinds, `±2.6 m/s` altitude wind gradients, stochastic turbulence, and `±25m` initial lateral offsets—achieving a **100.0% catch rate**, **`492.3 ± 80.0` mean stress-test reward**, and **`0.32m` (32 cm) best Stage-4 mean radial error**.
- **Monotonic Zero-Effort-Miss (ZEM) Guidance:** Combines ZEM velocity-vector tracking with outward radial drift suppression and quintic hydraulic chopstick actuation so the booster descends along a single smooth arc without mid-burn S-oscillations or arm-hull clipping.
- **Browser-Native Neural GNC Deployment:** Exported trained PyTorch actor weights (`[256, 256]` Tanh MLP) and running observation normalization statistics (`VecNormalize`) directly into a zero-backend **Three.js WebGL simulator** (`index.html`), enabling interactive wind perturbation and mid-air gust injection at 60 FPS.

---

## 🎥 3D Rollout Demonstration (`0.07m` Final Radial Offset)

https://github.com/Tomar-Ashish-Singh/starship-mechazilla-catch-rl/raw/main/starship_catch_demo.mp4

> **Interactive Live Neural Network Demo:** Launch [`index.html`](./index.html) or open the **[GitHub Pages Live 3D Simulator](https://tomar-ashish-singh.github.io/starship-mechazilla-catch-rl/)** to adjust crosswind vectors, altitude wind shear, turbulence intensity, and initial drop offsets in real time while the exported PPO policy gimbals the Raptor engines to capture the booster.

---

## 📊 Quantitative Benchmarks & Training Diagnostics

| Metric / System Spec | Result / Configuration | Engineering Details |
| :--- | :---: | :--- |
| **Total Training Timesteps** | **`1,966,080`** | 4-stage automated curriculum across 128 parallel CUDA environments |
| **CUDA Wall-Clock Runtime** | **`186.6s (3.11 mins)`** | Up to **`12,190 FPS`** (`~10,672 FPS` avg) on NVIDIA Tesla T4 |
| **30-Episode Storm Stress Test** | **`100.0% (30/30)`** | Mean reward **`492.3 ± 80.0`** on unseen seeds (`±5.0 m/s` wind + `±2.6 m/s` shear) |
| **Best Stage-4 Mean Radial Err** | **`0.32m` (32 cm)** | Peak Stage-4 eval reward **`493.4`** inside `0.80m` capture radius |
| **Featured 3D Rollout Offset** | **`0.07m`** | Caught in `7.15s` (`144` control steps) with smooth 1.6s hydraulic cradle |
| **Control Action Space (`4D`)** | `Continuous TVC + RCS` | Pitch gimbal `[-1, 1]` (`±16°`), yaw gimbal `[-1, 1]` (`±16°`), roll RCS, and throttle `[0, 1]` |
| **Policy & Web Deployment** | `MLP [256, 256]` + `VecNormalize` | Standalone JavaScript forward pass running at 60 FPS in Three.js WebGL |

### 1. 30-Episode Unseen Storm Wind Stress Test (`100.0%` Catch Rate)
All 30 unseen evaluation episodes cleared the `0.80m` chopstick capture envelope (`492.3 ± 80.0` mean reward):
![30-Episode Evaluation Benchmarks](./assets/starship_eval_benchmarks.png)

### 2. CUDA Wall-Clock Convergence & Radial Precision (`0.32m` Best Mean Error)
The policy locked onto a 100.0% extreme-wind catch plateau at `983k` steps (~96 seconds) and maintained `100.0%` across all remaining Stage-3 and Stage-4 checkpoints:
![CUDA Time Tracking and Radial Error](./assets/starship_time_tracking.png)

### 3. 4-Stage Curriculum Reward Progression (`2,000,000` Timesteps)
![2.0M-Step Curriculum Learning Curve](./assets/starship_training_curve.png)

---

## 📂 Repository Structure

```text
starship-mechazilla-catch-rl/
├── assets/
│   ├── starship_eval_benchmarks.png          # 30-episode unseen storm wind stress test & precision scatter
│   ├── starship_time_tracking.png            # CUDA wall-clock seconds vs. catch rate & radial error
│   └── starship_training_curve.png           # 2.0M-step 4-stage curriculum reward curve
├── models/
│   ├── best_model/best_model.zip             # Best Stage-4 PPO checkpoint (493.4 peak eval reward)
│   ├── ppo_starship_catch_final.zip          # Final 2.0M-step trained policy
│   └── vec_normalize.pkl                     # Running observation mean/variance statistics
├── logs/
│   ├── training_timeline.csv                 # Checkpoint telemetry (timesteps, stage, FPS, catch rate, error)
│   └── train_monitor.monitor.csv             # Episode-level training rewards and lengths
├── starship_catch_demo.mp4                   # 1280x720 ~18s 3D rollout video with hydraulic capture & HUD
├── index.html                                # GitHub Pages entry for interactive Three.js neural simulator
├── starship_catch_3d.html                    # Standalone WebGL simulator with embedded JS policy weights
├── telemetry_trace_3d.json                   # Full 6-DOF state-action rollout trace
├── run_agent.py                              # Standalone Python 30-episode evaluation script
└── requirements.txt                          # Python environment dependencies
```

---

## ⚡ Local Quickstart

```bash
git clone https://github.com/Tomar-Ashish-Singh/starship-mechazilla-catch-rl.git
cd starship-mechazilla-catch-rl
pip install -r requirements.txt
python run_agent.py
```
