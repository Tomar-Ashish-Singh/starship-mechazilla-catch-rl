<div align="center">

# 🚀 3D Starship Mechazilla Chopstick Tower Catch via CUDA GPU Deep RL (PPO)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/CUDA-128--Env%20Tensor%20Physics-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3%20PPO-FF6F00?style=for-the-badge)](https://stable-baselines3.readthedocs.io/)
[![Three.js](https://img.shields.io/badge/Live%20Neural%203D-Three.js-000000?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)

**A zero-copy batched PyTorch CUDA 6-DOF rocket booster recovery agent trained for 1,500,000 timesteps across a 4-stage storm-wind curriculum, featuring Continuous Thrust Vector Control (TVC) and an interactive browser-based Three.js neural network flight simulator.**

[🌐 Live Interactive 3D Neural Flight Simulator](https://tomar-ashish-singh.github.io/starship-mechazilla-catch-rl/) • [📦 Trained PPO Weights](./models/best_model/best_model.zip) • [📊 CUDA Training Timeline](./logs/training_timeline.csv)

</div>

---

## 🎥 True-RGB 3D Mechazilla Chopstick Catch Rollout (`0.07m` Radial Precision)

The trained PPO agent compensates for extreme crosswind shear and stochastic turbulence gusts, nulls out lateral offset (`0.07m` final radial error), and locks the Super Heavy forward catch pins into the Mechazilla chopsticks at `35.0m` altitude in `7.15s` (`144` steps):

https://github.com/Tomar-Ashish-Singh/starship-mechazilla-catch-rl/raw/main/starship_catch_demo.mp4

> **Interactive Live Neural Network Demo:** Open [`index.html`](./index.html) / [`starship_catch_3d.html`](./starship_catch_3d.html) (or launch the [GitHub Pages Live 3D Simulator](https://tomar-ashish-singh.github.io/starship-mechazilla-catch-rl/)) to adjust crosswinds, altitude wind shear, turbulence, and drop offsets in real time while the exported `[256, 256]` PPO Actor network flies the booster live in your browser.

---

## 📈 1,500,000-Step CUDA GPU Training & Storm-Wind Benchmarks

### 1. 4-Stage Curriculum PPO Progression (`1,500,000` Timesteps)
![Starship PPO Curriculum Curve](./assets/starship_training_curve.png)

### 2. CUDA Wall-Clock Speed & Radial Precision Convergence
![Starship Time Tracking](./assets/starship_time_tracking.png)

### 3. 30-Episode Unseen Storm Wind Stress Test (`100.0%` Catch Rate)
![Starship Evaluation Benchmarks](./assets/starship_eval_benchmarks.png)

| Metric / System Spec | Result / Configuration | Details |
| :--- | :---: | :--- |
| **CUDA GPU Training Speed** | **`133.8s (2.23 mins)`** | Up to **`13,593 FPS`** (`~11,451 FPS` avg) across 128 batched CUDA envs |
| **30-Episode Storm Catch Rate** | **`100.0% (30/30)`** | Unseen seeds under `±5.0 m/s` base crosswind + `±2.6 m/s` altitude shear + gusts |
| **Peak Stage 4 Mean Radial Err** | **`0.47m`** | Sub-half-meter alignment inside `0.85m` chopstick pin capture radius |
| **Featured 3D Demo Precision** | **`0.07m`** | Caught in `7.15s` (`144` control steps) |
| **Control Action Space** | `4D Continuous TVC` | Engine gimbal pitch, gimbal yaw (`±16°`), roll RCS, and main throttle `[0, 1]` |
| **Policy & Web Deployment** | `MLP [256, 256]` + `VecNormalize` | Exported to standalone JavaScript for real-time 60 FPS browser inference |

---

## 📂 Repository Structure

```text
starship-mechazilla-catch-rl/
├── assets/
│   ├── starship_training_curve.png    # 1.5M-step 4-stage curriculum reward curve
│   ├── starship_time_tracking.png     # CUDA wall-clock seconds vs. catch rate & radial error
│   └── starship_eval_benchmarks.png   # 30-episode unseen storm wind stress test (100% catch rate)
├── models/
│   ├── best_model/best_model.zip      # Best Stage 4 PPO checkpoint
│   ├── ppo_starship_catch_final.zip   # Final 1.5M-step policy weights
│   └── vec_normalize.pkl              # Saved observation normalization statistics
├── logs/
│   ├── training_timeline.csv          # Step-by-step CUDA FPS, elapsed time, catch rate & error log
│   └── train_monitor.monitor.csv      # Episode reward & length logs
├── starship_catch_demo.mp4            # 1280x720 True-RGB 3D rollout video with telemetry HUD
├── index.html                         # GitHub Pages live interactive neural-network 3D simulator
├── starship_catch_3d.html             # Standalone interactive Three.js + JS PPO policy simulator
├── telemetry_trace_3d.json            # Exported 6-DOF state-action catch trace (0.07m offset)
├── run_agent.py                       # Standalone Python environment & evaluation script
└── requirements.txt                   # Reproducible Python dependencies
```

---

## ⚡ Local Quickstart

```bash
git clone https://github.com/Tomar-Ashish-Singh/starship-mechazilla-catch-rl.git
cd starship-mechazilla-catch-rl
pip install -r requirements.txt
python run_agent.py
```
