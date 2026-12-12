import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize


class StarshipCatch3DEnv(gym.Env):
    def __init__(self, max_steps=380):
        super().__init__()
        self.max_steps = max_steps
        self.dt = 0.05
        self.gravity = 9.81
        self.max_thrust = 25.5
        self.gimbal_limit = np.deg2rad(16.0)
        self.catch_altitude = 35.0
        self.pin_offset_z = 12.2
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        high = np.full(15, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

    def _compute_wind(self, alt_z: float) -> np.ndarray:
        shear = self.wind_shear_grad * max(0.0, alt_z / 100.0)
        gust = self.np_random.normal(0.0, 0.45, size=2)
        return (self.wind_base + shear + gust).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.caught = False
        self.arm_closure = 0.0
        target_base_z = self.catch_altitude - self.pin_offset_z
        x0 = self.np_random.uniform(-25.0, 25.0)
        y0 = self.np_random.uniform(-25.0, 25.0)
        z0 = target_base_z + self.np_random.uniform(68.0, 95.0)
        vx0 = -0.24 * x0 + self.np_random.uniform(-2.5, 2.5)
        vy0 = -0.24 * y0 + self.np_random.uniform(-2.5, 2.5)
        vz0 = self.np_random.uniform(-19.0, -12.0)
        tilt0 = self.np_random.uniform(-0.22, 0.22, size=2)
        yaw0 = self.np_random.uniform(-0.12, 0.12)
        self.wind_base = self.np_random.uniform(-5.0, 5.0, size=2).astype(np.float32)
        self.wind_shear_grad = self.np_random.uniform(-2.6, 2.6, size=2).astype(np.float32)
        self.state = np.array([x0, y0, z0, vx0, vy0, vz0, tilt0[0], tilt0[1], yaw0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.current_wind = self._compute_wind(z0)
        return self._get_obs(), {}

    def _get_obs(self):
        x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz = self.state
        pin_rel_z = (z + self.pin_offset_z) - self.catch_altitude
        return np.array([
            x / 25.0, y / 25.0, pin_rel_z / 75.0,
            vx / 18.0, vy / 18.0, vz / 22.0,
            roll, pitch, yaw, wx, wy, wz,
            self.current_wind[0] / 5.0, self.current_wind[1] / 5.0, self.arm_closure,
        ], dtype=np.float32)

    def step(self, action):
        self.step_count += 1
        action = np.clip(action, self.action_space.low, self.action_space.high)
        g_pitch, g_yaw, roll_rcs, throttle = action
        x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz = self.state
        thrust = float(throttle) * self.max_thrust
        gp = float(g_pitch) * self.gimbal_limit
        gy = float(g_yaw) * self.gimbal_limit
        eff_pitch, eff_roll = pitch + gp, roll - gy
        fx = thrust * np.sin(eff_pitch) * np.cos(eff_roll)
        fy = -thrust * np.sin(eff_roll)
        fz = thrust * np.cos(eff_pitch) * np.cos(eff_roll)
        self.current_wind = self._compute_wind(z)
        ax = fx - 0.04 * (vx - self.current_wind[0]) * abs(vx - self.current_wind[0])
        ay = fy - 0.04 * (vy - self.current_wind[1]) * abs(vy - self.current_wind[1])
        az = fz - self.gravity - 0.03 * vz * abs(vz)
        vx += ax * self.dt
        vy += ay * self.dt
        vz += az * self.dt
        x += vx * self.dt
        y += vy * self.dt
        z += vz * self.dt
        wx += (-3.4 * thrust * np.sin(gy) / 13.0 - 2.6 * wx) * self.dt
        wy += (3.4 * thrust * np.sin(gp) / 13.0 - 2.6 * wy) * self.dt
        wz += (1.5 * float(roll_rcs) - 2.6 * wz) * self.dt
        roll += wx * self.dt
        pitch += wy * self.dt
        yaw += wz * self.dt
        self.state = np.array([x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz], dtype=np.float32)
        pin_z = z + self.pin_offset_z * np.cos(pitch) * np.cos(roll)
        rel_z = pin_z - self.catch_altitude
        radial_err = float(np.hypot(x, y))
        tilt_err = float(np.hypot(roll, pitch))
        if 0.0 <= rel_z < 16.0 and radial_err < 5.5:
            self.arm_closure = min(0.42, (1.0 - rel_z / 16.0) * 0.42)
        else:
            self.arm_closure = max(0.0, self.arm_closure - 0.05)
        terminated, truncated = False, False
        info = {'caught': False, 'radial_err': radial_err}
        if abs(rel_z) <= 1.20 and radial_err <= 0.80 and abs(vz) <= 3.5 and tilt_err <= 0.14:
            self.caught = True
            self.arm_closure = 1.0
            terminated = True
            info['caught'] = True
        elif z <= 4.0 or radial_err > 48.0 or tilt_err > 1.15:
            terminated = True
        elif self.step_count >= self.max_steps:
            truncated = True
        return self._get_obs(), 0.0, terminated, truncated, info


def main():
    model = PPO.load('./models/best_model/best_model.zip', device='cpu')
    norm_env = VecNormalize.load('./models/vec_normalize.pkl', VecMonitor(make_vec_env(StarshipCatch3DEnv, n_envs=1)))
    norm_env.training = False
    env = StarshipCatch3DEnv()
    catches, errs = [], []
    for ep in range(30):
        obs, _ = env.reset(seed=300 + ep)
        done = False
        while not done:
            action, _ = model.predict(norm_env.normalize_obs(obs), deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        catches.append(info['caught'])
        errs.append(info['radial_err'])
        print(f'Storm Episode {ep + 1:02d} | Caught: {info["caught"]} | Radial Offset: {info["radial_err"]:.2f}m')
    print(f'\nSummary: {sum(catches)}/30 Caught ({np.mean(catches)*100:.1f}%) | Mean Radial Offset: {np.mean(errs):.2f}m')


if __name__ == '__main__':
    main()
