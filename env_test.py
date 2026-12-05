import os
import time
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from quad_round_env import Quad_RoundEnv

# 1. Paths to your saved Stage 1 model and its MATCHING VecNormalize stats
xml_path = os.path.abspath("mjcf_circle.xml")
model_path = "./quad_stage1/ppo_circle_s1_final.zip"
stats_path = "./quad_stage1/vec_normalize_s1_final.pkl"

# 2. Keep a direct reference to the underlying Gymnasium env so the MuJoCo
#    passive viewer can read raw_env.model and raw_env.data directly.
raw_env = Quad_RoundEnv(model=xml_path, max_steps=2500)
vec_env = DummyVecEnv([lambda: raw_env])

# 3. Load the saved running mean/variance from training and FREEZE them:
#    - training = False: stops test rollouts from drifting the saved stats
#    - norm_reward = False: returns true unnormalized rewards for readable logging
vec_env = VecNormalize.load(stats_path, vec_env)
vec_env.training = False
vec_env.norm_reward = False

# 4. Load the trained PPO weights (passing env is optional for pure inference)
agent = PPO.load(model_path, device="cpu")

# Real-time pacing: 5 sub-steps * 0.002 s = 0.01 s (100 Hz) per RL step.
# Set slow_mo = 2.0 (half speed) if you want to inspect rotor/arm rim clearance closely.
step_dt = raw_env.model.opt.timestep * 5
slow_mo = 1.0

n_episodes = 5

try:
    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        # Optional: set a clear side-angle camera view of start -> wall -> goal
        viewer.cam.lookat[:] = [0.0, 0.0, 1.25]
        viewer.cam.distance = 5.5
        viewer.cam.azimuth = 115.0
        viewer.cam.elevation = -18.0

        for ep in range(n_episodes):
            if not viewer.is_running():
                break

            # Note: SB3 VecEnv.reset() returns ONLY `obs` (shape: (1, 21)), NOT (obs, info)
            obs = vec_env.reset()
            viewer.sync()

            ep_reward = 0.0
            ep_steps = 0

            while viewer.is_running():
                t_start = time.perf_counter()

                # deterministic=True uses the policy's mean action without exploration noise
                action, _ = agent.predict(obs, deterministic=True)

                # Note: SB3 VecEnv.step() returns 4 items (not Gymnasium's 5-tuple)
                # and AUTOMATICALLY resets the env when dones[0] is True.
                obs, rewards, dones, infos = vec_env.step(action)
                viewer.sync()

                ep_reward += float(rewards[0])
                ep_steps += 1

                # Pace the loop so playback matches real time (or slow_mo)
                elapsed = time.perf_counter() - t_start
                sleep_time = (step_dt * slow_mo) - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

                if dones[0]:
                    info = infos[0]
                    print(
                        f"Episode {ep + 1} | steps={ep_steps:3d} | "
                        f"reward={ep_reward:7.2f} | "
                        f"takeoff={info.get('Takeoff', False)} | "
                        f"passed={info.get('passed_aperture', False)} | "
                        f"crashed={info.get('crashed', False)} | "
                        f"final_goal_dist={info.get('dist_to_goal', -1.0):.3f} m"
                    )
                    time.sleep(0.5)  # Brief pause before starting the next rollout
                    break
finally:
    vec_env.close()
