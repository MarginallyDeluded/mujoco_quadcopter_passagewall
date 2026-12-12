import os
import time
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import argparse
from pathlib import Path
from roman import toRoman
import re 

from envs.quad_round_env3 import Quad_RoundEnv
from envs.quad_tenv import Quad_TEnv
from envs.quad_env import QuadEnv

ENV_FILES = {
    "circle": "models/mjcf_circle.xml",
    "t_opening": "models/mjcf_topen.xml",
}

POLICY_TYPES = {
    "default": "policies",
    "custom": "more_policies"
}

def run_viewer(env_name: str, policy_type: str, policy_num: int = 0) -> None:
    
    pdir = Path(__file__).parent
    xml_path = str(Path(__file__).parent / ENV_FILES[env_name])
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    if policy_num != 0:
        policy_stage_num = toRoman(policy_num)
        policy_dir = Path("./" + POLICY_TYPES[policy_type])

        if not policy_dir.is_dir():
            raise FileNotFoundError(f"Folder {str(policy_dir)} does not exist")

        policies = list(policy_dir.rglob(f"*_{policy_stage_num}", case_sensitive=False))
        
        if not policies:
            raise FileNotFoundError(f"Policy {policy_num} not found!")
        
        policy_dir = str(policies[0])
        path = Path(policy_dir)
        model = list(path.rglob("?*_final.zip")) 
        stats = list(path.rglob("?*_final.pkl"))

        if not (model and stats):
            raise FileNotFoundError(f"Model and Stats list not found in {policy_dir}")
        else:
            model_path = model[0]
            stats_path = stats[0]
        
        print(f"Using environment {xml_path}")

        if env_name == "circle":
            raw_env = Quad_RoundEnv(model=xml_path, max_steps=1200)
        else:
            raw_env = Quad_TEnv(model=xml_path, max_steps=1200)

    else:
        raw_env = QuadEnv(model=xml_path, max_steps=500)
        policy_dir = Path("./" + POLICY_TYPES[policy_type])
        

        if not policy_dir.is_dir():
            raise FileNotFoundError(f"Folder {str(policy_dir)} does not exist")

        policies = list(policy_dir.rglob(f"*{policy_num}", case_sensitive=False))
         
        if not policies:
            raise FileNotFoundError(f"Policy {policy_num} not found!")
        
        policy_dir = str(policies[0])
        path = Path(policy_dir)
        model = list(path.rglob("?*_final.zip")) 
        stats = list(path.rglob("?*_final.pkl"))

        if not (model and stats):
            raise FileNotFoundError(f"Model and Stats list not found in {policy_dir}")
        else:
            model_path = model[0]
            stats_path = stats[0]
        
        print(f"Using environment {xml_path}")
     
    vec_env = DummyVecEnv([lambda: raw_env])

    # Load the saved running mean/variance from training, freeze training and gradient updates:
    # training = False: stops test rollouts from drifting the saved stats
    # norm_reward = False: returns true unnormalized rewards for readable logging
    vec_env = VecNormalize.load(str(stats_path), vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    # Load the trained PPO weights 
    agent = PPO.load(model_path, device="cpu")

    # 5 sub-steps * 0.002 s = 0.01 s (100 Hz) per RL step.
    # Set slow_mo = 2.0
    step_dt = raw_env.model.opt.timestep * 5
    slow_mo = 1.0

    n_episodes = 5

    try:
        with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
            
            viewer.cam.lookat[:] = [0.0, 0.0, 1.25]
            viewer.cam.distance = 5.5
            viewer.cam.azimuth = 115.0
            viewer.cam.elevation = -18.0

            for ep in range(n_episodes):
                if not viewer.is_running():
                    break

                # SB3 VecEnv.reset() returns only `obs` (shape: (1, 18)), not (obs, info)
                obs = vec_env.reset()
                viewer.sync()

                ep_reward = 0.0
                ep_steps = 0

                while viewer.is_running():
                    t_start = time.perf_counter()

                    # deterministic=True uses the policy's mean action without exploration noise
                    action, _ = agent.predict(obs, deterministic=True)

                    # SB3 VecEnv.step() returns 4 items (not Gymnasium's 5-tuple)
                    obs, rewards, dones, infos = vec_env.step(action)
                    viewer.sync()

                    ep_reward += float(rewards[0])
                    ep_steps += 1

                    if ep_steps == 1:
                        min_dist = float("inf")

                    err = raw_env.goal_pos - raw_env.data.qpos[:3]  # [dx, dy, dz]
                    curr_d = float(np.linalg.norm(err))
                    min_dist = min(min_dist, curr_d)

                    if ep_steps % 300 == 0:
                        print(
                            f"  step={ep_steps:4d} | dx={err[0]:+.2f} dy={err[1]:+.2f} dz={err[2]:+.2f} "
                            f"| dist={curr_d:.3f} (min={min_dist:.3f}) | v=({raw_env.data.qvel[0]:+.2f}, {raw_env.data.qvel[1]:+.2f})"
                        )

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
                            f"crashed={info.get('crashed', False)} | "
                            f"final_goal_dist={info.get('dist_to_goal', -1.0):.3f} m"
                        )
                        time.sleep(0.5) 
                        break
    finally:
        vec_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View quadcopter MuJoCo environments.")
    parser.add_argument(
        "env",
        choices=list(ENV_FILES.keys()),
        help=f"Environment to launch ({', '.join(ENV_FILES.keys())}).",
    )
    parser.add_argument(
        "num",
        nargs="?",
        type=int,
        default=0,
        help="Policy stage number (0 for hover policy only).",
    )
    parser.add_argument(
        "policy_type",
        choices=list(POLICY_TYPES.keys()),
        help=f"Custom/Default Policy to use: ({', '.join(POLICY_TYPES.keys())}).",
    )
    args = parser.parse_args()
    run_viewer(args.env, policy_type=args.policy_type, policy_num=args.num)

