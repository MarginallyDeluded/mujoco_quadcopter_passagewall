from typing import Any, Optional
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
import functools
import inspect
from collections.abc import Iterable
from itertools import islice

#decorator to enforce iterable of size 4 in arguments with added exception of strings and bytes 
def set_iterable_len(param_name: str, expected_len: int = 4):
    def decorator(func):
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()

            if param_name in bound.arguments:
                val = bound.arguments[param_name]
                if not isinstance(val, Iterable) or isinstance(val, (str, bytes)):
                    raise TypeError(f"'{param_name}' must be a non-string iterable.")

                materialized = list(islice(iter(val), expected_len + 1))
                if len(materialized) != expected_len:
                    raise ValueError(f"'{param_name}' must contain exactly {expected_len} items.")

                # Rebind the materialized list so generators are not lost
                bound.arguments[param_name] = materialized

            return func(*bound.args, **bound.kwargs)
        return wrapper
    return decorator


class Quad_RoundEnv(gym.Env):

    def __init__(self, model: str, max_steps: int = 800):

        self.model = mujoco.MjModel.from_xml_path(model)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)

        #Environment Attributes 
        self.goal_pos = self.model.site("goal_site").pos.copy()
        self.open_centre = self.model.site("aperture_center").pos.copy()
        self.max_steps = max_steps
        self.curr_step = 0
        #at first policy train for non-contact arm so control input = [r1,r2,r3,r4]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(21,), dtype=np.float32)
        self.passed_aperture = False 
        self.prev_dist = 0.0
        self.prev_action = np.zeros(4, dtype=np.float32)

        #Drone Attributes 
        self.drone_mass = float(self.model.body("quad").subtreemass[0])
        self.max_thrust_per_motor = 8.0 #N 
        self.max_thrust = self.max_thrust_per_motor * 4.0 
        self.hover_thrust = self.drone_mass * 9.81 / 4.0 #per_rotor 

        arm_geom_mask = self.model.geom_contype == 2
        self.model.geom_conaffinity[arm_geom_mask] = 0 #contact disable for tendon arm 
        self.tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip") #lin velocity of tip 


    @set_iterable_len("quat", 4)
    def _get_euler(self, quat) -> np.ndarray:
        w, x, y, z = quat
        sci_quat = [x, y, z, w]

        rotation = R.from_quat(sci_quat)
        phi, theta, psi = rotation.as_euler('xyz', degrees=False)

        return np.array([phi, theta, psi], dtype=np.float64)

    @set_iterable_len("euler", 3)
    def _get_quat(self, euler) -> np.ndarray:
        phi, theta, psi = euler 
        x, y, z, w = R.from_euler('xyz', angles=euler, degrees=False).as_quat()
        return np.array([w, x, y, z], dtype=np.float64)


    def _get_obs(self) -> np.ndarray:
        #inertial frame 
        drone_pos = self.data.qpos[:3]
        phi, theta, psi = self._get_euler(self.data.qpos[3:7])
        vx, vy, vz = self.data.qvel[:3]
        #body frame 
        p, q, r = self.data.qvel[3:6]


        # Continuum arm tip (relative to quadcopter, in world axes)
        tip_pos = self.data.site_xpos[self.tip_site_id]
        rel_tip_pos = tip_pos - drone_pos

        tip_vel_6d = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.tip_site_id, tip_vel_6d, 0
        )
        rel_tip_vel = tip_vel_6d[3:6] - [vx,vy,vz]

        rel_goal = self.goal_pos - drone_pos
        rel_centre = self.open_centre - drone_pos        
        #return del_goal, phi,theta, psi, vx,vy,vz, p,q,r, rel_tip_pos, rel_tip_vel, del_centre (shape=21)
        return np.concatenate([
            rel_tip_vel,  # 0:3
            [p,q,r],      # 3:6   (p, q, r)
            [phi,theta,psi],        # 6:9   (phi, theta, psi)
            rel_tip_pos,  # 9:12
            rel_goal,     # 12:15
            [vx, vy, vz],      # 15:18 (vx, vy, vz)
            rel_centre,   # 18:21
        ], dtype=np.float32)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] += self.np_random.uniform(low=-0.1, high=0.1, size=(3,))
        phi, theta, psi = self.np_random.uniform(low=-0.05, high=0.05, size=(3,))
        self.data.qpos[3:7] = self._get_quat([phi, theta, psi])
        self.data.qvel[:3] = self.np_random.uniform(low=-0.2, high=0.2, size=(3,))
        self.data.qvel[3:6] = self.np_random.uniform(low=-0.2, high=0.2, size=(3,))

        self.data.ctrl[:4] = self.hover_thrust #rotor commands
        self.data.ctrl[4:] = 0.0 #arm actuations
        self.step_count = 0
        self.passed_aperture = False
        self.prev_action = np.zeros(4, dtype=np.float64)
        self.curr_step = 0
        mujoco.mj_forward(self.model, self.data)

        self.prev_dist = float(np.linalg.norm(self.data.qpos[:3] - self.open_centre))

        return self._get_obs(), {} #info 


    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        #action = [thrust(T), roll_in, pitch_in, yaw_in]
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        base_thrust = self.drone_mass * 9.81
        total_T = base_thrust + (action[0] * 10.0) #N

        tau_phi = action[1] * 0.5
        tau_theta = action[2] * 0.5
        tau_psi = action[3] * 0.4 

        '''control inputs'''
        u1 = (total_T / 4.0) + tau_phi - tau_theta + tau_psi
        u2 = (total_T / 4.0) + tau_phi + tau_theta - tau_psi
        u3 = (total_T / 4.0) - tau_phi + tau_theta + tau_psi
        u4 = (total_T / 4.0) - tau_phi - tau_theta - tau_psi

        self.data.ctrl[0] = np.clip(u1, 0, self.max_thrust_per_motor)
        self.data.ctrl[1] = np.clip(u2, 0, self.max_thrust_per_motor)
        self.data.ctrl[2] = np.clip(u3, 0, self.max_thrust_per_motor)
        self.data.ctrl[3] = np.clip(u4, 0, self.max_thrust_per_motor)

        self.data.ctrl[4:] = 0.0 

        self.curr_step += 1 
        crashed = False 

        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
            if self.data.ncon > 0:
                crashed = True

        obs = self._get_obs()
        drone_pos = self.data.qpos[:3]
        x, y, z = drone_pos
        ang_vel = self.data.qvel[3:6]   # [p, q, r]
        phi, theta, psi = obs[6:9]  

        terminated = bool(crashed or abs(phi) > 1.1 or abs(theta) > 1.1 or abs(x) > 3.0 
                          or abs(y) > 1.5 or z < 0.2 or z > 2.35)

        '''step-wise rewards'''
        r_prog, r_bonus, r_goal = np.zeros(3, dtype=np.float64)
        r_alive = 0.05 if not terminated else 0.0

        #approach opening 
        if not self.passed_aperture:
            curr_dist = float(np.linalg.norm(drone_pos - self.open_centre))
            r_prog = 20.0 * (self.prev_dist - curr_dist)
            self.prev_dist = curr_dist

            #when past the opening after approaching it 
            if x >= 0.40:
                self.passed_aperture = True
                r_bonus = 10.0
                self.prev_dist = float(np.linalg.norm(drone_pos - self.goal_pos))

        #operating towards the goal only 
        else:
            dt_goal = float(np.linalg.norm(drone_pos - self.goal_pos))
            r_prog =  20.0 * (self.prev_dist - dt_goal)
            self.prev_dist = dt_goal
            r_goal = 1.0 - float(np.tanh(1.5 * dt_goal))

        '''attitude penalties'''
        r_att = (
            - 0.01 * float(np.sum((action - self.prev_action) ** 2))
            - 0.01 * float(np.sum(action ** 2))
            - 0.05 * float((psi ** 2))
            - 0.02 * float(np.sum(ang_vel ** 2))
        )
        # Update prev_action for the next step's smoothness calculation
        self.prev_action = action.copy()

        r_crash = -10.0 if terminated else 0.0
        r_total = r_prog + r_att + r_bonus + r_goal + r_crash + r_alive

        truncated = bool((self.curr_step >= self.max_steps) and not terminated)
        info = {
            "crashed": crashed,
            "passed_aperture": self.passed_aperture,
            "dist_to_goal": float(np.linalg.norm(drone_pos - self.goal_pos)),
        }

        return obs, float(r_total), terminated, truncated, info 
