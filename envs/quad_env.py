"""Low-magnitude total thrust and raw torque output each scaled to [-1,1], that is, action in each step,
is [total_thrust, tau_x, tau_y, tau_z]. Armed quadcopter, but arm contact with other geoms set to 0.
c_t = curr_action, c_t-1 = prev_action, yaw = psi, ang_vel = omega

## MDP FOR HOVER CONTROL AT ANY POSITION NEAR THE WORLD COORDINATES OF QUADCOPTER.

One decision every 0.002 s (model.opt.timestep). Absolute Pitch and Roll are capped at 0.8 rad. 
Max velocity = 1 m/s and Max acceleration = 2 m/s^2, max_tilt = 0.25 rad 

at each timestep t, control input to 4 motors served after motor mixing, four rotor thrusts, built from the
            actuator gears in the MJCF so geometry/signs never go out of sync.

Reward per decision (at timestep t):
r_total = r_prog + r_att + r_goal + r_crash + r_alive + r_kinematics + r_floor

r_prog = w_prog * (prev_dist_from_goal - l2_norm(world_pos - goal_pos))
set prev_dist_from_goal = l2_norm(world_pos - goal_pos)
r_att = -[w1*(c_t - c_t-1)^2 + w2*sqrt(norm(c_t)) 
            + w3*(psi^2) + w4*(omega^2)]
set c_t-1 = c_t 
r_goal = 1.0 - tanh(w_goal*l2_norm(world_pos - goal_pos))
r_crash = -10 on termination else 0, termination boolean explained in step()
r_alive = 0.05 on no termination and in flight, else 0, flight boolean explained in step()
r_floor = penalty on floor_contact, explained in detail in step()
r_kinematics = -[w5 * delta(velocity), w6 * delta(acceleration), w7 * delta(tilt)]

Episode Init:
Based on the seed, generate random (X,Y) world coordinates for quadcopter with const Z as given, withing bounds of the wall 
Seed random position of goal surrounding a certain bound of the spawn position.
Set initial velocity to zero, any flags as required, calculate l2_norm, set all 4 motor commands to hover_thrust.
Set arm commands to zero, no arm is actuated.
"""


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


class QuadEnv(gym.Env):

    def __init__(self, model: str, max_steps: int = 500, z_spawn: float = 0.05):

        self.model = mujoco.MjModel.from_xml_path(model)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)

        #Environment Attributes 
        self.goal_pos = self.model.site("goal_site").pos.copy()
        goal_x = self.goal_pos[0]
        self.goal_pos[0] = -goal_x
        self.ground_z = z_spawn
        self.max_steps = max_steps
        self.curr_step = 0
        #at first policy train for non-contact arm so control input = [r1,r2,r3,r4]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        self.flight = False 
        self.prev_dist = 0.0
        self.prev_action = np.zeros(4, dtype=np.float32)
        self.prev_linvel = np.zeros(3, dtype=np.float32)
        self.action_alpha = 0.7 
        self.dt_rl = self.model.opt.timestep * 5 #100 Hz which is RL control loop frequency

        #Drone Attributes 
        self.drone_mass = float(self.model.body("quad").subtreemass[0])
        self.max_thrust_per_motor = 8.0 #N 
        self.max_thrust = self.max_thrust_per_motor * 4.0 
        self.hover_thrust = self.drone_mass * 9.81 / 4.0 #per_rotor 
        self.max_vel = 1.0 #m/s
        self.max_acc = 2.0 #m/s2 
        self.max_pitch = 0.25 

        arm_geom_mask = self.model.geom_contype == 2
        self.model.geom_conaffinity[arm_geom_mask] = 0 #contact disable for tendon arm 
        self.tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip") #lin velocity of tip
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")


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
        #rel_centre = self.open_centre - drone_pos        
        #return del_goal, phi,theta, psi, vx,vy,vz, p,q,r, rel_tip_pos, rel_tip_vel, del_centre (shape=21)
        return np.concatenate([
            rel_tip_vel,  # 0:3
            [p,q,r],      # 3:6   (p, q, r)
            [phi,theta,psi], # 6:9   (phi, theta, psi)
            rel_tip_pos,  # 9:12 
            rel_goal,     # 12:15 
            [vx, vy, vz], # 15:18 (vx, vy, vz) 
        ], dtype=np.float32)


    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)
        spawn_xy = self.np_random.uniform(low=[-2.15, -0.15], high=[-1.85, 0.15])
        self.data.qpos[:3] = [spawn_xy[0], spawn_xy[1], self.ground_z]

        #Randomized local hover point above spawn position 
        self.goal_pos = self.np_random.uniform(
                                low=[-2.5, -0.5, 0.9], high=[-1.5, 0.5, 1.6],
                                )
        self.model.site_pos[self.goal_site_id] = self.goal_pos
        psi = float(self.np_random.uniform(low=-0.1, high=0.1))
        self.data.qpos[3:7] = self._get_quat([0.0, 0.0, psi])

        self.data.qvel[:] = 0.0 
        self.prev_linvel = self.data.qvel[:3].copy()
        self.flight = False 

        self.data.ctrl[:4] = self.hover_thrust #rotor commands
        self.data.ctrl[4:] = 0.0 #arm actuations
        self.prev_action = np.zeros(4, dtype=np.float32)
        self.curr_step = 0
        mujoco.mj_forward(self.model, self.data)

        self.prev_dist = float(np.linalg.norm(self.data.qpos[:3] - self.goal_pos))

        return self._get_obs(), {} #info 


    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:

        #action = [thrust(T), roll_in, pitch_in, yaw_in]
        raw_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        action = (
            self.action_alpha * raw_action + (1.0 - self.action_alpha) * self.prev_action
        )

        base_thrust = self.drone_mass * 9.81
        total_T = base_thrust + (action[0] * 7.0) #N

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
        floor_contact = False
        wall_contact = False

        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                if c.geom1 == self.floor_geom_id or c.geom2 == self.floor_geom_id:
                    floor_contact = True
                else:
                    wall_contact = True

        obs = self._get_obs()
        drone_pos = self.data.qpos[:3]
        x, y, z = drone_pos
        ang_vel = self.data.qvel[3:6]   # [p, q, r]
        lin_vel = self.data.qvel[:3] # [vx,vy,vz]
        phi, theta, psi = obs[6:9]

        if z > 0.30:
            self.flight = True 

        failed_takeoff = (not self.flight) and (self.curr_step >= 150) #no flight over 150 timestep
        #if previous step self.flight tag is set but drone in this step touches the floor it will set crashed 
        crashed = wall_contact or (floor_contact and self.flight) or failed_takeoff 

        terminated = bool(
            crashed
            or abs(phi) > 0.8
            or abs(theta) > 0.8
            or abs(x) > 3.0
            or abs(y) > 2.0
            or z < 0.02
            or z > 2.35
            or (self.flight and z < 0.20)
        )

        '''step-wise rewards'''
        r_prog, r_goal = (0.0, 0.0)
        curr_dist = float(np.linalg.norm(drone_pos - self.goal_pos))
        r_prog = 20.0 * (self.prev_dist - curr_dist)
        self.prev_dist = curr_dist
        r_goal = 1.0 - float(np.tanh(1.5 * curr_dist))


        if floor_contact and not self.flight:
            r_floor = -0.50      #Still sitting on the ground
        elif not self.flight:
            r_floor = -0.10      #Off the floor, but hasn't cleared takeoff height yet
        else:
            r_floor = 0.0        #Properly airborne (cleared z > 0.30)

        r_alive = 0.05 if (not terminated and self.flight) else 0.0

        lin_acc = (lin_vel - self.prev_linvel) / self.dt_rl
        # _quantity_ = magnitude of the physical quantity 
        _vel_ = float(np.linalg.norm(lin_vel))
        _acc_ = float(np.linalg.norm(lin_acc))   
        _pitch_ = float(np.hypot(phi,theta))

        dvel = max(0.0, _vel_ - self.max_vel)
        dacc = max(0.0, _acc_ - self.max_acc)
        dpitch = max(0.0, _pitch_ - self.max_pitch)

        r_kinematics = (
            -0.50 * (dvel ** 2)    # Caps cruise speed cleanly around ~1.0-1.2 m/s
            - 0.08 * (dacc ** 2)   # Directly penalizes hard acceleration bursts (> 2.0 m/s^2)
            - 0.40 * (dpitch ** 2)  # Discourages steep forward pitch dives (> ~14 deg)
        )

        '''attitude penalties'''
        r_att = (
            - 0.01 * float(np.sum((raw_action - self.prev_action) ** 2))
            - 0.01 * float(np.sum(raw_action ** 2))
            - 0.05 * float((psi ** 2))
            - 0.02 * float(np.sum(ang_vel ** 2))
        )
        # Update prev_action for the next step's smoothness calculation
        self.prev_action = action.copy()
        self.prev_linvel = lin_vel.copy()

        r_crash = -10.0 if terminated else 0.0

        r_total = r_prog + r_att + r_crash + r_kinematics + r_goal + r_alive + r_floor

        truncated = bool((self.curr_step >= self.max_steps) and not terminated)
        info = {
            "crashed": crashed,
            "Takeoff": self.flight,
            "dist_to_goal": curr_dist,
        }

        return obs, float(r_total), terminated, truncated, info 

