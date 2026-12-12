"""
### This one is refining goal position hover accurately using previous environment policy weights.

Low-magnitude total thrust and raw torque output each scaled to [-1,1], that is, action in each step,
is [total_thrust, tau_x, tau_y, tau_z]. Armed quadcopter, but arm contact with other geoms set to 0.
c_t = curr_action, c_t-1 = prev_action, yaw = psi, ang_vel = omega 

One decision every 0.002 s (model.opt.timestep). Absolute Pitch and Roll are capped at 0.8 rad. 
Max velocity = 1 m/s and Max acceleration = 2 m/s^2, max_tilt = 0.25 rad 

at each timestep t, control input to 4 motors served after motor mixing, four rotor thrusts, built from the
            actuator gears in the MJCF so geometry/signs never go out of sync.

Reward per decision (at timestep t):
r_total = r_prog + r_att + r_goal + r_crash + r_alive + r_kinematics + r_floor

r_prog = w_prog * (prev_dist_from_goal - w_dpos), w_dpos = sqrt[(worldx-goalx)^2 + (worldy-goaly)^2 + (wz * worldz-goalz)^2]
set prev_dist_from_goal = w_dpos
r_att = -[w1*(c_t - c_t-1)^2 + w2*sqrt(norm(c_t)) 
            + w3*(psi^2) + w4*(omega^2)]
set c_t-1 = c_t 
r_goal = 1.0 - tanh(w_goal*norm(world_pos - goal_pos)) #some more functionality added, check in step()
r_crash = -10 on termination else 0, termination boolean explained in step()
r_alive = 0.05 on no termination and in flight, else 0, flight boolean explained in step()
r_floor = penalty on floor_contact, explained in detail in step()
r_kinematics = -[w5 * delta(velocity), w6 * delta(acceleration), w7 * delta(tilt)]

Episode Init (eval arg added): eval => True/False 
## 70% episodes start from ground and 30% near goal to experience hover by overshoot recovery
## If eval is set to True, then all episodes start from ground. 
Reset environment state completely
if ground_start:
Based on the seed, generate random (X,Y) world coordinates for quadcopter with const Z as given, withing bounds of the wall 
Set initial velocity to zero, any flags as required, sample random psi within range of -0.1 to 0.1 rad.

else:
Seed random position of offset nearby and around opening in the wall, maintaining bounds as in termination
Append offset to goal_pos
Set initial velocity to zero, any flags as required, sample random psi within range of -0.1 to 0.1 rad.
Set +ve vx and symmetric -ve vy to cancel -Y turn bias.

calculate w_dpos, set all 4 motor commands to hover_thrust.
Set arm commands to zero, no arm is actuated.
More explanation in reset()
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


class Quad_RoundEnv(gym.Env):

    def __init__(self, model: str, max_steps: int = 1200, z_spawn: float = 0.05, eval: bool = False):

        self.model = mujoco.MjModel.from_xml_path(model)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)

        #Environment Attributes
        self.goal_pos = self.model.site("goal_site").pos.copy()
        self.max_steps = max_steps
        self.curr_step = 0
        self.ground_z = z_spawn
        self.passed_aperture = False
        self.flight = False
        #at first policy train for non-contact arm so control input = [r1,r2,r3,r4]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32) 
        self.prev_dist = 0.0
        self.prev_action = np.zeros(4, dtype=np.float32)
        self.prev_linvel = np.zeros(3, dtype=np.float32)
        self.action_alpha = 0.7 
        self.dt_rl = self.model.opt.timestep * 5 #100 Hz which is RL control loop frequency
        self.eval = eval 
        self.from_ground = True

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
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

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
        self.from_ground = True if self.eval else bool(self.np_random.random() < 0.70)

        mujoco.mj_resetData(self.model, self.data)

        if self.from_ground:
            # 70% (100% in eval): Full ground takeoff -> wall traversal -> goal hover
            spawn_xy = self.np_random.uniform(low=[-2.15, -0.15], high=[-1.85, 0.15])
            self.data.qpos[:3] = [spawn_xy[0], spawn_xy[1], self.ground_z]
            psi = float(self.np_random.uniform(low=-0.1, high=0.1))
            self.data.qpos[3:7] = self._get_quat([0.0, 0.0, psi])
            self.data.qvel[:] = 0.0
            self.flight = False
            self.passed_aperture = False

        else:
        # 30%: Direct braking, overshoot-recovery & symmetric Y-centering practice
        # Safe bounds: x in [0.8, 3.2], y in [-1.1, 1.1], z in [0.9, 1.9] (clear of wall & OOB)
            offset = self.np_random.uniform(low=[-0.9, -0.8, -0.35], high=[0.9, 0.8, 0.35])
            self.data.qpos[:3] = self.goal_pos + offset
            psi = float(self.np_random.uniform(low=-0.15, high=0.15))
            self.data.qpos[3:7] = self._get_quat([0.0, 0.0, psi])
            self.data.qvel[:] = 0.0
            # Skew vx positive to mimic corridor arrival, plus symmetric vy to kill the +Y roll bias
            self.data.qvel[:3] = self.np_random.uniform(low=[-0.4, -0.4, -0.2], high=[0.9, 0.4, 0.2])
            self.flight = True
            self.passed_aperture = True

        '''weighted distance norm-alike calculated'''
        '''L2 norm between drone and goal, may prompt the reward in such a way to prioritize 
        x-axis traversal rather than hovering straight up z-axis first, leading to crashes in first step'''

        drone_pos = self.data.qpos[:3]
        self.prev_linvel = self.data.qvel[:3].copy()
        self.data.ctrl[:4] = self.hover_thrust
        self.data.ctrl[4:] = 0.0
        self.prev_action = np.zeros(4, dtype=np.float32)
        self.curr_step = 0
        mujoco.mj_forward(self.model, self.data)

        d_pos = drone_pos - self.goal_pos
        self.prev_dist = float(np.sqrt(d_pos[0]**2 + d_pos[1]**2 + (2.5 * d_pos[2])**2))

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
        p, q, r = ang_vel
        lin_vel = self.data.qvel[:3] # [vx,vy,vz]
        phi, theta, psi = obs[6:9]

        if z > 0.30:
            self.flight = True

        #approach opening 
        if not self.passed_aperture and not wall_contact and x >= 0.40:
            self.passed_aperture = True 


        failed_takeoff = (not self.flight) and (self.curr_step >= 150) #no flight over 150 timestep
        #if previous step self.flight tag is set but drone in this step touches the floor it will set crashed 
        crashed = wall_contact or (floor_contact and self.flight) or failed_takeoff 

        terminated = bool(crashed or abs(phi) > 0.8 or abs(theta) > 0.8 or abs(psi) > 0.8 or abs(x) > 3.5
                          or abs(y) > 1.5 or z < 0.02 or z > 2.35 or (self.flight and z < 0.20))

        '''STEP-WISE REWARDS'''
        r_prog, r_goal, r_floor = np.zeros(3, dtype=np.float64)

        if floor_contact and not self.flight:
            r_floor = -0.50      #Still sitting on the ground
        elif not self.flight:
            r_floor = -0.10      #Off the floor, but hasn't cleared takeoff height yet

        r_alive = 0.05 if (not terminated and self.flight) else 0.0 

        '''forward progress'''
        d_pos = drone_pos - self.goal_pos
        w_dpos = float(np.sqrt(d_pos[0]**2 + d_pos[1]**2 + (2.5 * d_pos[2])**2)) #curr_dist 
        r_prog = 20.0 * (self.prev_dist - w_dpos)
        self.prev_dist = w_dpos 
        l2_dist = float(np.linalg.norm(drone_pos - self.goal_pos)) 

        '''capping velocity, acceleration and pitch magnitudes'''
        lin_acc = (lin_vel - self.prev_linvel) / self.dt_rl
        # _quantity_ = magnitude of the physical quantity 
        _vel_ = float(np.linalg.norm(lin_vel))
        _acc_ = float(np.linalg.norm(lin_acc))   
        _pitch_ = float(np.hypot(phi,theta))

        #Rewards hovering tightly (< 0.15 m) and dead-still over parking at 0.35 m
        r_goal_pos = (
            1.0 * (1.0 - float(np.tanh(1.5 * l2_dist)))
            + 1.0 * float(np.exp(-3.0 * (l2_dist ** 2)))
            + 0.8 * float(np.exp(-25.0 * (l2_dist ** 2)))
        )

        stillness = 0.7 + 0.3 * float(np.exp(-1.0 * (_vel_ ** 2)))
        r_goal = r_goal_pos * stillness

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
            - 0.30 * float((psi ** 2))
            - 0.02 * float(p ** 2 + q ** 2)
            - 0.08 * float(r ** 2)
        )

        # Update prev_action for the next step's smoothness calculation
        self.prev_action = action.copy()
        self.prev_linvel = lin_vel.copy()

        r_crash = -10.0 if terminated else 0.0
        r_total = r_prog + r_att + r_goal + r_crash + r_alive + r_kinematics + r_floor

        truncated = bool((self.curr_step >= self.max_steps) and not terminated)
        info = {
            "crashed": crashed,
            "passed_aperture": self.passed_aperture,
            "Takeoff": self.flight,
            "dist_to_goal": float(np.linalg.norm(drone_pos - self.goal_pos)),
            "from_ground": self.from_ground,
            "term_reason": (
            "wall" if wall_contact else
            "floor" if (floor_contact and self.flight) else
            "failed_takeoff" if failed_takeoff else
            "tilt" if (abs(phi) > 0.8 or abs(theta) > 0.8) else
            "yaw" if abs(psi) > 0.8 else
            "oob" if (abs(x) > 3.5 or abs(y) > 1.5 or z < 0.02 or z > 2.35 or (self.flight and z < 0.20)) else
            "none"
            )
        }

        return obs, float(r_total), terminated, truncated, info 
