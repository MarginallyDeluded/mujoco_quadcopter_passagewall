import argparse
from pathlib import Path
import time
import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as R

ENV_FILES = {
    "circle": "models/mjcf_circle.xml",
    "t_opening": "models/mjcf_topen.xml",
}

def _get_euler(quat):
        w, x, y, z = quat
        sci_quat = [x, y, z, w]

        rotation = R.from_quat(sci_quat)
        phi, theta, psi = rotation.as_euler('xyz', degrees=False)

        return phi, theta, psi

def run_viewer(env_name: str, passive: bool = False) -> None:
    xml_path = Path(__file__).parent / ENV_FILES[env_name]
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Compute exact hover thrust for quad + continuum arm (1.26 kg -> ~3.09 N/rotor)
    quad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "quad")
    total_mass = float(model.body_subtreemass[quad_id])
    hover_thrust = total_mass * abs(model.opt.gravity[2]) / 4.0
    data.ctrl[:4] = hover_thrust    
    print(
        f"Loaded {xml_path.name} | mass={total_mass:.3f} kg | "
        f"hover_thrust={hover_thrust:.3f} N/rotor"
    )

    x,y,z = (-1.0, -1.0, -1.0)

    if not passive:
        # Press '[' / ']' to toggle between 'overview' and 'chase' cameras
        mujoco.viewer.launch(model, data)
        print(model.opt.timestep)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_CAMERA, "overview"
            )
            while viewer.is_running():
                step_start = time.perf_counter()
                mujoco.mj_step(model, data)
                viewer.sync()

                elapsed = time.perf_counter() - step_start
                sleep_time = model.opt.timestep - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

                x, y, z = data.qpos[0:3]

        print(x,y,z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View quadcopter MuJoCo environments.")
    parser.add_argument(
        "env",
        choices=list(ENV_FILES.keys()),
        help="Environment to launch ('circle' or 't_opening').",
    )
    parser.add_argument(
        "--passive",
        action="store_true",
        help="Run using launch_passive (for stepping custom RL/control loops).",
    )
    args = parser.parse_args()
    run_viewer(args.env, passive=args.passive)
