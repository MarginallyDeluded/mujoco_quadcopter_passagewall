# Learning to Fly a Quadcopter Through Wall Openings with PPO

A Proximal Policy Optimization (PPO) policy flies a quadrotor equipped with a hanging soft continuum arm, simulated in MuJoCo, from ground takeoff through either a circular or a T-shaped wall opening to a stable hover at a goal beyond the wall. The policy operates at 100 Hz using proprioceptive state, continuum arm tip kinematics, and relative target coordinates—without explicit wall or aperture geometry in its observations—and outputs direct thrust and body-torque commands. Training follows a staged curriculum: a foundational Stage 0 takeoff-and-hover policy is trained first, and its weights and normalization statistics are then transferred sequentially to Stage 1 opening-traversal policies.

Full technical documentation of each environment—including observation and action space definitions, reward shaping formulations, termination criteria, and sequential refinement details—is provided as multi-line module docstrings inside the Python files under `envs/`.

| Circular Opening (`circle`) | T-Shaped Opening (`t_opening`) |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/aaf37000-e568-4a25-a8ce-954dd60fc454" width="420" alt="circle_pass" /> | <img src="https://github.com/user-attachments/assets/c672d761-cbc0-40ec-92dc-43f83da5cb9c" width="420" alt="tpass" /> |

## Contents

```
passage/
├── README.md
├── view_env.py                  interactive MuJoCo scene viewer for the opening environments
├── env_test.py                  loads and visualizes trained policies in the MuJoCo viewer
├── train_hover.ipynb            Stage 0 training notebook: ground takeoff and stable hover
├── train_circle_pass.ipynb      Stage 1 training notebook: 3-step sequential circular-opening traversal
├── train_tpass.ipynb            Stage 1 training notebook: T-shaped opening traversal
├── videos/                      recorded rollout videos of trained policies
├── envs/                        custom Gymnasium environments (see module docstrings for full details)
│   ├── quad_env.py              Stage 0 takeoff and hover environment
│   ├── quad_round_env1.py       Stage 1 circular-opening environment (step 1: initial traversal)
│   ├── quad_round_env2.py       Stage 1 circular-opening environment (step 2: altitude refinement)
│   ├── quad_round_env3.py       Stage 1 circular-opening environment (step 3: lateral/offset polish)
│   └── quad_tenv.py             Stage 1 T-shaped opening traversal environment
├── models/                      MuJoCo MJCF vehicle and scene definitions
│   ├── quad_continuum.xml       quadrotor + soft continuum arm base model
│   ├── mjcf_circle.xml          scene with circular wall opening
│   └── mjcf_topen.xml           scene with T-shaped wall opening
└── policies/                    pre-trained default PPO checkpoints and VecNormalize statistics
    ├── quad_stage0/             Stage 0 hover-only policy (policy ID: 0)
    ├── quad_stage1_i/           Stage 1 circular-opening checkpoint, unpolished step 1 (policy ID: 1)
    ├── quad_stage1_iv/          Stage 1 circular-opening checkpoint, unpolished step 2 (policy ID: 4)
    ├── quad_stage1_vii/         Stage 1 circular-opening checkpoint, most refined (policy ID: 7)
    └── quad_stage1_viii/        Stage 1 T-shaped opening checkpoint (policy ID: 8)

```

## Setup

Create a Python 3 environment and install the simulation and RL dependencies (`mujoco`, `gymnasium`, `stable-baselines3`, `torch`, `numpy`, and `jupyter`):

```
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install mujoco gymnasium stable-baselines3 torch numpy jupyter
```

Run all commands below from the `passage/` root directory.

## Usage

| Goal | Command / Entry Point | 
| ----- | ----- | 
| Inspect a MuJoCo wall scene | `python3 view_env.py circle` or `python3 view_env.py t_opening` | 
| Train Stage 0 (hover) and Stage 1 (opening traversal) | Run `train_hover.ipynb`, then `train_circle_pass.ipynb` or `train_tpass.ipynb` | 
| Evaluate and visualize a pre-trained policy | `python3 env_test.py circle 7 default` | 
| Evaluate hover-only policy in any scene | `python3 env_test.py circle 0 default` or `python3 env_test.py t_opening 0 default` | 
| Evaluate a user-trained custom policy | `python3 env_test.py <env> <policy_id> custom` | 

### 1. Viewing the Environments

To inspect the circular or T-shaped opening scenes directly in the MuJoCo viewer without running a policy, pass the scene key (`circle` or `t_opening`) to `view_env.py`:

```
python3 view_env.py circle
python3 view_env.py t_opening
```

### 2. Training Policies

Training is managed through the Jupyter notebooks in the root directory and follows a strict two-stage dependency order. You can train your own policies directly from these notebooks:

1. **Stage 0 — Hover (`train_hover.ipynb`):** Train the base ground-takeoff and hover policy first (`envs/quad_env.py`). This generates the initial PPO weights and `VecNormalize` statistics required by Stage 1.

2. **Stage 1 — Opening Traversal (`train_circle_pass.ipynb` or `train_tpass.ipynb`):** Load the trained Stage 0 hover weights and train either:

   * **Circular opening (`train_circle_pass.ipynb`):** Runs the 3-step sequential fine-tuning curriculum across `quad_round_env1.py`, `quad_round_env2.py`, and `quad_round_env3.py`.

   * **T-shaped opening (`train_tpass.ipynb`):** Trains traversal through the T-shaped aperture using `quad_tenv.py`.

All hyperparameters, curriculum schedules, checkpoint paths, and cell-by-cell execution instructions are documented inside the respective notebooks.

### 3. Testing and Visualizing Trained Policies

Run `env_test.py` with three positional arguments to load a trained PPO policy alongside its matching `VecNormalize` statistics and roll it out in the MuJoCo viewer:

```
python3 env_test.py <env_name> <policy_number> <policy_type>
```

**Arguments:**

* `<env_name>` (`ENV_FILES`): Target opening scene to load.

  * `circle` — loads `models/mjcf_circle.xml`

  * `t_opening` — loads `models/mjcf_topen.xml`

* `<policy_number>` (`int`): Integer identifier of the policy checkpoint to load (must be an integer).

  * `0` — loads the **Stage 0 hover-only policy** (`quad_stage0`), valid for testing in either `circle` or `t_opening`.

  * `1`, `4`, `7` — **Circular opening (`circle`)** Stage 1 policies: `1` and `4` are earlier unpolished checkpoints used sequentially to refine the behavior, and `7` is the most refined circular-opening policy.

  * `8` — **T-shaped opening (`t_opening`)** Stage 1 policy.

* `<policy_type>` (`POLICY_TYPES`): Directory source for loading policy weights.

  * `default` — loads the shipped pre-trained policies from `policies/`.

  * `custom` — loads user-trained policies from your own `more_policies/` directory (directory resolution is handled automatically by `env_test.py`).

**Examples:**

```
# Test the most refined pre-trained Stage 1 policy (#7) in the circular opening environment
python3 env_test.py circle 7 default

# Test the pre-trained Stage 1 policy (#8) in the T-shaped opening environment
python3 env_test.py t_opening 8 default

# Test pre-trained Stage 0 hover-only policy in the T-shaped opening environment
python3 env_test.py t_opening 0 default

# Test a custom user-trained policy stored under more_policies/
python3 env_test.py t_opening 1 custom
```

## Saved Policies

* `policies/`: Holds the pre-trained default checkpoints (`default` mode), each containing its saved PPO model and `VecNormalize` statistics:

  * `quad_stage0/` (ID `0`): Stage 0 hover-only policy.

  * `quad_stage1_i/` (ID `1`) and `quad_stage1_iv/` (ID `4`): Earlier unpolished Stage 1 circular-opening policies used sequentially during refinement to obtain policy `7`.

  * `quad_stage1_vii/` (ID `7`): Most refined Stage 1 circular-opening policy.

  * `quad_stage1_viii/` (ID `8`): Stage 1 T-shaped opening policy.

* `more_policies/`: Optional user directory for newly trained checkpoints created from the notebooks and evaluated via the `custom` policy type in `env_test.py`.

## Notes

* **Directory & naming structure:** You are welcome to train your own policies using the provided notebooks, but please preferably keep the existing directory layout and policy naming convention intact so `env_test.py` and the training notebooks can resolve checkpoints without path errors.

* **In-code documentation:** Each file under `envs/` opens with a detailed multi-line docstring describing the exact state representation, control scaling, reward terms, and design rationale for that stage. Refer to those docstrings alongside the markdown cells in `train_*.ipynb` before modifying reward weights or observation dimensions.

* **Independent single-opening tasks:** The circular and T-shaped opening environments are standalone traversal tasks initialized from the shared Stage 0 hover policy.
