# Robot bridge: the arm for safe_rl_symbolic's real environment

safe_rl_symbolic runs HACS and its policies on the real arm as one more environment, `real_<task>` (`csafe/real_env.py`).
It doesn't run ROS. It reaches the robot through this bridge, and everything about the method lives there. The full
description (where everything is, the choices, what was checked, what is open) is in safe_rl_symbolic's `README.md`,
section "The real Franka".

| file | does |
|---|---|
| `bridge.py` | ROS in (`/teleop/state`, both cameras, the static camera's aligned depth). UDP actions out to `gamepad_teleop --input policy` (`src/policy_input.h`). Local socket `127.0.0.1:47930` for the environment. Obstacle page at http://localhost:8790: click the obstacle in the static camera. EdgeTAM mask + depth → obstacle points in the base frame, table removed. |
| `tracker_server.py` | EdgeTAM on another PC: JPEG frames in, masks out (the same `tools/click_to_move/tracker.py`). |
| `robot_bridge.sh` | Starts the cameras, the bridge and the teleop. `--tracker <ssh host>` copies the tracker there and starts it; it is stopped at exit. |

```bash
tools/robot_bridge/robot_bridge.sh                  # EdgeTAM on this PC
tools/robot_bridge/robot_bridge.sh --tracker merna  # EdgeTAM on merna (its bench env; TRACKER_PYTHON, TRACKER_HF_HOME)
```

Detours and HACS's stops reach the arm as joint targets: the teleop's joint-target mode (`src/policy_input.h`
flags bit 2, `src/gamepad_teleop.cpp` step 3a). The packet's 7 numbers are joint positions, and the teleop drives each
joint at 10 / s × its error within its usual joint bounds, workspace fence and joint S-curve; its IK is skipped. Policy
actions stay TeleMoMa actions through the IK, as in the demonstrations.

Then, in safe_rl_symbolic:

```bash
./py_real.sh tools/real_eval.py --task real_<task> --policy <...> --method hacs --name <run>
```

Close `./record.sh` first: it holds the cameras and the robot. Keep the stop button in reach.
