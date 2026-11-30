# Franka cup scene in MuJoCo, teleoperated with a Meta Quest

The lab's digital twin (the Isaac Lab twin of the `digital-twin` branch) in MuJoCo, with the robot PC's Quest
teleoperation, on macOS or Linux: no robot, ROS, libfranka or NVIDIA GPU. Setup on a Mac, connecting the Quest and the
checks: **[macos.md](macos.md)**.

| File | Does |
|---|---|
| `teleop_sim.py` | the teleop: Quest -> TeleMoMa action -> twist (lab speed caps, workspace box) -> joint velocities (damped least squares, posture pull) -> the Panda's joint position actuators |
| `quest.py` | the Quest through `adb logcat` and TeleMoMa's action: ports of the main branch's `src/quest_input.h` and `src/telemoma_policy.h` (same math) |
| `twin.py` | the MuJoCo scene: Menagerie's Panda + hand, the TCP (libfranka `O_T_EE`), the textured table, the cups, the static and wrist cameras |
| `scene.json` | the twin's numbers: table, cups (size, start position), cameras (calibrated poses, intrinsics), the lab's teleop settings |
| `table_texture.png` | the table top as the real static camera saw it |
| `assets/franka_emika_panda/` | the Panda model with its hand (MuJoCo Menagerie, Apache-2.0, see its NOTICE) |
| `tests/fake_adb.py` | a scripted Quest (stands in for adb) for the check without a headset |

```bash
pip install -r requirements.txt
mjpython teleop_sim.py          # macOS (the viewer needs mjpython); on Linux: python teleop_sim.py
```

Same as the real teleop: TeleMoMa's action (Quest axis order 3, 1, 2, 4, level frame, rotation scale 1.5), twist =
5 x action capped at 0.25 m/s and 0.4 rad/s, the workspace box x 0.16-1.0, y -0.3-0.35, z 0-0.71 m, the home pose.
Simpler than the real one: one acceleration limit instead of its S-curves, and the simulated arm's own joint limits
and speeds instead of the FR3's position-dependent limits; the Menagerie Panda stands in for the FR3 (as Isaac's Panda
did in the twin).

The scene: the cup scene of 2026-10-24 (40 real episodes): table edges and height, the red, blue and black cups (as
measured: wider at the bottom, standing mouth-down) at their median start positions, the static camera's leveled
calibrated pose and the wrist camera's hand-eye pose of that setup.
