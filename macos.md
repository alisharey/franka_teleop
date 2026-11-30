# Running on a Mac

What to install on a MacBook (Apple Silicon or Intel, macOS 13 or newer) to teleoperate the simulated Franka with
the Meta Quest, and how to check each step. Nothing here needs the robot, ROS, libfranka or an NVIDIA GPU.

## 1. Install

```bash
xcode-select --install                     # git and the command-line tools (once)
brew install android-platform-tools        # adb, to read the Quest (Homebrew: https://brew.sh)
brew install python@3.12                   # or any Python 3.10-3.13
```

Then, in this branch's folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt            # mujoco, numpy
```

The Franka Panda model is included (`assets/franka_emika_panda`, MuJoCo Menagerie, Apache-2.0).

Check: `python twin.py` prints `built: ... bodies ... TCP at home [0.261 0.014 0.401]`.

## 2. Check the simulator without the Quest

```bash
QUEST_ADB=$PWD/tests/fake_adb.py python teleop_sim.py --headless --duration 18
```

`tests/fake_adb.py` stands in for adb with a scripted controller. The printed TCP must go up 8 cm (z 0.40 -> 0.48)
between 2 and 4 s, stay still while the grip is released, move 5 cm in x (0.26 -> 0.31) with the gripper closing at
about 7 s, turn 30 deg in yaw at 11-13 s (20 deg of the hand x the rotation scale 1.5), and return home after the
stick flick at 14 s.

The same with the viewer (macOS runs MuJoCo's viewer only through `mjpython`, installed with mujoco):

```bash
QUEST_ADB=$PWD/tests/fake_adb.py mjpython teleop_sim.py --duration 18
```

## 3. Connect the Quest

The headset needs developer mode (Meta Horizon app on your phone -> the headset -> Developer mode) and the reader app
"Xr Controllers" (`com.rail.oculus.teleop`), already installed on the lab's Quest 3. To install it on another
headset: `adb install -r <apk>` with the APK from the robot PC (`third_party/oculus_reader_fixed`, see the main
branch's `docs/quest_reader_app.md`).

**USB** (simplest): a USB-C cable that carries data (not a charge-only cable or a hub's power port).

```bash
adb devices          # first time: put the headset on, accept "Allow USB debugging" (tick "Always allow")
```

It must list the headset as `device` (`unauthorized` = the prompt in the headset was not accepted yet).

**Wi-Fi** (no cable while teleoperating): the Mac and the Quest on a network that lets devices reach each other
(university Wi-Fi usually does not: use a small router or a phone hotspot).

```bash
adb tcpip 5555                                   # once after each headset restart, with the cable in
adb shell ip -f inet addr show wlan0             # the headset's IP (inet ...)
adb connect <headset IP>:5555                    # then the cable can come out
adb devices                                      # must list <headset IP>:5555  device
```

The Quest does not answer ping; `adb connect` is the test.

**Check that the Mac reads the controller** (reader app running in the headset, the right controller on):

```bash
adb logcat -T 0 -s wE9ryARX:I
```

Lines `... wE9ryARX: l:...|r:... &R,...` must scroll while you move the controller; `RG` appears while the grip is
held, `RTr` while the trigger is pulled. Ctrl-C to stop.

## 4. Teleoperate

```bash
mjpython teleop_sim.py                    # USB
mjpython teleop_sim.py --quest <headset IP>   # Wi-Fi
```

| Controller (right) | Does |
|---|---|
| hold the grip | the gripper follows the controller's motion (released: the arm stays) |
| trigger | toggles the gripper (open / closed) |
| B or stick click, grip released | re-sets "forward" to where the controller points |
| flick the stick down, grip released | the arm goes back to its home pose |

In the viewer: the left panel's camera list shows the twin's `static_cam` (the lab's third-person camera) and
`wrist_cam` (the D435 on the hand); `R` resets the scene; double-click a body and Ctrl+drag to push it.

## Troubleshooting

- `no Quest on USB`: `adb devices` empty or `unauthorized` - cable, or accept the prompt in the headset.
- `the reader app ... is not installed`: install the APK (above).
- Nothing moves while holding the grip: readings stopped (more than 300 ms old) - check the `adb logcat` line above;
  the app may have closed (it closes when the headset menu opens): start it again in the headset.
- `launch_passive requires that the Python script be run under mjpython`: use `mjpython`, not `python`, for the viewer.
- The viewer is slow: close other GPU-heavy apps; the simulation itself is light (one arm, three cups).
