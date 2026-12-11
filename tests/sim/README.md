# End-to-end simulation

Runs the real `src/gamepad_teleop.cpp` against a simulated FR3
(`fake_franka.cpp`) driven by a scripted gamepad (`gamepad_script.py`, a FIFO
emitting Linux joystick events), then checks the recorded trace
(`check_trace.py`). The simulated robot rejects, like the real one, any joint
velocity outside the FR3's position-dependent bounds, acceleration above
10 rad/s², jerk above 5000 rad/s³, or a joint leaving its position limits.

The scripted session: hold RB; descend 12 s; climb; drive toward the base;
release RB and push a stick (must not move); resume at 50 % speed; move
sideways; rotate with L1; Ctrl-C.

It is not part of the CMake build because it replaces libfranka's `Robot`,
`Model` and `Gripper` and needs libfranka's source for its real rate limiter:

```bash
git clone --depth 1 --branch 0.20.4 https://github.com/frankarobotics/libfranka.git /tmp/lf
git -C /tmp/lf submodule update --init --depth 1 common
# Eigen headers, e.g. sudo apt install libeigen3-dev (then use /usr/include/eigen3)
INC="-I/opt/ros/humble/include -isystem /tmp/lf/common/include -isystem /usr/include/eigen3 -I/tmp/lf/src"
mkdir -p /tmp/simbuild
for f in control_types duration errors exception rate_limiting control_tools; do
  g++ -std=c++17 -O2 -w $INC -c /tmp/lf/src/$f.cpp -o /tmp/simbuild/$f.o
done
g++ -std=c++20 -O2 $INC -c src/gamepad_teleop.cpp -o /tmp/simbuild/teleop.o
g++ -std=c++20 -O2 $INC -c tests/sim/fake_franka.cpp -o /tmp/simbuild/fake.o
g++ -std=c++20 -O2 $INC -c tests/sim/null_telemetry.cpp -o /tmp/simbuild/null_telemetry.o
g++ /tmp/simbuild/*.o -o /tmp/sim_teleop -Wl,--wrap=ioctl -lpthread
tests/sim/run_sim_session.sh /tmp/sim_teleop /tmp/simrun   # about 30 s, real time
tests/sim/run_policy_session.sh /tmp/sim_teleop /tmp/simrun_policy   # input=policy: TeleMoMa actions over UDP
tests/sim/run_joint_session.sh /tmp/sim_teleop /tmp/simrun_joint     # input=policy: joint targets (flags bit 2)
tests/sim/run_path_session.sh /tmp/sim_teleop /tmp/simrun_path       # input=policy: path playback (FPT1 / FPP1)
```

`run_path_session.sh` (`fake_policy_path.py`, `check_path_trace.py`) checks path playback, as safe_rl_symbolic's HACS
plays its detours: a path in 3 parts followed within 0.0003 rad and ended at its last point; a pause stops on the path and
holds, a resume finishes it; a path starting 0.2 rad from the arm is refused; an abort stops on the path; at most 1 rad/s.
Last run 2026-12-12 (libfranka 0.19's rate limiter): all pass; run_joint_session.sh and run_policy_session.sh all pass.

`run_joint_session.sh` (`fake_policy_joint.py`, `check_joint_trace.py`) checks the joint-target mode that
safe_rl_symbolic's real environment uses for its stops: a held target reached with the other joints still and
at most 1 rad/s; a moving target sent 0.1 s ahead tracked within 0.005 rad; a target past joint 7's limit stopped 0.07 rad
short of it without a reflex (driven at full speed into the limit before the stoppable-speed cap, it tripped the
simulated FR3's joint velocity reflex); one TeleMoMa action afterwards moves 2 cm; the arm stops when packets stop.
Last run 2026-12-02: all pass; run_policy_session.sh all pass; run_sim_session.sh fails "D-pad halved speed" and
"rotates about the tool point without translating" with and without the joint-target mode (the same with the source of
577afcb): not looked into.

## Policy server dry run (no robot, no cameras)

`fake_cameras.py` replays a recorded episode as the camera topics (`--depth`:
also the aligned depth; `--state`: also `/teleop/state` from the episode bag).
In a separate ROS domain so
nothing reaches a running robot stack:

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash && export ROS_DOMAIN_ID=77
python3 tests/sim/fake_cameras.py data/teleop/<episode> --depth --state &
vla/baku/deploy.sh --no-motion --record "" --http-port 8799
curl -XPOST localhost:8799/api/policy/load -d '{"checkpoint": "'$PWD'/vla/baku/runs/<run>/snapshot/<step>.pt"}'
curl -XPOST localhost:8799/api/policy/preview -d '{"on": true}'; curl localhost:8799/api/policy/status
```
