#!/usr/bin/env bash
# The robot for safe_rl_symbolic's real environment (csafe/real_env.py): starts the cameras (no recorder), the bridge
# (tools/robot_bridge/bridge.py: local socket 127.0.0.1:47930, obstacle page http://localhost:8790) and the teleop
# listening for its actions (teleop.sh: started again after a robot error). Ctrl-C ends everything. Close ./record.sh
# first (it holds the cameras and the robot).
#   tools/robot_bridge/robot_bridge.sh                   # EdgeTAM on this PC
#   tools/robot_bridge/robot_bridge.sh --tracker none    # no obstacle tracking (EdgeTAM not loaded)
#   tools/robot_bridge/robot_bridge.sh --tracker merna   # EdgeTAM on another PC (an ssh host): tracker_server.py is
#                                                        # copied there and started (TRACKER_PYTHON, TRACKER_HF_HOME)
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
TRACKER=local
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tracker) TRACKER="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
source /opt/ros/humble/setup.bash
source install/setup.bash
mkdir -p log
STAMP=$(date +%Y%m%d_%H%M%S)
export HF_HOME="$PWD/data/models/hf"
[[ -d "$HF_HOME/hub/models--yonigozlan--EdgeTAM-hf" ]] && export HF_HUB_OFFLINE=1
REMOTE=
if [[ "$TRACKER" != local && "$TRACKER" != none ]]; then
  # the tracking PC: its own Python with torch + transformers 4.57 and the EdgeTAM weights (merna: the bench env)
  TRACKER_PYTHON=${TRACKER_PYTHON:-'~/miniforge3/envs/bench/bin/python'}
  TRACKER_HF_HOME=${TRACKER_HF_HOME:-'~/bench/repo/data/models/hf'}
  ssh "$TRACKER" 'mkdir -p ~/franka_tracker'
  scp -q tools/robot_bridge/tracker_server.py tools/click_to_move/tracker.py "$TRACKER":franka_tracker/
  # (only the server in the background: a backgrounded "cd && ..." list would keep ssh's output open and ssh waiting;
  # stopped by its pid file: a pattern would also match this command's own shell there)
  ssh "$TRACKER" "cd ~/franka_tracker || exit 1; [ -f server.pid ] && kill \$(cat server.pid) 2> /dev/null; rm -f tracker_server.log; \
    HF_HOME=$TRACKER_HF_HOME HF_HUB_OFFLINE=1 nohup $TRACKER_PYTHON tracker_server.py > tracker_server.log 2>&1 < /dev/null & \
    echo \$! > server.pid" > /dev/null 2>&1 < /dev/null
  for _ in $(seq 1 60); do ssh "$TRACKER" 'grep -q serving ~/franka_tracker/tracker_server.log' && break; sleep 1; done
  ssh "$TRACKER" 'grep -q serving ~/franka_tracker/tracker_server.log' || { ssh "$TRACKER" 'tail -5 ~/franka_tracker/tracker_server.log'; exit 1; }
  REMOTE=$TRACKER
  TRACKER=$(ssh -G "$TRACKER" | awk '/^hostname /{print $2}')   # (the bridge connects by address)
fi
# own sessions (setsid): Ctrl-C is for the teleop; the cleanup below stops these
setsid ros2 launch franka_teleop recording.launch.py config:=config/recording.yaml recorder:=false > "log/bridge_cameras_$STAMP.log" 2>&1 &
CAMERAS=$!
# the bridge's Python: rclpy from ROS, numpy, OpenCV, torch + transformers for a local EdgeTAM (BRIDGE_PYTHON; default
# this repository's click_to_move venv; safe_rl_symbolic's real/start.sh passes its own HACS environment)
BRIDGE_PYTHON=${BRIDGE_PYTHON:-tools/click_to_move/curobo/.venv/bin/python}
# the teleop's settings (TELEOP_CONFIG; default config/teleop.conf; safe_rl_symbolic's real/start.sh passes its own copy)
TELEOP_CONFIG=${TELEOP_CONFIG:-config/teleop.conf}
setsid "$BRIDGE_PYTHON" tools/robot_bridge/bridge.py --tracker "$TRACKER" --teleop-config "$TELEOP_CONFIG" "${ARGS[@]}" > "log/bridge_$STAMP.log" 2>&1 &
BRIDGE=$!
cleanup() {
  kill -TERM "$BRIDGE" 2> /dev/null  # a background python ignores SIGINT
  kill -INT -- "-$CAMERAS" 2> /dev/null
  for _ in $(seq 1 50); do kill -0 "$CAMERAS" 2> /dev/null || break; sleep 0.2; done
  kill -TERM -- "-$CAMERAS" 2> /dev/null || true
  [[ -n "$REMOTE" ]] && ssh "$REMOTE" 'kill $(cat ~/franka_tracker/server.pid) 2> /dev/null; rm -f ~/franka_tracker/server.pid' < /dev/null 2> /dev/null || true
}
trap cleanup EXIT
trap ':' INT
echo "Bridge: 127.0.0.1:47930, obstacle page http://localhost:8790 (logs: log/bridge*_$STAMP.log). Keep the robot's stop button in reach."
# the teleop, started again after a robot error (teleop.sh): the bridge and the cameras stay up across it
tools/robot_bridge/teleop.sh "$TELEOP_CONFIG"
