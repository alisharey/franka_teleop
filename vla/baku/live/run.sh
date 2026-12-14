#!/usr/bin/env bash
# A live imitation session on the Franka (the learner first: vla/baku/live/hpc.sh start):
#   vla/baku/live/run.sh        # cameras, the teleop with input = live, the actor and its page (http://localhost:8770)
# Ctrl-C ends everything. Logs in log/live_*.
set -eo pipefail
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
cd "$ROOT"
set +u; source /opt/ros/humble/setup.bash; source install/setup.bash; set -u
ss -Hltn "sport = :47940" | grep -q . || { echo "no learner at 127.0.0.1:47940: run vla/baku/live/hpc.sh start"; exit 1; }
for port in 8770; do
  [[ $(ss -Hltn "sport = :$port" | wc -l) -eq 0 ]] || { echo "port $port is in use: an earlier session still running?"; exit 1; }
done
mkdir -p log; STAMP=$(date +%Y%m%d_%H%M%S)
PIDS=()                                              # each part in its own session (setsid), stopped in reverse order
start() { local log=$1; shift; setsid "$@" > "$log" 2>&1 < /dev/null & PIDS+=($!); }
cleanup() {
  for (( i=${#PIDS[@]}-1; i>=0; i-- )); do kill -INT -- "-${PIDS[i]}" 2> /dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2> /dev/null || true; done
}
trap cleanup EXIT
trap ':' INT
start "log/live_cameras_$STAMP.log" ros2 launch franka_teleop recording.launch.py config:="$ROOT/config/recording.yaml" recorder:=false
start "log/live_actor_$STAMP.log" vla/baku/.venv/bin/python -u vla/baku/live/actor.py "$@"
for _ in $(seq 1 40); do curl -s -m 1 -o /dev/null http://127.0.0.1:8770/api/status && break; sleep 0.5; done
curl -s -m 1 -o /dev/null http://127.0.0.1:8770/api/status || { echo "the actor did not start:"; tail -20 "log/live_actor_$STAMP.log"; exit 1; }
echo "Page: http://localhost:8770 (logs: log/live_*_$STAMP.log). Keep the robot's stop button in reach."
command -v xdg-open > /dev/null && (xdg-open http://localhost:8770 > /dev/null 2>&1 &)
install/franka_teleop/lib/franka_teleop/gamepad_teleop --config "${TELEOP_CONFIG:-config/teleop.conf}" --input live --enable-motion
