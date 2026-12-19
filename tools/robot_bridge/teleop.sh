#!/usr/bin/env bash
# The teleop for the bridge (policy input), kept up across robot errors: it ends on an error it does not recover (the
# stop button, programming mode, a rejected command, more than 3 reflexes a minute) and is started again every 2 s
# until the robot takes control again; it holds the arm until the page's next Home or Start. The cameras, the bridge
# and the page on them stay up meanwhile. A first start that fails ends with its error, as does Ctrl-C.
#   tools/robot_bridge/teleop.sh <teleop.conf>      (ROS and install/setup.bash sourced by the caller)
cd "$(dirname "$(readlink -f "$0")")/../.."
TELEOP=${TELEOP_BINARY:-install/franka_teleop/lib/franka_teleop/gamepad_teleop}
RAN=; STOP=
trap 'STOP=1' INT
while :; do
  BEGAN=$SECONDS
  "$TELEOP" --config "$1" --input policy --enable-motion && exit 0     # ended on request (Ctrl-C)
  (( SECONDS - BEGAN > 15 )) && RAN=1
  [[ -n $RAN && -z $STOP ]] || exit 1                                  # it never ran, or Ctrl-C: the error ends it
  echo "The teleop ended on an error: starting it again in 2 s (robot in execution mode, then Home on the page). Ctrl-C ends."
  sleep 2
done
