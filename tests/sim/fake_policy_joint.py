#!/usr/bin/env python3
"""Scripted sender for run_joint_session.sh: the joint-target mode of gamepad_teleop --input policy (src/policy_input.h
flags bit 2), as safe_rl_symbolic's csafe/real_env.py uses it for detours and stops; a packet every 20 ms.

  1.5- 4.0 s  joint 1 to start + 0.3 rad (held target): reached, the other joints still, at most 1 rad/s
  4.0- 6.5 s  joint 4 along a ramp of +0.2 rad/s for 1.25 s, each target sent 0.1 s ahead (the sender's lead): tracked
  6.5-10.0 s  joint 7 to 0.5 rad beyond its upper limit (the wrist turns, the hand stays in the workspace box, whose fence
              would stop other joints first): the arm stops short of the limit (the simulated FR3 fails on any violation)
 10.0-11.5 s  back to one TeleMoMa action, dz = +2 cm, re-sent: the Cartesian mode works again after joint targets
 11.5-13.0 s  nothing sent: the arm stops (policy_timeout_ms)
"""
import socket
import struct
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 47820
START = [0.036286, -1.367388, -0.180505, -2.794799, -0.043301, 2.076045, 0.407056]   # fake_franka.cpp's start joints
J7_UPPER = 3.0196


def packet(sequence, values, joint):
    return struct.pack('<4sIQQ7d', b'FPA1', 1 | (4 if joint else 0), sequence, 7 << 32, *values)


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    start, sequence, cartesian = time.monotonic(), 0, 0
    while True:
        t = time.monotonic() - start
        message = None
        sequence += 1
        if 1.5 <= t < 4.0:
            q = list(START)
            q[0] += 0.3
            message = packet(sequence, q, True)
        elif 4.0 <= t < 6.5:
            q = list(START)
            q[0] += 0.3
            q[3] += 0.2 * min(max(t + 0.1 - 4.0, 0.0), 1.25)          # the path point 0.1 s ahead
            message = packet(sequence, q, True)
        elif 6.5 <= t < 10.0:
            q = list(START)
            q[0] += 0.3
            q[3] += 0.25
            q[6] = J7_UPPER + 0.5
            message = packet(sequence, q, True)
        elif 10.0 <= t < 11.5:                                   # one action, re-sent (same sequence): +2 cm, then still
            cartesian = cartesian or sequence
            message = packet(cartesian, [0, 0, 0.02, 0, 0, 0, 1], False)
        if message is not None:
            sock.sendto(message, ('127.0.0.1', PORT))
        if t > 30:
            return
        time.sleep(0.02)


if __name__ == '__main__':
    main()
