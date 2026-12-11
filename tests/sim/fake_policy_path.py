#!/usr/bin/env python3
"""Scripted sender for run_path_session.sh: path playback of gamepad_teleop --input policy (src/policy_input.h FPT1 / FPP1),
as safe_rl_symbolic's HACS plays its detours. No policy actions are sent.

  1.0 s  path A (id 1): joints 1 and 4 +0.4 / +0.3 rad, minimum jerk over 2.5 s, 25 ms points, sent in 3 parts
  4.0 s  path B (id 2): back to the start over 2.0 s; paused at 4.8 s, resumed at 5.8 s
  8.0 s  path C (id 3): starts 0.2 rad from the arm: refused
  9.0 s  path D (id 4): joint 1 +0.5 rad over 3.0 s; aborted at 10.0 s
"""
import socket
import struct
import sys
import time

import numpy as np

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 47820
START = np.array([0.036286, -1.367388, -0.180505, -2.794799, -0.043301, 2.076045, 0.407056])   # fake_franka.cpp
DT = 0.025


def path(q0, q1, duration):
    tau = np.linspace(0., 1., int(round(duration / DT)) + 1)[:, None]
    return q0 + (q1 - q0) * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)


def send_path(sock, pid, points, part=40):
    for first in range(0, len(points), part):
        chunk = points[first:first + part]
        sock.sendto(struct.pack('<4sIQIId', b'FPT1', len(points), pid, first, len(chunk), DT) + chunk.astype('<f8').tobytes(),
                    ('127.0.0.1', PORT))


def send_command(sock, pid, command, sequence):
    sock.sendto(struct.pack('<4sIQQ', b'FPP1', command, pid, sequence), ('127.0.0.1', PORT))


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    a_end = START + np.array([0.4, 0, 0, 0.3, 0, 0, 0])
    plan = [(1.0, lambda: send_path(sock, 1, path(START, a_end, 2.5))),
            (4.0, lambda: send_path(sock, 2, path(a_end, START, 2.0))),
            (4.8, lambda: send_command(sock, 2, 0, 1)),
            (5.8, lambda: send_command(sock, 2, 1, 2)),
            (8.0, lambda: send_path(sock, 3, path(START + 0.2, START, 1.0))),
            (9.0, lambda: send_path(sock, 4, path(START, START + np.array([0.5, 0, 0, 0, 0, 0, 0]), 3.0))),
            (10.0, lambda: send_command(sock, 4, 2, 3))]
    start = time.monotonic()
    for at, do in plan:
        time.sleep(max(0., at - (time.monotonic() - start)))
        do()
    time.sleep(10.)


if __name__ == '__main__':
    main()
