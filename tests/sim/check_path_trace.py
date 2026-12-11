"""Checks a simulated path-playback session (run_path_session.sh, script in fake_policy_path.py). Times are taken from
path A's start (the sender and the control loop start apart)."""
import csv
import sys

import numpy as np

rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(sys.argv[1]))]
t = np.array([r['t'] for r in rows])
q = np.array([[r['j%d' % (i + 1)] for i in range(7)] for r in rows])
START = np.array([0.036286, -1.367388, -0.180505, -2.794799, -0.043301, 2.076045, 0.407056])
A_END = START + np.array([0.4, 0, 0, 0.3, 0, 0, 0])
DT = 0.025
failures = 0


def check(ok, text):
    global failures
    print('%s %s' % ('PASS' if ok else 'FAIL', text))
    failures += 0 if ok else 1


def minjerk(q0, q1, duration, s):
    tau = np.clip(s / duration, 0., 1.)[:, None]
    return q0 + (q1 - q0) * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)


def at(time_s):
    return q[np.argmin(np.abs(t - time_s))]


def window(t0, t1):
    return (t >= t0) & (t <= t1)


moved = np.flatnonzero(np.abs(q[:, 0] - START[0]) > 1e-3)        # path A's start (the sender's 1.0 s): the time that
rough = t[moved[0]] if len(moved) else 0.                          # fits its motion best (a minimum-jerk start is slow)
fits = [(np.abs(q[window(c, c + 3.0)] - minjerk(START, A_END, 2.5, t[window(c, c + 3.0)] - c)).max(), c)
        for c in np.arange(rough - 0.6, rough + 0.01, 0.002)]
error, t0 = min(fits)
check(error < 0.005, 'path A followed: at most %.4f rad from the path' % error)
check(np.abs(at(t0 + 2.9) - A_END).max() < 0.002, 'path A ends at its last point')
p = at(t0 + 4.1)                                                  # B paused at 3.8 s after A's start, for 1 s
held = window(t0 + 3.95, t0 + 4.75)
check(np.abs(q[held] - p).max() < 0.002 and np.all((p[[0, 3]] < A_END[[0, 3]] - 0.01) & (p[[0, 3]] > START[[0, 3]] + 0.01)),
      'a pause stops on path B and holds there')
check(np.abs(at(t0 + 6.4) - START).max() < 0.002, 'resumed, path B ends at its last point')
check(np.abs(q[window(t0 + 7.05, t0 + 7.95)] - START).max() < 0.002, 'path C (start 0.2 rad off) refused: the arm stays')
d = at(t0 + 9.3)
check(START[0] + 0.02 < d[0] < START[0] + 0.48 and np.abs(q[window(t0 + 9.2, t0 + 11.0)] - d).max() < 0.002,
      'an abort stops on path D and the arm stays there')
check(max(r['max_abs_dq'] for r in rows) < 1.0 + 1e-6, 'joint speed within the teleop cap (1 rad/s)')
sys.exit(1 if failures else 0)
