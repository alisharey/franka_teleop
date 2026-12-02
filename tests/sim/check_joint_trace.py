"""Checks a simulated joint-target session (run_joint_session.sh, script in fake_policy_joint.py)."""
import csv
import sys

rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(sys.argv[1]))]
START = [0.036286, -1.367388, -0.180505, -2.794799, -0.043301, 2.076045, 0.407056]
J7_UPPER = 3.0196


def at(t):
    return min(rows, key=lambda r: abs(r['t'] - t))


def window(t0, t1):
    return [r for r in rows if t0 <= r['t'] <= t1]


failures = 0


def check(ok, text):
    global failures
    print('%s %s' % ('PASS' if ok else 'FAIL', text))
    failures += 0 if ok else 1


# The sender and the control loop start within ~0.2 s of each other.
r = at(3.9)
j1 = r['j1'] - START[0]
others = max(abs(r['j%d' % (i + 1)] - START[i]) for i in range(1, 7))
peak = max(x['max_abs_dq'] for x in window(1.5, 3.9))
print('joint 1 target +0.3 rad: moved %+.4f rad, other joints up to %.4f rad, peak joint speed %.2f rad/s' % (j1, others, peak))
check(abs(j1 - 0.3) < 2e-3 and others < 2e-3, 'a held joint target is reached, the other joints stay')
check(peak <= 1.0 + 1e-3, 'joint speed within the teleop cap (1 rad/s)')
lag = max(abs(x['j4'] - (START[3] + 0.2 * min(max(x['t'] - 4.0, 0.0), 1.25))) for x in window(4.6, 5.2))
end = at(6.4)['j4'] - START[3]
print('joint 4 ramp at 0.2 rad/s, sent 0.1 s ahead: tracking error up to %.4f rad, end %+.4f rad (path +0.25)' % (lag, end))
check(lag < 0.01 and abs(end - 0.25) < 2e-3, 'a moving joint target sent 0.1 s ahead is tracked')
top = max(x['j7'] for x in window(6.5, 10.0))
gap = min(x['min_limit_dist'] for x in window(6.5, 10.0))
print('joint 7 target 0.5 rad past its limit: highest %.4f rad (limit %.4f), closest any joint came to a limit %.4f rad'
      % (top, J7_UPPER, gap))
check(J7_UPPER - 0.1 < top < J7_UPPER and gap > 0.0, 'a target beyond a joint limit stops short of it, near it')
rise = (at(11.4)['z'] - at(10.0)['z']) * 1000
print('TeleMoMa action dz = +2 cm after joint targets: rose %.1f mm' % rise)
check(abs(rise - 20) < 2, 'the Cartesian mode works again after joint targets')
after = max(abs(at(t)['j%d' % (i + 1)] - at(12.2)['j%d' % (i + 1)]) for t in (12.5, 12.9) for i in range(7))
print('nothing sent from 11.5 s: joints moved up to %.5f rad after 12.2 s' % after)
check(after < 1e-3, 'the arm stops when packets stop (policy_timeout_ms)')
sys.exit(1 if failures else 0)
