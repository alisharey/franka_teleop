#!/usr/bin/env python3
"""Meta Quest teleoperation of the Franka in the MuJoCo twin (twin.py), the way the robot PC's teleop does it
(main branch src/gamepad_teleop.cpp, Quest input): hold the grip to move, the trigger toggles the gripper, B or a
stick click (grip released) re-sets "forward", a downward stick flick (grip released) sends the arm home.
Each tick, TeleMoMa's action (quest.py OculusPolicy) against the TCP's pose gives the twist toward the target
(gain x action, capped at the lab's 0.25 m/s and 0.4 rad/s, acceleration-limited), kept inside the lab's workspace box,
turned into joint velocities by damped least squares with a pull toward the home posture, integrated and sent to the
Panda's joint position actuators.

    mjpython teleop_sim.py                   # macOS (MuJoCo's viewer needs mjpython there); Linux: python
    mjpython teleop_sim.py --quest 10.42.0.175   # Wi-Fi adb instead of USB
    python teleop_sim.py --headless --duration 16   # no viewer, prints the TCP (with QUEST_ADB=tests/fake_adb.py: a test)

Viewer: the camera list (left panel, Rendering) shows the twin's static_cam and wrist_cam; R resets the scene.
"""
import argparse
import time

import mujoco
import numpy as np

from quest import OculusPolicy, QuestReader, from_euler_xyz, rotation_vector
from twin import build

# Panda joint speed limits [rad/s] (Franka datasheet)
DQ_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
LAMBDA = 0.05           # damped least squares damping
POSTURE_GAIN = 0.5      # null-space pull toward the home posture [1/s]
HOME_SPEED = 0.5        # rad/s, the home motion's largest joint speed
CONTROL_HZ = 500


class Teleop:
    def __init__(self, model, info, reader):
        self.m, self.info, self.reader = model, info, reader
        self.d = mujoco.MjData(model)
        cfg = info['scene']['teleop']
        self.cfg = cfg
        self.home = np.array(cfg['home_joints'])
        self.box = np.array([cfg['workspace_x_m'], cfg['workspace_y_m'], cfg['workspace_z_m']])
        self.policy = OculusPolicy(cfg['quest_axis_reorder'], cfg['quest_position_scale'], cfg['quest_level_frame'],
                                   cfg['quest_rotation_scale'])
        self.qa, self.aa = info['arm_joints'], info['arm_actuators']
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qa] = self.home
        self.d.qpos[self.info['fingers']] = 0.04
        mujoco.mj_forward(self.m, self.d)
        self.q_cmd = self.home.copy()
        self.twist = np.zeros(6)
        self.gripper_open = True
        self.homing = False
        self.last_sequence, self.stick_was_down = 0, False
        self.policy = OculusPolicy(self.cfg['quest_axis_reorder'], self.cfg['quest_position_scale'],
                                   self.cfg['quest_level_frame'], self.cfg['quest_rotation_scale'])

    def tcp_pose(self):
        T = np.eye(4)
        T[:3, :3] = self.d.site_xmat[self.info['tcp']].reshape(3, 3)
        T[:3, 3] = self.d.site_xpos[self.info['tcp']]
        return T

    def gripper_fraction(self):
        return float(np.clip(self.d.qpos[self.info['fingers']].sum() / 0.08, 0.0, 1.0))

    def _target_twist(self):
        """The twist toward TeleMoMa's target while the grip is held and readings are fresh, else zero."""
        reading, sequence, stamp = self.reader.latest()
        if reading is None:
            return np.zeros(6)
        if sequence != self.last_sequence:
            self.last_sequence = sequence
            stick_down = reading['joystick'][1] < -0.7
            if stick_down and not self.stick_was_down and not reading['grip']:
                self.homing = True                                        # downward flick: go home
            self.stick_was_down = stick_down or (self.stick_was_down and reading['joystick'][1] < -0.3)
            if reading['pose_valid']:
                reset_forward = (reading['joystick_click'] or reading['b']) and not reading['grip']
                self.policy.on_reading(reading['pose'], reading['grip'], reset_forward, reading['trigger'])
        if not self.policy.has_pose:
            return np.zeros(6)
        action = self.policy.calculate_action(self.tcp_pose(), self.gripper_fraction())
        if self.policy.take_gripper_toggled():
            self.gripper_open = self.policy.target_gripper == 1
        fresh = (time.monotonic() - stamp) * 1000 <= self.cfg['quest_timeout_ms']
        if not (fresh and reading['pose_valid'] and self.policy.movement_enabled):
            return np.zeros(6)
        if self.homing:
            self.homing = False                                           # moving the controller cancels homing
        twist = np.r_[self.cfg['quest_position_gain'] * action[:3],
                      self.cfg['quest_rotation_gain'] * rotation_vector(from_euler_xyz(action[3:6]))]
        lin, ang = np.linalg.norm(twist[:3]), np.linalg.norm(twist[3:])
        if lin > self.cfg['max_linear_speed_m_s']:
            twist[:3] *= self.cfg['max_linear_speed_m_s'] / lin
        if ang > self.cfg['max_angular_speed_rad_s']:
            twist[3:] *= self.cfg['max_angular_speed_rad_s'] / ang
        return twist

    def step(self, dt):
        target = self._target_twist()
        # acceleration-limited twist (the real teleop shapes it with S-curves)
        dv = target - self.twist
        for sl, a_max in ((slice(0, 3), self.cfg['max_linear_acceleration_m_s2']),
                          (slice(3, 6), self.cfg['max_angular_acceleration_rad_s2'])):
            n = np.linalg.norm(dv[sl])
            if n > a_max * dt:
                dv[sl] *= a_max * dt / n
        self.twist += dv
        # workspace box: an axis moving toward a wall slows so that it can stop 2 cm inside it
        p = self.d.site_xpos[self.info['tcp']]
        a = self.cfg['max_linear_acceleration_m_s2']
        for i in range(3):
            v = self.twist[i]
            room = (self.box[i, 1] - 0.02 - p[i]) if v > 0 else (p[i] - self.box[i, 0] - 0.02)
            allowed = np.sqrt(2 * a * max(room, 0.0))
            if abs(v) > allowed:
                self.twist[i] = np.sign(v) * allowed
        q = self.d.qpos[self.qa]
        if self.homing and not np.any(self.twist):
            err = self.home - self.q_cmd                               # straight to home, largest joint at HOME_SPEED
            largest = float(np.max(np.abs(err)))
            dq = err / max(largest, 1e-9) * min(HOME_SPEED, largest / dt)
            if largest < 1e-4:
                self.homing = False
        else:
            # damped least squares on the TCP's Jacobian, plus a null-space pull toward home
            jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.info['tcp'])
            dofs = [self.m.jnt_dofadr[j] for j in self.qa]
            J = np.r_[jp[:, dofs], jr[:, dofs]]
            J_pinv = J.T @ np.linalg.inv(J @ J.T + LAMBDA ** 2 * np.eye(6))
            dq = J_pinv @ self.twist
            if np.any(self.twist):
                dq += (np.eye(7) - J_pinv @ J) @ (POSTURE_GAIN * (self.home - q))
            dq = dq / max(1.0, np.max(np.abs(dq) / DQ_MAX))
        # stay inside the joint limits
        lo, hi = self.m.jnt_range[self.qa, 0] + 0.02, self.m.jnt_range[self.qa, 1] - 0.02
        self.q_cmd = np.clip(self.q_cmd + dq * dt, lo, hi)
        self.d.ctrl[self.aa] = self.q_cmd
        self.d.ctrl[self.info['gripper']] = 255.0 if self.gripper_open else 0.0
        mujoco.mj_step(self.m, self.d)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quest', default='usb', help='"usb" or the headset\'s IP (Wi-Fi adb)')
    p.add_argument('--headless', action='store_true', help='no viewer (tests)')
    p.add_argument('--duration', type=float, default=0, help='stop after this many seconds (0: until closed)')
    args = p.parse_args()
    model, info = build()
    reader = QuestReader(args.quest)
    reader.start()
    print(f'Meta Quest connected ({reader.serial}). Hold the grip to move; the trigger toggles the gripper.', flush=True)
    teleop = Teleop(model, info, reader)
    dt = model.opt.timestep
    started = time.monotonic()

    def run(viewer=None):
        next_print, steps = 0.0, 0
        while viewer is None or viewer.is_running():
            now = time.monotonic() - started
            if args.duration and now > args.duration:
                break
            while steps * dt < now:                               # physics in real time
                teleop.step(dt)
                steps += 1
            if viewer is not None:
                viewer.sync()
            if args.headless and now >= next_print:
                tcp = teleop.d.site_xpos[info['tcp']]
                R = teleop.d.site_xmat[info['tcp']].reshape(3, 3)
                yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
                print(f't={now:5.1f}s tcp=({tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f}) yaw={yaw:6.1f} deg '
                      f'gripper={"open" if teleop.gripper_open else "closed"}'
                      f' homing={teleop.homing}', flush=True)
                next_print += 1.0
            time.sleep(0.005)

    if args.headless:
        run()
    else:
        import mujoco.viewer

        def key(keycode):
            if keycode == ord('R'):
                teleop.reset()
        with mujoco.viewer.launch_passive(model, teleop.d, key_callback=key) as viewer:
            run(viewer)
    reader.stop()


if __name__ == '__main__':
    main()
