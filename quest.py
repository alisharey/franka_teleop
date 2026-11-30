"""Meta Quest right controller through adb, and TeleMoMa's action, ported from the robot PC's teleop
(franka_teleop main branch: src/quest_input.h and src/telemoma_policy.h, the same math line by line).

QuestReader: the oculus_reader app on the headset ("Xr Controllers", package com.rail.oculus.teleop) logs each
controller pose (relative to the headset, row-major 4x4) and the buttons to logcat under tag wE9ryARX; a thread runs
`adb logcat` and keeps the latest reading. Connection: "usb" (the first USB device) or "IP[:PORT]" (Wi-Fi adb; run
`adb tcpip 5555` once over USB first). QUEST_ADB overrides the adb executable (tests/fake_adb.py: a scripted Quest).

OculusPolicy: action = [dx, dy, dz, droll, dpitch, dyaw, gripper], clipped to +-1:
  position: (vr - vr_origin) - (robot - robot_origin)
  rotation: (R_vr R_vr_origin^T) (R_robot R_robot_origin^T)^T as scipy "xyz" Euler
  gripper:  the trigger toggles the target, 1 = open, 0 = closed
Origins reset on every grip press and release; the VR frame is the controller's heading at the first grip press with
"up" from the headset (level_frame); rotation_scale scales the controller's rotation since the grip press.
"""
import os
import re
import subprocess
import threading
import time

import numpy as np

PACKAGE = 'com.rail.oculus.teleop'
ACTIVITY = 'com.rail.oculus.teleop/com.rail.oculus.teleop.MainActivity'
TAG = 'wE9ryARX'


def parse_payload(text):
    """One logcat payload (the text after 'wE9ryARX: '): l:<16>|r:<16>&R,A,RTr,rightJS x y,rightTrig v,rightGrip v.
    Returns a dict or None."""
    if '&' not in text:
        return None
    poses, buttons = text.split('&', 1)
    out = dict(pose=np.eye(4), pose_valid=False, right=False, a=False, b=False, trigger_pressed=False, grip=False,
               joystick_click=False, trigger=0.0, grip_value=0.0, joystick=(0.0, 0.0))
    for pair in poses.split('|'):
        if pair.startswith('r:'):
            values = pair[2:].split()
            if len(values) >= 16:
                pose = np.array([float(v) for v in values[:16]]).reshape(4, 4)
                out['pose'], out['pose_valid'] = pose, not np.array_equal(pose, np.eye(4))
    for item in buttons.split(','):
        fields = item.split()
        if not fields:
            continue
        key = fields[0]
        if key == 'R':
            out['right'] = True
        elif key == 'A':
            out['a'] = True
        elif key == 'B':
            out['b'] = True
        elif key == 'RTr':
            out['trigger_pressed'] = True
        elif key == 'RG':
            out['grip'] = True
        elif key == 'RJ':
            out['joystick_click'] = True
        elif key == 'rightTrig' and len(fields) > 1:
            out['trigger'] = float(fields[1])
        elif key == 'rightGrip' and len(fields) > 1:
            out['grip_value'] = float(fields[1])
        elif key == 'rightJS' and len(fields) > 2:
            out['joystick'] = (float(fields[1]), float(fields[2]))
    return out


class QuestReader:
    """The newest reading of the right controller (latest()), from `adb logcat` in a background thread."""

    def __init__(self, connection='usb'):
        self.adb = os.environ.get('QUEST_ADB', 'adb')
        self.connection = connection
        self.serial = None
        self.lock = threading.Lock()
        self.reading, self.sequence, self.stamp = None, 0, 0.0
        self.running = True

    def _run(self, *args):
        cmd = [self.adb] + (['-s', self.serial] if self.serial else []) + list(args)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout

    def start(self):
        if self.connection != 'usb':
            if not re.fullmatch(r'\d{1,3}(\.\d{1,3}){3}(:\d{1,5})?', self.connection):
                raise ValueError('connection must be "usb" or an IP address[:port]')
            target = self.connection if ':' in self.connection else self.connection + ':5555'
            self._run('connect', target)
            self.serial = target
        else:
            devices = [line.split()[0] for line in self._run('devices').splitlines()[1:]
                       if line.strip() and line.split()[-1] == 'device' and ':' not in line.split()[0]]
            if not devices:
                raise RuntimeError('no Quest on USB (adb devices): plug it in and allow USB debugging in the headset')
            self.serial = devices[0]
        if PACKAGE not in self._run('shell', 'pm', 'list', 'packages', PACKAGE):
            raise RuntimeError(f'the reader app ({PACKAGE}) is not installed on the headset')
        if not self._run('shell', 'pidof', PACKAGE).strip():
            self._run('shell', 'am', 'start', '-n', ACTIVITY)
        threading.Thread(target=self._loop, daemon=True).start()
        threading.Thread(target=self._keep_awake, daemon=True).start()

    def _keep_awake(self):
        """Keeps the headset awake when not worn (proximity override), as the robot PC's teleop does."""
        while self.running:
            self._run('shell', 'input', 'keyevent', 'KEYCODE_WAKEUP')
            self._run('shell', 'am', 'broadcast', '-a', 'com.oculus.vrpowermanager.prox_close')
            time.sleep(20)

    def _loop(self):
        marker = TAG + ': '
        while self.running:
            cmd = [self.adb, '-s', self.serial, 'logcat', '-T', '0', '-s', TAG + ':I']
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1) as proc:
                for line in proc.stdout:
                    if not self.running:
                        proc.terminate()
                        return
                    start = line.find(marker)
                    if start < 0:
                        continue
                    reading = parse_payload(line[start + len(marker):].strip())
                    if reading is None:
                        continue
                    with self.lock:
                        self.reading, self.sequence, self.stamp = reading, self.sequence + 1, time.monotonic()
            time.sleep(0.5)                                       # logcat ended (e.g. a USB hiccup): restart it

    def latest(self):
        with self.lock:
            return self.reading, self.sequence, self.stamp

    def stop(self):
        self.running = False


# ---------------------------------------------------------------- TeleMoMa's action (src/telemoma_policy.h)
def reorder_matrix(vec):
    """vec_to_reorder_mat: row i has sign(vec[i]) in column |vec[i]| - 1."""
    m = np.zeros((4, 4))
    for i, v in enumerate(vec):
        m[i, abs(v) - 1] = 1.0 if v > 0 else -1.0
    return m


def euler_xyz(r):
    """scipy Rotation.as_euler('xyz') (extrinsic): R = Rz(c) Ry(b) Rx(a) -> (a, b, c)."""
    sine = float(np.clip(-r[2, 0], -1.0, 1.0))
    pitch = np.arcsin(sine)
    if abs(sine) < 1.0 - 1e-9:
        return np.array([np.arctan2(r[2, 1], r[2, 2]), pitch, np.arctan2(r[1, 0], r[0, 0])])
    return np.array([np.arctan2(-r[1, 2], r[1, 1]), pitch, 0.0])


def from_euler_xyz(e):
    ca, sa, cb, sb, cc, sc = np.cos(e[0]), np.sin(e[0]), np.cos(e[1]), np.sin(e[1]), np.cos(e[2]), np.sin(e[2])
    return np.array([[cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
                     [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
                     [-sb, cb * sa, cb * ca]])


def rotation_exp(w):
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(w) / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rotation_vector(r):
    angle = float(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)))
    vee = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return vee * (0.5 if angle < 1e-7 else angle / (2.0 * np.sin(angle)))


def leveled(pose):
    """The controller pose with its rotation reduced to a heading about the headset's up axis (+y)."""
    fx, fz = -pose[0, 2], -pose[2, 2]
    length = np.hypot(fx, fz)
    if length < 1e-3:
        fx, fz = pose[0, 1], pose[2, 1]
        length = np.hypot(fx, fz)
        if length < 1e-9:
            return pose
    fx, fz = fx / length, fz / length
    return np.array([[-fz, 0.0, -fx, pose[0, 3]], [0.0, 1.0, 0.0, pose[1, 3]], [fx, 0.0, -fz, pose[2, 3]], [0, 0, 0, 1.0]])


class OculusPolicy:
    def __init__(self, reorder=(3, 1, 2, 4), spatial_coeff=1.0, level_frame=True, rotation_scale=1.0):
        self.global_to_env = reorder_matrix(reorder)
        self.spatial_coeff, self.level_frame, self.rotation_scale = spatial_coeff, level_frame, rotation_scale
        self.vr_to_global = np.eye(4)
        self.pose = np.eye(4)
        self.has_pose = self.movement_enabled = self.prev_gripper = self.gripper_toggle = False
        self.update_sensor = self.reset_origin = self.reset_orientation = True
        self.target_gripper = 1
        self.vr_pos, self.vr_rot = np.zeros(3), np.eye(3)
        self.vr_gripper_toggle = self.gripper_toggled = False
        self.vr_origin_pos, self.vr_origin_rot = np.zeros(3), np.eye(3)
        self.robot_origin_pos, self.robot_origin_rot = np.zeros(3), np.eye(3)

    def on_reading(self, pose, grip, joystick_click, trigger):
        toggled = self.movement_enabled != grip
        self.update_sensor = self.update_sensor or grip
        self.reset_orientation = self.reset_orientation or joystick_click
        self.reset_origin = self.reset_origin or toggled
        self.pose, self.has_pose, self.movement_enabled = pose, True, grip
        new_gripper = trigger > 0.5
        self.gripper_toggle = (not self.prev_gripper and new_gripper) or self.gripper_toggle
        self.prev_gripper = new_gripper
        stop_updating = joystick_click or self.movement_enabled
        if self.reset_orientation:
            if stop_updating:
                self.reset_orientation = False
            try:
                self.vr_to_global = np.linalg.inv(leveled(self.pose) if self.level_frame else self.pose)
            except np.linalg.LinAlgError:
                self.vr_to_global, self.reset_orientation = np.eye(4), True

    def _process_reading(self):
        rot_mat = self.global_to_env @ self.vr_to_global @ self.pose
        self.vr_pos = self.spatial_coeff * rot_mat[:3, 3]
        self.vr_rot = rot_mat[:3, :3]
        self.vr_gripper_toggle, self.gripper_toggle = self.gripper_toggle, False

    def calculate_action(self, robot_pose, gripper_position):
        """robot_pose: end-effector pose in the base frame (4x4); gripper_position: 1 open ... 0 closed."""
        if self.update_sensor:
            self._process_reading()
            self.update_sensor = False
        robot_pos, robot_rot = robot_pose[:3, 3], robot_pose[:3, :3]
        if self.reset_origin:
            self.robot_origin_pos, self.robot_origin_rot = robot_pos.copy(), robot_rot.copy()
            self.vr_origin_pos, self.vr_origin_rot = self.vr_pos.copy(), self.vr_rot.copy()
            self.reset_origin = False
        action = np.zeros(7)
        action[:3] = (self.vr_pos - self.vr_origin_pos) - (robot_pos - self.robot_origin_pos)
        robot_offset = robot_rot @ self.robot_origin_rot.T
        target_offset = self.vr_rot @ self.vr_origin_rot.T
        if self.rotation_scale != 1.0:
            target_offset = rotation_exp(rotation_vector(target_offset) * self.rotation_scale)
        action[3:6] = euler_xyz(target_offset @ robot_offset.T)
        if self.vr_gripper_toggle:
            self.target_gripper = 1 - (1 if gripper_position > 0.5 else 0)
            self.vr_gripper_toggle, self.gripper_toggled = False, True
        action[6] = self.target_gripper
        return np.clip(action, -1.0, 1.0)

    def take_gripper_toggled(self):
        toggled, self.gripper_toggled = self.gripper_toggled, False
        return toggled
