#!/usr/bin/env python3
"""The robot for a program that does not run ROS: safe_rl_symbolic's real environment (csafe/real_env.py) drives the arm
and reads its sensors through this process, as its Isaac environment drives a simulator process.

    /teleop/state, camera topics -> this bridge -> local socket (127.0.0.1:--port) -> csafe/real_env.py
    csafe/real_env.py -> this bridge -> UDP -> gamepad_teleop --input policy (src/policy_input.h)

Requests (multiprocessing.connection, one client at a time), each answered at once:
    ('info',)                      calibration (T_base_cam static, T_ee_cam wrist), config/table_plane.json, the teleop's
                                   gains, speed caps, workspace box and home joints (config/teleop.conf)
    ('state',)                     q, dq (7), O_T_EE (4x4), gripper width (m), motion enabled, stamp (unix s); None when
                                   /teleop/state is older than STATE_STALE_S
    ('images', size)               the static and the wrist camera's newest color frames, RGB, the whole frame resized to
                                   size x size (cv2 INTER_AREA, as the training data: safe_rl_symbolic tools/franka_dataset.py),
                                   with their stamps
    ('frames',)                    both cameras' newest whole color frames, RGB, by camera name, and the older one's stamp
                                   (unix s): {'frames': {name: frame}, 'stamp': s} (a policy that preprocesses
                                   them itself: safe_rl_symbolic csafe/baku.py)
    ('obstacle',)                  the tracked obstacle's points (N, 3, base frame) and the stamp of the camera frame they come
                                   from, the tracker's rate and time per frame; points None while nothing is selected
    ('send', action, enabled, grip[, joint])  one packet to the teleop (action: TeleMoMa (7), gripper 1 open / 0
                                   closed; joint: action = 7 joint positions, the teleop's joint-target mode)
    ('home',)                      the teleop's saved home pose (as vla/baku/deploy.py): returns when there, raises otherwise
    ('path', points, dt)           a timed joint path (N x 7, dt s apart, from the arm's joints) the teleop plays at 1 kHz
                                   (src/policy_input.h FPT1); returns its id; 'state' has 'playback': (id, time along it,
                                   status: TeleopState PLAYBACK_*)
    ('playback', command)          pause, resume or abort the path last sent (FPP1)

The obstacle: clicked on the page (http://localhost:--web-port) in the static camera's view; EdgeTAM tracks it
(tools/click_to_move/tracker.py) on this PC (--tracker local), not at all (--tracker none: runs without obstacles) or on
another (--tracker <host>: tracker_server.py there,
started by robot_bridge.sh; color frames go as JPEG, masks come back). Each mask with the aligned depth of its own frame
gives the points: base frame through the static camera's calibration, without what lies within TABLE_BAND_M of the table
plane or under it, in VOXEL_M voxels. The robot's own points (a mask leaking onto the arm) are removed by the
environment, which has the arm's model.

Runs in tools/click_to_move/curobo/.venv with ROS sourced; started by robot_bridge.sh.
"""
import argparse
import json
import multiprocessing
import os
import random
import signal
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image

from franka_teleop.msg import TeleopState

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'click_to_move'))
PACKET = struct.Struct('<4sIQQ7d')  # src/policy_input.h
PATH_HEADER = struct.Struct('<4sIQIId')   # a path part (src/policy_input.h FPT1), then count x 7 doubles
PATH_PART = 1000                          # points per part (src/policy_input.h kMaxPartPoints)
COMMAND = struct.Struct('<4sIQQ')         # a playback command (FPP1)
PLAYBACK = {'pause': 0, 'resume': 1, 'abort': 2}
AUTHKEY = b'franka-bridge'
TRACKER_AUTHKEY = b'franka-tracker'
STATE_STALE_S = 0.3
TABLE_BAND_M = 0.015     # points this close to the table plane (or under it) are the table
VOXEL_M = 0.01
MAX_POINTS = 400
DEPTH_RANGE_M = (0.15, 2.0)
DEPTH_JUMP_M = 0.02      # a mask pixel whose depth differs from a neighbour's by more is an edge pixel (flying: its depth
                         # mixes the object's and what is behind it) and is dropped
MASK_EDGE_PX = 2         # the mask's outline is shrunk by this much first (it overlaps the background)
HOME_TOLERANCE_RAD, HOME_TIMEOUT_S = 0.01, 40.0
JPEG_QUALITY = 90


def read_teleop_config(path):
    """key = value lines of config/teleop.conf (comments dropped)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if '=' in line:
            key, value = (s.strip() for s in line.split('=', 1))
            out[key] = value
    return out


def numbers(text):
    return [float(v) for v in text.replace(',', ' ').split()]


# The newest /teleop/state, written by a process of its own (state_reader) and read by robot(): in this process its
# callbacks shared Python with the cameras' and the tracker's work and fell behind it (2026-12-12: the state
# "stale" for 0.3-0.4 s about once a second with tracking, while the teleop published it steadily). `seq` is odd while
# a state is being written (a reader retries then); `time` is time.monotonic() at its arrival (the same clock here).
STATE = np.dtype([('seq', '<u8'), ('time', '<f8'), ('q', '<f8', 7), ('dq', '<f8', 7), ('o_t_ee', '<f8', 16),
                  ('gripper_width', '<f8'), ('motion_enabled', '?'), ('stamp', '<f8'), ('playback_id', '<u8'),
                  ('playback_time', '<f8'), ('playback_status', '<u1'), ('errors', 'S256')])


def state_reader(name, parent):
    """The /teleop/state subscriber: each state into the shared memory `name` (STATE); ends with the bridge."""
    shm = SharedMemory(name=name)
    out = np.ndarray((), STATE, buffer=shm.buf)
    rclpy.init()
    node = rclpy.create_node('robot_bridge_state')
    last = [0.0]

    def receive(data):
        now = time.monotonic()
        if now - last[0] < 0.002:                       # 1 kHz topic: 500 per second
            return
        last[0] = now
        m = deserialize_message(data, TeleopState)
        out['seq'] += 1
        out['time'], out['q'], out['dq'], out['o_t_ee'] = now, m.q, m.dq, m.o_t_ee
        out['gripper_width'], out['motion_enabled'] = m.gripper_width, m.motion_enabled
        out['stamp'] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        out['playback_id'], out['playback_time'], out['playback_status'] = m.playback_id, m.playback_time, m.playback_status
        out['errors'] = m.current_errors.encode()[:256]
        out['seq'] += 1
    # best effort, the newest only: a reliable subscriber that falls behind makes the teleop's publisher thread wait for
    # it, and then no one gets a state (gaps of 0.15-0.35 s in the teleop's own stamps, 2026-12-10, without a reflex)
    node.create_subscription(TeleopState, '/teleop/state', receive,
                             QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)

    def orphaned():                                     # (the bridge gone, however: this process goes too)
        while os.getppid() == parent:
            time.sleep(0.5)
        os._exit(0)
    threading.Thread(target=orphaned, daemon=True).start()
    rclpy.spin(node)


class Ros:
    """Color of both cameras, the static camera's aligned depth and intrinsics, and /teleop/state (state_reader)."""

    def __init__(self, static, wrist):
        self.shm = SharedMemory(create=True, size=STATE.itemsize)
        self.shared = np.ndarray((), STATE, buffer=self.shm.buf)
        self.shared['seq'] = 0
        multiprocessing.get_context('spawn').Process(target=state_reader, args=(self.shm.name, os.getpid()), daemon=True).start()
        rclpy.init()
        self.node = rclpy.create_node('robot_bridge')
        self.lock = threading.Lock()
        self.static, self.wrist = static, wrist
        self.color, self.stamp, self.depth, self.K = {}, {}, {}, None
        for cam in (static, wrist):
            self.node.create_subscription(Image, '/cameras/%s/color/image_raw' % cam,
                                          lambda m, c=cam: self._image(c, m), qos_profile_sensor_data)
        self.node.create_subscription(Image, '/cameras/%s/aligned_depth_to_color/image_raw' % static, self._depth,
                                      qos_profile_sensor_data)
        self.node.create_subscription(CameraInfo, '/cameras/%s/color/camera_info' % static, self._info,
                                      qos_profile_sensor_data)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    @staticmethod
    def _stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def _image(self, cam, m):
        if m.encoding not in ('rgb8', 'bgr8'):
            return
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        with self.lock:
            self.color[cam] = img[:, :, ::-1].copy() if m.encoding == 'bgr8' else img.copy()   # RGB
            self.stamp[cam] = self._stamp(m)

    def _depth(self, m):
        if m.encoding not in ('16UC1', 'mono16'):
            return
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, :m.width].copy()
        with self.lock:
            self.depth[self._stamp(m)] = d
            for old in sorted(self.depth)[:-30]:          # the last second: a remote mask comes back ~60 ms later
                del self.depth[old]

    def _info(self, m):
        with self.lock:
            self.K = np.array(m.k, float).reshape(3, 3)

    def robot(self):
        """The newest /teleop/state (dict), or None if none came for STATE_STALE_S."""
        while True:
            seq = int(self.shared['seq'])
            if seq % 2:
                continue
            m = self.shared.copy()[()]
            if int(self.shared['seq']) == seq:
                break
        if seq == 0 or time.monotonic() - float(m['time']) > STATE_STALE_S:
            return None
        return dict(q=m['q'].tolist(), dq=m['dq'].tolist(), o_t_ee=m['o_t_ee'].reshape(4, 4, order='F').tolist(),
                    gripper_width=float(m['gripper_width']), motion_enabled=bool(m['motion_enabled']), stamp=float(m['stamp']),
                    errors=m['errors'].decode(), playback=(int(m['playback_id']), float(m['playback_time']), int(m['playback_status'])))

    def rgb_frame(self, cam):
        """For the tracker: (RGB, depth, K, stamp) of the newest color frame; depth: the aligned frame of that stamp."""
        with self.lock:
            color, stamp = self.color.get(cam), self.stamp.get(cam)
            depth = self.depth.get(stamp) if stamp is not None else None
            if depth is None and self.depth:               # (depth and color are paired by the camera; nearest stamp)
                near = min(self.depth, key=lambda s: abs(s - stamp)) if stamp is not None else None
                depth = self.depth[near] if near is not None and abs(near - stamp) < 0.02 else None
            return color, depth, self.K, stamp

    def depth_at(self, stamp):
        with self.lock:
            if not self.depth:
                return None, self.K
            near = min(self.depth, key=lambda s: abs(s - stamp))
            return (self.depth[near] if abs(near - stamp) < 0.02 else None), self.K


class RemoteTracker:
    """tracker_server.py on another PC, with tools/click_to_move/tracker.py Tracker's interface: the static camera's color
    frames go there as JPEG (the newest one whenever a new one arrives, while an object is selected), masks come back
    with their frame's stamp; the depth of that frame is taken here."""

    def __init__(self, ros, cam, host, port):
        self.ros, self.cam = ros, cam
        self.conn = Client((host, port), authkey=TRACKER_AUTHKEY)
        self.send_lock, self.lock = threading.Lock(), threading.Lock()
        self.ready, self.error = True, None
        self.active, self.result, self.ms, self.fps, self.link_ms = False, None, None, None, None
        self.sent = {}                                   # stamp -> time sent (the link's time)
        threading.Thread(target=self._send_loop, daemon=True).start()
        threading.Thread(target=self._receive_loop, daemon=True).start()

    def _send(self, message):
        with self.send_lock:
            self.conn.send(message)

    def start(self, cam, u, v):
        with self.lock:
            self.active, self.result = True, None
        self._send(('start', float(u), float(v)))

    def clear(self):
        with self.lock:
            self.active, self.result, self.ms, self.fps = False, None, None, None
        self._send(('clear',))

    def latest(self):
        with self.lock:
            return self.result

    def _send_loop(self):
        last = None
        while True:
            color, _, _, stamp = self.ros.rgb_frame(self.cam)
            if not self.active or color is None or stamp == last:
                time.sleep(0.003)
                continue
            last = stamp
            ok, jpg = cv2.imencode('.jpg', color[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            self.sent[stamp] = time.monotonic()
            for old in sorted(self.sent)[:-60]:
                del self.sent[old]
            self._send(('frame', stamp, jpg.tobytes()))

    def _receive_loop(self):
        while True:
            try:
                kind, stamp, packed, shape, ms, fps = self.conn.recv()
            except (EOFError, OSError) as error:
                self.error, self.ready = 'tracker server gone: %r' % error, False
                return
            if kind != 'mask':
                continue
            mask = np.unpackbits(np.frombuffer(packed, np.uint8))[:shape[0] * shape[1]].reshape(shape).astype(bool)
            depth, K = self.ros.depth_at(stamp)
            sent = self.sent.get(stamp)
            with self.lock:
                if not self.active:
                    continue
                self.ms, self.fps = ms, fps
                if sent is not None:
                    self.link_ms = (time.monotonic() - sent) * 1000 - ms   # (the link + the frame's wait for EdgeTAM there)
                self.result = dict(cam=self.cam, mask=mask, depth=depth, K=K, stamp=stamp, time=time.monotonic())


class NoTracker:
    """--tracker none: no obstacle tracking (a policy run without obstacles: EdgeTAM is not loaded)."""
    ready, error, fps, ms, link_ms = True, None, None, None, None

    def start(self, cam, u, v):
        raise RuntimeError('no obstacle tracking in this session (--tracker none)')

    def clear(self):
        pass

    def latest(self):
        return None


class Bridge:
    def __init__(self, args):
        self.args = args
        calib = json.loads(Path(args.calibration).read_text())
        self.T_base_cam = np.array(calib['T_base_cam_' + args.static], float)
        self.T_ee_cam = np.array(calib['T_ee_cam_' + args.wrist], float)
        self.table = json.loads(Path(args.table).read_text()) if Path(args.table).exists() else None
        if self.table is not None:
            self.up = np.asarray(self.table['up'], float) / np.linalg.norm(self.table['up'])
            self.origin = np.asarray(self.table['origin'], float)
        elif 'T_base_tag' in calib:                    # the calibration board's plane (as click_to_move.py Table)
            board = np.array(calib['T_base_tag'])
            self.up, self.origin = -board[:3, 2] * np.sign(-board[2, 2]), board[:3, 3]
        else:
            raise RuntimeError('no table: run curobo_move.sh and identify the table (config/table_plane.json)')
        self.teleop = read_teleop_config(args.teleop_config)
        self.ros = Ros(args.static, args.wrist)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp = ('127.0.0.1', int(self.teleop.get('policy_port', 47820)))
        self.sequence, self.session, self.home_requests = 0, random.getrandbits(32) | 1, 0
        self.path_id, self.command_sequence = self.session << 20, 0     # (paths: new ids per sender session)
        if args.tracker == 'none':
            self.tracker = NoTracker()
        elif args.tracker == 'local':
            from tracker import Tracker
            self.tracker = Tracker(self.ros.rgb_frame)
        else:
            self.tracker = RemoteTracker(self.ros, args.static, args.tracker, args.tracker_port)
        self.lock = threading.Lock()
        self.points, self.points_stamp, self.points_ms = None, None, None
        threading.Thread(target=self._points_loop, daemon=True).start()

    # ------------------------------------------------------------------------------------------- the obstacle
    def _points_loop(self):
        last = None
        while True:
            result = self.tracker.latest()
            if result is None or result['stamp'] == last or result.get('depth') is None or result.get('K') is None:
                if result is None:
                    with self.lock:
                        self.points, self.points_stamp = None, None
                time.sleep(0.003)
                continue
            last = result['stamp']
            began = time.monotonic()
            points = self._lift(result['mask'], result['depth'], result['K'])
            with self.lock:
                self.points, self.points_stamp = points, result['stamp']
                self.points_ms = (time.monotonic() - began) * 1000

    def _lift(self, mask, depth, K):
        """The mask's depth points in the base frame, without the table, in VOXEL_M voxels (at most MAX_POINTS)."""
        if mask.shape != depth.shape:
            return np.zeros((0, 3))
        d = depth.astype(np.float32) / 1000.0
        jump = np.zeros(d.shape, bool)                   # depth discontinuities: object / background edges
        for a, b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                     ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
            j = (np.abs(d[a] - d[b]) > DEPTH_JUMP_M) & (d[a] > 0) & (d[b] > 0)
            jump[a] |= j
            jump[b] |= j
        inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=MASK_EDGE_PX) > 0
        v, u = np.nonzero(inner & (depth > 0) & ~jump)
        z = depth[v, u].astype(float) / 1000.0
        keep = (z > DEPTH_RANGE_M[0]) & (z < DEPTH_RANGE_M[1])
        u, v, z = u[keep], v[keep], z[keep]
        cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
        base = cam @ self.T_base_cam[:3, :3].T + self.T_base_cam[:3, 3]
        base = base[(base - self.origin) @ self.up > TABLE_BAND_M]
        if not len(base):
            return base
        _, first = np.unique(np.floor(base / VOXEL_M).astype(np.int64), axis=0, return_index=True)
        base = base[first]
        if len(base) > MAX_POINTS:
            base = base[np.random.default_rng(0).choice(len(base), MAX_POINTS, replace=False)]
        return base

    def select(self, fx, fy):
        color, _, _, _ = self.ros.rgb_frame(self.args.static)
        if color is None:
            raise RuntimeError('no %s image' % self.args.static)
        h, w = color.shape[:2]
        self.tracker.start(self.args.static, fx * w, fy * h)

    def clear(self):
        self.tracker.clear()
        with self.lock:
            self.points, self.points_stamp = None, None

    def obstacle(self):
        t = self.tracker
        with self.lock:
            points = None if self.points is None else self.points.copy()
            stamp = self.points_stamp
        return dict(points=points, stamp=stamp, tracker_fps=t.fps, tracker_ms=t.ms, link_ms=getattr(t, 'link_ms', None),
                    lift_ms=self.points_ms, error=t.error, tracker=self.args.tracker)

    # ------------------------------------------------------------------------------------------- the robot
    def send(self, action, enabled, gripper=False, joint=False):
        self.sequence += 1
        flags = (1 if enabled else 0) | (2 if gripper else 0) | (4 if joint else 0)
        self.socket.sendto(PACKET.pack(b'FPA1', flags, self.sequence,
                                       (self.session << 32) | (self.home_requests & 0xFFFFFFFF),
                                       *[float(v) for v in action]), self.udp)

    def path(self, points, dt):
        """A timed joint path for the teleop to play (its points dt apart; the first one the arm's joints); returns its
        id (the teleop's playback state in 'state': (id, time along it, status))."""
        points = np.asarray(points, '<f8').reshape(-1, 7)
        self.path_id += 1
        for first in range(0, len(points), PATH_PART):
            part = points[first:first + PATH_PART]
            self.socket.sendto(PATH_HEADER.pack(b'FPT1', len(points), self.path_id, first, len(part), float(dt)) + part.tobytes(),
                               self.udp)
        return self.path_id

    def playback(self, command):
        """pause, resume or abort the path last sent."""
        self.command_sequence += 1
        self.socket.sendto(COMMAND.pack(b'FPP1', PLAYBACK[command], self.path_id, self.command_sequence), self.udp)
        return True

    def hold(self):
        self.send(np.zeros(7), False)

    def home(self):
        """The teleop's saved home pose (vla/baku/deploy.py _home)."""
        home = np.array(numbers(self.teleop['home_joints'])) if 'home_joints' in self.teleop else None
        if home is None:
            raise RuntimeError('no home_joints in %s (tools/save_home_pose.sh)' % self.args.teleop_config)
        robot = self.ros.robot()
        if robot is not None and max(abs(x) for x in robot['dq']) < 0.01 \
                and float(np.max(np.abs(np.array(robot['q']) - home))) < HOME_TOLERANCE_RAD:
            return True                     # (already there and still: no move, no wait)
        for _ in range(3):                  # announce this sender's session first, so the request below counts
            self.hold()
            time.sleep(0.02)
        self.home_requests += 1
        started = time.monotonic()
        while True:
            self.hold()
            robot = self.ros.robot()
            elapsed = time.monotonic() - started
            if robot is None and elapsed > 3.0:
                raise RuntimeError('no /teleop/state: is the teleop running (record.sh --deploy)?')
            if robot is not None and elapsed > 1.0 and max(abs(x) for x in robot['dq']) < 0.01 \
                    and float(np.max(np.abs(np.array(robot['q']) - home))) < HOME_TOLERANCE_RAD:
                return True
            if elapsed > HOME_TIMEOUT_S:
                self.home_requests += 1     # a second request cancels the teleop's home move
                raise RuntimeError('home pose not reached in %.0f s' % HOME_TIMEOUT_S)
            time.sleep(0.05)

    def info(self):
        c = self.teleop
        return dict(T_base_cam=self.T_base_cam.tolist(), T_ee_cam=self.T_ee_cam.tolist(), table=self.table,
                    table_origin=self.origin.tolist(), table_up=self.up.tolist(),
                    position_gain=float(c.get('quest_position_gain', 5.0)), rotation_gain=float(c.get('quest_rotation_gain', 5.0)),
                    max_linear_speed=float(c['max_linear_speed_m_s']), max_angular_speed=float(c['max_angular_speed_rad_s']),
                    workspace=[numbers(c[k]) for k in ('workspace_x_m', 'workspace_y_m', 'workspace_z_m')],
                    home_joints=numbers(c['home_joints']) if 'home_joints' in c else None,
                    policy_timeout_ms=int(c.get('policy_timeout_ms', 300)), tracker=self.args.tracker,
                    ik_posture_weights=numbers(c['ik_posture_weights']) if 'ik_posture_weights' in c else None,
                    cameras=dict(static=self.args.static, wrist=self.args.wrist))

    def images(self, size):
        out = {}
        for key, cam in (('table_cam', self.args.static), ('wrist_cam', self.args.wrist)):
            with self.ros.lock:
                color, stamp = self.ros.color.get(cam), self.ros.stamp.get(cam)
            if color is None:
                return None
            out[key] = cv2.resize(color, (size, size), interpolation=cv2.INTER_AREA)
            out[key + '_stamp'] = stamp
        return out

    def frames(self):
        with self.ros.lock:
            out = {cam: self.ros.color.get(cam) for cam in (self.args.static, self.args.wrist)}
            stamp = min((self.ros.stamp.get(cam) or 0.) for cam in out)
        return None if any(v is None for v in out.values()) else dict(frames=out, stamp=stamp)

    def handle(self, request):
        kind = request[0]
        if kind == 'frames':
            return self.frames()
        if kind == 'state':
            return self.ros.robot()
        if kind == 'send':
            self.send(*request[1:])
            return True
        if kind == 'path':
            return self.path(*request[1:])
        if kind == 'playback':
            return self.playback(request[1])
        if kind == 'images':
            return self.images(int(request[1]))
        if kind == 'obstacle':
            return self.obstacle()
        if kind == 'info':
            return self.info()
        if kind == 'home':
            return self.home()
        raise ValueError('unknown request %r' % (kind,))

    def serve(self):
        listener = Listener(('127.0.0.1', self.args.port), authkey=AUTHKEY)
        print('bridge serving on 127.0.0.1:%d' % self.args.port, flush=True)
        while True:
            try:
                conn = listener.accept()
            except (OSError, EOFError, AuthenticationError) as error:      # (a probe, a wrong key: the bridge goes on)
                print('connection refused: %r' % error, flush=True)
                continue
            print('client connected', flush=True)
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()   # (each connection its own thread:
                                                                                        # e.g. a camera stream beside the
                                                                                        # commands, neither waiting)

    def _client(self, conn):
        commands = False
        while True:
            try:
                request = conn.recv()
            except (EOFError, OSError):
                break
            commands |= request[0] == 'send'
            try:
                conn.send(('ok', self.handle(request)))
            except Exception as error:          # the client gets the error; the bridge goes on
                try:
                    conn.send(('error', repr(error)))
                except (EOFError, OSError):
                    break
        if commands:
            self.hold()                         # the commanding client is gone: the arm holds (the teleop then pauses)
            print('client disconnected', flush=True)

    # ------------------------------------------------------------------------------------------- the page
    def view(self):
        color, _, _, _ = self.ros.rgb_frame(self.args.static)
        if color is None:
            return None
        img = color[:, :, ::-1].copy()
        result = self.tracker.latest()
        if result is not None and result['mask'].shape == img.shape[:2]:
            img[result['mask']] = (0.5 * img[result['mask']] + [0, 0, 127]).astype(np.uint8)
        return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def wrist_view(self):
        with self.ros.lock:
            color = self.ros.color.get(self.args.wrist)
        return None if color is None else cv2.imencode('.jpg', color[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    def camera(self):
        """The static camera for drawing in its view: intrinsics (None until camera_info arrives), its pose in the base
        frame, the image size."""
        color, _, K, _ = self.ros.rgb_frame(self.args.static)
        c = self.teleop
        return dict(K=None if K is None else K.tolist(), T_base_cam=self.T_base_cam.tolist(), T_ee_cam=self.T_ee_cam.tolist(),
                    size=None if color is None else [color.shape[1], color.shape[0]], table=self.table,
                    workspace=[numbers(c[k]) for k in ('workspace_x_m', 'workspace_y_m', 'workspace_z_m')])

    def robot_state(self):
        r = self.ros.robot()
        return {} if r is None else dict(q=r['q'], gripper_width=r['gripper_width'], o_t_ee=r['o_t_ee'])

    def obstacle_points(self):
        o = self.obstacle()
        return dict(points=None if o['points'] is None else o['points'].tolist(), stamp=o['stamp'])

    def table_point(self, fx, fy):
        """The base-frame point under a click on the static view (the median depth around it, as curobo_move.py)."""
        color, depth, K, _ = self.ros.rgb_frame(self.args.static)
        if depth is None or K is None:
            raise RuntimeError('no depth from %s' % self.args.static)
        h, w = depth.shape
        u, v = int(round(fx * w)), int(round(fy * h))
        patch = depth[max(v - 3, 0):v + 4, max(u - 3, 0):u + 4].astype(float)
        patch = patch[patch > 0]
        if not len(patch):
            raise RuntimeError('no depth at that pixel: click on the table surface')
        z = float(np.median(patch)) / 1000.0
        p = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        return (self.T_base_cam[:3, :3] @ p + self.T_base_cam[:3, 3]).tolist()

    def table_save(self, points):
        """A least-squares plane through the clicked corners (>= 3) as config/table_plane.json (the format of
        tools/click_to_move/curobo_move.py), used from now on here (the obstacle's table cut) and by the environment."""
        pts = np.asarray(points, float)
        if pts.ndim != 2 or len(pts) < 3:
            raise ValueError('at least 3 table points')
        centre = pts.mean(0)
        normal = np.linalg.svd(pts - centre, full_matrices=False)[2][2]
        normal = normal if normal[2] > 0 else -normal
        residual = float(np.max(np.abs((pts - centre) @ normal))) * 1000
        table = dict(origin=centre.tolist(), up=normal.tolist(), clicked=pts.tolist(), max_residual_mm=round(residual, 1),
                     saved=time.strftime('%Y-%m-%d %H:%M:%S'))
        Path(self.args.table).write_text(json.dumps(table, indent=1))
        self.table, self.origin, self.up = table, centre, normal
        return table

    def status(self):
        o = self.obstacle()
        robot = self.ros.robot()
        f = lambda x, n=0: None if x is None else round(x, n)      # noqa: E731
        with self.ros.lock:
            stamps = {k: self.ros.stamp.get(cam) for k, cam in (('static', self.args.static), ('wrist', self.args.wrist))}
        cams = {k + '_age_ms': None if v is None else round((time.time() - v) * 1000) for k, v in stamps.items()}
        return dict(robot=robot is not None, robot_errors=None if robot is None else robot.get('errors'),
                    points=None if o['points'] is None else len(o['points']), **cams,
                    age_ms=None if o['stamp'] is None else f((time.time() - o['stamp']) * 1000),
                    tracker=o['tracker'], tracker_fps=f(o['tracker_fps'], 1), tracker_ms=f(o['tracker_ms']),
                    link_and_wait_ms=f(o['link_ms'], 1), error=o['error'] or (None if self.tracker.ready else 'EdgeTAM loading'))


PAGE = '''<!doctype html><html><head><meta charset="utf-8"><title>Robot bridge</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font-family:sans-serif;margin:16px;background:#fff;color:#222}img{max-width:100%;cursor:crosshair;border:1px solid #ccc}
button{font-size:15px;padding:6px 14px;margin:6px 6px 6px 0}#s{font-family:monospace;white-space:pre}</style></head><body>
<h3>Obstacle: click it in the static camera</h3>
<img id="v" src="/view.jpg"><br><button onclick="post('/api/clear',{})">Clear obstacle</button>
<div id="s"></div>
<script>
function post(u,b){return fetch(u,{method:'POST',body:JSON.stringify(b)}).then(r=>r.json()).then(j=>{if(j.error)alert(j.error)})}
const v=document.getElementById('v');
v.onclick=e=>{const r=v.getBoundingClientRect();post('/api/select',{fx:(e.clientX-r.left)/r.width,fy:(e.clientY-r.top)/r.height})};
setInterval(()=>{v.src='/view.jpg?'+Date.now()},150);
setInterval(()=>fetch('/api/status').then(r=>r.json()).then(j=>{document.getElementById('s').textContent=JSON.stringify(j,null,1)}),500);
</script></body></html>'''


def serve_page(bridge, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, data, code=200):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith('/view.jpg') or self.path.startswith('/wrist.jpg'):
                jpg = bridge.view() if self.path.startswith('/view.jpg') else bridge.wrist_view()
                if jpg is None:
                    return self._json({'error': 'no image'}, 503)
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            elif self.path.startswith('/api/status'):
                self._json(bridge.status())
            elif self.path.startswith('/api/camera'):
                self._json(bridge.camera())
            elif self.path.startswith('/api/robot'):
                self._json(bridge.robot_state())
            elif self.path.startswith('/api/obstacle'):
                self._json(bridge.obstacle_points())
            else:
                body = PAGE.encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                out = {'ok': True}
                if self.path == '/api/select':
                    bridge.select(float(body['fx']), float(body['fy']))
                elif self.path == '/api/clear':
                    bridge.clear()
                elif self.path == '/api/table_point':
                    out = {'point': bridge.table_point(float(body['fx']), float(body['fy']))}
                elif self.path == '/api/table_save':
                    out = {'table': bridge.table_save(body['points'])}
                self._json(out)
            except Exception as error:
                self._json({'error': str(error)}, 400)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print('obstacle page: http://localhost:%d' % port, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=47930, help='the local socket for csafe/real_env.py')
    p.add_argument('--web-port', type=int, default=8790)
    p.add_argument('--tracker', default='local', help="'local' (EdgeTAM on this PC), 'none' (no tracking) or the tracking "
                                                     "PC's address")
    p.add_argument('--tracker-port', type=int, default=47912)
    p.add_argument('--static', default='cam_2')
    p.add_argument('--wrist', default='cam_1')
    p.add_argument('--calibration', default=str(ROOT / 'config' / 'camera_calibration.json'))
    p.add_argument('--table', default=str(ROOT / 'config' / 'table_plane.json'))
    p.add_argument('--teleop-config', default=str(ROOT / 'config' / 'teleop.conf'))
    args = p.parse_args()
    bridge = Bridge(args)
    serve_page(bridge, args.web_port)

    def quit_(*_):  # after rclpy.init, which otherwise takes SIGINT/SIGTERM
        bridge.hold()
        raise SystemExit(0)
    signal.signal(signal.SIGINT, quit_)
    signal.signal(signal.SIGTERM, quit_)
    bridge.serve()


if __name__ == '__main__':
    main()
