#!/usr/bin/env python3
"""Policy server: runs a Franka BAKU snapshot on the robot, controlled from the
recorder web page (Policy panel) or its HTTP API.

    camera topics -> BAKU -> UDP -> gamepad_teleop --input policy (src/policy_input.h)

Started by ./record.sh --deploy (cameras, recorder, teleop and this server).
The teleop executes each action as it executed the demonstrations: target =
pose + action, tracked with the Quest's gains, speed caps, IK and workspace fence.

Modes (state machine, one at a time):
    load      load a checkpoint from vla/baku/runs/*/snapshot/*.pt
    home      ask the teleop for the saved home pose; "arrived" from /teleop/state
    preview   run the policy on the live cameras and show its actions; NOTHING is
              sent to the robot
    run       an episode: actions are sent (enabled) at the dataset rate until
              Stop or max steps, then it waits for a label
    label     success / failure / intervention / discard for the last episode (optional,
              can be changed; the episode is saved when it ends)

--no-motion refuses home and run (preview only).

HTTP API (127.0.0.1:<port>, JSON):
    GET  /api/policy/status
    POST /api/policy/load    {"checkpoint": path}
    POST /api/policy/home
    POST /api/policy/preview {"on": true|false}
    POST /api/policy/start   {"home_first": bool, "record": bool}
    POST /api/policy/stop
    POST /api/policy/label   {"outcome": "success"|"failure"|"intervention"|"discard"}
    POST /api/policy/task    {"index": n}
    POST /api/policy/gripper {"open": bool}   idle: opens/closes the gripper; during an episode: forces the gripper
                                              for GRIP_OVERRIDE_S, then the policy has it again (a perturbation)
    POST /api/policy/nudge                    during an episode: a small push in a random horizontal direction
                                              (NUDGE_STEPS steps of NUDGE_M added to the policy's move; a perturbation)
    POST /api/policy/steer {"direction": "+x"|"-x"|"+y"|"-y"|"+z"|"-z", "on": bool}
                                              during an episode: while on (re-sent by the page at least every
                                              STEER_TIMEOUT_S), the arm moves STEER_M per step that way (base frame)
                                              in place of the policy's position move (a perturbation)

Per rollout: <out>/<id>/rollout.npz + rollout.json (actions sent and raw, the
policy's input images, VQ-BeT entropies/probabilities, full code distributions,
picked codes, predicted action chunk, action-token feature, timing), with
"record" the recorder episode (cameras + robot bag), moved into <out>/<id>/recording
once it is written. The label is written into rollout.json; vla/baku/upload_rollouts.sh converts the labelled runs into the
Failure_Detection format and uploads them to the HPC.
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import struct
import sys
import threading
import time
import traceback
import urllib.request
from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# BAKU with the Franka add-ons: the vla/BAKU submodule (branch franka-teleop of alisharey/BAKU)
sys.path.insert(0, str(HERE.parent / 'BAKU' / 'baku'))

PACKET = struct.Struct('<4sIQQ7d')  # src/policy_input.h
HOME_TOLERANCE_RAD = 0.01
HOME_TIMEOUT_S = 40.0
GRIP_OVERRIDE_S = 2.0      # a gripper press during an episode holds that gripper state this long (it fully opens/closes)
NUDGE_M, NUDGE_STEPS = 0.01, 5   # a nudge: 1 cm per 100 ms step for 0.5 s (5 cm) in a random horizontal direction
STEER_M, STEER_TIMEOUT_S = 0.015, 0.5   # steering: 1.5 cm per 100 ms step (15 cm/s); ends without a refresh this long
STEER_DIRECTIONS = {'+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0), '-y': (0, -1, 0), '+z': (0, 0, 1), '-z': (0, 0, -1)}
PERTURB_GRIP_OPEN, PERTURB_GRIP_CLOSE, PERTURB_NUDGE, PERTURB_STEER = 1, 2, 4, 8   # bits of the per-step 'perturbation'

STATE_SAMPLE_S = 0.01      # /teleop/state (1 kHz) decoded at most every 10 ms (status)


def read_home_joints(config_path):
    for line in Path(config_path).read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if line.startswith('home_joints') and '=' in line:
            return np.array([float(v) for v in line.split('=', 1)[1].split(',')])
    return None


class RosIO:
    """Latest color frames per camera and samples of /teleop/state."""

    def __init__(self, cameras):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from franka_teleop.msg import TeleopState

        self._deserialize = __import__('rclpy.serialization', fromlist=['deserialize_message']).deserialize_message
        self._state_type = TeleopState
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C / SIGTERM handled in main()
        self.node = Node('baku_policy_server')
        self.lock = threading.Lock()
        self.cameras = list(cameras)
        self.frames = {}  # camera -> deque of (receive time, RGB, stamp_ns), newest last
        self.state = None
        self.state_time = None
        self._last_decode = 0.0
        for camera in cameras:
            self.node.create_subscription(Image, '/cameras/%s/color/image_raw' % camera,
                                          lambda msg, c=camera: self._on_image(c, msg), qos_profile_sensor_data)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=100, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(TeleopState, '/teleop/state', self._on_state, qos, raw=True)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    @staticmethod
    def _stamp_ns(msg):
        return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

    def _on_image(self, camera, msg):
        if msg.encoding not in ('rgb8', 'bgr8'):
            return
        image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        image = image.reshape(msg.height, msg.width, 3)
        if msg.encoding == 'bgr8':
            image = image[:, :, ::-1]
        with self.lock:
            self.frames.setdefault(camera, deque(maxlen=6)).append(
                (time.monotonic(), np.ascontiguousarray(image), self._stamp_ns(msg)))

    def _on_state(self, data):
        now = time.monotonic()
        if now - self._last_decode < STATE_SAMPLE_S:  # 1 kHz topic: decode ~100 per second
            return
        self._last_decode = now
        state = self._deserialize(data, self._state_type)
        sample = {'q': np.array(state.q), 'ee_xyz': [float(v) for v in state.o_t_ee[12:15]],
                  'motion_enabled': bool(state.motion_enabled), 'deadman': bool(state.deadman),
                  'gripper_width': float(state.gripper_width), 'robot_mode': int(state.robot_mode),
                  'dq_max': float(np.max(np.abs(state.dq)))}
        with self.lock:
            self.state, self.state_time = sample, now

    def latest_frames(self):
        """camera -> (receive time, RGB, stamp_ns) of its newest frame."""
        with self.lock:
            return {c: q[-1] for c, q in self.frames.items() if q}

    def robot(self):
        with self.lock:
            if self.state is None or time.monotonic() - self.state_time > 1.0:
                return None
            return dict(self.state)


class Link:
    """UDP to gamepad_teleop --input policy."""

    def __init__(self, port):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.address = ('127.0.0.1', port)
        self.sequence = 0
        # The teleop takes a new session as a restart (sync, no home move) and each count
        # increment within a session as one home request (src/gamepad_teleop.cpp).
        self.session = random.getrandbits(32) | 1
        self.home_requests = 0

    def send(self, action, enabled, gripper=False):
        """gripper: also apply action[6] while not enabled (src/policy_input.h flags bit 1)."""
        self.sequence += 1
        self.socket.sendto(PACKET.pack(b'FPA1', (1 if enabled else 0) | (2 if gripper else 0), self.sequence,
                                       (self.session << 32) | (self.home_requests & 0xFFFFFFFF),
                                       *[float(v) for v in action]), self.address)

    def hold(self):
        self.send(np.zeros(7), False)


class Recorder:
    """The recording web UI's API (franka_teleop_recorder/web.py)."""

    def __init__(self, url):
        self.url = url.rstrip('/') if url else None

    def _post(self, path, body):
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.loads(response.read())

    def start(self, task, name):
        self._post('/api/settings', {'task': task, 'next_name': name})
        reply = self._post('/api/record', {'action': 'start'})
        if not reply.get('ok'):
            raise RuntimeError('recorder: %s' % reply.get('error'))
        return reply['id']

    def stop(self):
        return self._post('/api/record', {'action': 'stop'}).get('id')


def checkpoint_step(path):
    """The training step of a snapshot named <step>.pt or <name>_<steps>k.pt (e.g. 40000.pt, unstack_80demos_12.4k.pt)."""
    stem = Path(path).stem
    if stem.isdigit():
        return int(stem)
    match = re.search(r'(\d+(?:\.\d+)?)k$', stem)
    return int(float(match.group(1)) * 1000) if match else 0


OPENVLA = 'openvla_oft'   # the checkpoint entry of the OpenVLA-OFT server (vla/openvla): loaded by connecting to it


def checkpoint_label(path):
    path = Path(path)
    step = path.stem
    if not step.isdigit():   # a named snapshot (microwave_40k.pt): its name
        return step, step
    label = '%sk' % (int(step) // 1000) if int(step) % 1000 == 0 else step
    return '%s / %s' % (path.parents[1].name, label), label


class Server:
    def __init__(self, args):
        self.args = args
        self.lock = threading.RLock()
        self.state = 'idle'  # idle loading homing preview running label
        self.message = 'Load a checkpoint.'
        self.error = None
        self.policy = None
        self.loaded = None
        self.step = 0
        self.last = {}
        self.log = None
        self.record_episode = None
        self.last_run = None  # the last episode: saved at once; its label can be set or changed later
        self.stop_requested = False
        self.want_record = False
        self.grip_override = None   # (gripper 1 open / 0 closed, until monotonic time) while a gripper press holds
        self.nudging = None           # (unit direction (3,), steps left) while a nudge runs
        self.steering = None          # (direction name, until monotonic time) while a steer button is held
        self.perturbations = []     # this episode's presses: {'step', 't', 'kind'}
        self.home_joints = read_home_joints(args.teleop_config)
        self.link = Link(args.port)
        self.recorder = Recorder(args.record)
        self.ros = RosIO(['cam_1', 'cam_2'])
        self.worker = None

    # ------------------------------------------------------------ helpers
    def checkpoints(self):
        found = sorted(Path(self.args.runs).glob('*/snapshot/*.pt'),
                       key=lambda p: (p.parents[1].name, checkpoint_step(p)))
        return [{'path': str(p), 'label': checkpoint_label(p)[0]} for p in found] + [
            {'path': OPENVLA, 'label': 'OpenVLA-OFT on the cluster (%s; vla/openvla/hpc.sh start)' % self.args.oft}]

    def robot_status(self):
        robot = self.ros.robot()
        if robot is None:
            return {'connected': False}
        out = {'connected': True, 'ee_xyz': [round(v, 4) for v in robot['ee_xyz']],
               'motion_enabled': robot['motion_enabled'], 'gripper_width': round(robot['gripper_width'], 4),
               'moving': robot['dq_max'] > 0.01}
        if self.home_joints is not None:
            error = float(np.max(np.abs(robot['q'] - self.home_joints)))
            out.update(home_error_rad=round(error, 4), at_home=error < HOME_TOLERANCE_RAD)
        return out

    def camera_ages(self):
        now = time.monotonic()
        frames = self.ros.latest_frames()
        return {c: round(now - frames[c][0], 2) if c in frames else None for c in ('cam_1', 'cam_2')}

    def fresh_frames(self):
        """{policy key: RGB frame}, or (None, what is missing) when a camera is older than --camera-timeout-s."""
        frames = self.ros.latest_frames()
        now = time.monotonic()
        out = {}
        for key, camera in self.policy.cameras.items():
            if camera not in frames or now - frames[camera][0] > self.args.camera_timeout_s:
                return None, 'camera %s' % camera
            out[key] = frames[camera][1]
        return out, None

    def status(self):
        with self.lock:
            last = {}
            if self.last:
                action = self.last.get('action')
                last = {'action': None if action is None else [round(float(v), 4) for v in action],
                        'entropy': self.last.get('entropy_avg'), 'codes': self.last.get('codes'),
                        'chunk_xyz_mm': self.last.get('chunk_xyz_mm'), 'compute_ms': self.last.get('compute_ms')}
            return {
                'ok': True, 'state': self.state, 'message': self.message, 'error': self.error,
                'no_motion': self.args.no_motion, 'checkpoints': self.checkpoints(),
                'loaded': self.loaded, 'tasks': self.policy.info['task_texts'] if self.policy else [],
                'task_index': self.policy.task_index if self.policy else None,
                'step': self.step, 'max_steps': self.args.max_steps,
                'rate_hz': round(self.policy.rate_hz, 2) if self.policy else None,
                'last': last, 'cameras': self.camera_ages(), 'robot': self.robot_status(),
                'home_saved': self.home_joints is not None, 'gpu_free_mb': gpu_free_mb(),
                'last_run': None if self.last_run is None else {
                    k: self.last_run[k] for k in ('id', 'steps', 'outcome', 'reason', 'record_episode')},
                'recorder': bool(self.recorder.url),
            }

    def _set(self, state, message, error=None):
        with self.lock:
            self.state, self.message, self.error = state, message, error
        print('[%s] %s%s' % (state, message, ('  ERROR: ' + error) if error else ''), flush=True)

    def _require(self, *states):
        if self.state not in states:
            raise RuntimeError('busy: %s (%s)' % (self.state, self.message))

    def _start_worker(self, target, *args):
        def run():
            try:
                target(*args)
            except Exception as error:  # report on the page, keep the server up
                traceback.print_exc()
                if self.state in ('running', 'homing'):  # preview and loading never send anything
                    self.link.hold()
                if self.state == 'running' and self.record_episode:
                    try:
                        self.recorder.stop()
                    except OSError:
                        pass
                self._set('idle', 'Stopped after an error.', str(error))
        self.stop_requested = False
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------ commands
    def load(self, checkpoint):
        with self.lock:
            self._require('idle')
            if checkpoint not in [c['path'] for c in self.checkpoints()]:
                raise RuntimeError('unknown checkpoint %s' % checkpoint)
            self._set('loading', 'Loading %s ...' % checkpoint_label(checkpoint)[0])
        self._start_worker(self._load, checkpoint)

    def _load(self, checkpoint):
        if checkpoint == OPENVLA:
            return self._load_openvla()
        import torch
        from franka.policy import FrankaPolicy
        self.policy = None
        self.loaded = None
        torch.cuda.empty_cache()
        policy = FrankaPolicy(checkpoint, device=self.args.device, max_steps=self.args.max_steps)
        policy.act({k: np.zeros((480, 640, 3), np.uint8) for k in policy.pixel_keys})  # warm up CUDA kernels
        policy.reset()
        self.policy = policy
        name, short = checkpoint_label(checkpoint)
        self.loaded = {'path': checkpoint, 'label': name, 'short': short, 'task': policy.task_text}
        self._set('idle', 'Loaded %s.' % name)

    def _load_openvla(self):
        sys.path.insert(0, str(HERE.parent / 'openvla'))
        from policy import OpenVLAOFTPolicy
        self.policy = None
        self.loaded = None
        host, port = self.args.oft.rsplit(':', 1)
        policy = OpenVLAOFTPolicy(host, int(port), Path(self.args.oft_token).read_text().strip(),
                                  self.args.oft_rate_hz, self.args.max_steps, self.args.oft_execute)
        policy.act(policy.preprocess({k: np.zeros((480, 640, 3), np.uint8) for k in policy.pixel_keys}),
                   preprocessed=True)  # warm-up
        policy.reset()
        self.policy = policy
        step = Path(policy.model).name                       # step_030000
        short = 'oft_%dk' % (int(step.split('_')[-1]) // 1000) if step.split('_')[-1].isdigit() else 'oft'
        self.loaded = {'path': OPENVLA, 'label': 'OpenVLA-OFT %s, %d of 8 per query' % (step, policy.execute),
                       'short': short, 'task': policy.task_text, 'execute': policy.execute,
                       'model': policy.model}
        self._set('idle', 'Loaded OpenVLA-OFT %s (cluster, %s): %d of each 8-action chunk run before the next query.' % (
            step, self.args.oft, policy.execute))

    def set_task(self, index):
        with self.lock:
            self._require('idle')
            self.policy.set_task(int(index))
            self.loaded['task'] = self.policy.task_text

    def home(self):
        with self.lock:
            if self.args.no_motion:
                raise RuntimeError('--no-motion: home is disabled')
            self._require('idle')
            if self.home_joints is None:
                raise RuntimeError('no home_joints in %s (tools/save_home_pose.sh)' % self.args.teleop_config)
            self._set('homing', 'Moving to the home pose ...')
        self._start_worker(self._home_then, None)

    def gripper(self, open_):
        """Opens or closes the gripper while no episode runs (the arm holds still); during an episode it forces the
        gripper for GRIP_OVERRIDE_S over the policy's (logged as a perturbation)."""
        with self.lock:
            if self.args.no_motion:
                raise RuntimeError('--no-motion: the gripper is disabled')
            if self.state == 'running':
                self.grip_override = (1.0 if open_ else 0.0, time.monotonic() + GRIP_OVERRIDE_S)
                self._perturbed('gripper_open' if open_ else 'gripper_close')
                return
            self._require('idle')
            action = np.zeros(7)
            action[6] = 1.0 if open_ else 0.0
            for _ in range(3):
                self.link.send(action, False, gripper=True)
                time.sleep(0.02)
            self.message = 'Gripper %s.' % ('opening' if open_ else 'closing')

    def nudge(self):
        """A small push during an episode: NUDGE_STEPS steps of NUDGE_M added to the policy's move, one random
        horizontal direction (logged as a perturbation)."""
        with self.lock:
            self._require('running')
            angle = random.uniform(0, 2 * math.pi)
            self.nudging = (np.array([math.cos(angle), math.sin(angle), 0.0]), NUDGE_STEPS)
            self._perturbed('nudge')

    def steer(self, direction, on):
        """While on (the page re-sends it while the button is held): the arm moves that way in place of the policy's
        position move; it ends with on=false or STEER_TIMEOUT_S without a refresh (logged as a perturbation)."""
        with self.lock:
            if not on:
                self.steering = None
                return
            self._require('running')
            if direction not in STEER_DIRECTIONS:
                raise ValueError('direction must be one of %s' % ', '.join(STEER_DIRECTIONS))
            if self.steering is None or self.steering[0] != direction:
                self._perturbed('steer_' + direction)
            self.steering = (direction, time.monotonic() + STEER_TIMEOUT_S)

    def _perturbed(self, kind):
        start = getattr(self, 'episode_start', None)
        self.perturbations.append({'step': int(self.step), 'kind': kind,
                                   't': None if start is None else round(time.monotonic() - start, 2)})
        self.message = 'Perturbation: %s at step %d.' % (kind.replace('_', ' '), self.step)

    def _home(self):
        for _ in range(3):  # announce this sender's session first, so the request below counts
            self.link.hold()
            time.sleep(0.02)
        self.link.home_requests += 1
        started = time.monotonic()
        while True:
            self.link.hold()  # carries the home request; keeps the arm otherwise still
            robot = self.ros.robot()
            elapsed = time.monotonic() - started
            if robot is None:
                if elapsed > 3.0:
                    raise RuntimeError('no /teleop/state: is the teleop running (record.sh --deploy)?')
            elif elapsed > 1.0 and robot['dq_max'] < 0.01 and self.robot_status().get('at_home'):
                return
            if self.stop_requested:
                self.link.home_requests += 1  # a second request cancels the teleop's home move
                for _ in range(3):
                    self.link.hold()
                raise RuntimeError('home move stopped')
            if elapsed > HOME_TIMEOUT_S:
                raise RuntimeError('home pose not reached in %.0f s' % HOME_TIMEOUT_S)
            time.sleep(0.05)

    def _home_then(self, then):
        self._home()
        if then is None:
            self._set('idle', 'At the home pose.')
        else:
            then()

    def preview(self, on):
        with self.lock:
            if on:
                self._require('idle')
                if self.policy is None:
                    raise RuntimeError('load a checkpoint first')
                self._set('preview', 'Preview: the policy runs on the live cameras; nothing is sent to the robot.')
                self._start_worker(self._loop, False)
            elif self.state == 'preview':
                self.stop_requested = True

    def start(self, home_first, record):
        with self.lock:
            if self.args.no_motion:
                raise RuntimeError('--no-motion: running episodes is disabled (use preview)')
            self._require('idle')
            if self.policy is None:
                raise RuntimeError('load a checkpoint first')
            frames, missing = self.fresh_frames()
            if frames is None:
                raise RuntimeError('no recent %s' % missing)
            if self.ros.robot() is None:
                raise RuntimeError('no /teleop/state: is the teleop running (record.sh --deploy)?')
            self.want_record = bool(record and self.recorder.url)
            if home_first:
                self._set('homing', 'Moving to the home pose, then starting ...')
                self._start_worker(self._home_then, lambda: self._loop(True))
            else:
                self._set('running', 'Starting ...')
                self._start_worker(self._loop, True)

    def stop(self):
        with self.lock:
            self.stop_requested = True

    def _loop(self, execute):
        policy = self.policy
        policy.reset()
        self.step = 0
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log = {'id': '%s_%s_task%d' % (stamp, self.loaded['short'], policy.task_index), 'checkpoint': self.loaded,
               't': [], 'action': [], 'raw_action': [], 'entropy_avg': [], 'token_entropy': [], 'token_prob': [],
               'code_probs': [], 'codes': [], 'action_chunk': [], 'feature': [], 'images': [], 'compute_ms': [],
               'camera_age_s': [], 'perturbation': [], 'executed': execute}
        with self.lock:
            self.grip_override, self.nudging, self.steering, self.perturbations = None, None, None, []
        self.record_episode = None
        if execute:
            if self.want_record:
                self.record_episode = self.recorder.start(policy.task_text, 'policy_%s_%s' % (
                    self.loaded['short'], stamp))
            self._set('running', 'Running %s (Stop to end) ...' % self.loaded['label'])
        period = 1.0 / policy.rate_hz
        remote = getattr(policy, 'remote', False)   # OpenVLA-OFT: the server keeps the per-step hidden states
        if execute and remote:
            policy.begin(log['id'])
        start = time.monotonic()
        self.episode_start = start
        next_tick = start
        late = 0
        reason = 'stopped'
        stale_since = None
        message = self.message
        while not self.stop_requested:
            if execute and self.ros.robot() is None:
                reason = 'no robot state (teleop stopped?)'
                break
            began = time.monotonic()
            frames, missing = self.fresh_frames()
            if frames is None:  # hold still; give up if the camera stays stale
                if execute:
                    self.link.hold()
                stale_since = stale_since or time.monotonic()
                if time.monotonic() - stale_since > 1.0:
                    if execute:
                        reason = '%s stopped' % missing
                        break
                    with self.lock:
                        self.message = 'Preview waiting: no recent %s.' % missing
                time.sleep(0.02)
                next_tick = time.monotonic()
                continue
            if stale_since is not None:
                stale_since = None
                with self.lock:
                    self.message = message
            policy_input = policy.preprocess(frames)  # the 128x128 images, also logged
            raw = policy.act(policy_input, preprocessed=True)
            compute_ms = (time.monotonic() - began) * 1000
            action = raw.copy()
            norm = np.linalg.norm(action[:3])
            if norm > self.args.max_position_m:
                action[:3] *= self.args.max_position_m / norm
            action[3:6] = np.clip(action[3:6], -self.args.max_rotation_rad, self.args.max_rotation_rad)
            perturbation = 0
            with self.lock:  # the operator's perturbations (the panel's gripper, Nudge and steer buttons)
                if self.grip_override is not None:
                    if time.monotonic() < self.grip_override[1]:
                        action[6] = self.grip_override[0]
                        perturbation |= PERTURB_GRIP_OPEN if self.grip_override[0] else PERTURB_GRIP_CLOSE
                    else:
                        self.grip_override = None
                if self.nudging is not None:
                    action[:3] += NUDGE_M * self.nudging[0]
                    perturbation |= PERTURB_NUDGE
                    self.nudging = (self.nudging[0], self.nudging[1] - 1) if self.nudging[1] > 1 else None
                if self.steering is not None:
                    if time.monotonic() < self.steering[1]:
                        action[:3] = STEER_M * np.array(STEER_DIRECTIONS[self.steering[0]], float)
                        perturbation |= PERTURB_STEER
                    else:
                        self.steering = None
                if perturbation & (PERTURB_NUDGE | PERTURB_STEER):
                    norm = np.linalg.norm(action[:3])
                    if norm > self.args.max_position_m:
                        action[:3] *= self.args.max_position_m / norm
            if execute:
                self.link.send(action, True)
            entropy, prob = policy.token_columns()
            last = policy.last
            chunk = last.get('action_chunk')
            with self.lock:
                self.step = policy.step_index
                self.last = {'action': action, 'entropy_avg': last.get('entropy_avg'),
                             'codes': None if last.get('codes') is None else [int(c) for c in last['codes']],
                             'chunk_xyz_mm': None if chunk is None else
                             [round(float(v), 1) for v in 1000 * chunk[:, :3].sum(axis=0)],
                             'compute_ms': round(compute_ms, 1)}
            ages = self.camera_ages()
            log['t'].append(began - start)
            log['action'].append(action)
            log['raw_action'].append(raw)
            log['entropy_avg'].append(last.get('entropy_avg', math.nan))
            log['token_entropy'].append(entropy)
            log['token_prob'].append(prob)
            log['code_probs'].append(last.get('code_probs', np.full((2, 16), np.nan)))
            log['codes'].append(last.get('codes', np.full(2, -1)))
            log['action_chunk'].append(chunk if chunk is not None else np.full((policy.info['num_queries'], 7), np.nan))
            if not remote:
                log['feature'].append(last.get('feature', np.full(256, np.nan, np.float32)))
            log['images'].append(np.stack([policy_input[k] for k in policy.pixel_keys]))
            log['compute_ms'].append(compute_ms)
            log['perturbation'].append(perturbation)
            for key, value in last.get('extra', {}).items():   # (OpenVLA-OFT: the step's query and chunk row)
                log.setdefault(key, []).append(value)
            log['camera_age_s'].append([ages[c] if ages[c] is not None else math.nan for c in ('cam_1', 'cam_2')])
            if policy.step_index >= self.args.max_steps:
                if not execute:
                    policy.reset()  # preview keeps going
                    continue
                reason = 'max steps (%d)' % self.args.max_steps
                break
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                late += 1
                next_tick = time.monotonic()
        log['late_ticks'] = late
        if not execute:
            self._set('idle', 'Preview stopped (%d steps, nothing sent).' % len(log['action']))
            return
        self.link.hold()
        end_error = None
        if remote:  # the server writes the episode's hidden states on the cluster (an error is shown; the run is saved)
            try:
                log['policy_log'] = policy.end(log['id'])
            except Exception as error:
                log['policy_log'] = None
                end_error = 'OpenVLA-OFT server: the hidden states of %s were not written: %s' % (log['id'], error)
        if self.record_episode:
            try:
                self.recorder.stop()
            except OSError as error:
                print('recorder stop failed: %s' % error, flush=True)
        run = self.save(log, reason)
        with self.lock:
            self.last_run = run
        if run['record_episode']:
            threading.Thread(target=self._collect_recording, args=(run,), daemon=True).start()
        self._set('idle', 'Episode ended (%s) after %d steps; saved %s. Label it below (needed for the failure-detection data).' % (
            reason, run['steps'], run['id']), end_error)

    def save(self, log, reason):
        """Writes the rollout at once (unlabeled); label() adds or changes the outcome later."""
        steps = len(log['action'])
        folder = Path(self.args.out) / log['id']
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.array(v) for k, v in log.items()
                  if k not in ('id', 'checkpoint', 'executed', 'late_ticks', 'policy_log') and len(v)}
        if arrays:
            np.savez_compressed(folder / 'rollout.npz', **arrays)
        info = {'checkpoint': log['checkpoint'], 'policy': OPENVLA if log['checkpoint']['path'] == OPENVLA else 'baku',
                'task_index': self.policy.task_index, 'task': self.policy.task_text,
                'rate_hz': self.policy.rate_hz, 'steps': steps, 'late_ticks': log['late_ticks'], 'ended': reason,
                'outcome': None, 'recorder_episode': self.record_episode,
                'clip': {'position_m': self.args.max_position_m, 'rotation_rad': self.args.max_rotation_rad},
                'robot_id': self.args.robot_id, 'camera_calibration_version': self.args.camera_calibration,
                'demo_dataset': {'path': self.policy.info['dataset']['path'],
                                 'episodes': self.policy.info['dataset']['episode_ids']},
                'policy_log': log.get('policy_log'),           # OpenVLA-OFT: its hidden states on the cluster
                'perturbations': list(self.perturbations),   # the operator's presses (also per step: 'perturbation')
                'arrays': {k: list(np.shape(v)) for k, v in arrays.items()}}
        (folder / 'rollout.json').write_text(json.dumps(info, indent=1))
        return {'id': log['id'], 'folder': folder, 'info': info, 'log': log, 'steps': steps, 'reason': reason,
                'outcome': None, 'record_episode': self.record_episode,
                'task_index': self.policy.task_index}

    def _collect_recording(self, run):
        """Moves the run's recorder episode (cameras + robot bag) into <run>/recording once the recorder has
        finished writing it, so each policy run is one folder and the demo episodes list stays clean."""
        source = Path(self.args.recordings_dir).expanduser() / run['record_episode']
        for _ in range(600):  # the recorder encodes the videos after stopping
            try:
                if json.loads((source / 'meta.json').read_text()).get('status') not in ('recording', 'processing'):
                    break
            except (OSError, ValueError):
                pass
            time.sleep(1.0)
        else:
            print('recording %s not finished after 10 min; left in %s' % (run['record_episode'], source), flush=True)
            return
        if not (run['folder'] / 'rollout.json').is_file():  # the run was deleted on the Rollouts tab meanwhile
            print('run %s was deleted; its recording is left in %s' % (run['folder'].name, source), flush=True)
            return
        try:
            shutil.move(str(source), str(run['folder'] / 'recording'))
        except OSError as error:
            print('could not move recording %s: %s' % (source, error), flush=True)
            return
        with self.lock:
            run['info']['recording'] = 'recording'
            update_info(run['folder'], recording='recording')

    def label(self, outcome):
        """Sets (or changes) the outcome of the last episode (in its rollout.json)."""
        outcome = {'s': 'success', 'f': 'failure', 'i': 'intervention', 'x': 'discard'}.get(outcome, outcome)
        if outcome not in ('success', 'failure', 'intervention', 'discard'):
            raise RuntimeError('outcome must be success, failure, intervention or discard')
        with self.lock:
            run = self.last_run
            if run is None:
                raise RuntimeError('no episode to label yet')
            run['outcome'] = outcome
            run['info']['outcome'] = outcome
            update_info(run['folder'], outcome=outcome)
            self.message = 'Last episode %s: %s.' % (run['id'], outcome)


def update_info(folder, **fields):
    """Changes fields of a run's rollout.json, keeping the rest (the recorder's Rollouts tab also labels runs)."""
    path = Path(folder) / 'rollout.json'
    info = json.loads(path.read_text())
    info.update(fields)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(info, indent=1))
    os.replace(temporary, path)


def gpu_free_mb():
    try:
        import torch
        free, _ = torch.cuda.mem_get_info()
        return int(free / 2**20)
    except Exception:
        return None


def make_http(server, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, payload):
            body = json.dumps(payload, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')  # the recorder page (another port) calls this
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.end_headers()

        def do_GET(self):
            if self.path == '/api/policy/status':
                return self._send(200, server.status())
            self._send(404, {'ok': False, 'error': 'not found'})

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(length) or b'{}')
                route = self.path
                if route == '/api/policy/load':
                    server.load(body['checkpoint'])
                elif route == '/api/policy/home':
                    server.home()
                elif route == '/api/policy/gripper':
                    server.gripper(bool(body.get('open', True)))
                elif route == '/api/policy/steer':
                    server.steer(body.get('direction'), bool(body.get('on')))
                elif route == '/api/policy/nudge':
                    server.nudge()
                elif route == '/api/policy/preview':
                    server.preview(bool(body.get('on', True)))
                elif route == '/api/policy/start':
                    server.start(bool(body.get('home_first')), bool(body.get('record', True)))
                elif route == '/api/policy/stop':
                    server.stop()
                elif route == '/api/policy/label':
                    server.label(body.get('outcome', ''))
                elif route == '/api/policy/task':
                    server.set_task(body['index'])
                else:
                    return self._send(404, {'ok': False, 'error': 'not found'})
                return self._send(200, {'ok': True})
            except Exception as error:
                return self._send(409, {'ok': False, 'error': str(error)})

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--http-port', type=int, default=8766, help='API port (the recorder page calls it)')
    parser.add_argument('--runs', default=str(HERE / 'runs'), help='checkpoints: <runs>/<run>/snapshot/<step>.pt')
    parser.add_argument('--checkpoint', default=None, help='load this one at start')
    parser.add_argument('--no-motion', action='store_true', help='preview only: never send enabled actions or home')
    parser.add_argument('--max-steps', type=int, default=600, help='episode length limit in policy steps')
    parser.add_argument('--port', type=int, default=47820, help='policy_port of gamepad_teleop')
    parser.add_argument('--teleop-config', default=str(ROOT / 'config' / 'teleop.conf'), help='for home_joints')
    parser.add_argument('--max-position-m', type=float, default=0.05, help='clip of the position action')
    parser.add_argument('--max-rotation-rad', type=float, default=0.3, help='clip of the rotation action')
    parser.add_argument('--camera-timeout-s', type=float, default=0.25)
    parser.add_argument('--out', default='data/rollouts', help='one folder per run (relative: to the repository)')
    parser.add_argument('--record', default='http://localhost:8765', metavar='URL',
                        help='recorder web UI used to record episodes ("" = none)')
    parser.add_argument('--robot-id', default='franka_fr3')
    parser.add_argument('--camera-calibration', default='unversioned')
    parser.add_argument('--recordings-dir', default='data/teleop',
                        help="the recorder's data_dir (config/recording.yaml): each run's recording is moved from "
                             "there into <out>/<run>/recording")
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--oft', default='127.0.0.1:47950', metavar='HOST:PORT',
                        help='the OpenVLA-OFT server (vla/openvla/hpc.sh start: on the cluster, tunnelled here)')
    parser.add_argument('--oft-rate-hz', type=float, default=10.0, help="OpenVLA-OFT's control rate (its data's, 10 Hz)")
    parser.add_argument('--oft-execute', type=int, default=int(os.environ.get('OFT_EXECUTE', 4)),
                        help='actions run from each 8-action chunk before the next query (env OFT_EXECUTE; '
                             'a query takes about 0.1 s)')
    parser.add_argument('--oft-token', default=str(HERE / 'runs' / 'live_token'), help='the shared secret')
    args = parser.parse_args()
    for name in ('out', 'recordings_dir'):  # relative paths are relative to the repository
        value = Path(getattr(args, name)).expanduser()
        setattr(args, name, str(value if value.is_absolute() else ROOT / value))

    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)  # also when started in the background (bash ignores SIGINT there)
    server = Server(args)
    if args.checkpoint:
        server.load(str(Path(args.checkpoint).resolve()))
    http = make_http(server, args.http_port)
    print('Policy server on http://127.0.0.1:%d (Policy panel on the recorder page)%s' % (
        args.http_port, '; NO-MOTION mode' if args.no_motion else ''), flush=True)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print('Stopping the policy server ...', flush=True)
    finally:
        server.stop_requested = True
        if server.worker is not None:
            server.worker.join(timeout=3.0)
        if not args.no_motion:
            server.link.hold()


if __name__ == '__main__':
    main()
