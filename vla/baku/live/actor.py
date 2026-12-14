"""Live imitation, the robot's side: runs episodes of one task on the Franka with the learner on the cluster
(learner.py, reached through hpc.sh's tunnel) and serves the session's page (page.html).

    cameras, /teleop/quest, /teleop/state -> learner (infer) -> UDP -> gamepad_teleop --input live

An episode, with the Quest's right controller:
    A                    starts one; the page's "next start" says who drives it: you (a demonstration, the policy
                         stays out) or the policy
    grip squeezed        you drive (in a policy episode: you take over); released for --handback-s, the policy
                         drives again (a shorter release is a clutch pause: yours)
    stick flicked down   ends it: kept and sent to the learner, the arm goes home
The learner trains on the steps you drove. Started by live/run.sh; ports and paths in --help.
"""
import argparse
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import deploy  # noqa: E402  (RosIO, Link, the home pose; adds BAKU to the path)
import wire  # noqa: E402
from franka import images  # noqa: E402

TRIM_STEPS = 5       # a demonstration keeps this many steps before the first and after the last driven one
                     # (0.5 s at 10 Hz, as franka/build_dataset.py)


class Ros(deploy.RosIO):
    """deploy's cameras and /teleop/state, with the gripper's state and the Quest's side (/teleop/quest)."""

    def __init__(self, cameras):
        self.quest, self.quest_time, self._last_quest = None, 0.0, 0.0
        self.a_presses = self.flicks = 0
        self._a = self._down = False
        super().__init__(cameras)
        from franka_teleop.msg import QuestState
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        self._quest_type = QuestState
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=100, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(QuestState, '/teleop/quest', self._on_quest, qos, raw=True)

    def _on_state(self, data):
        now = time.monotonic()
        if now - self._last_decode < deploy.STATE_SAMPLE_S:
            return
        self._last_decode = now
        s = self._deserialize(data, self._state_type)
        open_ = s.gripper_width > 0.5 * s.gripper_max_width  # before any command: judged from the width
        sample = {'q': np.array(s.q), 'ee_xyz': [float(v) for v in s.o_t_ee[12:15]],
                  'motion_enabled': bool(s.motion_enabled), 'gripper_width': float(s.gripper_width),
                  'gripper_open': 1.0 if s.gripper_command == 1 or (s.gripper_command == 0 and open_) else 0.0,
                  'dq_max': float(np.max(np.abs(s.dq)))}
        with self.lock:
            self.state, self.state_time = sample, now

    def _on_quest(self, data):
        now = time.monotonic()
        if now - self._last_quest < deploy.STATE_SAMPLE_S:  # 1 kHz topic: 100 per second are decoded
            return
        self._last_quest = now
        q = self._deserialize(data, self._quest_type)
        fresh = q.reading_valid and q.reading_age <= 0.5
        # the teleop's own test of a home flick (src/gamepad_teleop.cpp): down past 0.7, grip released
        down = q.joystick[1] < -0.7 or (self._down and q.joystick[1] < -0.3)
        with self.lock:
            self.a_presses += bool(fresh and q.button_a and not self._a)
            self.flicks += bool(fresh and down and not self._down and not q.grip_pressed)
            self._a, self._down = bool(q.button_a), down
            self.quest, self.quest_time = {
                'fresh': bool(fresh), 'squeezed': bool(q.movement_enabled),
                'driven': bool(fresh and q.movement_enabled and q.pose_valid and q.policy_active),
                'action': np.array(q.action[:6])}, now

    def quest_sample(self):
        with self.lock:
            return None if self.quest is None or time.monotonic() - self.quest_time > 1.0 else dict(self.quest)

    def presses(self):
        with self.lock:
            return self.a_presses, self.flicks


class Actor:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.state, self.message, self.error = 'idle', 'Open a task.', None
        self.next_start = 'policy'           # who drives the next episode: 'human' or 'policy'
        self.driver, self.step, self.infer_ms = None, 0, None
        self.task = None                     # the learner's reply to 'task' (image_specs, rate_hz, ...)
        self.tasks, self.learner = [], {}
        self.end_requested, self.keep = False, True
        self.link = deploy.Link(args.port)
        self.home_joints = deploy.read_home_joints(args.teleop_config)
        self.ros = Ros(['cam_1', 'cam_2'])
        self.client = None
        threading.Thread(target=self._poll, daemon=True).start()

    # ------------------------------------------------------------ the learner
    def _poll(self):
        """Connects to the learner (again when the connection is lost) and reads its numbers once a second."""
        while True:
            try:
                if self.client is None:
                    client = wire.Client(self.args.learner_host, self.args.learner_port,
                                         Path(self.args.token).read_text().strip())
                    self.tasks = client.call('tasks')[0]['tasks']
                    self.client = client
                self.learner = self.client.call('status')[0]
            except RuntimeError as error:   # the learner's own error
                self.learner = {'error': str(error)}
            except OSError as error:        # no connection: a new one (the learner serves one at a time)
                if self.client is not None:
                    self.client.sock.close()
                self.client, self.learner = None, {'error': 'no learner: %s' % error}
                time.sleep(3)
            time.sleep(1)

    def _client(self):
        if self.client is None:
            raise RuntimeError('no learner: %s (vla/baku/live/hpc.sh start)' % self.learner.get('error'))
        return self.client

    # ------------------------------------------------------------ state
    def _set(self, state, message, error=None):
        with self.lock:
            self.state, self.message, self.error = state, message, error
        print('[%s] %s%s' % (state, message, ('  ERROR: ' + error) if error else ''), flush=True)

    def _work(self, state, message, target, *args):
        """One job at a time, in its own thread; an error is shown on the page and the arm holds."""
        with self.lock:
            if self.state != 'idle':
                raise RuntimeError('busy: %s' % self.message)
            self.state, self.message, self.error = state, message, None
            self.end_requested = False

        def run():
            try:
                target(*args)
            except Exception as error:
                traceback.print_exc()
                self.link.hold()
                self.driver = None
                self._set('idle', 'Stopped after an error.', str(error))
        threading.Thread(target=run, daemon=True).start()

    def robot_status(self):
        robot = self.ros.robot()
        if robot is None:
            return {'connected': False}
        error = None if self.home_joints is None else float(np.max(np.abs(robot['q'] - self.home_joints)))
        return {'connected': True, 'at_home': error is not None and error < deploy.HOME_TOLERANCE_RAD,
                'moving': robot['dq_max'] > 0.01, 'gripper_open': robot['gripper_open']}

    def status(self):
        now = time.monotonic()
        frames = self.ros.latest_frames()
        quest = self.ros.quest_sample()
        with self.lock:
            return {'state': self.state, 'message': self.message, 'error': self.error, 'next_start': self.next_start,
                    'driver': self.driver, 'step': self.step, 'infer_ms': self.infer_ms,
                    'task': self.task and {'name': self.task['task'], 'text': self.task['text']},
                    'pixel_keys': self.task['pixel_keys'] if self.task else [], 'tasks': self.tasks,
                    'learner': self.learner, 'robot': self.robot_status(),
                    'quest': None if quest is None else {'fresh': quest['fresh'], 'squeezed': quest['squeezed']},
                    'cameras': {c: round(now - frames[c][0], 2) if c in frames else None for c in self.ros.cameras}}

    # ------------------------------------------------------------ commands (the page, the controller)
    def open_task(self, name, text):
        self._work('opening', 'Opening the task %s on the learner ...' % name, self._open_task, name, text)

    def _open_task(self, name, text):
        client = self._client()
        self.task = client.call('task', name=name, text=text)[0]
        self.tasks = client.call('tasks')[0]['tasks']
        self._set('idle', 'Task %s: step %d, %d episodes. A on the controller starts an episode.' % (
            name, self.task['step'], self.task['episodes']))

    def set_next(self, start):
        if start not in ('human', 'policy'):
            raise ValueError('next start: human or policy')
        self.next_start = start

    def start(self):
        if self.task is None:
            raise RuntimeError('open a task first')
        if self.ros.robot() is None or self.ros.quest_sample() is None:
            raise RuntimeError('no /teleop/state or /teleop/quest: is the teleop running (live/run.sh)?')
        self._client()
        start, self.keep = self.next_start, True
        self._work('running', 'Episode: %s.' % ('you drive (a demonstration)' if start == 'human' else
                                                'the policy drives; squeeze the grip to take over'),
                   self._episode, start)

    def end(self, keep=True):
        self.keep, self.end_requested = keep, True

    def home(self):
        self._work('homing', 'Moving to the home pose ...', self._home)

    def save(self):
        reply = self._client().call('save')[0]
        with self.lock:
            self.message = 'Saved %s on the cluster.' % Path(reply['path']).name

    def train(self, on):
        self.learner = self._client().call('train', on=bool(on))[0]
        with self.lock:
            self.message = 'Training goes on.' if on else 'Training stopped: the weights stay as they are.'

    def discard(self, episode):
        self._client().call('discard', id=episode)

    # ------------------------------------------------------------ an episode
    def frames(self):
        """{pixel key: 3 x S x S uint8} from the newest camera frames as the dataset makes them; None when a
        camera is older than --camera-timeout-s."""
        frames, now, out = self.ros.latest_frames(), time.monotonic(), {}
        for key, (camera, spec) in self.task['image_specs'].items():
            if camera not in frames or now - frames[camera][0] > self.args.camera_timeout_s:
                return None
            out[key] = images.apply(frames[camera][1], spec, self.task['img_size']).transpose(2, 0, 1)
        return out

    def _episode(self, start):
        client, args = self._client(), self.args
        period = 1.0 / self.task['rate_hz']
        steps = []                # (images, action, who): who = 'human' | 'pause' (grip released) | 'policy'
        policy_on, released, stale_since = False, -1e9, None   # released: when the grip was let go
        next_tick = time.monotonic()
        while not self.end_requested and len(steps) < args.max_steps:
            now = time.monotonic()
            robot, quest, obs = self.ros.robot(), self.ros.quest_sample(), self.frames()
            if robot is None or quest is None:
                raise RuntimeError('no /teleop/state or /teleop/quest (teleop stopped?)')
            if obs is None:       # hold still; give up when the camera stays stale
                self.link.hold()
                stale_since = stale_since or now
                if now - stale_since > 1.0:
                    raise RuntimeError('a camera stopped')
                time.sleep(0.02)
                next_tick = time.monotonic()
                continue
            stale_since = None
            action = np.zeros(7)
            action[6] = robot['gripper_open']
            if quest['squeezed']:
                released = None
            elif released is None:
                released = now
            if start == 'human' or quest['squeezed'] or now - released < args.handback_s:
                # yours: what the teleop executes from the controller (nothing where the arm is not driven)
                if quest['driven']:
                    action[:6] = quest['action']
                who, policy_on = ('human' if quest['squeezed'] else 'pause'), False
                self.link.hold()
            else:
                if not policy_on:  # the episode's start, or handed back: the policy forgets its earlier chunks
                    client.call('reset')
                    policy_on = True
                began = time.monotonic()
                action = np.array(client.call('infer', arrays=obs)[1]['action'], dtype=float)
                self.infer_ms = round(1000 * (time.monotonic() - began), 1)
                norm = np.linalg.norm(action[:3])       # deploy.py's limits
                if norm > args.max_position_m:
                    action[:3] *= args.max_position_m / norm
                action[3:6] = np.clip(action[3:6], -args.max_rotation_rad, args.max_rotation_rad)
                quest = self.ros.quest_sample()
                if quest is None:
                    raise RuntimeError('no /teleop/quest (teleop stopped?)')
                if quest['squeezed']:                   # squeezed while the learner answered: yours from now
                    continue
                self.link.send(action, True)
                who = 'policy'
            steps.append((obs, action, who))
            self.driver = 'you' if who == 'human' else 'policy' if who == 'policy' else \
                'paused' if start == 'human' else 'handing back'
            self.step = len(steps)
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
        for _ in range(3):
            self.link.hold()
            time.sleep(0.02)
        self.driver = None
        upload, result = None, {}
        if self.keep and self.end_requested or len(steps) >= args.max_steps:
            def send():
                try:
                    result['message'] = self._upload(client, start, steps)
                except Exception as error:
                    traceback.print_exc()
                    result.update(message='The episode did not reach the learner.', error=str(error))
            upload = threading.Thread(target=send)
            upload.start()
        self._set('homing', 'Episode ended after %d steps%s; going home ...' % (
            len(steps), '' if upload else ' (not kept)'))
        self._home(quiet=True)
        if upload:
            upload.join()
        self._set('idle', result.get('message', 'Episode not kept. A starts the next one.'), result.get('error'))

    def _upload(self, client, start, steps):
        """Who drove each step, then the episode to the learner."""
        who = np.array([w for _, _, w in steps])
        human = who == 'human'
        if not human.any():
            if start == 'human':
                return 'Nothing was driven: the episode is not kept.'
            keep = np.ones(len(steps), bool)             # the policy alone: kept as a record, no training rows
        elif start == 'human':  # a demonstration: all yours, trimmed around what was driven (clutch pauses stay)
            driven = np.flatnonzero(human)
            keep = np.zeros(len(steps), bool)
            keep[max(driven[0] - TRIM_STEPS, 0):driven[-1] + TRIM_STEPS + 1] = True
            human = keep.copy()
        else:  # a pause is yours when you squeezed again after it; the last one (before the flick): its 0.5 s
            keep = np.ones(len(steps), bool)
            runs = np.flatnonzero(np.diff(np.r_[False, who == 'pause', False]))
            for a, b in zip(runs[::2], runs[1::2]):
                if b < len(steps):
                    human[a:b] = who[b] == 'human'
                else:
                    human[a:a + TRIM_STEPS], keep[a + TRIM_STEPS:] = True, False
        arrays = {key: np.stack([s[0][key] for s in steps])[keep] for key in self.task['pixel_keys']}
        arrays['actions'] = np.stack([s[1] for s in steps])[keep].astype(np.float32)
        arrays['human'] = human[keep]
        reply = client.call('episode', arrays=arrays, start=start)[0]
        entry = reply['episode']
        return 'Kept %s: %d steps, %d yours, %d training rows. A starts the next one.' % (
            entry['id'], entry['steps'], entry['human_steps'], entry['rows'])

    def _home(self, quiet=False):
        """Asks the teleop for the saved home pose and waits for it (a squeeze of the grip stops the move)."""
        if self.home_joints is None:
            raise RuntimeError('no home_joints in %s (tools/save_home_pose.sh)' % self.args.teleop_config)
        for _ in range(3):  # this sender's session first, so the request below counts
            self.link.hold()
            time.sleep(0.02)
        self.link.home_requests += 1
        started = still_since = time.monotonic()
        while True:
            self.link.hold()  # carries the request; the policy stays out
            robot, now = self.ros.robot(), time.monotonic()
            if robot is None:
                raise RuntimeError('no /teleop/state (teleop stopped?)')
            if robot['dq_max'] > 0.01:
                still_since = now
            if now - started > 1.0 and now - still_since > 0.3:
                arrived = self.robot_status()['at_home']
                if not quiet:
                    self._set('idle', 'At the home pose.' if arrived else 'The home move stopped before the home pose.')
                return
            if now - started > deploy.HOME_TIMEOUT_S:
                raise RuntimeError('home pose not reached in %.0f s' % deploy.HOME_TIMEOUT_S)
            time.sleep(0.05)

    def watch(self):
        """The controller's buttons: A starts an episode; the stick's downward flick ends it (kept), or with no
        episode running sends the arm home."""
        a_seen, flick_seen = self.ros.presses()
        while True:
            time.sleep(0.02)
            a, flick = self.ros.presses()
            try:
                if a != a_seen and self.state == 'idle' and self.task is not None:
                    self.start()
                if flick != flick_seen:
                    if self.state == 'running':
                        self.end(keep=True)
                    elif self.state == 'idle':
                        self.home()
            except RuntimeError as error:
                with self.lock:
                    self.error = str(error)
            a_seen, flick_seen = a, flick


def make_http(actor, port):
    import cv2

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, kind='application/json'):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/':
                return self._send(200, (HERE / 'page.html').read_bytes(), 'text/html')
            if path == '/api/status':
                return self._send(200, actor.status())
            if path.startswith('/image/'):  # the policy's input from that camera, now
                obs = actor.frames() if actor.task else None
                key = path[7:-4]
                if obs is None or key not in obs:
                    return self._send(404, {'error': 'no image'})
                jpg = cv2.imencode('.jpg', obs[key].transpose(1, 2, 0)[:, :, ::-1])[1].tobytes()
                return self._send(200, jpg, 'image/jpeg')
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
                {'/api/task': lambda: actor.open_task(body['name'].strip(), body.get('text', '').strip()),
                 '/api/next': lambda: actor.set_next(body['start']),
                 '/api/start': actor.start,
                 '/api/end': lambda: actor.end(bool(body.get('keep', True))),
                 '/api/home': actor.home,
                 '/api/save': actor.save,
                 '/api/train': lambda: actor.train(body['on']),
                 '/api/discard': lambda: actor.discard(body['id'])}[self.path]()
                self._send(200, {'ok': True})
            except Exception as error:
                self._send(400, {'ok': False, 'error': str(error)})

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--learner-host', default='127.0.0.1', help='hpc.sh forwards the learner here')
    parser.add_argument('--learner-port', type=int, default=47940)
    parser.add_argument('--token', default=str(HERE.parent / 'runs' / 'live_token'), help='file with the learner\'s token')
    parser.add_argument('--http-port', type=int, default=8770, help='the page')
    parser.add_argument('--port', type=int, default=47820, help='policy_port of gamepad_teleop')
    parser.add_argument('--teleop-config', default=str(deploy.ROOT / 'config' / 'teleop.conf'), help='for home_joints')
    parser.add_argument('--handback-s', type=float, default=1.0,
                        help='the grip released this long hands back to the policy (shorter: a clutch pause)')
    parser.add_argument('--max-steps', type=int, default=1200, help='an episode ends (kept) after this many steps')
    parser.add_argument('--max-position-m', type=float, default=0.05, help='clip of the policy\'s position action')
    parser.add_argument('--max-rotation-rad', type=float, default=0.3, help='clip of its rotation action')
    parser.add_argument('--camera-timeout-s', type=float, default=0.25)
    actor = Actor(parser.parse_args())
    http = make_http(actor, actor.args.http_port)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    print('page: http://localhost:%d' % actor.args.http_port, flush=True)
    try:
        actor.watch()
    except KeyboardInterrupt:
        actor.link.hold()


if __name__ == '__main__':
    main()
