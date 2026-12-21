"""OpenVLA-OFT on the cluster (vla/openvla/server.py, started by vla/openvla/hpc.sh) as vla/baku/deploy.py's policy: the
calls deploy.py makes on BAKU's FrankaPolicy (reset, preprocess, act, token_columns, set_task, last, info).

Two images per query, as the fine-tune's data (openvla-franka convert/build_rlds_2cam.py): cam_2 (third person) and cam_1
(wrist), each whole frame squashed to 224 x 224 (BAKU's 'resize' spec, franka/images.py), JPEG q95. A query returns a chunk
of 8 actions (10 Hz steps); the first `execute` of them run, one per act() call, then the next act() queries again with
the frames of that step. Per step: the chunk row's bin entropies / largest bin probabilities (token_columns(): the sim
OpenVLA CSV fields), and policy.last['extra'] = which query and which row of it (deploy.py logs them per step: the
failure-detection export takes the step's hidden states from that row). The hidden states stay on the cluster: begin() /
end() around a robot episode make the server write them there (<rollouts>/<run id>/openvla_oft.npz).

mode (deploy.py --oft-mode / env OFT_MODE), with E = execute:
  execute   query, run rows 0 .. E-1 of the chunk, query again with that step's frames (the robot waits on each query)
  average   as execute, but a step's action is BAKU's temporal aggregation (baku/agent/baku.py): the weighted mean of
            every kept chunk's row for that step (all 7 values, the gripper too: the teleop's 0.65/0.35 hysteresis
            turns it into one switch), weights exp(-0.01 i), i = 0 the oldest chunk (E 2: up to 4 chunks)
  realtime  asynchronous queries (SmolVLA / LeRobot async inference) with the average: the first chunk is waited for
            and runs rows 0 .. 2E-1; from step E on, every E steps a query goes out with that step's frames in the
            background while the robot keeps going, and the chunk queried at step t is used at steps t+E .. t+2E-1
            (its rows E .. 2E-1: rows 0 .. E-1 are the steps that ran while it was computed). A chunk not back by its
            step is waited for (deploy.py counts the tick late). Needs 2E <= the chunk (8).
The entropy columns and extra are the step's own chunk row (the newest chunk in use: the hidden states the export takes).
"""
import collections
import concurrent.futures
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baku' / 'live'))
import wire  # noqa: E402  (live imitation's messages)
from franka import images  # noqa: E402  (BAKU's, on the path through deploy.py)

JPEG_QUALITY = 95
MODES = ('execute', 'average', 'realtime')


def jpeg(chw):
    ok, data = cv2.imencode('.jpg', cv2.cvtColor(np.ascontiguousarray(chw.transpose(1, 2, 0)), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return data.reshape(-1)


class OpenVLAOFTPolicy:
    remote = True   # deploy.py: no per-step features here (the server keeps them)

    def __init__(self, host, port, token, rate_hz, max_steps, execute, mode='execute'):
        self.client = wire.Client(host, port, token)
        info = self.client.call('info')[0]
        self.model, self.size, self.chunk = info['model'], int(info['image_size']), int(info['chunk'])
        if mode not in MODES:
            raise ValueError('mode must be one of %s, got %r' % (', '.join(MODES), mode))
        most = self.chunk // 2 if mode == 'realtime' else self.chunk
        if not 1 <= execute <= most:
            raise ValueError('execute must be 1..%d for mode %s (the chunk: %d), got %d' % (most, mode, self.chunk, execute))
        self.execute, self.mode = int(execute), mode
        self.background = concurrent.futures.ThreadPoolExecutor(1) if mode == 'realtime' else None
        self.pending = None
        self.info = {'task_names': list(info['tasks']), 'task_texts': list(info['tasks']), 'num_queries': self.chunk,
                     'dataset': {'path': '/l/users/ali.abouzeid/openvla-franka/data/franka_6task_newmw_2cam_224',
                                 'episode_ids': []}}
        self.pixel_keys = ['pixels', 'pixels_egocentric']
        self.cameras = {'pixels': 'cam_2', 'pixels_egocentric': 'cam_1'}
        self.spec = images.parse('resize')
        self.rate_hz, self.max_steps = float(rate_hz), int(max_steps)
        self.set_task(0)
        self.reset()

    def set_task(self, task):
        names = self.info['task_texts']
        self.task_index = names.index(task) if isinstance(task, str) else int(task)
        self.task_text = names[self.task_index]

    def begin(self, rollout):
        self.client.call('begin', rollout=rollout, execute=self.execute)

    def end(self, rollout):
        """-> {'path': the episode's openvla_oft.npz on the cluster, 'queries': n}"""
        return self.client.call('end', rollout=rollout)[0]

    def reset(self):
        if self.pending is not None:   # a realtime query still out from the last episode: waited for, not used
            self.pending.result()
        self.step_index, self.last, self.queries, self.current, self.pending = 0, {}, 0, None, None
        self.columns = (np.full(7, np.nan), np.full(7, np.nan))
        self.chunks = collections.deque()   # (query step, (8, 7) actions) of the chunks in use, oldest first: for average

    def preprocess(self, frames):
        """-> the step's JPEGs, exactly what the server gets (deploy.py logs these bytes, not pixels)"""
        return {key: jpeg(images.apply(frames[key], self.spec, self.size).transpose(2, 0, 1)) for key in self.pixel_keys}

    def act(self, frames, preprocessed=False):
        if self.step_index >= self.max_steps:
            raise RuntimeError('max_steps (%d) reached; reset() to start a new episode' % self.max_steps)
        frames = frames if preprocessed else self.preprocess(frames)
        model_ms = self._schedule_realtime(frames) if self.mode == 'realtime' else self._schedule(frames)
        query, query_step, out = self.current
        row = self.step_index - query_step
        action = self._average() if self.mode in ('average', 'realtime') else np.array(out['actions'][row], np.float64)
        self.columns = (np.array(out['token_entropy'][row]), np.array(out['token_prob'][row]))
        self.last = {'entropy_avg': float(np.mean(out['token_entropy'][row])), 'action_chunk': np.array(out['actions']),
                     'model_ms': model_ms, 'extra': {'chunk_query': query, 'chunk_row': row}}
        self.step_index += 1
        return action

    # -- when chunks are queried and which one a step uses (self.current: query index, query step, reply) --------------
    def _query(self, frames, step):
        """One query, waited for -> (query index, its step, reply ms, out)"""
        index, self.queries = self.queries, self.queries + 1
        reply, out = self.client.call('act', arrays={'image': frames['pixels'], 'wrist': frames['pixels_egocentric']},
                                      task=self.task_text, step=step)
        return index, step, reply['ms'], out

    def _use(self, result):
        """The query's chunk is the one steps use from now on (and joins the average) -> its model ms"""
        index, step, ms, out = result
        self.current = (index, step, out)
        self.chunks.append((step, np.array(out['actions'], np.float64)))
        self._drop_expired()
        return ms

    def _schedule(self, frames):
        """execute / average: a query, waited for, every `execute` steps -> model ms on a query step, else None"""
        if self.current is None or self.step_index - self.current[1] >= self.execute:
            return self._use(self._query(frames, self.step_index))
        return None

    def _schedule_realtime(self, frames):
        """realtime: the chunk sent E steps ago is taken up and the next query goes out, every E steps"""
        s, e, ms = self.step_index, self.execute, None
        if self.current is None:   # the episode's first chunk: waited for
            return self._use(self._query(frames, s))
        if s % e == 0:
            if s >= 2 * e:
                ms = self._use(self.pending.result())
            self.pending = self.background.submit(self._query, frames, s)
        return ms

    def _drop_expired(self):
        while self.step_index - self.chunks[0][0] >= self.chunk:   # no longer covers this step
            self.chunks.popleft()

    # -- the step's action from the chunks in use ------------------------------------------------------------------
    def _average(self):
        """BAKU's temporal aggregation: every kept chunk's row for this step, weights exp(-0.01 i), i = 0 the oldest"""
        self._drop_expired()
        rows = np.array([actions[self.step_index - step] for step, actions in self.chunks])
        weights = np.exp(-0.01 * np.arange(len(rows)))
        return weights @ rows / weights.sum()

    def token_columns(self, count=7):
        return self.columns
