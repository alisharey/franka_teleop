"""OpenVLA-OFT on the cluster (vla/openvla/server.py, started by vla/openvla/hpc.sh) as vla/baku/deploy.py's policy: the
calls deploy.py makes on BAKU's FrankaPolicy (reset, preprocess, act, token_columns, set_task, last, info).

Two images per query, as the fine-tune's data (openvla-franka convert/build_rlds_2cam.py): cam_2 (third person) and cam_1
(wrist), each whole frame squashed to 224 x 224 (BAKU's 'resize' spec, franka/images.py), JPEG q95. A query returns a chunk
of 8 actions (10 Hz steps); the first `execute` of them run, one per act() call, then the next act() queries again with
the frames of that step. Per step: the chunk row's bin entropies / largest bin probabilities (token_columns(): the sim
OpenVLA CSV fields), and policy.last['extra'] = which query and which row of it (deploy.py logs them per step: the
failure-detection export takes the step's hidden states from that row). The hidden states stay on the cluster: begin() /
end() around a robot episode make the server write them there (<rollouts>/<run id>/openvla_oft.npz).

average=True: BAKU's temporal aggregation (baku/agent/baku.py): a step's action is the weighted mean of every kept chunk's
row for that step (all 7 values, the gripper too: the teleop's 0.65/0.35 hysteresis turns it into one switch), weights
exp(-0.01 i), i = 0 the oldest chunk. With execute 2 that is up to 4 chunks (BAKU queries every step: up to 10). The
entropy columns and extra stay the newest chunk's row (the hidden states the export takes).
"""
import collections
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baku' / 'live'))
import wire  # noqa: E402  (live imitation's messages)
from franka import images  # noqa: E402  (BAKU's, on the path through deploy.py)

JPEG_QUALITY = 95


def jpeg(chw):
    ok, data = cv2.imencode('.jpg', cv2.cvtColor(np.ascontiguousarray(chw.transpose(1, 2, 0)), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return data.reshape(-1)


class OpenVLAOFTPolicy:
    remote = True   # deploy.py: no per-step features here (the server keeps them)

    def __init__(self, host, port, token, rate_hz, max_steps, execute, average=False):
        self.client = wire.Client(host, port, token)
        info = self.client.call('info')[0]
        self.model, self.size, self.chunk = info['model'], int(info['image_size']), int(info['chunk'])
        if not 1 <= execute <= self.chunk:
            raise ValueError('execute must be 1..%d (the chunk), got %d' % (self.chunk, execute))
        self.execute, self.average = int(execute), bool(average)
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
        self.step_index, self.last, self.out, self.row, self.query = 0, {}, None, 0, -1
        self.columns = (np.full(7, np.nan), np.full(7, np.nan))
        self.chunks = collections.deque()   # (query step, (8, 7) actions), oldest first: for average

    def preprocess(self, frames):
        """-> the step's JPEGs, exactly what the server gets (deploy.py logs these bytes, not pixels)"""
        return {key: jpeg(images.apply(frames[key], self.spec, self.size).transpose(2, 0, 1)) for key in self.pixel_keys}

    def act(self, frames, preprocessed=False):
        if self.step_index >= self.max_steps:
            raise RuntimeError('max_steps (%d) reached; reset() to start a new episode' % self.max_steps)
        frames = frames if preprocessed else self.preprocess(frames)
        model_ms = None
        if self.out is None or self.row >= self.execute:   # a new chunk from this step's frames
            reply, self.out = self.client.call('act', arrays={'image': frames['pixels'],
                                                              'wrist': frames['pixels_egocentric']},
                                               task=self.task_text, step=self.step_index)
            self.row, self.query, model_ms = 0, self.query + 1, reply['ms']
            self.chunks.append((self.step_index, np.array(self.out['actions'], np.float64)))
            while self.step_index - self.chunks[0][0] >= self.chunk:   # no longer covers this step
                self.chunks.popleft()
        out, row = self.out, self.row
        action = np.array(out['actions'][row], np.float64)
        if self.average:
            rows = np.array([actions[self.step_index - step] for step, actions in self.chunks])
            weights = np.exp(-0.01 * np.arange(len(rows)))
            action = weights @ rows / weights.sum()
        self.columns = (np.array(out['token_entropy'][row]), np.array(out['token_prob'][row]))
        self.last = {'entropy_avg': float(np.mean(out['token_entropy'][row])), 'action_chunk': np.array(out['actions']),
                     'model_ms': model_ms, 'extra': {'chunk_query': self.query, 'chunk_row': row}}
        self.row += 1
        self.step_index += 1
        return action

    def token_columns(self, count=7):
        return self.columns
