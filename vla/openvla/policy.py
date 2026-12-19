"""OpenVLA on the cluster (vla/openvla/server.py, started by vla/openvla/hpc.sh) as vla/baku/deploy.py's policy: the
calls deploy.py makes on BAKU's FrankaPolicy (reset, preprocess, act, token_columns, set_task, last, info).

One image: cam_2's whole frame squashed to 224 x 224 (BAKU's 'resize' spec, franka/images.py) and JPEG q95, as the
fine-tune's data (openvla-franka convert/build_rlds.py). One action per query, no chunking. Per step the bin entropies /
largest bin probabilities come back (token_columns(): the sim OpenVLA rollouts' CSV fields); the hidden states stay on
the cluster: begin() / end() around a robot episode make the server write them there (<rollouts>/<run id>/openvla.npz).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baku' / 'live'))
import wire  # noqa: E402  (live imitation's messages)
from franka import images  # noqa: E402  (BAKU's, on the path through deploy.py)

JPEG_QUALITY = 95


class OpenVLAPolicy:
    def __init__(self, host, port, token, rate_hz, max_steps):
        self.client = wire.Client(host, port, token)
        info = self.client.call('info')[0]
        self.model, self.size = info['model'], int(info['image_size'])
        self.info = {'task_names': list(info['tasks']), 'task_texts': list(info['tasks']), 'num_queries': 1,
                     'dataset': {'path': info['dataset'], 'episode_ids': []}}
        self.pixel_keys, self.cameras, self.spec = ['pixels'], {'pixels': 'cam_2'}, images.parse('resize')
        self.rate_hz, self.max_steps = float(rate_hz), int(max_steps)
        self.set_task(0)
        self.reset()

    def set_task(self, task):
        names = self.info['task_texts']
        self.task_index = names.index(task) if isinstance(task, str) else int(task)
        self.task_text = names[self.task_index]

    remote = True   # deploy.py: no per-step features here (the server keeps them)

    def begin(self, rollout):
        self.client.call('begin', rollout=rollout)

    def end(self, rollout):
        """-> {'path': the episode's openvla.npz on the cluster, 'steps': n}"""
        return self.client.call('end', rollout=rollout)[0]

    def reset(self):
        self.step_index, self.last, self.columns = 0, {}, (np.full(7, np.nan), np.full(7, np.nan))

    def preprocess(self, frames):
        return {'pixels': images.apply(frames['pixels'], self.spec, self.size).transpose(2, 0, 1)}

    def act(self, frames, preprocessed=False):
        if self.step_index >= self.max_steps:
            raise RuntimeError('max_steps (%d) reached; reset() to start a new episode' % self.max_steps)
        rgb = (frames if preprocessed else self.preprocess(frames))['pixels'].transpose(1, 2, 0)
        ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise RuntimeError('JPEG encoding failed')
        reply, out = self.client.call('act', arrays={'jpeg': jpeg.reshape(-1)}, task=self.task_text, step=self.step_index)
        self.step_index += 1
        action = np.array(out['action'], np.float64)
        self.columns = (np.array(out['token_entropy']), np.array(out['token_prob']))
        self.last = {'entropy_avg': float(np.mean(out['token_entropy'])), 'action_chunk': action[None],
                     'entropy_vocab': np.array(out['entropy_vocab']),
                     'model_ms': reply['ms']}
        return action

    def token_columns(self, count=7):
        return self.columns
