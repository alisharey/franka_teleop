#!/usr/bin/env python3
"""Live imitation with BAKU, the learner (the GPU machine): trains on the episodes the robot PC sends while they are
collected and answers its policy queries with the newest weights, so the weights never travel. After live-imitation
(github.com/Aneeshers/live-imitation): its messages (wire.py) and its data rule, around BAKU's own agent.

A task = a name + an instruction. Its run folder <runs>/<name>/ holds
    task.json                    name, instruction, its language embedding, the weights it started from
    .hydra/                      the starting weights' training config (FrankaPolicy reads it)
    episodes/*.npz               every episode received; episodes.jsonl lists them (and which were discarded)
    snapshot/<name>_latest.pt    the newest weights, every --save-every-s and at the end: a later session continues
                                 from them
    snapshot/<name>_<steps>k.pt  written on 'save'; both load in vla/baku/deploy.py as any Franka BAKU snapshot
    train.jsonl                  step, loss, rows, every 100 updates

Trained on: the steps the human drove, where the human also drove the whole action chunk that starts there (VQ-BeT
codes a chunk as a whole: it cannot be masked in part, as live-imitation does). At an episode's end a chunk is
completed with "hold still", as the dataset does. Steps the policy drove are never targets.

    LIVE_TOKEN=<secret> python learner.py --init <run>/snapshot/100000.pt --runs <folder> [--baku <BAKU>/baku]
"""
import argparse
import copy
import hmac
import json
import os
import re
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import wire

QUERY_GAP_S = 0.5  # no query this long after one was due: the policy is not driving, training runs freely


def augment(x):
    """The dataset's RandomCrop(padding=4) and ColorJitter(brightness 0.3, contrast 0.3, saturation 0.2) for a batch
    on the GPU (B x 3 x S x S, 0..1); the jitter always in this order (torchvision shuffles it per image)."""
    b, s, dev = x.shape[0], x.shape[-1], x.device
    span = torch.arange(s, device=dev)
    rows = (torch.randint(0, 9, (b, 1), device=dev) + span)[:, None, :, None]
    cols = (torch.randint(0, 9, (b, 1), device=dev) + span)[:, None, None, :]
    x = F.pad(x, (4, 4, 4, 4))[torch.arange(b, device=dev)[:, None, None, None],
                               torch.arange(3, device=dev)[None, :, None, None], rows, cols]

    def gray(v):
        return (0.299 * v[:, 0] + 0.587 * v[:, 1] + 0.114 * v[:, 2])[:, None]

    def factor(amount):
        return 1 + amount * (2 * torch.rand(b, 1, 1, 1, device=dev) - 1)

    x = (x * factor(0.3)).clamp(0, 1)
    mean = gray(x).mean((1, 2, 3), keepdim=True)
    x = ((x - mean) * factor(0.3) + mean).clamp(0, 1)
    g = gray(x)
    return ((x - g) * factor(0.2) + g).clamp(0, 1)


class Learner:
    def __init__(self, args):
        self.args = args
        self.token = os.environ['LIVE_TOKEN']  # the port is open to the cluster: the actor must show this
        self.lock = threading.Lock()           # the model: one update or one query at a time
        self.policy = None                     # FrankaPolicy on the task's weights: queried and trained
        self.buffer = ([], np.zeros((0, 3), int))  # (kept episodes, their rows: episode, step, target)
        self.query_due = 0.0                   # when the next policy query is expected
        self.update_s = deque([0.1], maxlen=20)  # the last updates' durations (batch included)
        self.updates = deque(maxlen=200)       # (time, loss) of the last updates
        self.queries = deque(maxlen=200)       # the last queries' durations here, waiting for an update included
        self.saved_step = -1
        self.paused = False                    # training stopped from the page (queries still answered)
        signal.signal(signal.SIGTERM, self.quit)
        for target in (self.train, self.autosave):
            threading.Thread(target=self.fatal, args=(target,), daemon=True).start()

    @staticmethod
    def fatal(target):  # a thread's error ends the learner
        try:
            target()
        except Exception:
            traceback.print_exc()
            os._exit(1)

    # ------------------------------------------------------------ task
    def op_task(self, header, arrays):
        """Opens the task (made on first use, with its instruction); a known task continues from its newest weights
        and its episodes."""
        name, text = header['name'], header.get('text') or ''
        if not re.fullmatch(r'[a-z0-9_]+', name):
            raise ValueError('task name: lower-case letters, digits and _ only, got %r' % name)
        run = Path(self.args.runs) / name
        if not (run / 'task.json').exists():
            if not text:
                raise ValueError('new task %r: its instruction text is needed' % name)
            from sentence_transformers import SentenceTransformer  # as franka/build_dataset.py
            emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu').encode(text)
            (run / 'episodes').mkdir(parents=True)
            (run / 'snapshot').mkdir()
            shutil.copytree(Path(self.args.init).resolve().parents[1] / '.hydra', run / '.hydra')
            (run / 'task.json').write_text(json.dumps(dict(
                name=name, text=text, task_emb=emb.tolist(), init_from=str(Path(self.args.init).resolve()),
                created=time.strftime('%Y-%m-%d %H:%M:%S'))))
        task = json.loads((run / 'task.json').read_text())
        if text and text != task['text']:
            raise ValueError('task %r exists with the instruction %r' % (name, task['text']))

        if self.policy is not None and self.step != self.saved_step:  # the task open until now: its newest weights
            self.snapshot(self.run / 'snapshot' / ('%s_latest.pt' % self.name))
        from franka.policy import FrankaPolicy
        latest = run / 'snapshot' / ('%s_latest.pt' % name)
        policy = FrankaPolicy(latest if latest.exists() else task['init_from'], device=self.args.device)
        if policy.info['dataset']['normalization'] != 'libero':
            raise ValueError('the starting weights need the fixed "libero" action limits (theirs come from their data)')
        policy.info = dict(policy.info, task_names=[name], task_texts=[task['text']], task_embs=[task['task_emb']],
                           init_from=task['init_from'])
        policy.set_task(0)
        policy.agent.reinit_optimizers()
        policy.act({key: np.zeros((3, policy.size, policy.size), np.uint8) for key in policy.pixel_keys},
                   preprocessed=True)  # the first query is slow (seconds): not the robot's
        policy.reset()
        step = torch.load(latest, map_location='cpu', weights_only=False)['_global_step'] if latest.exists() else 0
        with self.lock:
            self.name, self.run, self.task, self.policy, self.step = name, run, task, policy, step
            self.saved_step = step
            self.updates.clear()
            self.episodes = []  # every episode of the task, in order
            log = run / 'episodes.jsonl'
            for line in (log.read_text().splitlines() if log.exists() else []):
                entry = json.loads(line)
                if entry.get('discarded'):
                    next(e for e in self.episodes if e['id'] == entry['id'])['discarded'] = True
                else:
                    self.episodes.append(dict(entry, discarded=False))
            for episode in self.episodes:
                if not episode['discarded']:
                    episode.update(self.prepare(dict(np.load(run / 'episodes' / (episode['id'] + '.npz')))))
            self.rebuild()
        dataset = policy.info['dataset']
        return dict(self.status(), image_specs=dataset['image_specs'], img_size=policy.size, rate_hz=policy.rate_hz,
                    pixel_keys=policy.pixel_keys, num_queries=policy.info['num_queries'])

    # ------------------------------------------------------------ data
    def prepare(self, arrays):
        """An episode's training rows and their normalized targets (see the top of this file)."""
        from read_data.franka_teleop import LIBERO_LIMITS
        q = int(self.policy.info['num_queries'])
        actions, human = arrays['actions'].astype(np.float32), arrays['human'].astype(bool)
        pixels = {key: arrays[key] for key in self.policy.pixel_keys}
        size = (len(actions), 3, self.policy.size, self.policy.size)
        if actions.shape != (size[0], 7) or human.shape != size[:1] or any(p.shape != size for p in pixels.values()):
            raise ValueError('episode: actions %s, human %s, images %s' % (
                actions.shape, human.shape, [p.shape for p in pixels.values()]))
        actions[:, :3] = np.clip(actions[:, :3], -LIBERO_LIMITS[0], LIBERO_LIMITS[0])  # as the dataset
        actions[:, 3:6] = np.clip(actions[:, 3:6], -LIBERO_LIMITS[1], LIBERO_LIMITS[1])
        hold = np.zeros(7, np.float32)  # past the end: hold still, the last gripper state
        hold[6] = actions[-1, 6]
        actions = np.concatenate([actions, np.tile(hold, (q - 1, 1))])
        human = np.concatenate([human, np.full(q - 1, human[-1])])
        rows = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(human, q).all(1))
        low, high = self.policy.stats['actions']['min'], self.policy.stats['actions']['max']
        targets = np.lib.stride_tricks.sliding_window_view(actions, (q, 7))[:, 0][rows]
        return dict(pixels=pixels, index=rows, targets=((targets - low) / (high - low + 1e-5)).astype(np.float32))

    def rebuild(self):
        kept = [e for e in self.episodes if not e['discarded']]
        index = [np.stack([np.full(len(e['index']), i), e['index'], np.arange(len(e['index']))], 1)
                 for i, e in enumerate(kept)]
        self.buffer = (kept, np.concatenate(index) if index else np.zeros((0, 3), int))

    def op_episode(self, header, arrays):
        """An episode: {pixel key: T x 3 x S x S uint8}, actions T x 7 (as executed, robot units), human T (who
        drove each step); the header's other fields (who started, ...) go to episodes.jsonl."""
        prepared = self.prepare(arrays)
        entry = dict({k: v for k, v in header.items() if k != 'op'}, id='ep_%04d' % (len(self.episodes) + 1),
                     time=time.strftime('%Y-%m-%d %H:%M:%S'), steps=len(arrays['human']),
                     human_steps=int(arrays['human'].sum()), rows=len(prepared['index']))
        np.savez_compressed(self.run / 'episodes' / (entry['id'] + '.npz'), **arrays)
        with (self.run / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(entry) + '\n')
        self.episodes.append(dict(entry, discarded=False, **prepared))
        self.rebuild()
        return dict(self.status(), episode=entry)

    def op_discard(self, header, arrays):
        """Takes an episode out of training (its file stays)."""
        episode = next(e for e in self.episodes if e['id'] == header['id'])
        if not episode['discarded']:
            episode['discarded'] = True
            with (self.run / 'episodes.jsonl').open('a') as f:
                f.write(json.dumps(dict(id=header['id'], discarded=True)) + '\n')
            self.rebuild()
        return self.status()

    def batch(self):
        kept, index = self.buffer
        device = self.args.device
        pick = index[np.random.randint(len(index), size=self.args.batch_size)]
        out = {key: augment(torch.as_tensor(np.stack([kept[e]['pixels'][key][t] for e, t, _ in pick]), device=device)
                            .float() / 255.0)[:, None] for key in self.policy.pixel_keys}  # B x 1 x 3 x S x S
        out['actions'] = torch.as_tensor(np.stack([kept[e]['targets'][j] for e, _, j in pick]), device=device)[:, None]
        out['task_emb'] = torch.as_tensor(self.policy.prompt['task_emb'], device=device).repeat(len(pick), 1)
        return out

    # ------------------------------------------------------------ training and queries
    def train(self):
        while True:
            now = time.time()
            if self.policy is None or self.paused or len(self.buffer[1]) < self.args.batch_size \
                    or now - QUERY_GAP_S < self.query_due < now + max(self.update_s) + 0.01:
                # (a query is due before an update would be over: the query goes first)
                time.sleep(0.002)
                continue
            with self.lock:
                if self.paused or len(self.buffer[1]) < self.args.batch_size:  # (changed meanwhile)
                    continue
                agent = self.policy.agent
                agent.train(True)
                loss = agent.update(iter([self.batch()]), self.step)['actor_loss']
                self.step += 1
                self.updates.append((time.time(), loss))
                self.update_s.append(time.time() - now)
                if self.step % 100 == 0:
                    with (self.run / 'train.jsonl').open('a') as f:
                        f.write(json.dumps(dict(t=round(time.time(), 1), step=self.step, rows=len(self.buffer[1]),
                                                loss=float(np.mean([l for _, l in self.updates][-100:])))) + '\n')

    def op_reset(self, header, arrays):
        """Before the policy drives (an episode's start, the human handing back): forgets its earlier chunks."""
        self.query_due = time.time()
        with self.lock:
            self.policy.reset()
        return {}

    def op_infer(self, header, arrays):
        """{pixel key: 3 x S x S uint8} -> the action in robot units, from the newest weights."""
        start = time.time()
        self.query_due = start + 1.0 / self.policy.rate_hz
        with self.lock:
            action = self.policy.act(dict(arrays), preprocessed=True)
        self.queries.append(time.time() - start)
        return {'ms': 1000 * self.queries[-1]}, {'action': action}

    # ------------------------------------------------------------ weights
    def snapshot(self, path):
        with self.lock:  # models and the VQ-VAE as agent.save_snapshot, without the optimizers
            payload = copy.deepcopy({k: v for k, v in self.policy.agent.save_snapshot().items()
                                     if not k.endswith('_opt')})
            payload.update(_global_step=self.step, stats=self.policy.stats, franka=self.policy.info)
            self.saved_step = self.step
        torch.save(payload, path.with_suffix('.tmp'))
        os.replace(path.with_suffix('.tmp'), path)

    def autosave(self):
        while True:
            time.sleep(self.args.save_every_s)
            if self.policy is not None and self.step != self.saved_step:
                self.snapshot(self.run / 'snapshot' / ('%s_latest.pt' % self.name))

    def op_save(self, header, arrays):
        path = self.run / 'snapshot' / ('%s_%.1fk.pt' % (self.name, self.step / 1000))
        self.snapshot(path)
        shutil.copyfile(path, self.run / 'snapshot' / ('%s_latest.pt' % self.name))
        return dict(self.status(), path=str(path))

    def quit(self, *_):
        """Saves the newest weights and ends the learner ('quit' from the actor, or the job's end: SIGTERM)."""
        def run():
            if self.policy is not None and self.step != self.saved_step:
                self.snapshot(self.run / 'snapshot' / ('%s_latest.pt' % self.name))
            print('learner ended at step %s' % getattr(self, 'step', None), flush=True)
            os._exit(0)
        threading.Thread(target=run).start()  # (not in the signal's frame: it may hold the model's lock)

    def op_train(self, header, arrays):
        """Training on or off (the page's button); off: the weights stay as they are, the policy still answers."""
        self.paused = not header['on']
        return self.status()

    def op_quit(self, header, arrays):
        self.quit()
        return {}

    def op_tasks(self, header, arrays):
        """The tasks there are (their run folders)."""
        tasks = [json.loads(f.read_text()) for f in sorted(Path(self.args.runs).glob('*/task.json'))]
        return dict(tasks=[dict(name=t['name'], text=t['text'], created=t['created']) for t in tasks])

    def status(self):
        if self.policy is None:
            return dict(task=None, training=not self.paused)
        kept, index = self.buffer
        recent = [t for t, _ in self.updates if t > time.time() - 10]
        return dict(task=self.name, text=self.task['text'], step=self.step, episodes=len(kept), rows=len(index),
                    training=not self.paused,
                    human_steps=sum(e['human_steps'] for e in kept), updates_per_s=len(recent) / 10,
                    loss=float(np.mean([l for _, l in self.updates][-100:])) if self.updates else None,
                    query_ms=1000 * float(np.median(self.queries)) if self.queries else None,
                    recent=[{k: e.get(k) for k in ('id', 'start', 'steps', 'human_steps', 'rows', 'discarded')}
                            for e in self.episodes[-8:]])

    def op_status(self, header, arrays):
        return self.status()

    # ------------------------------------------------------------ the actor's connection
    def serve(self):
        server = socket.create_server((self.args.host, self.args.port))
        print('learner on port %d (starting weights %s)' % (self.args.port, self.args.init), flush=True)
        while True:
            conn, peer = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                hello, _ = wire.recv(conn)
                if not hmac.compare_digest(str(hello.get('token')), self.token):
                    wire.send(conn, {'error': 'wrong token'})
                    continue
                wire.send(conn, {})
                print('actor connected from %s' % peer[0], flush=True)
                while True:
                    header, arrays = wire.recv(conn)
                    try:
                        reply = getattr(self, 'op_' + header['op'])(header, arrays)
                        json.dumps(reply[0] if isinstance(reply, tuple) else reply)  # (a reply that cannot be sent)
                    except Exception as error:  # reported to the actor (raised there) and here
                        traceback.print_exc()
                        reply = {'error': repr(error)}
                    wire.send(conn, *(reply if isinstance(reply, tuple) else (reply,)))
            except ConnectionError:
                print('actor disconnected', flush=True)
            finally:
                conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--init', required=True, help='the snapshot a new task starts from (multi-task BAKU)')
    parser.add_argument('--runs', required=True, help='folder of the tasks\' run folders')
    parser.add_argument('--baku', default=str(Path(__file__).resolve().parents[2] / 'BAKU' / 'baku'))
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=47940)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=64, help='as the weights\' training')
    parser.add_argument('--save-every-s', type=float, default=300)
    args = parser.parse_args()
    sys.path.insert(0, args.baku)
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    Learner(args).serve()


if __name__ == '__main__':
    main()
