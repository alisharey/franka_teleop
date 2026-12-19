#!/usr/bin/env python3
"""OpenVLA for the real Franka on a cluster GPU, answering the robot PC (vla/baku/deploy.py through
vla/openvla/policy.py), as live imitation's learner does: wire.py messages on one TCP connection, the shared token in
OPENVLA_TOKEN. Started on a GPU node by vla/openvla/hpc.sh.

The model is one merged checkpoint of openvla-franka (train/merge_lora.py), run through the sim rollouts' own call:
interp/roboticAttack-1 openvla_utils.get_vla (bf16, flash attention 2) and get_vla_action_with_entropy(center_crop=True,
the model was trained with image augmentation), so the entropies and hidden states are the sim OpenVLA data's:
    token_entropy  (7,)        entropy over the 256 action bins per action token (the sim CSVs' token_<i>_entropy)
    token_prob     (7,)        the largest bin probability per action token (the sim CSVs' token_<i>_prob)
    hidden         (7, 4096)   the last layer's state at each action token (the sim PKLs' hidden_states per step)
Requests:
    info                                   -> model folder, unnorm key, the training task texts, image size
    begin {rollout}                        a robot episode starts (deploy.py's run id): its steps are kept here
    act  {task, step}, jpeg (uint8 bytes)  -> action (7: dxyz m, xyz Euler rad, gripper 1 open / 0 closed),
                                              token_entropy, token_prob, entropy_vocab (7, over the whole vocabulary),
                                              'ms' (model time); the hidden states stay here
    end  {rollout}                         -> writes the episode's steps to <rollouts>/<rollout>/openvla.npz (hidden
                                              (T, 7, 4096) float32, token_entropy, token_prob, entropy_vocab, action,
                                              step) + openvla.json (model, steps); 'path', 'steps'
The hidden states never leave the cluster: vla/baku/upload_rollouts.sh (POLICY=openvla) copies the robot PC's
rollout.json + rollout.npz next to openvla.npz and builds the failure-detection files here.
The image: cam_2's whole frame squashed to 224 x 224 (BAKU's 'resize'), JPEG q95, as convert/build_rlds.py stored it.

    OPENVLA_TOKEN=<secret> python server.py --ckpt <run>/merged/step_030000 [--port 47950]
"""
import argparse
import hmac
import json
import os
import socket
import sys
import time
import traceback

from pathlib import Path

import cv2
import numpy as np
import torch

import wire

KEY = 'franka_6task_newmw_224'   # the unnorm key of the fine-tune
TASKS = ['stack the grey cube on top of the black one', 'pick up the black cube and place it in between the cups',
         'open the microwave', 'unstack the grey cube', 'turn on the stove', 'slide the red cup into the roll']
SIZE = 224


class Server:
    def __init__(self, args):
        sys.path.insert(0, args.sim)
        from experiments.robot import openvla_utils as ou
        self.ou, self.args, self.token = ou, args, os.environ['OPENVLA_TOKEN']
        cfg = argparse.Namespace(pretrained_checkpoint=args.ckpt, load_in_8bit=False, load_in_4bit=False)
        self.vla, self.processor = ou.get_vla(cfg), ou.get_processor(cfg)
        if KEY not in self.vla.norm_stats:
            raise ValueError('%s has no %s statistics: %s' % (args.ckpt, KEY, list(self.vla.norm_stats)))
        self._act(np.zeros((SIZE, SIZE, 3), np.uint8), TASKS[0])   # warm-up
        self.episode = None   # (rollout id, [steps]) while a robot episode runs

    def _act(self, rgb, task):
        action, _, entropy_vocab, extra = self.ou.get_vla_action_with_entropy(
            self.vla, self.processor, 'openvla', {'full_image': rgb}, task, KEY, center_crop=True,
            return_generated=True, output_hidden_states=True)
        return {'action': np.asarray(action, np.float64).reshape(7),
                'token_entropy': np.asarray(extra['token_entropy_bins'], np.float64).reshape(7),
                'token_prob': np.asarray(extra['token_prob_max'], np.float64).reshape(7),
                'entropy_vocab': np.asarray(entropy_vocab, np.float64).reshape(7),
                'hidden': extra['hidden_states'].float().numpy().reshape(7, -1)}

    def op_info(self, header, arrays):
        return {'model': self.args.ckpt, 'unnorm_key': KEY, 'tasks': TASKS, 'image_size': SIZE,
                'dataset': '/l/users/ali.abouzeid/openvla-franka/data/%s/1.0.0' % KEY}

    def op_begin(self, header, arrays):
        self.episode = (header['rollout'], [])
        return {}

    def op_act(self, header, arrays):
        if header['task'] not in TASKS:
            raise ValueError('unknown task %r' % header['task'])
        bgr = cv2.imdecode(np.asarray(arrays['jpeg'], np.uint8), cv2.IMREAD_COLOR)
        start = time.perf_counter()
        out = self._act(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), header['task'])
        torch.cuda.synchronize()
        if self.episode is not None and header.get('step') is not None:   # (a preview keeps nothing)
            self.episode[1].append(dict(out, step=int(header['step'])))
        return {'ms': round(1000 * (time.perf_counter() - start), 1)}, {k: v for k, v in out.items() if k != 'hidden'}

    def op_end(self, header, arrays):
        if self.episode is None or self.episode[0] != header['rollout']:
            raise ValueError('no running episode %r' % header['rollout'])
        rollout, steps = self.episode
        self.episode = None
        folder = Path(self.args.rollouts) / rollout
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / 'openvla.npz', **{k: np.stack([s[k] for s in steps]) for k in steps[0]} if steps
                            else {'step': np.zeros(0, int)})
        (folder / 'openvla.json').write_text(json.dumps({'model': self.args.ckpt, 'unnorm_key': KEY, 'steps': len(steps),
                                                         'center_crop': True}, indent=1))
        return {'path': str(folder / 'openvla.npz'), 'steps': len(steps)}

    def serve(self):
        server = socket.create_server((self.args.host, self.args.port))
        print('openvla on port %d (%s)' % (self.args.port, self.args.ckpt), flush=True)
        while True:
            conn, peer = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                hello, _ = wire.recv(conn)
                if not hmac.compare_digest(str(hello.get('token')), self.token):
                    wire.send(conn, {'error': 'wrong token'})
                    continue
                wire.send(conn, {})
                print('robot PC connected from %s' % peer[0], flush=True)
                while True:
                    header, arrays = wire.recv(conn)
                    try:
                        reply = getattr(self, 'op_' + header['op'])(header, arrays)
                    except Exception as error:   # reported to the robot PC (raised there) and here
                        traceback.print_exc()
                        reply = {'error': repr(error)}
                    wire.send(conn, *(reply if isinstance(reply, tuple) else (reply,)))
            except ConnectionError:
                print('robot PC disconnected', flush=True)
            finally:
                conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', required=True, help='a merged model folder (openvla-franka train/merge_lora.py)')
    parser.add_argument('--sim', default='/l/users/ali.abouzeid/interp/roboticAttack-1',
                        help='the sim rollouts\' repository (experiments/robot/openvla_utils.py)')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=47950)
    parser.add_argument('--rollouts', default='/l/users/ali.abouzeid/openvla-franka/deploy/rollouts',
                        help='per robot episode: openvla.npz (hidden states, entropies), and the uploaded rollout files')
    Server(parser.parse_args()).serve()


if __name__ == '__main__':
    main()
