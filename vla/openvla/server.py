#!/usr/bin/env python3
"""OpenVLA-OFT for the real Franka on a cluster GPU, answering the robot PC (vla/baku/deploy.py through
vla/openvla/policy.py), as live imitation's learner does: wire.py messages on one TCP connection, the shared token in
OPENVLA_TOKEN. Started on a GPU node by vla/openvla/hpc.sh, from openvla-franka/deploy/ (next to oft_model.py).

The model is one merged checkpoint of the two-camera OFT run (openvla-franka train/merge_lora_oft.py), called through
openvla-franka's deploy/oft_model.py: both cameras -> a chunk of 8 actions in one forward pass (discrete tokens decoded in
parallel), with per action token: the entropy over the 256 action bins and the largest bin probability (the sim CSVs'
token_<i>_entropy / token_<i>_prob), the entropy over the whole vocabulary, and the last layer's state (4096).
Requests:
    info                                      -> model folder, the training task texts, image size, chunk length
    begin {rollout, execute}                  a robot episode starts (deploy.py's run id); the robot executes the first
                                              `execute` actions of each chunk; all 8 rows are kept here
    act {task, step}, image, wrist            the step's cam_2 and cam_1 JPEGs -> actions (8, 7: dxyz m, xyz Euler rad,
                                              gripper 1 open / 0 closed), token_entropy, token_prob, entropy_vocab
                                              (8, 7), 'ms' (model time); the hidden states stay here
    end {rollout}                             -> writes the episode's queries to <rollouts>/<rollout>/openvla_oft.npz:
                                              step (Q: the episode step of each query), hidden (Q, 8, 7, 4096)
                                              float16, actions / token_entropy / token_prob / entropy_vocab (Q, 8, 7);
                                              + openvla_oft.json (model, execute, queries); 'path', 'queries'
The hidden states never leave the cluster: vla/baku/upload_rollouts.sh (POLICY=openvla_oft) copies the robot PC's run
next to openvla_oft.npz and builds the failure-detection files here (a step's record = its chunk row).
Images: each camera's whole frame squashed to 224 x 224 (BAKU's 'resize'), JPEG q95, as convert/build_rlds_2cam.py
stored them (cam_2 = image, cam_1 = wrist_image).

    OPENVLA_TOKEN=<secret> python server.py --ckpt runs/oft-discrete-2cam-chunk8/merged/step_050000 [--port 47950]
"""
from oft_model import OFTPolicy  # noqa: I001  (first: it loads OFT's fork of transformers)

import argparse
import hmac
import json
import threading
import os
import socket
import traceback
from pathlib import Path

import cv2
import numpy as np

import wire

TASKS = ['stack the grey cube on top of the black one', 'pick up the black cube and place it in between the cups',
         'open the microwave', 'unstack the grey cube', 'turn on the stove', 'slide the red cup into the roll']
SIZE, CHUNK = 224, 8


def rgb(jpeg):
    return cv2.cvtColor(cv2.imdecode(np.asarray(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Server:
    def __init__(self, args):
        self.args, self.token = args, os.environ['OPENVLA_TOKEN']
        self.policy = OFTPolicy(args.ckpt)
        self.policy.act(np.zeros((SIZE, SIZE, 3), np.uint8), np.zeros((SIZE, SIZE, 3), np.uint8), TASKS[0])  # warm-up
        self.episode = None   # {'rollout', 'execute', 'queries': [...]} while a robot episode runs

    def op_info(self, header, arrays):
        return {'model': self.args.ckpt, 'tasks': TASKS, 'image_size': SIZE, 'chunk': CHUNK}

    def op_begin(self, header, arrays):
        self.episode = {'rollout': header['rollout'], 'execute': int(header['execute']), 'queries': []}
        return {}

    def op_act(self, header, arrays):
        if header['task'] not in TASKS:
            raise ValueError('unknown task %r' % header['task'])
        out = self.policy.act(rgb(arrays['image']), rgb(arrays['wrist']), header['task'])
        if self.episode is not None and header.get('step') is not None:   # (a preview keeps nothing)
            e = self.episode
            e['queries'].append(dict({k: out[k] for k in ('actions', 'token_entropy', 'token_prob', 'entropy_vocab')},
                                     step=int(header['step']), hidden=out['hidden'].astype(np.float16)))  # all 8 rows (bf16 model: no loss)
        return {'ms': out['ms']}, {k: out[k] for k in ('actions', 'token_entropy', 'token_prob', 'entropy_vocab')}

    def op_end(self, header, arrays):
        e = self.episode
        if e is None or e['rollout'] != header['rollout']:
            raise ValueError('no running episode %r' % header['rollout'])
        self.episode = None
        folder = Path(self.args.rollouts) / e['rollout']
        folder.mkdir(parents=True, exist_ok=True)
        queries = e['queries']
        meta = {'model': self.args.ckpt, 'execute': e['execute'], 'queries': len(queries), 'chunk': CHUNK,
                'decoding': 'parallel (one forward pass per chunk)', 'center_crop': True}

        def write():   # in the background (uncompressed: float16 hidden states barely compress, zlib took ~0.05 s a query)
            np.savez(folder / 'openvla_oft.npz', **{k: np.stack([q[k] for q in queries]) for k in queries[0]}
                     if queries else {'step': np.zeros(0, int)})
            (folder / 'openvla_oft.json').write_text(json.dumps(meta, indent=1))
        threading.Thread(target=write).start()
        return {'path': str(folder / 'openvla_oft.npz'), 'queries': len(queries)}

    def serve(self):
        server = socket.create_server((self.args.host, self.args.port))
        print('openvla-oft on port %d (%s)' % (self.args.port, self.args.ckpt), flush=True)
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
                if self.episode is not None:   # deploy ended mid-episode (Ctrl-C): keep what the episode got
                    print('episode %s ended by the disconnect: %s' % (
                        self.episode['rollout'], self.op_end({'rollout': self.episode['rollout']}, None)), flush=True)
            finally:
                conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', required=True, help='a merged OFT model folder (train/merge_lora_oft.py)')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=47950)
    parser.add_argument('--rollouts', default='/l/users/ali.abouzeid/openvla-franka/deploy/rollouts',
                        help='per robot episode: openvla_oft.npz (hidden states, entropies) and the uploaded run')
    Server(parser.parse_args()).serve()


if __name__ == '__main__':
    main()
