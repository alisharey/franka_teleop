#!/usr/bin/env python3
"""Dry run of the learner without the robot: recorded demos (a <task>.pkl of franka/build_dataset.py) are sent one at
a time as if just collected, each followed by what a policy rollout asks of the learner: held-out demos' images at
the policy's rate, the answers compared with their recorded actions (open loop: the fit and the timing, not success).

    LIVE_TOKEN=<secret> python replay.py <task>.pkl --name dry_unstack --text "take the grey cube off" \
        --train 50:76 --test 76:80 [--host 127.0.0.1 --port 47940]
"""
import argparse
import os
import pickle
import time

import numpy as np

import wire

LIMITS = np.array([0.05] * 3 + [0.3] * 3)  # the training's action limits (read_data/franka_teleop.py)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pkl')
    parser.add_argument('--name', required=True)
    parser.add_argument('--text', default='')
    parser.add_argument('--train', required=True, help='demos a:b sent as episodes')
    parser.add_argument('--test', required=True, help='demos a:b replayed as policy rollouts after each episode')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=47940)
    args = parser.parse_args()
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    client = wire.Client(args.host, args.port, os.environ['LIVE_TOKEN'])
    task, _ = client.call('task', name=args.name, text=args.text)
    keys, period = task['pixel_keys'], 1.0 / task['rate_hz']
    print('task %s (%r): step %d, %d episodes, %d rows' % (task['task'], task['text'], task['step'],
                                                         task['episodes'], task['rows']))

    def demo(i):  # images as the actor sends them (T x 3 x S x S), actions clipped as in training
        actions = np.asarray(data['actions'][i], np.float32).copy()
        actions[:, :6] = np.clip(actions[:, :6], -LIMITS, LIMITS)
        return {k: np.ascontiguousarray(data['observations'][i][k].transpose(0, 3, 1, 2)) for k in keys}, actions

    def rollouts():
        errors, grip, ms = [], [], []
        for i in range(*map(int, args.test.split(':'))):
            pixels, actions = demo(i)
            client.call('reset')
            for step in range(len(actions)):
                start = time.time()
                _, reply = client.call('infer', {k: pixels[k][step] for k in keys})
                ms.append(1000 * (time.time() - start))
                errors.append(np.abs(reply['action'] - actions[step]))
                grip.append((reply['action'][6] > 0.5) == (actions[step, 6] > 0.5))
                time.sleep(max(0.0, period - (time.time() - start)))
        status, _ = client.call('status')
        errors = np.array(errors)
        print('%3d episodes %5d rows | step %6d %4.1f updates/s loss %s | position %4.1f mm rotation %4.2f deg '
              'gripper %3.0f %% | query ms median %4.1f p90 %4.1f max %5.1f' % (
                  status['episodes'], status['rows'], status['step'], status['updates_per_s'],
                  '%.3f' % status['loss'] if status['loss'] is not None else '  -  ',
                  1000 * errors[:, :3].mean(), np.degrees(errors[:, 3:6].mean()), 100 * np.mean(grip),
                  np.median(ms), np.percentile(ms, 90), np.max(ms)), flush=True)

    rollouts()  # the starting weights
    upload = 0.0
    for i in range(*map(int, args.train.split(':'))):
        pixels, actions = demo(i)
        start = time.time()
        client.call('episode', dict(pixels, actions=actions, human=np.ones(len(actions), bool)),
                    start='human', source=data['episode_ids'][i])
        upload = time.time() - start
        rollouts()
    saved, _ = client.call('save')
    print('last episode\'s upload %.2f s; saved %s' % (upload, saved['path']))


if __name__ == '__main__':
    main()
