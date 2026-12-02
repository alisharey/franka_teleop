#!/usr/bin/env python3
"""EdgeTAM tracking for the robot bridge on another PC (bridge.py --tracker <this PC>): frames in, masks out.

    bridge.py -> ('frame', stamp, JPEG) for each new static-camera frame while an object is selected
              -> ('start', u, v) a click (pixels of that camera), ('clear',)
    here      -> ('mask', stamp, bit-packed mask, (h, w), EdgeTAM ms, tracked fps) for each tracked frame

Tracking is tools/click_to_move/tracker.py's Tracker, on the newest frame received (frames that arrive while it works on
one are dropped, as on the robot PC). One bridge at a time. The depth stays on the robot PC: the bridge lifts each mask
with the depth of the frame of the same stamp.

    python tracker_server.py --port 47912         (HF_HOME with yonigozlan/EdgeTAM-hf; started by robot_bridge.sh)
"""
import argparse
import threading
import time
from multiprocessing import AuthenticationError
from multiprocessing.connection import Listener

import cv2
import numpy as np

from tracker import Tracker

AUTHKEY = b'franka-tracker'
NO_DEPTH, NO_K = np.zeros((1, 1), np.uint16), np.eye(3)     # (Tracker wants them; the bridge has the real ones)


class Frames:
    """The newest received frame, as Tracker's frame source."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rgb, self.stamp = None, None

    def put(self, stamp, jpg):
        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        with self.lock:
            self.rgb, self.stamp = bgr[:, :, ::-1].copy(), stamp

    def clear(self):
        with self.lock:
            self.rgb, self.stamp = None, None

    def __call__(self, cam):
        with self.lock:
            return self.rgb, NO_DEPTH, NO_K, self.stamp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=47912)
    args = p.parse_args()
    frames = Frames()
    tracker = Tracker(frames)
    while not tracker.ready and tracker.error is None:
        time.sleep(0.2)
    if tracker.error:
        raise SystemExit(tracker.error)
    listener = Listener(('0.0.0.0', args.port), authkey=AUTHKEY)
    print('tracker serving on port %d' % args.port, flush=True)
    while True:
        try:
            conn = listener.accept()
        except (OSError, EOFError, AuthenticationError) as error:          # (a probe, a wrong key: it goes on)
            print('connection refused: %r' % error, flush=True)
            continue
        print('bridge connected', flush=True)
        send_lock, alive = threading.Lock(), [True]

        def reply():
            last = None
            while alive[0]:
                result = tracker.latest()
                if result is None or result['stamp'] == last:
                    time.sleep(0.002)
                    continue
                last = result['stamp']
                mask = result['mask']
                try:
                    with send_lock:
                        conn.send(('mask', result['stamp'], np.packbits(mask).tobytes(), mask.shape, tracker.ms, tracker.fps))
                except (OSError, EOFError):
                    return
        threading.Thread(target=reply, daemon=True).start()
        while True:
            try:
                message = conn.recv()
            except (EOFError, OSError):
                break
            if message[0] == 'frame':
                frames.put(message[1], message[2])
            elif message[0] == 'start':              # prompted on the first frame that arrives after the click
                frames.clear()
                tracker.start('static', message[1], message[2])
            elif message[0] == 'clear':
                tracker.clear()
                frames.clear()
        alive[0] = False
        tracker.clear()
        print('bridge disconnected', flush=True)


if __name__ == '__main__':
    main()
