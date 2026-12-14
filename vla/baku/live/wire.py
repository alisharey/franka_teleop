"""Messages between the robot PC (actor) and the learner, as live-imitation's wire.py: one TCP connection; a message is
an 8-byte length, a JSON header and the raw bytes of its numpy arrays (the header lists their names, types, shapes)."""
import json
import socket
import struct
import threading

import numpy as np


def send(sock, header, arrays=None):
    arrays = {name: np.ascontiguousarray(a) for name, a in (arrays or {}).items()}
    head = json.dumps(dict(header, arrays=[[name, a.dtype.str, a.shape] for name, a in arrays.items()])).encode()
    body = b''.join([struct.pack('<I', len(head)), head] + [a.tobytes() for a in arrays.values()])
    sock.sendall(struct.pack('<Q', len(body)) + body)  # one write per message


def _read(sock, n):
    data, got = bytearray(n), 0
    while got < n:
        count = sock.recv_into(memoryview(data)[got:])
        if count == 0:
            raise ConnectionError('the other side closed the connection')
        got += count
    return data


def recv(sock):
    body = _read(sock, struct.unpack('<Q', _read(sock, 8))[0])
    offset = 4 + struct.unpack_from('<I', body)[0]
    header = json.loads(bytes(body[4:offset]))
    arrays = {}
    for name, dtype, shape in header.pop('arrays'):
        arrays[name] = np.frombuffer(body, dtype, int(np.prod(shape)), offset).reshape(shape)
        offset += arrays[name].nbytes
    return header, arrays


class Client:
    """The actor's side: one request and its reply at a time; an error on the learner is raised here."""

    def __init__(self, host, port, token):
        self.sock = socket.create_connection((host, port), timeout=120)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.lock = threading.Lock()
        self.call('hello', token=token)

    def call(self, op, arrays=None, **header):
        with self.lock:
            send(self.sock, dict(header, op=op), arrays)
            reply, arrays = recv(self.sock)
        if 'error' in reply:
            raise RuntimeError('learner: %s' % reply['error'])
        return reply, arrays
