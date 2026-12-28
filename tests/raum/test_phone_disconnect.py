"""Real phone receiver boundary classification and CPU-only live queue draining."""
import importlib.util
import json
from pathlib import Path
import struct

import pytest


@pytest.fixture
def phone_live(monkeypatch):
    root = Path(__file__).resolve().parents[2] / 'native'
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location('_phone_disconnect_live', root / 'live.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Connection:
    def __init__(self, payload=b'', ending=None):
        self.payload = payload
        self.ending = ending
        self.closed = False

    def recv(self, size):
        if self.payload:
            result, self.payload = self.payload[:size], self.payload[size:]
            return result
        if self.ending is not None:
            raise self.ending
        return b''

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.closed = True


def packet(body):
    return struct.pack('>I', len(body)) + body


def camera_packet():
    return packet(b'\x03' + struct.pack('>IIfffff', 10, 10, 8., 8., 5., 5., 0.))


def complete_prefix():
    parts = [camera_packet()]
    for stamp, sensor in [(0, 1), (2_000_000_000, 1), (500_000_000, 0), (1_500_000_000, 0)]:
        parts.append(packet(b'\x02' + struct.pack('>QBddd', stamp, sensor, 0., 0., 1.)))
    for stamp in (750_000_000, 1_250_000_000, 3_000_000_000):
        parts.append(packet(b'\x01' + struct.pack('>QIII', stamp, 10, 10, 4) + b'jpeg'))
    return b''.join(parts)


@pytest.mark.parametrize('reset', [False, True])
def test_live_drains_only_imu_bracketed_prefix_and_records_capture_end(phone_live, tmp_path, capsys, reset):
    live = phone_live
    conn = Connection(complete_prefix(), ConnectionResetError(104, 'connection reset') if reset else None)
    recorder = live.Recorder(tmp_path / 'capture')
    handoff = live.LiveBuffer()
    report = {}
    live.receive_live(conn, recorder, handoff, report, handoff.consume)
    first, second = handoff.next_frame(), handoff.next_frame()
    assert [first[0], second[0]] == [750_000_000, 1_250_000_000]
    assert handoff.next_frame() is None and handoff.outside_imu == 1
    assert len(handoff.snapshot()) == 2 and handoff.error is None and conn.closed
    assert report['capture_complete'] is (not reset)
    session = json.loads((tmp_path / 'capture/session.json').read_text())
    assert session['packets'] == 8 and session['images'] == 3
    assert report['capture_end_reason'] == session['end_reason']
    assert ('interrupted' in capsys.readouterr().err) is reset


def test_default_receive_remains_strict_and_retains_boundary_reset_cause(phone_live, tmp_path):
    from streaming.phone import PacketBoundaryReset, receive
    original = ConnectionResetError(104, 'connection reset')
    recorder = phone_live.Recorder(tmp_path / 'strict')
    with pytest.raises(PacketBoundaryReset) as caught:
        receive(Connection(camera_packet(), original), recorder)
    assert isinstance(caught.value, ConnectionResetError) and caught.value.__cause__ is original
    summary = json.loads((tmp_path / 'strict/session.json').read_text())
    assert summary['end_reason'] == f'PacketBoundaryReset: {original}'


@pytest.mark.parametrize('kind', ['partial_header', 'partial_body', 'bad_length', 'malformed', 'callback'])
def test_other_failures_remain_fatal_to_live_handoff(phone_live, tmp_path, kind):
    live = phone_live
    payload = {'partial_header': b'\x00\x00',
               'partial_body': struct.pack('>I', 9) + b'\x03\x00',
               'bad_length': struct.pack('>I', 0),
               'malformed': packet(b'\x63'),
               'callback': camera_packet()}[kind]
    reset = ConnectionResetError(104, 'strict failure')
    conn = Connection(payload, reset if kind.startswith('partial') else None)
    handoff = live.LiveBuffer()
    recorder = live.Recorder(tmp_path / kind)
    report = {}
    def consume(event, rows):
        if kind == 'callback':
            raise reset
        handoff.consume(event, rows)
    live.receive_live(conn, recorder, handoff, report, consume)
    assert handoff.error is not None and not isinstance(handoff.error, live.PacketBoundaryReset)
    if kind.startswith('partial') or kind == 'callback':
        assert handoff.error is reset
    else:
        assert isinstance(handoff.error, ValueError)
    with pytest.raises(RuntimeError, match='Phone receiver failed') as caught:
        handoff.next_frame()
    assert caught.value.__cause__ is handoff.error
    assert report['capture_complete'] is False and conn.closed
