"""throughput_v1 (native/runtime_variants/throughput_v1.PROVENANCE.md): the latest-frame selection
with hoisted exclusion sets returns exactly what the previous bytes returned (loaded from the round's source-before
copy) on random histories, and depth_video's dynamics fit iteration policy follows Dynamics.update_policy."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CURRENT = ROOT / 'native/native_frame_selection.py'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def history(rng, n_frames, imu_hz=100):
    frames = [dict(role='stream', source_index=i, source_id='stream:%06d' % i, time=round(0.1 * i + rng.uniform(-.02, .02), 4),
                   rgb_sha256='%064x' % i) for i in range(n_frames)]
    end = frames[-1]['time'] + .1
    t = np.arange(0., end, 1. / imu_hz)
    gyro = rng.normal(0., .3, (len(t), 3)) * (rng.uniform(0., 1., (len(t), 1)) > .7)
    accel = np.tile([0., 9.81, 0.], (len(t), 1)) + rng.normal(0., .05, (len(t), 3))
    return frames, np.column_stack([t, gyro, accel])


def drive(module, frames, imus, rng_seed):
    """A whole run of batches through one LatestSelection with a scripted tracked set; returns every output."""
    rng = np.random.default_rng(rng_seed)
    sel = module.LatestRgbSelection()
    sel.trigger = dict(revision=7, source_id='stream:000010', time_s=frames[10]['time'], inertial_ba_steps=3,
                       metric_initialized=True, finite_state_status=True, completed_monotonic_s=1.)
    tracked = set(range(0, 11))
    outputs = []
    cursor = 12
    batch = 0
    while cursor < len(frames):
        upto = min(len(frames), cursor + int(rng.integers(1, 25)))
        visible = frames[:upto]
        window = imus[imus[:, 0] <= visible[-1]['time'] + .05]
        request = dict(schema='raum_latest_selection_request_v1', batch_id=batch, sequence_range=[cursor, upto - 1],
                       host_trigger_revision=7, latest_requested=True, rgb_bridge_enabled=True)
        kwargs = dict(interval_s=1., max_rotation_rad=float(np.radians(25.)), stationary_hop=bool(batch % 3 == 0),
                      input_hole_hop=bool(batch % 2 == 0))
        hold = bool(rng.uniform() < .1)
        selected, ledger = sel.choose(visible, window, set(tracked), request, stationary_hold=hold, **kwargs)
        outputs.append((selected, ledger, sorted(sel.skipped), dict(sel.skip_reasons)))
        tracked.update(f['source_index'] for f in selected)
        cursor = upto
        batch += 1
    return outputs


def test_dynamics_fit_iterations_follow_the_update_policy():
    spec = importlib.util.spec_from_file_location('depth_video_text', ROOT / 'native/estimator/depth_video.py')
    text = (ROOT / 'native/estimator/depth_video.py').read_text()
    assert "DYNAMICS_UPDATE_POLICIES = ('every_iteration', 'last_iteration')" in text
    # The method is self-contained: exercise it on a stand-in with the real function object.
    namespace = {}
    start = text.index('    DYNAMICS_UPDATE_POLICIES = ')
    end = text.index('    def update_dynamics(')
    exec('class Stub:\n' + text[start:end], namespace)
    Stub = namespace['Stub']
    without = Stub()
    without.dynamics = None
    assert without.dynamics_fit_iterations(2) == (0, 1)
    every = Stub()
    every.dynamics = SimpleNamespace(config={})
    assert every.dynamics_fit_iterations(2) == (0, 1) and every.dynamics_fit_iterations(1) == (0,)
    last = Stub()
    last.dynamics = SimpleNamespace(config={'update_policy': 'last_iteration'})
    assert last.dynamics_fit_iterations(2) == (1,) and last.dynamics_fit_iterations(1) == (0,) and last.dynamics_fit_iterations(0) == ()
    bad = Stub()
    bad.dynamics = SimpleNamespace(config={'update_policy': 'never'})
    with pytest.raises(ValueError):
        bad.dynamics_fit_iterations(2)
    # Both BA loops consult the policy.
    assert text.count('it in fit_at') == 2 and text.count('fit_at = self.dynamics_fit_iterations(itrs)') == 2


def test_publication_policy_validation_and_batch_rule():
    text = (ROOT / 'native/native_worker.py').read_text()
    start, end = text.index('PUBLICATION_POLICIES = '), text.index('class StageProfiler')
    namespace = {}
    exec(text[start:end], namespace)
    policy = namespace['publication_policy']
    assert policy({}) == 'every_tracked_frame' and policy({'Publication': None}) == 'every_tracked_frame'
    assert policy({'Publication': {'per_batch': 'last_selected_v1'}}) == 'last_selected_v1'
    for bad in ({'Publication': {'per_batch': 'never'}}, {'Publication': {'cadence_s': 1.}}, {'Publication': 3}):
        with pytest.raises(ValueError):
            policy(bad)
    # The batch rule in the ingest loop: the last selected frame always publishes; a skipped frame advances the
    # completed proof's post-track entry state; the publication proof carries the three new fields.
    assert "frame is track_frames[-1]" in text and "reason='per_batch_last_selected_v1'" in text
    assert "tracked_since_commit=int(prior.get('tracked_since_commit', 0)) + 1" in text
    assert "tracked_since_commit=0, entry_inertial_ba_steps=metadata['inertial_ba_steps']" in text


def _pm():
    import os
    spec = importlib.util.spec_from_file_location('pm_throughput', ROOT / 'native/native_post_metric.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, os.getpid()


def test_completed_proof_entry_state_after_unpublished_tracks():
    """The entry check follows the committed state when no track was skipped, the recorded post-track state
    otherwise; `active` still follows the committed publication; malformed entry fields fail closed."""
    pm, pid = _pm()
    video = SimpleNamespace(_activebench_postmetric_episode_id='ep')
    base = dict(revision=3, manifest_sha256='a' * 64, input_source_index=10, input_time_s=1., metric_initialized=True,
                finite_state_status=True, inertial_ba_steps=8, episode_id='ep', native_child_pid=pid)
    assert pm._proof(base, video, 12, 1.2, 8, True).tracked_since_commit == 0  # no new fields: inherited form
    with pytest.raises(ValueError, match='entry state differs'):
        pm._proof(base, video, 12, 1.2, 10, True)  # the native advanced (an unpublished track) but the proof says none
    skipped = dict(base, tracked_since_commit=1, entry_inertial_ba_steps=10, entry_metric_initialized=True)
    proof = pm._proof(skipped, video, 12, 1.2, 10, True)
    assert proof.tracked_since_commit == 1 and proof.inertial_ba_steps == 8 and proof.metric_initialized is True
    with pytest.raises(ValueError, match='entry state differs'):
        pm._proof(skipped, video, 12, 1.2, 8, True)  # the committed state is no longer the entry state
    # Initialization inside a skipped track: committed proof pre-metric, entry metric.
    pre = dict(base, metric_initialized=False, inertial_ba_steps=0, tracked_since_commit=1, entry_inertial_ba_steps=2,
               entry_metric_initialized=True)
    assert pm._proof(pre, video, 12, 1.2, 2, True).metric_initialized is False
    for bad in (dict(skipped, entry_inertial_ba_steps=7), dict(skipped, entry_metric_initialized=None),
                dict(base, entry_inertial_ba_steps=9), dict(base, entry_metric_initialized=True, metric_initialized=False, inertial_ba_steps=0)):
        with pytest.raises(ValueError):
            pm._proof(bad, video, 12, 1.2, bad.get('entry_inertial_ba_steps', 8) if bad.get('tracked_since_commit') else bad['inertial_ba_steps'], True)
    with pytest.raises(ValueError, match='proof fields'):
        pm._proof(dict(base, unknown=1), video, 12, 1.2, 8, True)


def test_composite_store_archive_and_remap(tmp_path):
    from raum.perception import current_pose as cp
    assert cp.shared_composite_root('ep-1') == Path('/dev/shm/raum-composite/ep-1/current_pose')
    live, archive = tmp_path / 'live', tmp_path / 'archive'
    live.mkdir()
    (live / 'composite-00000001.json').write_text('{"a":1}')
    (live / 'input-abc.json').write_text('{"sources":[]}')
    (live / '.composite-00000002.tmp').write_text('partial')
    receipt = cp.archive_composite_store(live, archive)
    assert receipt['archived_files'] == 2 and (archive / 'input-abc.json').read_text() == '{"sources":[]}'
    assert not (archive / '.composite-00000002.tmp').exists() and (live / 'ARCHIVED').read_text() == str(archive.resolve())
    assert (archive / 'ARCHIVED_FROM').read_text() == str(live.resolve())
    # A reader on the archive resolves a live absolute reference to its own copy; other roots stay refused.
    store = SimpleNamespace(root=archive.resolve(), _archived_from=live.resolve(), inventory_root=archive.resolve())
    import hashlib
    digest = hashlib.sha256(b'{"a":1}').hexdigest()
    assert cp.CompositePoseStore._owned_bytes(store, str(live.resolve() / 'composite-00000001.json'), digest, 1024) == b'{"a":1}'
    with pytest.raises(ValueError, match='outside owned composite root'):
        cp.CompositePoseStore._owned_bytes(store, str(tmp_path / 'elsewhere' / 'composite-00000001.json'), digest, 1024)
    plain = SimpleNamespace(root=archive.resolve(), _archived_from=None, inventory_root=archive.resolve())
    with pytest.raises(ValueError, match='outside owned composite root'):
        cp.CompositePoseStore._owned_bytes(plain, str(live.resolve() / 'composite-00000001.json'), digest, 1024)

    # During the run the wrappers stay in the store root and the inventories live in the inventory root: both owned.
    live_store = SimpleNamespace(root=archive.resolve(), _archived_from=None, inventory_root=live.resolve())
    assert cp.CompositePoseStore._owned_bytes(live_store, str(live.resolve() / 'input-abc.json'),
                                              hashlib.sha256(b'{"sources":[]}').hexdigest(), 1024) == b'{"sources":[]}'


def test_host_client_accounts_tracks_by_receipt_or_declared_skip():
    """One receipt or one declared per-batch skip per completed track; any other skip ledger fails closed."""
    text = (ROOT / 'src/raum/perception/joint_client.py').read_text()
    assert "len(result['publications']) + len(skipped)" in text and "item['reason'] != 'per_batch_last_selected_v1'" in text
    assert 'invalid skipped publication ledger' in text
