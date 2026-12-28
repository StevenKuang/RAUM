"""Bounded RGB continuity, independent host validation and original identities."""
import copy
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raum.policy.joint import JointSensorConsumer
from raum.perception.joint_client import JointNativeWorkerClient
from raum.perception.worker_client import NativeWorkerError


SPEC = importlib.util.spec_from_file_location('rgb_continuity_native',
    Path(__file__).resolve().parents[2] / 'native/native_frame_selection.py')
NATIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NATIVE)


def selection(times, *, bridge=True, active=True, tracked=(0,), imu_end=None, hold=False, interval=1., rows=None,
              max_rotation=None, hop=False, hole=False):
    frames = [dict(source_id='s%d' % i, source_index=i, time=float(t),
        rgb_sha256=hashlib.sha256(str(i).encode()).hexdigest(), role='stream') for i, t in enumerate(times)]
    if rows is None:
        rows = np.zeros((2, 7), dtype=np.float64)
        rows[-1, 0] = times[-1] if imu_end is None else imu_end
    native = NATIVE.LatestRgbSelection()
    native.observe_completed(dict(metric_initialized=True, inertial_ba_steps=3,
        finite_state_status=True, current_pose_c2w_cv=np.eye(4).tolist(),
        current_pose_source_id='s0', current_pose_time_s=times[0], completed_monotonic_s=10.), 1)
    request = dict(schema='raum_latest_selection_request_v1', batch_id=1,
        sequence_range=[1, len(times)], host_trigger_revision=1 if active else None, latest_requested=active)
    if bridge is not None:
        request['rgb_bridge_enabled'] = bridge
    host = JointSensorConsumer.__new__(JointSensorConsumer)
    host.config = dict(rgb_bridge_enabled=bool(bridge))
    host.client = SimpleNamespace(rgb_bridge_interval_s=interval, rgb_bridge_max_rotation_rad=max_rotation,
                                  rgb_bridge_stationary_hop=hop, rgb_bridge_input_hole_hop=hole)
    host.sources = {f['source_id']:dict(f) for f in frames}
    host.rows = rows.tolist()
    host.last_measurement = float(rows[-1, 0] + .01)
    host.latest_trigger = copy.deepcopy(native.trigger)
    host.latest_tracked = {'s%d' % i for i in tracked}
    host.latest_skipped = set()
    host.record = lambda value: None
    host._batch_motion_request = dict(mode='stationary_hold') if hold else None
    picked, ledger = native.choose(frames, rows, set(tracked), request, stationary_hold=hold, interval_s=interval,
                                   max_rotation_rad=max_rotation, stationary_hop=hop, input_hole_hop=hole)
    completed = set(tracked) | {f['source_index'] for f in picked}
    native.complete(ledger, frames, completed)
    ledger['snapshot_time_s'] = host.last_measurement
    return host, native, frames, rows, request, picked, ledger


@pytest.mark.parametrize('interval', [.5, 1.])
@pytest.mark.parametrize('times,expected,reason', [
    ([0., .5, 1.], [2], 'within_interval'),
    ([0., .5, 1.5, 2.], [1, 2], 'bounded_catchup'),
    ([0., .5, 1., 1.5, 2.], [2, 4], 'midpoint_bridge'),
    ([0., .2, .8, 1.2, 1.6], [2, 4], 'midpoint_bridge'),
    ([0., 1.5], [], 'unbridgeable_input_gap'),
    ([0., 1., 2.001], [1], 'unbridgeable_input_gap'),
    ([0., .94, 1.04, 1.99], [1, 2], 'bounded_catchup'),
    ([0., .8, 2.5], [1], 'unbridgeable_input_gap'),
    ([0., .1, .2, 3.], [2], 'unbridgeable_input_gap'),
    ([0., np.nextafter(1., np.inf), 2.], [], 'unbridgeable_input_gap'),
])
def test_bounded_midpoint_and_gap_boundaries(times, expected, reason, interval):
    times = [stamp * interval for stamp in times]
    host, _, frames, rows, request, picked, ledger = selection(times,interval=interval)
    assert [f['source_index'] for f in picked] == expected
    assert len(picked) <= 2 and len({f['source_id'] for f in picked}) == len(picked)
    assert all(a['time'] < b['time'] for a, b in zip(picked, picked[1:]))
    assert ledger['selection_reason'] == reason
    assert ledger['completed_source_gap_s'] == times[-1] - times[0]
    assert ledger['selected_step_gaps_s'] == np.diff([times[0]]+[times[i] for i in expected]).tolist()
    assert all(0 < gap <= interval for gap in ledger['selected_step_gaps_s'])
    assert ledger['rgb_bridge_interval_s'] == interval
    assert ledger['remaining_eligible_gap_s'] == times[-1] - (times[expected[-1]] if expected else times[0])
    assert ledger['raw_imu_sha256'] == hashlib.sha256(rows.tobytes()).hexdigest()
    assert ledger['raw_imu_count'] == len(rows)
    host._validate_selection(ledger, request)
    assert host.latest_tracked | host.latest_skipped | {f['source_id'] for f in ledger['pending']} == {f['source_id'] for f in frames}
    assert not host.latest_tracked & host.latest_skipped


def test_previous_completed_source_not_initial_trigger_or_retained_frame():
    host, _, _, _, request, picked, ledger = selection([0., .4, .9, 1.1, 1.8], tracked=(0, 1))
    assert [f['source_index'] for f in picked] == [3, 4]
    assert ledger['completed_source_gap_s'] == 1.8 - .4
    host._validate_selection(ledger, request)


@pytest.mark.parametrize('flag', [None, False])
@pytest.mark.parametrize('interval', [.5, 1.])
def test_default_single_latest_and_legacy_ledger_unchanged(flag,interval):
    host, _, _, _, request, picked, ledger = selection([0., .5, 1.5, 2.], bridge=flag,interval=interval)
    assert [f['source_index'] for f in picked] == [3]
    assert 'selection_reason' not in ledger and 'completed_source_gap_s' not in ledger
    assert 'selected_step_gaps_s' not in ledger and 'remaining_eligible_gap_s' not in ledger
    assert 'rgb_bridge_interval_s' not in ledger
    host._validate_selection(ledger, request)


@pytest.mark.parametrize('interval', [.5, 1.])
def test_initialization_fifo_and_full_imu_unchanged_with_bridge_enabled(interval):
    host, _, _, rows, request, picked, ledger = selection([0., .3, .8, 1.2, 1.6], active=False,interval=interval)
    assert [f['source_index'] for f in picked] == [1, 2, 3, 4]
    assert ledger['selection_reason'] == 'initialization_fifo'
    assert ledger['completed_source_gap_s'] is None and not ledger['skipped']
    assert ledger['raw_imu_sha256'] == hashlib.sha256(rows.tobytes()).hexdigest()
    host._validate_selection(ledger, request)


def test_future_imu_unbracketed_rgb_stays_pending_with_original_identity():
    host, _, frames, _, request, picked, ledger = selection([0., .8, 1.6, 1.7], imu_end=1.6)
    assert [f['source_index'] for f in picked] == [1, 2]
    assert ledger['pending'] == [NATIVE.LatestRgbSelection.identity(frames[3])]
    host._validate_selection(ledger, request)


@pytest.mark.parametrize('interval', [.5, 1.])
def test_stationary_hold_keeps_original_skip_contract(interval):
    host, _, _, _, request, picked, ledger = selection([0., .8, 1.6], hold=True,interval=interval)
    assert picked == [] and ledger['selection_reason'] == 'stationary_hold'
    assert all(f['reason'] == 'stationary_after_native_planning' for f in ledger['skipped'])
    host._validate_selection(ledger, request)


@pytest.mark.parametrize('mutation', ['hash', 'reason', 'gap', 'missing_gap', 'skip_reason',
    'partition', 'imu', 'order', 'extra', 'flag', 'nonboolean_result', 'wrong_midpoint'])
def test_host_rejects_forged_bridge_ledgers(mutation):
    host, _, frames, _, request, _, ledger = selection([0., .2, .8, 1.2, 1.6])
    if mutation == 'hash':
        ledger['selected'][0]['rgb_sha256'] = 'forged'
    elif mutation == 'reason':
        ledger['selection_reason'] = 'within_interval'
    elif mutation == 'gap':
        ledger['completed_source_gap_s'] = 1.
    elif mutation == 'missing_gap':
        del ledger['completed_source_gap_s']
    elif mutation == 'skip_reason':
        ledger['skipped'][0]['reason'] = 'unrecorded_drop'
    elif mutation == 'partition':
        ledger['deliberately_skipped'].append(ledger['selected'][0])
    elif mutation == 'imu':
        ledger['raw_imu_sha256'] = 'forged'
    elif mutation == 'order':
        ledger['selected'].reverse()
    elif mutation == 'extra':
        ledger['selected'].insert(0, NATIVE.LatestRgbSelection.identity(frames[1]))
    elif mutation == 'flag':
        request['rgb_bridge_enabled'] = False
        ledger['rgb_bridge_enabled'] = False
    elif mutation == 'nonboolean_result':
        ledger['rgb_bridge_enabled'] = 1
    elif mutation == 'wrong_midpoint':
        # Forge a fully consistent partition around a different real source.
        ledger['selected'][0] = NATIVE.LatestRgbSelection.identity(frames[3])
        ids = {0, 3, 4}
        ledger['completed_tracked'] = [NATIVE.LatestRgbSelection.identity(f) for f in frames if f['source_index'] in ids]
        ledger['deliberately_skipped'] = [dict(NATIVE.LatestRgbSelection.identity(f), reason='superseded_before_tracking')
            for f in frames if f['source_index'] not in ids]
        ledger['skipped'] = copy.deepcopy(ledger['deliberately_skipped'])
    with pytest.raises(ValueError):
        host._validate_selection(ledger, request)


@pytest.mark.parametrize('flag', [1, 'true', None])
def test_native_rejects_nonboolean_bridge_flag(flag):
    _, native, frames, rows, request, _, _ = selection([0., .8, 1.6])
    request['rgb_bridge_enabled'] = flag
    with pytest.raises(ValueError, match='invalid latest selection request'):
        native.choose(frames, rows, {0}, request)


def test_nonmonotonic_selected_time_is_not_silently_rebased():
    with pytest.raises(ValueError, match='follow the last completed track'):
        selection([1., .8])


def test_empty_eligible_batch_reports_no_new_rgb_without_changing_partition():
    host, _, _, _, request, picked, ledger = selection([0., .8], tracked=(0, 1))
    assert picked == [] and ledger['selection_reason'] == 'no_eligible_rgb'
    assert ledger['completed_source_gap_s'] is None
    host._validate_selection(ledger, request)


def test_bridge_requires_completed_finite_inertial_trigger():
    _, _, frames, rows, request, _, _ = selection([0., .8, 1.6])
    native = NATIVE.LatestRgbSelection()
    native.observe_completed(dict(metric_initialized=True, inertial_ba_steps=0,
        finite_state_status=True, current_pose_c2w_cv=np.eye(4).tolist()), 1)
    with pytest.raises(ValueError, match='matching completed native ready trigger'):
        native.choose(frames, rows, {0}, request)


def test_later_batch_never_reuses_skipped_or_completed_sources():
    host, native, frames, rows, request, _, ledger = selection([0., .2, .8, 1.2, 1.6])
    host._validate_selection(ledger, request)
    for index, stamp in [(5, 2.2), (6, 2.8)]:
        frame = dict(source_id='s%d' % index, source_index=index, time=stamp,
            rgb_sha256=hashlib.sha256(str(index).encode()).hexdigest(), role='stream')
        frames.append(frame)
        host.sources[frame['source_id']] = dict(frame)
    rows[-1, 0] = 2.8
    host.rows = rows.tolist()
    host.last_measurement = 2.81
    request = dict(request, batch_id=2, sequence_range=[6, 7])
    picked, ledger = native.choose(frames, rows, {0, 2, 4}, request)
    assert [f['source_index'] for f in picked] == [5, 6]
    native.complete(ledger, frames, {0, 2, 4, 5, 6})
    ledger['snapshot_time_s'] = host.last_measurement
    host._validate_selection(ledger, request)
    assert host.latest_skipped == {'s1', 's3'}


def next_batch(host, native, frames, rows, request):
    tracked = {host.sources[sid]['source_index'] for sid in host.latest_tracked}
    picked, ledger = native.choose(frames, rows, tracked, request,
        interval_s=getattr(host.client,'rgb_bridge_interval_s',1.))
    native.complete(ledger, frames, tracked | {f['source_index'] for f in picked})
    ledger['snapshot_time_s'] = host.last_measurement
    host._validate_selection(ledger, request)
    return picked, ledger


@pytest.mark.parametrize('interval', [.5, 1.])
def test_long_backlog_catches_up_across_batches_without_losing_pending_or_reusing_history(interval):
    times = (np.arange(0., 4.75, .25) * interval).tolist()
    host, native, frames, rows, request, picked, ledger = selection(times,interval=interval)
    assert [f['time'] for f in picked] == [interval, 2.*interval]
    host._validate_selection(ledger, request)
    assert {f['source_id'] for f in ledger['pending']} == {f['source_id'] for f in frames if f['time'] > 2.*interval}
    seen = {f['source_id'] for f in picked}
    picked, ledger = next_batch(host, native, frames, rows, dict(request, batch_id=2))
    assert [f['time'] for f in picked] == [3.*interval, 4.*interval]
    assert not seen & {f['source_id'] for f in picked}
    assert ledger['selected_step_gaps_s'] == [interval, interval] and ledger['remaining_eligible_gap_s'] == .5*interval
    seen.update(f['source_id'] for f in picked)
    picked, ledger = next_batch(host, native, frames, rows, dict(request, batch_id=3))
    assert [f['time'] for f in picked] == [4.5*interval] and not seen & {f['source_id'] for f in picked}
    assert ledger['selected_step_gaps_s'] == [.5*interval] and ledger['remaining_eligible_gap_s'] == 0.
    assert not ledger['pending'] and host.latest_tracked | host.latest_skipped == set(host.sources)
    assert ledger['raw_imu_sha256'] == hashlib.sha256(rows.tobytes()).hexdigest()


@pytest.mark.parametrize('interval', [.5, 1.])
def test_real_input_gap_allows_reachable_prefix_then_stays_explicitly_blocked(interval):
    host, native, frames, rows, request, picked, ledger = selection(
        [stamp*interval for stamp in [0., .5, 1.7, 2.5]],interval=interval)
    assert [f['time'] for f in picked] == [.5*interval] and not ledger['skipped']
    assert ledger['selection_reason'] == 'unbridgeable_input_gap'
    host._validate_selection(ledger, request)
    pending = copy.deepcopy(ledger['pending'])
    for batch in (2, 3):
        picked, ledger = next_batch(host, native, frames, rows, dict(request, batch_id=batch))
        assert not picked and not ledger['skipped']
        assert ledger['selection_reason'] == 'unbridgeable_input_gap'
        assert ledger['selected_step_gaps_s'] == [] and ledger['remaining_eligible_gap_s'] == 2.*interval
        assert ledger['pending'] == pending and host.latest_tracked == {'s0', 's1'}
        assert ledger['raw_imu_count'] == len(rows)
        assert ledger['raw_imu_sha256'] == hashlib.sha256(rows.tobytes()).hexdigest()


@pytest.mark.parametrize('mutation', ['steps', 'missing_steps', 'remaining', 'missing_remaining',
    'force_latest', 'skip_future', 'lose_pending', 'boolean_step', 'boolean_remaining'])
def test_independent_host_rejects_forged_catchup_or_pending_progress(mutation):
    host, _, frames, _, request, _, ledger = selection([0., .5, 1., 1.5, 2., 2.5, 3.])
    if mutation == 'steps':
        ledger['selected_step_gaps_s'] = [.5, 1.]
    elif mutation == 'missing_steps':
        del ledger['selected_step_gaps_s']
    elif mutation == 'remaining':
        ledger['remaining_eligible_gap_s'] = 0.
    elif mutation == 'missing_remaining':
        del ledger['remaining_eligible_gap_s']
    elif mutation == 'boolean_step':
        ledger['selected_step_gaps_s'][0] = True
    elif mutation == 'boolean_remaining':
        ledger['remaining_eligible_gap_s'] = True
    elif mutation == 'force_latest':
        # A self-consistent terminal partition cannot justify an over-one-second step.
        ledger['selected'] = [NATIVE.LatestRgbSelection.identity(frames[-1])]
        ledger['completed_tracked'] = [NATIVE.LatestRgbSelection.identity(frames[i]) for i in (0, 6)]
        ledger['deliberately_skipped'] = [dict(NATIVE.LatestRgbSelection.identity(f), reason='superseded_before_tracking') for f in frames[1:-1]]
        ledger['skipped'] = copy.deepcopy(ledger['deliberately_skipped'])
        ledger.update(completed_track_count=2, skipped_rgb_count=5, pending_rgb_count=0,
                      pending=[], selected_step_gaps_s=[3.], remaining_eligible_gap_s=0.)
    elif mutation == 'skip_future':
        future = ledger['pending'].pop()
        future['reason'] = 'superseded_before_tracking'
        ledger['skipped'].append(future)
        ledger['deliberately_skipped'].append(future)
        ledger['skipped_rgb_count'] += 1
        ledger['pending_rgb_count'] -= 1
    elif mutation == 'lose_pending':
        ledger['pending'].pop()
        ledger['pending_rgb_count'] -= 1
    with pytest.raises(ValueError):
        host._validate_selection(ledger, request)


def test_midpoint_counterexample_catches_up_instead_of_crossing_one_second():
    host, native, frames, rows, request, picked, ledger = selection([0., .94, 1.04, 1.99])
    assert [f['time'] for f in picked] == [.94, 1.04]
    assert ledger['pending'] == [NATIVE.LatestRgbSelection.identity(frames[-1])]
    host._validate_selection(ledger, request)
    picked, ledger = next_batch(host, native, frames, rows, dict(request, batch_id=2))
    assert [f['time'] for f in picked] == [1.99]
    assert ledger['selection_reason'] == 'within_interval' and not ledger['pending']


@pytest.mark.parametrize('invalid', [True, False, None, '0.5', -1., 0., 3.5, float('nan'), float('inf'), np.float64(.5)])
def test_native_bridge_interval_is_an_explicit_supported_scalar(invalid):
    _, native, frames, rows, request, _, _ = selection([0., .25, .5])
    with pytest.raises(ValueError,match='RGB bridge interval'):
        native.choose(frames,rows,{0},request,interval_s=invalid)


def test_omitted_native_interval_keeps_legacy_one_second_bridge():
    _, native, frames, rows, request, picked, ledger = selection([0., .5, 1., 1.5, 2.])
    fresh = NATIVE.LatestRgbSelection()
    fresh.trigger = copy.deepcopy(native.trigger)
    default_picked, default_ledger = fresh.choose(frames,rows,{0},request)
    assert default_picked == picked and default_ledger['rgb_bridge_interval_s'] == 1.
    for key in ('selection_reason','selected_step_gaps_s','remaining_eligible_gap_s'):
        assert default_ledger[key] == ledger[key]


@pytest.mark.parametrize('interval', [.5,1.])
@pytest.mark.parametrize('forged', ['missing',True,False,None,'0.5',.25,'other'])
def test_host_bridge_interval_is_authenticated_against_initialized_client(interval,forged):
    host, _, _, _, request, _, ledger = selection([0.,.25,.5],interval=interval)
    if forged == 'missing': ledger.pop('rgb_bridge_interval_s')
    else: ledger['rgb_bridge_interval_s'] = 1.5-interval if forged == 'other' else forged
    with pytest.raises(ValueError,match='bridge interval'):
        host._validate_selection(ledger,request)


def test_only_legacy_host_without_gaussian_owner_can_fall_back_to_one_second():
    host, _, _, _, request, _, ledger = selection([0.,.5,1.])
    del host.client
    host._validate_selection(ledger,request)
    host, _, _, _, request, _, ledger = selection([0.,.5,1.])
    del host.client
    host.config['gaussian_surface'] = True
    with pytest.raises(ValueError,match='bridge interval'):
        host._validate_selection(ledger,request)


def bridge_client(tmp_path,online=True):
    client = JointNativeWorkerClient.__new__(JointNativeWorkerClient)
    client.output_dir, client.config_path, client.buffer, client.seed = tmp_path,'unused',32,1
    client.depth_validity_policy, client.rgb_timing_policy, client.rgb_queue_policy = (
        'native_zero_disparity_unknown_v1','uniform_10hz_v1','fifo')
    client.motion_policy,client.kinematic_export_policy = 'none','none'
    client.preset = 'activebench_sync_v1' if online else 'activebench_frontend_only_v1'
    client.online_gaussian_mapping,client.episode_id,client.init_timeout_s = online,'episode',1.
    response = dict(preset=client.preset,online_gaussian_mapping=online,pgba=False,
        parallel_mapping=False,fill_current_pose=False,setup_prewarmed=True,
        publication_mode='joint_components_v1',episode_id='episode',
        joint_state_root=str(tmp_path/'native/joint_state'),
        depth_validity_policy=client.depth_validity_policy,component_schema='raum_joint_components_v2',
        capabilities={'estimated_valid_depth_mask_v1':True})
    client._request = lambda *args,**kwargs: response
    return client,response


@pytest.mark.parametrize('interval',[.5,1.,1])
def test_online_client_initialization_negotiates_bridge_interval(tmp_path,interval):
    client,response = bridge_client(tmp_path)
    response['rgb_bridge_interval_s'] = interval
    client._initialize(dict(synthesis='causal_delayed_centered_v2',config={'frequency':100}))
    assert client.initialized is True and client.rgb_bridge_interval_s == interval
    assert type(client.rgb_bridge_interval_s) is float


@pytest.mark.parametrize('invalid',['missing',True,False,None,'0.5',-1.,0.,3.5,float('nan'),float('inf')])
def test_online_client_rejects_missing_or_malformed_bridge_interval(tmp_path,invalid):
    client,response = bridge_client(tmp_path)
    if invalid != 'missing': response['rgb_bridge_interval_s'] = invalid
    with pytest.raises(NativeWorkerError,match='bridge interval negotiation'):
        client._initialize(dict(synthesis='causal_delayed_centered_v2',config={'frequency':100}))
    assert not hasattr(client,'rgb_bridge_interval_s')


@pytest.mark.parametrize('reported',['missing',.5,True,'forged'])
def test_non_gaussian_client_keeps_one_second_cadence(tmp_path,reported):
    client,response = bridge_client(tmp_path,online=False)
    if reported != 'missing': response['rgb_bridge_interval_s'] = reported
    client._initialize(dict(synthesis='causal_delayed_centered_v2',config={'frequency':100}))
    assert client.initialized and client.rgb_bridge_interval_s == 1.


def worker_init_ast():
    path = Path(SPEC.origin).with_name('native_worker.py')
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name == 'NativeWorker')
    return path,next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name == 'init')


@pytest.mark.parametrize('shared',[False,True])
@pytest.mark.parametrize('cadence',[None,'post_metric_completed_1s_v1','post_metric_completed_0p5s_v1'])
def test_worker_interval_derives_only_from_validated_shared_surface_settings(shared,cadence,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(SPEC.origin).parent))
    from native_post_metric import validate_config
    config = {} if cadence is None else dict(Tracking=dict(post_metric_backend_policy='completed_full_v1',
        motion_filter=dict(post_metric_temporal_policy=cadence)))
    settings = validate_config(config)
    path,init = worker_init_ast()
    assignment = next(node for node in init.body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Attribute) and target.attr == 'rgb_bridge_interval_s' for target in node.targets))
    owner = SimpleNamespace(shared_surface=shared,post_metric_settings=settings)
    # The actual derivation has no request/config override and imports no estimator.
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),str(path),'exec'),{'self':owner})
    expected = .5 if shared and cadence == 'post_metric_completed_0p5s_v1' else 1.
    assert owner.rgb_bridge_interval_s == expected


@pytest.mark.parametrize('shared,joint',[(False,False),(False,True),(True,False),(True,True)])
def test_worker_exports_interval_only_for_shared_joint_owner(shared,joint):
    path,init = worker_init_ast()
    blocks = [node for node in init.body if isinstance(node,ast.If) and isinstance(node.test,ast.Name)
        and node.test.id == 'joint' and any(isinstance(child,ast.Subscript)
            and isinstance(child.slice,ast.Constant) and child.slice.value == 'rgb_bridge_interval_s'
            for child in ast.walk(node))]
    assert len(blocks) == 2
    owner = SimpleNamespace(shared_surface=shared,rgb_bridge_interval_s=.5,rgb_bridge_max_rotation_rad=None,
        rgb_bridge_stationary_hop=False,rgb_bridge_input_hole_hop=False,publication_mode='joint_components_v1',content_audit_policy='full',
        joint_publisher=SimpleNamespace(root=Path('/unused/joint_state')))
    context = dict(self=owner,joint=joint,episode_id='episode',settings={},result={})
    exec(compile(ast.Module(body=blocks,type_ignores=[]),str(path),'exec'),context)
    for name in ('settings','result'):
        assert ('rgb_bridge_interval_s' in context[name]) is (shared and joint)
        if shared and joint: assert context[name]['rgb_bridge_interval_s'] == .5
        assert 'rgb_bridge_max_rotation_rad' not in context[name]  # unset bound keeps the original contract
        assert 'rgb_bridge_stationary_hop' not in context[name]
        assert 'rgb_bridge_input_hole_hop' not in context[name]  # unset hop keeps the original contract


def test_worker_normal_and_stationary_selection_use_same_initialized_interval():
    path = Path(SPEC.origin).with_name('native_worker.py')
    calls = [node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node,ast.Call)
        and isinstance(node.func,ast.Attribute) and node.func.attr == 'choose'
        and isinstance(node.func.value,ast.Attribute) and node.func.value.attr == 'latest_selection']
    assert len(calls) == 2
    for call in calls:
        interval = next(keyword.value for keyword in call.keywords if keyword.arg == 'interval_s')
        assert isinstance(interval,ast.Attribute) and interval.attr == 'rgb_bridge_interval_s'


@pytest.mark.parametrize('capacity', [1200, 1201, 3000])
@pytest.mark.parametrize('delta', [0, 1])
@pytest.mark.parametrize('stationary', [False, True])
def test_actual_native_history_boundary_before_selection(capacity, delta, stationary, monkeypatch):
    import sys
    path = Path(SPEC.origin).with_name('native_worker.py')
    spec = importlib.util.spec_from_file_location('_capacity_boundary_worker', path)
    native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    owner = native.NativeWorker()
    owner.max_rgb_inventory, owner.rgb_queue_policy = capacity, 'latest_after_metric_init_v1'
    frames, calls = [None]*(capacity+delta), []
    class SelectedBoundary(Exception):
        pass
    def choose(*args, **kwargs):
        calls.append(len(args[0]))
        raise SelectedBoundary()
    owner.history = SimpleNamespace(frames=[], stage=lambda *args: ([], frames, None, None, {}),
                                    trackable=lambda *args: [])
    owner.latest_selection = SimpleNamespace(choose=choose)
    owner.recovery = SimpleNamespace(set_epoch=lambda *args: None)
    if stationary:
        owner.motion_policy = 'motion_gated_after_planning_v1'
        owner.validate_motion_request = lambda value: dict(mode='stationary_hold')
    monkeypatch.setitem(sys.modules, 'reconstruct', SimpleNamespace(prepare_image=object()))
    monkeypatch.setitem(sys.modules, 'estimator', SimpleNamespace(Estimator=object()))
    request = dict(frames=[], imu_samples=[], snapshot_time_s=1., selection_request={}, motion_request={})
    with pytest.raises(ValueError if delta else SelectedBoundary):
        owner._ingest(request, joint=True)
    assert calls == ([] if delta else [capacity])


@pytest.mark.parametrize('yaw_rate_deg,expected,reason', [
    (5., [12], 'within_interval'),          # slow turn: the 3 s hop stays within the bound
    (20., [5, 10], 'bounded_catchup'),      # in-place scan: 1.25 s / 25° hops (bound 26°)
    (200., [1, 2], 'bounded_catchup'),      # faster than the bound per frame: next exposure
])
def test_rotation_bound_shortens_bridge_steps_over_a_turn(yaw_rate_deg, expected, reason):
    times = [.25 * i for i in range(13)]
    rows = np.zeros((301, 7))
    rows[:, 0] = np.linspace(0., 3., 301)
    rows[:, 2] = np.radians(yaw_rate_deg)
    bound = float(np.radians(26.))
    host, _, _, _, request, picked, ledger = selection(times, interval=3., rows=rows, max_rotation=bound)
    assert [f['source_index'] for f in picked] == expected and ledger['selection_reason'] == reason
    assert ledger['rgb_bridge_max_rotation_rad'] == bound
    host._validate_selection(ledger, request)
    forged = dict(ledger, rgb_bridge_max_rotation_rad=None)
    host, *_ = selection(times, interval=3., rows=rows, max_rotation=bound)
    with pytest.raises(ValueError, match='rotation bound'):
        host._validate_selection(forged, request)


@pytest.mark.parametrize('moving,expected,reason', [
    (False, [18], 'stationary_hop'),     # 4.5 s gap without camera motion: newest frame only
    (True, [9, 18], 'midpoint_bridge'),  # a start/stop acceleration keeps the original bridge
])
def test_stationary_hop_skips_bridge_frames_only_without_motion(moving, expected, reason):
    times = [.25 * i for i in range(19)]
    rows = np.zeros((451, 7))
    rows[:, 0] = np.linspace(0., 4.5, 451)
    rows[:, 5] = 9.81 + np.random.default_rng(0).normal(0., .02, len(rows))
    if moving:
        rows[200:210, 6] += .5
    host, _, _, _, request, picked, ledger = selection(times, interval=3., rows=rows, hop=True)
    assert [f['source_index'] for f in picked] == expected and ledger['selection_reason'] == reason
    assert ledger['rgb_bridge_stationary_hop'] is True
    host._validate_selection(ledger, request)
    forged = {k: v for k, v in ledger.items() if k != 'rgb_bridge_stationary_hop'}
    host, *_ = selection(times, interval=3., rows=rows, hop=True)
    with pytest.raises(ValueError, match='stationary hop'):
        host._validate_selection(forged, request)


def test_stationary_hop_unset_keeps_the_original_bridge():
    times = [.25 * i for i in range(19)]
    rows = np.zeros((451, 7))
    rows[:, 0] = np.linspace(0., 4.5, 451)
    rows[:, 5] = 9.81
    host, _, _, _, request, picked, ledger = selection(times, interval=3., rows=rows)
    assert ledger['selection_reason'] == 'midpoint_bridge' and 'rgb_bridge_stationary_hop' not in ledger
    host._validate_selection(ledger, request)


@pytest.mark.parametrize('interval', [.5, 1.])
def test_opt_in_input_hole_hop_resumes_after_a_stream_hole(interval):
    """A hole in the RGB stream longer than the bridge interval (mp3d: 0.9-3 s) blocked every later
    batch; with the opt-in hop the catch-up continues from the next exposure and both sides agree."""
    host, native, frames, rows, request, picked, ledger = selection(
        [stamp*interval for stamp in [0., .5, 1.7, 2.5]], interval=interval, hole=True)
    assert [f['time'] for f in picked] == [.5*interval, 1.7*interval]
    assert ledger['selection_reason'] == 'input_hole_next_exposure' and ledger['rgb_bridge_input_hole_hop'] is True
    host._validate_selection(ledger, request)
    tracked = {host.sources[sid]['source_index'] for sid in host.latest_tracked}
    second = dict(request, batch_id=2)
    picked, ledger = native.choose(frames, rows, tracked, second, interval_s=interval, input_hole_hop=True)
    native.complete(ledger, frames, tracked | {f['source_index'] for f in picked})
    ledger['snapshot_time_s'] = host.last_measurement
    host._validate_selection(ledger, second)
    assert [f['time'] for f in picked] == [2.5*interval] and ledger['selection_reason'] == 'within_interval'
    # A hole straight to the newest exposure selects it; the hop never skips past it.
    host, _, _, _, request, picked, ledger = selection([0., 1.5*interval], interval=interval, hole=True)
    assert [f['time'] for f in picked] == [1.5*interval] and ledger['selection_reason'] == 'input_hole_next_exposure'
    host._validate_selection(ledger, request)


def test_input_hole_hop_flag_is_authenticated_against_the_initialized_client():
    host, _, _, _, request, _, ledger = selection([0., .5, 1.7, 2.5], hole=True)
    host.client.rgb_bridge_input_hole_hop = False
    with pytest.raises(ValueError, match='input-hole'):
        host._validate_selection(ledger, request)
