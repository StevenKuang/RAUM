"""CPU contracts for planner-only sparse obstacle evidence and full segments."""
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.episode import AgentMotionModel
from raum.planning import navigation as nav
from raum.planning import room_planner as room
from raum.planning.metrics import PhaseRecorder


def frozen(value, dtype=None):
    value = np.asarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def header():
    return dict(origin=np.array([-3, -3, 0], np.float32),
                size=np.ones(3, np.float32), dim=np.array([6, 6, 6], np.int64))


def cell(key=(3, 3, 2)):
    return int(np.ravel_multi_index(key, (6, 6, 6)))


def observation(stamp=1., hits=(), depth=10., shape=(32, 32), revision=170):
    h = header()
    coded = frozen(np.full(shape, depth, np.float32) if np.isscalar(depth) else depth, np.float32)
    return dict(source_id='native-depth-170', payload_revision=revision, time_s=stamp,
        episode_id='cpu-contract', gravity_transform=frozen(np.eye(4)),
        pose_c2w_cv=frozen(np.eye(4)), intrinsics_px=frozen([8., 8., 16., 16.]),
        coded_depth=coded, depth=coded,
        depth_encoding='native_surface_positive_free_-1_unknown_-2',
        hit_cell_ids=frozen(sorted(hits), np.int64), grid_origin=frozen(h['origin']),
        grid_size=frozen(h['size']), grid_dim=frozen(h['dim']))


def populated(hits=None, **kwargs):
    ledger = nav.LocalObstacleLedger(**kwargs)
    assert ledger.update(observation(hits=[cell()] if hits is None else hits), header(), 1.01)['admitted']
    return ledger


def mask(*ids):
    result = np.zeros(216, bool)
    result[list(ids)] = True
    return result


def test_new_hit_vetoes_saturated_free_and_entire_segment_without_mutating_native():
    ledger = populated()
    native_occupied = mask()
    native_free = np.ones(216, bool)
    allowance = mask(cell(), cell((2, 3, 2)))
    clipped, receipt = ledger.filter_allowance(allowance, native_occupied, header(), 1.02)
    assert receipt['admitted'] and not clipped[cell()]
    assert clipped[cell((2, 3, 2))] and allowance[cell()] and native_free.all()
    # Both endpoints are clear; a newly hit cell lies strictly inside the edge.
    result = ledger.check_route([[-.5, .5, 2.5], [1.5, .5, 2.5]], native_occupied, header(), 1.03)
    assert not result['admitted'] and result['reason'] == 'recent_local_hit_route_supercover'
    assert result['physical_body_clearance'] is False and not native_occupied.any()


@pytest.mark.parametrize('depth', [-2., -1., 0., 2.])
def test_missing_unknown_free_ray_or_occlusion_never_clears(depth):
    ledger = populated()
    receipt = ledger.update(observation(1.1, depth=depth), header(), 1.11)
    assert receipt['admitted'] and receipt['cleared_cell_count'] == 0
    assert ledger.cell_ids.tolist() == [cell()]


def test_entire_footprint_and_out_of_view_are_required_then_new_far_depth_clears():
    ledger = populated()
    image = np.full((32, 32), 10., np.float32)
    image[17, 18] = -2  # Within projected cell, away from its center pixel.
    assert ledger.update(observation(1.1, depth=image), header(), 1.11)['admitted']
    assert ledger.cell_ids.tolist() == [cell()]
    outside = observation(1.2)
    pose = np.eye(4); pose[0, 3] = 100.
    outside['pose_c2w_cv'] = frozen(pose)
    assert ledger.update(outside, header(), 1.21)['admitted']
    assert ledger.cell_ids.tolist() == [cell()]
    receipt = ledger.update(observation(1.3), header(), 1.31)
    assert receipt['admitted'] and receipt['cleared_cell_count'] == 1 and not len(ledger.cell_ids)


def test_same_time_ba_only_unions_and_same_frame_hit_wins_free():
    ledger = populated()
    other = cell((4, 3, 2))
    receipt = ledger.update(observation(hits=[other], revision={'depth': 4}), header(), 1.01)
    assert receipt['same_time_union_only'] and ledger.cell_ids.tolist() == [cell(), other]
    receipt = ledger.update(observation(1.1, hits=[cell()]), header(), 1.11)
    assert receipt['admitted'] and ledger.cell_ids.tolist() == [cell()]


def test_duplicate_revision_is_canonical_and_depth_identity_is_not_omitted():
    ledger = nav.LocalObstacleLedger()
    first = observation(hits=[cell()], revision={'depth': 4, 'parts': [1, True]})
    assert ledger.update(first, header(), 1.01)['admitted']
    state = ledger._state
    second = dict(first, payload_revision={'parts': [1, True], 'depth': 4})
    assert ledger.update(second, header(), 1.02)['duplicate'] and ledger._state is state
    changed = dict(second)
    changed['depth'] = changed['coded_depth'] = frozen(np.full((32, 32), -2, np.float32))
    assert not ledger.update(changed, header(), 1.03)['duplicate']
    assert ledger.cell_ids.tolist() == [cell()]


@pytest.mark.parametrize('revision', [float('nan'), {'depth': float('inf')}, {1: 2}, 'x' * 70000])
def test_invalid_revision_rejected_without_discarding_blocks(revision):
    ledger = populated(); state = ledger._state
    assert not ledger.update(observation(1.1, revision=revision), header(), 1.11)['admitted']
    assert ledger._state is state


@pytest.mark.parametrize('kind', ['older', 'future', 'stale', 'episode', 'grid', 'gravity', 'mutable_depth'])
def test_bad_measurement_retains_blocks_and_revokes_permission(kind):
    ledger = populated(); state = ledger._state
    obs = observation(1.1); now = 1.11; h = header()
    if kind == 'older': obs['time_s'] = .9
    elif kind == 'future': obs['time_s'] = 2.
    elif kind == 'stale': now = 4.
    elif kind == 'episode': obs['episode_id'] = 'another'
    elif kind == 'grid': h['size'][0] = .5
    elif kind == 'gravity':
        gravity = np.eye(4); gravity[0, 3] = 1.; obs['gravity_transform'] = gravity
    else: obs['depth'] = obs['coded_depth'] = obs['coded_depth'].copy()
    assert not ledger.update(obs, h, now)['admitted'] and ledger._state is state
    assert not ledger.check_route([[1.5, 1.5, 2.5]], mask(), header(), now)['admitted']


def test_capacity_cancel_and_mutation_never_publish_partial_clearing():
    ledger = populated(max_cells=1); state = ledger._state
    assert not ledger.update(observation(1., hits=[cell((4, 3, 2))]), header(), 1.01)['admitted']
    assert ledger._state is state
    def cancel(name):
        if name.endswith('update_commit'): raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        ledger.update(observation(1.2), header(), 1.21, cancel)
    assert ledger._state is state and ledger.cell_ids.tolist() == [cell()]
    obs = observation(1.3)
    def mutate(name):
        if name.endswith('update_commit'): obs['episode_id'] = 'changed'
    assert not ledger.update(obs, header(), 1.31, mutate)['admitted']
    assert ledger._state is state


def test_allowance_clips_native_occupied_and_uses_only_current_prior_no_unknown_credit():
    ledger = populated()
    occupied = mask(cell((2, 2, 2)))
    prior = mask(cell(), cell((2, 2, 2)), cell((1, 1, 1)))
    result, receipt = ledger.filter_allowance(prior, occupied, header(), 1.02)
    assert result.sum() == 1 and result[cell((1, 1, 1))]
    assert receipt['clipped_native_occupied'] == receipt['clipped_local_hits'] == 1
    result, _ = ledger.filter_allowance(mask(cell((4, 4, 4))), occupied, header(), 1.03)
    assert result.sum() == 1 and not result[cell((1, 1, 1))]


def test_closed_segment_supercover_handles_zero_length_face_edge_corner_and_grid_boundary():
    origin, size, dim = np.zeros(3), np.ones(3), np.array([4, 4, 4])
    for point, expected in [([1.5, 1.5, 1.5], 1), ([1., 1.5, 1.5], 2),
                            ([1., 1., 1.5], 4), ([1., 1., 1.], 8)]:
        assert len(nav.segment_supercover([point], origin, size, dim)) == expected
    forward = nav.segment_supercover([[.5, .5, .5], [2.5, 2.5, 2.5]], origin, size, dim)
    reverse = nav.segment_supercover([[2.5, 2.5, 2.5], [.5, .5, .5]], origin, size, dim)
    np.testing.assert_array_equal(forward, reverse)
    assert np.ravel_multi_index((0, 1, 1), tuple(dim)) in forward
    with pytest.raises(ValueError, match='outside_grid'):
        nav.segment_supercover([[0., 1.5, 1.5]], origin, size, dim)
    with pytest.raises(ValueError, match='capacity'):
        nav.segment_supercover([[.5, .5, .5], [3.5, 3.5, 3.5]], origin, size, dim, max_cells=2)


@pytest.mark.parametrize('operation', ['update', 'duplicate', 'allowance', 'route'])
def test_original_depth_age_rechecked_after_actual_work(operation, monkeypatch):
    ledger = populated(); state = ledger._state; clock = [0.]
    monkeypatch.setattr(nav.time, 'perf_counter', lambda: clock[0])
    suffix = dict(update='update_commit', duplicate='duplicate_consumption',
                  allowance='allowance_complete', route='route_complete')[operation]
    def delay(name):
        if name.endswith(suffix): clock[0] = 2.1
    if operation in ('update', 'duplicate'):
        result = ledger.update(observation(1.1) if operation == 'update' else observation(hits=[cell()]),
                               header(), 1.11, delay)
        assert ledger._state is state
    elif operation == 'allowance':
        output, result = ledger.filter_allowance(mask(cell((1, 1, 1))), mask(), header(), 1.11, delay)
        assert not output.any()
    else: result = ledger.check_route([[1.5, 1.5, 2.5]], mask(), header(), 1.11, delay)
    assert not result['admitted'] and 'stale' in result['reason']


def policy(enabled=True, runtime='strict_v1'):
    result = object.__new__(room.RoomOnlinePolicy)
    result._room_init(room_runtime_policy=runtime, local_obstacle_safety=enabled)
    result._context = dict(now=1.01, metadata=dict(episode_id='cpu-contract'))
    result._catalog_phases = PhaseRecorder()
    result._evidence = SimpleNamespace(raw_obstacles=observation(), gravity_transform=np.eye(4),
                                       current_pose=np.eye(4))
    result._local_now = lambda: 1.01
    result._local_safety_clock_scope = 'explicit_cpu_fixture_clock'
    return result


def test_strict_opt_in_and_light_header_unknown_current_allowed_known_occupied_or_hit_rejected():
    owner = object.__new__(room.RoomOnlinePolicy); owner._room_init()
    assert owner.local_obstacle_safety is False and owner._local_obstacle_ledger is None
    for value in (1, 'true', None):
        with pytest.raises(ValueError, match='boolean'): owner._room_init(local_obstacle_safety=value)
    current = np.eye(4); current[:3, 3] = [.5, .5, 2.5]
    for kind in ('unknown', 'native_occupied', 'recent_hit'):
        owner = policy(); occupied = mask()
        if kind == 'native_occupied': occupied[cell()] = True
        if kind == 'recent_hit': owner._evidence.raw_obstacles = observation(hits=[cell()])
        if kind == 'unknown':
            result = owner._prepare_local_obstacles(header(), current, mask(cell()), occupied)
            assert result[cell()] and owner._local_safety_receipt['catalog_policy_rollback_affects_safety'] is False
        else:
            with pytest.raises(ValueError, match='current_camera'):
                owner._prepare_local_obstacles(header(), current, mask(cell()), occupied)


def test_real_room_route_retains_graph_check_and_vetoes_hit_between_clear_waypoints():
    owner = policy(); owner.motion = AgentMotionModel()
    current = np.eye(4); current[:3, 3] = [-.5, .5, 2.5]
    target = current.copy(); target[0, 3] = 1.5
    owner._evidence.current_pose = current
    owner._evidence.raw_obstacles = observation(hits=[cell()])
    owner._prepare_local_obstacles(header(), current, mask(cell((2, 3, 2))), mask())
    owner._native_route = lambda *_: [target]
    owner._route_is_free = lambda _: True
    result = owner.route(target, [[2, 3, 2], [4, 3, 2]], 0, 0)
    assert not result['feasible'] and result['rejection'] == 'recent_local_hit_route_supercover'
    owner._route_is_free = lambda _: False
    assert owner.route(target, [[2, 3, 2]], 0, 0)['rejection'] == 'native smoothed route leaves free graph'


def test_independent_safety_hit_and_clear_survive_later_catalog_rollback():
    owner = policy(runtime='causal_room_runtime_v1')
    owner._check_recovery_deadline = lambda _: None
    owner._bounded_revision_receipt = lambda value: value
    for hits in ([cell()], []):
        stamp = 1. if hits else 1.1
        def failed_catalog():
            owner._local_obstacle_ledger.update(observation(stamp, hits=hits), header(), stamp + .01)
            owner._aliases['partial'] = True
            raise RuntimeError('later catalog failure')
        owner._catalog_impl = failed_catalog
        with pytest.raises(RuntimeError, match='later catalog'): owner.catalog()
        assert 'partial' not in owner._aliases
        assert owner._local_obstacle_ledger.cell_ids.tolist() == hits
    saved = owner._local_obstacle_ledger.snapshot()
    assert saved[1] is owner._local_obstacle_ledger._state
    owner._local_obstacle_ledger.restore(saved)
    with pytest.raises(ValueError, match='another ledger'): nav.LocalObstacleLedger().restore(saved)


def test_actual_epoch_precedes_fallback_and_accept_revision_copy_time_is_charged(monkeypatch):
    owner = object.__new__(room.RoomOnlinePolicy); owner._room_init(local_obstacle_safety=True)
    clock = [100.]
    monkeypatch.setattr(room.time, 'monotonic', lambda: clock[0])
    original = room.METRICS.serial
    def costly_serial(value):
        clock[0] += .2
        return original(value)
    monkeypatch.setattr(room.METRICS, 'serial', costly_serial)
    owner.accept_revision(SimpleNamespace(metadata={}, revision=170), {}, 1., [])
    assert room.RoomOnlinePolicy._local_now(owner) >= 1.2
    owner._act_deadline_context = dict(reference_monotonic_s=99., reference_time_s=1.)
    assert room.RoomOnlinePolicy._local_now(owner) == pytest.approx(clock[0] - 98.)
    assert owner._local_safety_clock_scope == 'actual_runtime_monotonic_epoch'


def test_two_frame_confirmation_blocks_only_after_a_second_source_frame():
    ledger = nav.LocalObstacleLedger(confirmation='two_frame_v1', max_age_s=2.)
    receipt = ledger.update(observation(hits=[cell()], depth=-2.), header(), 1.01)
    assert receipt['admitted'] and receipt['confirmed_hit_cell_count'] == 0 and receipt['pending_cell_count'] == 1
    route = [[-.5, .5, 2.5], [1.5, .5, 2.5]]
    assert ledger.check_route(route, mask(), header(), 1.02)['admitted']
    # A same-time BA revision is the same source frame: no confirmation.
    ledger.update(observation(hits=[cell()], depth=-2., revision={'depth': 4}), header(), 1.02)
    assert not len(ledger.cell_ids)
    receipt = ledger.update(observation(1.5, hits=[cell()], depth=-2.), header(), 1.51)
    assert receipt['confirmed_hit_cell_count'] == 1 and ledger.cell_ids.tolist() == [cell()]
    result = ledger.check_route(route, mask(), header(), 1.52)
    assert not result['admitted'] and result['reason'] == 'recent_local_hit_route_supercover'
    # A blocking cell hit again stays blocking.
    ledger.update(observation(1.8, hits=[cell()], depth=-2.), header(), 1.81)
    assert ledger.cell_ids.tolist() == [cell()]


def test_two_frame_pending_hits_expire_and_free_rays_clear_them():
    ledger = nav.LocalObstacleLedger(confirmation='two_frame_v1', max_age_s=2.)
    ledger.update(observation(hits=[cell()], depth=-2.), header(), 1.01)
    receipt = ledger.update(observation(3.5, hits=[cell()], depth=-2.), header(), 3.51)
    assert receipt['confirmed_hit_cell_count'] == 0 and not len(ledger.cell_ids)  # first hit too old
    receipt = ledger.update(observation(3.6, depth=10.), header(), 3.61)  # free rays through the cell
    assert receipt['pending_cell_count'] == 0
    receipt = ledger.update(observation(3.7, hits=[cell()], depth=-2.), header(), 3.71)
    assert receipt['confirmed_hit_cell_count'] == 0 and not len(ledger.cell_ids)


def test_single_frame_default_is_unchanged():
    ledger = nav.LocalObstacleLedger()
    receipt = ledger.update(observation(hits=[cell()], depth=-2.), header(), 1.01)
    assert ledger.cell_ids.tolist() == [cell()] and 'confirmed_hit_cell_count' not in receipt
    with pytest.raises(ValueError, match='confirmation'):
        nav.LocalObstacleLedger(confirmation='three_frame')


def moved(stamp, x, hits, depth=-2.):
    result = observation(stamp, hits=hits, depth=depth)
    pose = np.eye(4); pose[0, 3] = x
    result['pose_c2w_cv'] = frozen(pose)
    return result


def test_multiview_needs_parallax_between_the_two_hits():
    ledger = nav.LocalObstacleLedger(confirmation='multiview_v1', max_age_s=2.)
    ledger.update(observation(hits=[cell()], depth=-2.), header(), 1.01)
    receipt = ledger.update(moved(1.2, .05, [cell()]), header(), 1.21)  # ~1 degree at the cell
    assert receipt['confirmed_hit_cell_count'] == 0 and receipt['pending_cell_count'] == 1
    receipt = ledger.update(moved(1.4, 1.5, [cell()]), header(), 1.41)  # ~32 degrees from the first hit
    assert receipt['confirmed_hit_cell_count'] == 1 and ledger.cell_ids.tolist() == [cell()]


def test_multiview_needs_enough_points_in_the_cell():
    sparse = np.full((32, 32), -2., np.float32)
    sparse[17, 17] = 2.5  # one point in cell (3, 3, 2), whose face projects to ~9 pixels
    dense = sparse.copy()
    dense[16:19, 16:19] = 2.5
    for image, supported in ((sparse, 0), (dense, 1)):
        ledger = nav.LocalObstacleLedger(confirmation='multiview_v1', max_age_s=2.)
        receipt = ledger.update(observation(hits=[cell()], depth=image), header(), 1.01)
        assert receipt['supported_hit_cell_count'] == supported and receipt['pending_cell_count'] == supported
