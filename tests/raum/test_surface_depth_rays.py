"""ray_depth_source surface_v1 (2026-11-08): the planning map's rays from the native's published surface_depth /
surface_valid components; a keyframe without an exact component casts no rays and is counted (placeholder /
absent), the BA depth is never substituted. CPU: prepare_snapshot on a real publisher -> store -> legacy view."""
from pathlib import Path

import numpy as np
import pytest

from raum.planning import evidence as E
from raum.perception import joint_state as state
from test_surface_depth_contract import exact, frame, metadata, placeholder, writer


def evidence(tmp_path, source='surface_v1'):
    return E.R3ConEvidence(tmp_path, [[-5., -5., -5.], [5., 5., 5.]], ray_depth_source=source)


def legacy_view(tmp_path, frames, *, surface=True):
    owner = writer(tmp_path, 'full', surface=surface)
    reader = state.JointStateStore(tmp_path, 'episode', gaussian_surface=True, depth_validity_policy=state.SOLVER_BOUNDS_POLICY)
    receipt = owner.publish(metadata(frames, surface=surface), frames)
    return reader.load(receipt['manifest_path'], receipt['manifest_sha256']).to_legacy_snapshot()


def test_surface_source_is_selectable_and_unknown_sources_are_rejected(tmp_path):
    assert E.RAY_DEPTH_SOURCES == ('native_v1', 'moge_frames_v1', 'surface_v1')
    assert evidence(tmp_path).ray_depth_source == 'surface_v1'
    with pytest.raises(ValueError, match='unknown ray depth source'):
        evidence(tmp_path, 'surface_v2')
    ev = evidence(tmp_path)
    counts = ev._ray_depth_begin()
    assert counts == dict(policy='surface_v1', exact=0, placeholder=0, absent=0) and ev._ray_depth_receipt is counts
    assert ev._ray_depth_grid() is None                       # the native 1/8 grid, no finer archive level
    ev = evidence(tmp_path, 'native_v1')
    assert ev._ray_depth_begin() is None and ev._ray_depth_receipt is None


def test_exact_components_replace_the_ba_depth_and_placeholders_cast_no_rays(tmp_path):
    frames = [placeholder(0), exact(1, surface=[[2.5, 0.]])]
    frames[1]['arrays']['depth'][:] = 7.                      # the BA depth the rays must not come from
    view = legacy_view(tmp_path / 'pub', frames)
    ev = evidence(tmp_path)
    prepared = ev.prepare_snapshot(view)
    assert [f.source_id for f in prepared] == ['rgb-0', 'rgb-1']
    pending, scaled = prepared
    assert scaled.depth.tolist() == [[2.5, 0.]] and scaled.depth_valid.tolist() == [[True, False]]
    assert pending.depth.tolist() == [[0., 0.]] and pending.depth_valid.tolist() == [[False, False]]
    assert ev._ray_depth_receipt == dict(policy='surface_v1', exact=1, placeholder=1, absent=0)
    codes = ev.coded_depth(scaled)
    assert codes[0, 0] == 2.5 and codes[0, 1] == -2.          # a suppressed cell is unknown, not free
    assert (ev.coded_depth(pending) == -2.).all()
    # The same publication under native_v1 keeps the BA depth and carries no ray receipt.
    native = evidence(tmp_path, 'native_v1')
    assert native.prepare_snapshot(view)[1].depth.tolist() == [[7., 7.]] and native._ray_depth_receipt is None


def test_all_placeholders_refuse_the_map_instead_of_falling_back_to_the_ba_depth(tmp_path):
    view = legacy_view(tmp_path / 'pub', [placeholder(0), placeholder(1)])
    ev = evidence(tmp_path)
    with pytest.raises(ValueError, match=r'no keyframe has an exact published surface depth yet \(placeholder 2, absent 0\)'):
        ev.prepare_snapshot(view)
    assert ev._ray_depth_receipt == dict(policy='surface_v1', exact=0, placeholder=2, absent=0)


def test_publications_without_the_components_are_counted_absent_and_refused(tmp_path):
    view = legacy_view(tmp_path / 'pub', [frame(0), frame(1)], surface=False)
    ev = evidence(tmp_path)
    with pytest.raises(ValueError, match=r'\(placeholder 0, absent 2\)'):
        ev.prepare_snapshot(view)
    assert ev._ray_depth_receipt['absent'] == 2


def test_invalid_published_surface_components_are_rejected_not_substituted(tmp_path):
    view = legacy_view(tmp_path / 'pub', [exact(0)])
    record = view['keyframes'][0]
    np.save(Path(record['surface_valid_path']), np.array([[False, False]]), allow_pickle=False)
    with pytest.raises(ValueError, match='does not match the native grid'):
        evidence(tmp_path).prepare_snapshot(view)
