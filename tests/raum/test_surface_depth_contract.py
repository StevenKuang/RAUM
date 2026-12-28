"""Mapping.publish_surface_depth (2026-11-08): the native's MoGe surface depth with its suppression mask as two
joint-state components (surface_depth, surface_valid), placeholder at first, revised like depth; the host reader
accepts them when the manifest declares them. CPU contracts on the fork publisher, the extracted fork function and
the host store; no estimator, renderer or CUDA."""
import ast
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from raum.perception import joint_state as state

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / 'native'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publisher = load('_surface_depth_publisher', FORK / 'native_joint_state.py')


def module_function(file, name, globals):
    tree = ast.parse((FORK / 'estimator' / file).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(globals)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(FORK / 'estimator' / file), 'exec'), namespace)
    return namespace[name]


surface_depth_publication = module_function('depth_video.py', 'surface_depth_publication',
                                            dict(np=np, SURFACE_GRID_OFFSET=3))


# --- the fork function: centre sample of the native 1/8 grid, suppression -------------------------------------

def test_publication_takes_the_centre_sample_that_defines_the_native_grid():
    """Cell (i, j) is full-resolution pixel (8 i + 3, 8 j + 3): the pixel DROID samples for disps_prior."""
    rows, cols = np.meshgrid(np.arange(400), np.arange(536), indexing='ij')
    depth = (rows * 1000 + cols).astype(np.float32)[None] + 1.
    out = surface_depth_publication(depth, [7])
    published, valid = out[7]
    assert published.shape == (50, 67) and published.dtype == np.float32 and valid.dtype == np.bool_
    assert published[0, 0] == 3 * 1000 + 3 + 1 and published[1, 2] == 11 * 1000 + 19 + 1
    assert valid.all()


def test_zero_nonfinite_and_unsupported_cells_are_suppressed_and_published_as_zero():
    depth = np.full((2, 16, 16), 2., np.float32)
    depth[0, 3, 3] = 0.                      # no MoGe depth / disagreeing with the BA: 0 from _moge_surface_depths
    depth[0, 3, 11] = np.nan
    rel = np.array([[1., 50.], [np.nan, np.inf]], np.float32)   # the seed-support map of source 5 (1/8 grid)
    out = surface_depth_publication(depth, [5, 6], {5: rel}, 20.)
    published, valid = out[5]
    assert valid.tolist() == [[False, False], [False, False]]     # 0, > 20, NaN, inf
    assert published.tolist() == [[0., 0.], [0., 0.]]
    published, valid = out[6]                                   # no map for 6: unmasked, as the backend seeds it
    assert valid.all() and (published == 2.).all()
    assert surface_depth_publication(depth, [5, 6], None, None)[5][1].tolist() == [[False, False], [True, True]]


def test_publication_rejects_mismatched_rows_and_support_maps():
    depth = np.ones((1, 16, 16), np.float32)
    with pytest.raises(ValueError, match='one source per depth row'):
        surface_depth_publication(depth, [1, 2])
    with pytest.raises(ValueError, match='does not match the native 1/8 grid'):
        surface_depth_publication(depth, [1], {1: np.ones((3, 3), np.float32)}, 20.)


# --- the fork publisher ---------------------------------------------------------------------------------------

def frame(index=0, *, surface=None, state=None):
    record = dict(source_id=f'rgb-{index}', source_index=index, time_s=float(index + 1),
        image_size=[2, 1], prepared_image_size=[16, 8], uncertainty_observed=True,
        depth_metric=True, depth_kind='native_video_inverse_disparity_camera_z',
        rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
        arrays=dict(pose_c2w_cv=np.eye(4, dtype=np.float32),
            prepared_rgb=np.full((1, 2, 3), 128, np.uint8), depth=np.ones((1, 2), np.float32),
            static_weight=np.ones((1, 2), np.float32), intrinsics_px=np.array([2., 2., 0., 0.], np.float32),
            depth_valid=np.ones((1, 2), bool)))
    if surface is not None:
        record['arrays'].update(surface_depth=np.asarray(surface, np.float32),
                                surface_valid=np.asarray(surface, np.float32) > 0)
        record['surface_depth_state'] = state
    return record


def placeholder(index=0):
    return frame(index, surface=[[0., 0.]], state='pending')


def exact(index=0, surface=((2.5, 0.),)):
    return frame(index, surface=surface, state='exact')


MAPPING = dict(surface_depth_source='moge_median_v1', surface_moge_window=1, surface_moge_agreement=.1,
               surface_moge_support=20.)   # the Mapping block of an earlier benchmark: no seed_support_policy


def metadata(frames, *, surface=True):
    current = max(frames, key=lambda value: value['time_s']) if frames else None
    meta = dict(completed_monotonic_s=20., input_watermark_s=10., tracking_watermark_s=10.,
        imu_watermark_s=10., metric_initialized=True, inertial_ba_steps=2, finite_state_status=True,
        estimated_gravity_direction=[0., 0., -9.81], worker_preset='activebench_sync_v1',
        online_gaussian_mapping=True, publication_boundary=publisher.GAUSSIAN_BOUNDARY,
        estimator_world_gauge='native_estimated_world_no_GT_orientation',
        estimator_instance_id='episode:native:123', estimator_gauge_generation=0, gaussian_surface=None,
        current_pose_c2w_cv=current['arrays']['pose_c2w_cv'].tolist() if current else None,
        current_pose_source_id=current['source_id'] if current else None,
        current_pose_time_s=current['time_s'] if current else None,
        current_pose_kind='retained_stale' if current else 'unavailable')
    if surface:
        meta['surface_depth_publication'] = publisher.surface_depth_declaration(MAPPING)
    return meta


def writer(path, policy='content_once', *, surface=True, module=publisher):
    return module.ComponentPublisher(path, 'episode', content_audit_policy=policy, gaussian_surface=True,
        depth_validity_policy=module.SOLVER_BOUNDS_POLICY, **({'surface_depth': True} if surface else {}))


def publish(owner, frames, **options):
    receipt = owner.publish(metadata(frames, **options), frames)
    return json.loads(Path(receipt['manifest_path']).read_bytes())


def test_declaration_names_the_recipe_suppression_without_a_seed_support_policy():
    declared = publisher.surface_depth_declaration(MAPPING)
    assert declared['policy'] == 'moge_surface_v1' and declared['components'] == ['surface_depth', 'surface_valid']
    assert declared['suppression']['surface_moge_agreement'] == .1 and declared['suppression']['surface_moge_support'] == 20.
    assert declared['suppression']['seed_support_policy'] == 'none' and declared['suppression']['seed_support_max_rel_sigma'] is None
    assert declared['suppression']['static_weight'] == 'separate component, not folded in'
    with_support = publisher.surface_depth_declaration(dict(MAPPING, seed_support_policy='disparity_information_v1'))
    assert with_support['suppression']['seed_support_max_rel_sigma'] == .25


def test_option_requires_the_gaussian_surface_and_a_boolean(tmp_path):
    with pytest.raises(ValueError, match='requires the Gaussian surface'):
        publisher.ComponentPublisher(tmp_path, 'episode', surface_depth=True)
    with pytest.raises(ValueError, match='surface_depth must be a boolean'):
        publisher.ComponentPublisher(tmp_path, 'episode', gaussian_surface=True, surface_depth=1)


@pytest.mark.parametrize('policy', ['full', 'content_once', 'shared_memory_v1'])
def test_placeholder_then_exact_is_revised_the_way_depth_is(tmp_path, policy):
    owner = writer(tmp_path, policy)
    key = 'identity' if policy == 'shared_memory_v1' else 'sha256'
    first = publish(owner, [placeholder()])
    record = first['keyframes'][0]
    assert record['surface_depth_state'] == 'pending' and record['surface_valid_pixel_count'] == 0
    assert set(record['components']) == set(owner.components) >= {'surface_depth', 'surface_valid'}
    assert first['surface_depth_publication']['pending_keyframes'] == 1
    assert first['surface_depth_publication']['exact_keyframes'] == 0
    assert first['surface_depth_publication']['suppression']['surface_moge_agreement'] == .1
    # The placeholder is unchanged at the second publication: no new component, no changed source.
    second = publish(owner, [placeholder()])
    assert second['keyframes'][0]['components'] == record['components'] and second['changed_source_ids'] == []
    # The mapping dispatch scaled the keyframe: the two surface components get this publication's revision,
    # every other component keeps its first revision, exactly as a revised depth would.
    third = publish(owner, [exact()])
    revised = third['keyframes'][0]
    assert revised['surface_depth_state'] == 'exact' and revised['surface_valid_pixel_count'] == 1
    for name in ('surface_depth', 'surface_valid'):
        assert revised['components'][name]['revision'] == 3
        assert revised['components'][name][key] != record['components'][name][key]
    for name in ('depth', 'depth_valid', 'prepared_rgb', 'static_weight', 'pose_c2w_cv', 'intrinsics_px'):
        assert revised['components'][name] == record['components'][name]
    assert third['changed_source_ids'] == ['rgb-0']
    assert third['surface_depth_publication'] == dict(first['surface_depth_publication'],
        exact_keyframes=1, pending_keyframes=0, surface_valid_pixel_count=1)
    stored = np.load(Path(revised['components']['surface_depth']['path']) if policy != 'shared_memory_v1'
                     else owner.root / revised['components']['surface_depth']['path'], allow_pickle=False)
    assert stored.tolist() == [[2.5, 0.]] and stored.dtype == np.float32
    # A keyframe can be scaled yet fully suppressed: the bytes equal the placeholder's, the record changes.
    fourth = publish(owner, [exact(surface=[[0., 0.]])])
    assert fourth['keyframes'][0]['surface_depth_state'] == 'exact'
    assert fourth['keyframes'][0]['surface_valid_pixel_count'] == 0 and fourth['changed_source_ids'] == ['rgb-0']
    assert owner.revision == 4


@pytest.mark.parametrize('mutate, message', [
    (lambda f: f['arrays'].pop('surface_valid'), 'components must be finite nonobject arrays'),
    (lambda f: f.pop('surface_depth_state'), 'invalid surface depth state'),
    (lambda f: f.update(surface_depth_state='exact') or f['arrays'].update(surface_depth=np.array([[2.5, 0.]], np.float32)),
     'invalid published surface depth/validity'),                     # mask no longer equals depth > 0
    (lambda f: f['arrays'].update(surface_depth=np.array([[1.], [1.]], np.float32), surface_valid=np.ones((2, 1), bool)),
     'surface depth grid differs'),
    (lambda f: f['arrays'].update(surface_depth=np.array([[-1., 0.]], np.float32)), 'invalid published surface depth/validity'),
    (lambda f: f['arrays'].update(surface_depth=np.array([[np.inf, 0.]], np.float32), surface_valid=np.array([[True, False]])),
     'components must be finite nonobject arrays'),
    (lambda f: f['arrays'].update(surface_depth=np.array([[2., 0.]], np.float32), surface_valid=np.array([[True, False]])),
     'pending surface depth must be a placeholder'),
])
def test_publisher_rejects_invalid_surface_components(tmp_path, mutate, message):
    owner = writer(tmp_path)
    publish(owner, [placeholder()])
    bad = placeholder()
    mutate(bad)
    with pytest.raises(ValueError, match=message):
        owner.publish(metadata([bad]), [bad])
    assert owner.revision == 1


# --- the host store ---------------------------------------------------------------------------------------------

def store(root, audit='full'):
    return state.JointStateStore(root, 'episode', gaussian_surface=True,
                                 depth_validity_policy=state.SOLVER_BOUNDS_POLICY, content_audit_policy=audit)


def load_manifest(reader, receipt):
    return reader.load(receipt['manifest_path'], receipt['manifest_sha256'])


@pytest.mark.parametrize('audit', ['full', 'content_once'])
def test_store_round_trip_exposes_the_components_and_the_legacy_paths(tmp_path, audit):
    owner = writer(tmp_path, audit)
    reader = store(tmp_path, audit)
    pin = load_manifest(reader, owner.publish(metadata([placeholder(), exact(1)]), [placeholder(), exact(1)]))
    assert pin.component('rgb-0', 'surface_depth').tolist() == [[0., 0.]]
    assert pin.component('rgb-0', 'surface_valid').tolist() == [[False, False]]
    assert pin.component('rgb-1', 'surface_depth').tolist() == [[2.5, 0.]]
    assert pin.component('rgb-1', 'surface_valid').tolist() == [[True, False]]
    assert not pin.component('rgb-1', 'surface_valid').flags.writeable
    assert pin.metadata['surface_depth_publication']['exact_keyframes'] == 1
    view = pin.to_legacy_snapshot()
    pending, scaled = view['keyframes']
    assert pending['surface_depth_state'] == 'pending' and scaled['surface_depth_state'] == 'exact'
    for record in (pending, scaled):
        assert record['surface_depth_path'] == record['components']['surface_depth']['path']
        assert record['surface_valid_path'] == record['components']['surface_valid']['path']
        assert np.array_equal(pin.array_for_path(record['surface_valid_path']), pin.component(record['source_id'], 'surface_valid'))
    # The revision of the exact keyframe follows the surface components (depth-like revisioning).
    again = load_manifest(reader, owner.publish(metadata([exact(0), exact(1)]), [exact(0), exact(1)]))
    assert again.to_legacy_snapshot()['keyframes'][0]['payload_revision'] == 2
    assert again.diagnostics['exact_base_validated'] is True


def test_store_keeps_loading_publications_without_the_declaration(tmp_path):
    owner = writer(tmp_path, surface=False)
    reader = store(tmp_path)
    pin = load_manifest(reader, owner.publish(metadata([frame()], surface=False), [frame()]))
    assert 'surface_depth' not in pin.arrays[('str', 'rgb-0')]
    assert 'surface_depth_path' not in pin.to_legacy_snapshot()['keyframes'][0]
    assert 'surface_depth_state' not in pin.keyframes[0]


def rewrite(receipt, change):
    import hashlib
    path = Path(receipt['manifest_path'])
    manifest = json.loads(path.read_bytes())
    change(manifest)
    payload = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    path.write_bytes(payload)
    return dict(receipt, manifest_sha256=hashlib.sha256(payload).hexdigest())


@pytest.mark.parametrize('change, message', [
    (lambda m: m['surface_depth_publication'].update(exact_keyframes=2), 'inventory surface depth count mismatch'),
    (lambda m: m['keyframes'][1].update(surface_valid_pixel_count=2), 'surface validity count mismatch'),
    (lambda m: m['keyframes'][1].update(surface_depth_state='pending'), 'pending surface depth must be a placeholder'),
    (lambda m: m['keyframes'][0].update(surface_depth_state='stale'), 'invalid surface depth state'),
    (lambda m: m.pop('surface_depth_publication'), 'incomplete component inventory'),
    (lambda m: m['keyframes'][0]['components'].pop('surface_valid'), 'incomplete component inventory'),
    (lambda m: m['surface_depth_publication'].update(policy='other'), 'unsupported surface depth publication'),
])
def test_store_rejects_inconsistent_surface_declarations(tmp_path, change, message):
    owner = writer(tmp_path, 'full')
    receipt = owner.publish(metadata([placeholder(), exact(1)]), [placeholder(), exact(1)])
    with pytest.raises(ValueError, match=message):
        load_manifest(store(tmp_path), rewrite(receipt, change))


def test_store_rejects_a_tampered_surface_array(tmp_path):
    owner = writer(tmp_path, 'full')
    receipt = owner.publish(metadata([exact()]), [exact()])
    manifest = json.loads(Path(receipt['manifest_path']).read_bytes())
    path = Path(manifest['keyframes'][0]['components']['surface_valid']['path'])
    np.save(path, np.array([[False, False]]), allow_pickle=False)
    with pytest.raises(ValueError, match='SHA256'):
        load_manifest(store(tmp_path), receipt)


# --- the worker and video contracts (text) ---------------------------------------------------------------------

def test_fork_sources_gate_the_publication_on_the_option():
    video = (FORK / 'estimator/depth_video.py').read_text()
    estimator = (FORK / 'estimator/estimator.py').read_text()
    worker = (FORK / 'native_worker.py').read_text()
    assert "self.publish_surface_depth = config.get('Mapping', {}).get('publish_surface_depth', False)" in video
    assert "requires a MoGe surface depth source" in video and 'SURFACE_GRID_OFFSET = 3' in video
    assert "if getattr(self.video, 'publish_surface_depth', False):" in estimator       # recorded inside _moge_surface_depths
    assert "scaled = [k for k, u in enumerate(unscaled.tolist()) if not u]" in estimator  # unscaled rows stay pending
    assert "self.publish_surface_depth = self.config.get('Mapping', {}).get('publish_surface_depth', False)" in worker
    assert "requires the joint shared-surface publication" in worker
    assert "**({'surface_depth': True} if self.publish_surface_depth else {}))" in worker
    assert "published = video.surface_published.get(stamp_index)" in worker
    assert "metadata['surface_depth_publication'] = surface_depth_declaration(self.config.get('Mapping', {}))" in worker
    # The frontend local observation (native_inertial_base) keeps its six-component inventory.
    base = (FORK / 'native_inertial_base.py').read_text()
    assert "names = ('pose_c2w_cv', 'prepared_rgb', 'depth', 'depth_valid', 'static_weight', 'intrinsics_px')" in base
