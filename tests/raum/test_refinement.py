"""Post-deadline refinement of the method's own Gaussian map (raum.refinement):
the inputs come from the method's own archive only, the terminal online export is never
changed, the receipt binds its input and declares the result as trained after the acquisition, and the method's static
weights keep dynamic pixels out of the supervision. The optimisation is driven with an injected CPU rasterizer."""
import hashlib
import json

import numpy as np
import pytest

from raum import refinement as rf

H, W = 24, 32
BLUE, RED = (30, 60, 220), (220, 40, 30)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flat_rasterizer(params, viewmat, K, width, height, torch):
    """Every pixel shows the mean Gaussian colour: enough to drive the loss, the schedule and the receipt."""
    colour = (params['sh0'][:, 0] * rf.SH_C0 + 0.5).mean(0)
    touch = sum(params[name].sum() for name in ('means', 'log_scales', 'quats', 'logit_opacities')) * 0.
    return (colour + touch)[None, :, None, None].expand(1, 3, height, width)


def make_episode(tmp_path, *, dynamic_half=False, weight_for=(5, 9), final_optimization=False):
    from PIL import Image
    episode = tmp_path / 'episode'
    native = episode / 'method/native_client/native'
    export_dir = native / 'online_gaussians'
    export_dir.mkdir(parents=True)
    indices, ids = [9, 5], ['stream:000009', 'stream:000005']   # export order is not chronological
    count = 6
    rng = np.random.default_rng(0)
    arrays = dict(centers=rng.normal(size=(count, 3)).astype(np.float32), scales=np.full((count, 3), .05, np.float32),
                  quats_wxyz=np.tile(np.array([1., 0., 0., 0.], np.float32), (count, 1)),
                  opacities=np.full((count, 1), .6, np.float32), colors=np.full((count, 3), .5, np.float32),
                  birth_source_indices=np.array([5, 5, 5, 9, 9, 9]),
                  source_poses_w2c=np.array([[0., 0., 2., 0., 0., 0., 1.], [.1, 0., 2., 0., 0., 0., 1.]], np.float32))
    np.savez_compressed(export_dir / 'gaussians.npz', rotations=arrays['quats_wxyz'], **arrays)
    refs = dict(source_ids=ids, source_indices=indices, source_times_s=[.9, .5])
    (export_dir / 'export.json').write_text(json.dumps(dict(final_optimization=final_optimization, finite_gaussians=True,
        gaussian_count=count, source=dict(descriptor=dict(metadata=refs), publication=dict(revision=7)))))
    (native / 'calibration.json').write_text(json.dumps(dict(intrinsics_px=[20., 20., (W - 1) / 2, (H - 1) / 2])))
    keyframes = []
    for index, source_id in zip(indices, ids):
        components = {}
        if index in weight_for:
            path = native / 'joint_state/components' / ('source_%08d' % index) / 'static_weight/r00000007.npy'
            path.parent.mkdir(parents=True)
            weight = np.ones((H // 4, W // 4), np.float32)
            if dynamic_half:
                weight[:, : W // 8] = 0.   # the left half of the image is a moving object
            np.save(path, weight)
            components['static_weight'] = dict(path=str(path.relative_to(native / 'joint_state')))
        keyframes.append(dict(source_id=source_id, source_index=index, components=components))
    manifest = native / 'joint_state/manifests/00000007.json'
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(dict(keyframes=keyframes)))
    (episode / 'stream').mkdir()
    for index in indices:
        image = np.zeros((H, W, 3), np.uint8)
        image[:] = BLUE
        if dynamic_half:
            image[:, : W // 2] = RED
        Image.fromarray(image).save(episode / 'stream' / ('frame_%05d.png' % index))
    return episode


def test_inputs_come_from_the_method_archive_only(tmp_path):
    episode = make_episode(tmp_path, weight_for=(5,))
    assert not (episode / 'transforms_sensors.json').exists()       # no evaluator catalog is needed or read
    inputs = rf.load_inputs(episode)
    assert inputs['source_indices'] == [9, 5]
    assert [path.name for path in inputs['frames']] == ['frame_00009.png', 'frame_00005.png']
    assert inputs['weights'][0] is None and inputs['weights'][1].shape == (H // 4, W // 4)   # unknown is not dynamic
    assert list(inputs['weight_paths']) == ['stream:000005']
    assert inputs['poses_w2c'].shape == (2, 7) and inputs['intrinsics'].tolist() == [20., 20., (W - 1) / 2, (H - 1) / 2]
    assert all(weight is None for weight in rf.load_inputs(episode, static_weights=False)['weights'])


def test_inputs_are_refused_when_inconsistent(tmp_path):
    with pytest.raises(ValueError, match='unchanged terminal online export'):
        rf.load_inputs(make_episode(tmp_path / 'a', final_optimization=True))
    episode = make_episode(tmp_path / 'b')
    (episode / 'stream/frame_00005.png').unlink()
    with pytest.raises(FileNotFoundError, match='keyframe RGB frames missing'):
        rf.load_inputs(episode)
    episode = make_episode(tmp_path / 'c')
    export = episode / 'method/native_client/native/online_gaussians/export.json'
    data = json.loads(export.read_text())
    data['gaussian_count'] = 99
    export.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='inconsistent with its receipt'):
        rf.load_inputs(episode)
    episode = make_episode(tmp_path / 'd')
    manifest = episode / 'method/native_client/native/joint_state/manifests/00000007.json'
    data = json.loads(manifest.read_text())
    data['keyframes'][0]['components']['static_weight']['path'] = '../../../../../outside.npy'
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='outside the method archive'):
        rf.load_inputs(episode)


def test_view_matrices_follow_the_export_convention():
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_euler('xyz', [10, -20, 35], degrees=True)
    row = np.concatenate([[.3, -.2, 1.5], rotation.as_quat()])[None]   # [t, q_xyzw], as native_final reads it
    matrix = rf.view_matrices(row)[0]
    assert np.allclose(matrix[:3, :3], rotation.as_matrix()) and np.allclose(matrix[:3, 3], [.3, -.2, 1.5])
    assert np.allclose(matrix[3], [0, 0, 0, 1])


def test_position_schedule_and_supervision_weight():
    import torch
    assert rf.position_lr(0, 4000) == pytest.approx(rf.LEARNING_RATES['position_init'])
    assert rf.position_lr(4000, 4000) > rf.LEARNING_RATES['position_final']        # steps + 1000, as the fork
    assert rf.position_lr(5000, 4000) == pytest.approx(rf.LEARNING_RATES['position_final'])
    assert rf.supervision_weights(None, H, W, torch) == (None, None)
    static = torch.ones(6, 8)
    static[:, :2] = 0.1          # below the floor: no supervision
    static[:, 2:4] = 0.5         # squared
    weight, structure = rf.supervision_weights(static, 48, 64, torch)
    assert weight.shape == (48, 64) and float(weight[:, :8].max()) == 0. and float(weight[:, 56:].min()) == 1.
    assert float(weight[24, 24]) == pytest.approx(0.25, abs=0.02)
    assert bool((structure <= weight).all()) and float(structure[:, :16].max()) == 0.   # eroded: wider suppression


def test_refinement_writes_a_labelled_model_and_leaves_the_export_alone(tmp_path):
    episode = make_episode(tmp_path)
    terminal = episode / 'method/native_client/native/online_gaussians/gaussians.npz'
    before = sha(terminal)
    out = tmp_path / 'refined'
    receipt = rf.refine(episode, out, steps=60, device='cpu', rasterize=flat_rasterizer)
    assert sha(terminal) == before                                           # the online result is never touched
    assert receipt['schema'] == rf.SCHEMA and receipt['post_deadline'] is True
    assert receipt['additional_training'] is True and receipt['online_credit'] is False
    assert receipt['input']['gaussians_sha256'] == before and receipt['input']['keyframes'] == 2
    assert receipt['output']['sha256'] == sha(out / 'gaussians.npz') and receipt['output']['gaussian_count'] == 6
    assert receipt['settings']['steps'] == 60 and receipt['settings']['densification'] is False
    assert receipt['loss']['last_mean'] < receipt['loss']['first_mean']
    assert json.loads((out / 'refinement.json').read_text()) == receipt
    with np.load(out / 'gaussians.npz') as refined, np.load(terminal) as first:
        assert set(refined.files) >= {'centers', 'scales', 'quats_wxyz', 'opacities', 'colors', 'sh0', 'source_poses_w2c'}
        assert np.array_equal(refined['source_poses_w2c'], first['source_poses_w2c'])   # poses fixed
        assert np.array_equal(refined['birth_source_indices'], first['birth_source_indices'])
        assert np.allclose(np.clip(refined['sh0'][:, 0] * rf.SH_C0 + .5, 0, 1), refined['colors'])
        colour = refined['colors'].mean(0)
    assert colour[2] > colour[0]                                             # towards the keyframes' blue
    with pytest.raises(FileExistsError, match='preserve the previous result'):
        rf.refine(episode, out, steps=5, device='cpu', rasterize=flat_rasterizer)
    with pytest.raises(ValueError, match='positive integer'):
        rf.refine(episode, tmp_path / 'other', steps=0, device='cpu', rasterize=flat_rasterizer)


def test_static_weights_keep_dynamic_pixels_out_of_the_map(tmp_path):
    episode = make_episode(tmp_path, dynamic_half=True)
    # colour moves by at most 0.0025 x SH_C0 per step: 1,500 steps reach either target from mid grey
    with_weights = rf.refine(episode, tmp_path / 'weighted', steps=1500, device='cpu', rasterize=flat_rasterizer)
    without = rf.refine(episode, tmp_path / 'plain', steps=1500, static_weights=False, device='cpu',
                        rasterize=flat_rasterizer)
    assert with_weights['dynamic_suppression']['enabled'] and with_weights['dynamic_suppression']['maps'] == 2
    assert with_weights['dynamic_suppression']['keyframes_with_suppressed_pixels'] == 2
    assert not without['dynamic_suppression']['enabled'] and without['dynamic_suppression']['maps'] == 0
    with np.load(tmp_path / 'weighted/gaussians.npz') as model:
        weighted = model['colors'].mean(0)
    with np.load(tmp_path / 'plain/gaussians.npz') as model:
        plain = model['colors'].mean(0)
    blue, red = np.array(BLUE) / 255., np.array(RED) / 255.
    assert np.abs(weighted - blue).max() < 0.08                 # the static half only
    assert np.abs(plain - blue).max() > 0.2 and plain[0] > weighted[0] + 0.2   # the moving object's red bleeds in
