"""A buffered writer must be explicitly requested and acknowledged."""
from pathlib import Path

import pytest

from raum.perception.joint_client import JointNativeWorkerClient, NativeWorkerError


def client_at(root):
    client = JointNativeWorkerClient.__new__(JointNativeWorkerClient)
    client.output_dir, client.config_path, client.buffer, client.seed = root, 'unused', 32, 1
    client.depth_validity_policy = 'strict_positive_v1'
    client.rgb_timing_policy, client.rgb_queue_policy = 'uniform_10hz_v1', 'fifo'
    client.motion_policy, client.kinematic_export_policy = 'none', 'none'
    client.preset, client.online_gaussian_mapping = 'activebench_frontend_only_v1', False
    client.episode_id, client.init_timeout_s = 'episode', 1.
    response = dict(preset=client.preset, online_gaussian_mapping=False, pgba=False,
        parallel_mapping=False, fill_current_pose=False, setup_prewarmed=True,
        publication_mode='joint_components_v1', episode_id='episode',
        joint_state_root=str(root/'native/joint_state'))
    requests = []
    def request(op, payload, timeout):
        requests.append(payload)
        return response
    client._request = request
    return client, response, requests


CALIBRATION = dict(synthesis='causal_delayed_centered_v2', config={'frequency': 100})


def test_default_accepts_legacy_worker_and_omits_new_request_field(tmp_path):
    client, _, requests = client_at(tmp_path)
    client._initialize(CALIBRATION)
    assert client.initialized
    assert 'persistence_policy' not in requests[0]


def test_buffered_request_requires_exact_acknowledgement(tmp_path):
    client, response, requests = client_at(tmp_path)
    client.persistence_policy = 'end_of_run'
    with pytest.raises(NativeWorkerError, match='persistence negotiation'):
        client._initialize(CALIBRATION)
    assert not getattr(client, 'initialized', False)
    assert requests[0]['persistence_policy'] == 'end_of_run'
    response['persistence_policy'] = 'end_of_run'
    client._initialize(CALIBRATION)
    assert client.initialized


@pytest.mark.parametrize('reported', ['end_of_run', None, True, 'unknown'])
def test_default_cannot_silently_accept_weaker_or_unknown_policy(tmp_path, reported):
    client, response, _ = client_at(tmp_path)
    response['persistence_policy'] = reported
    with pytest.raises(NativeWorkerError, match='persistence negotiation'):
        client._initialize(CALIBRATION)


@pytest.mark.parametrize('inventory', [1200, 1201, 3000])
@pytest.mark.parametrize('reported', ['missing', 1200, 1201, 3000, True, None, '3000', 3000.])
def test_inventory_capacity_requires_exact_integer_ack(tmp_path, inventory, reported):
    client, response, requests = client_at(tmp_path)
    client.max_rgb_inventory = inventory
    if inventory > 1200:
        client.rgb_queue_policy = response['rgb_queue_policy'] = 'latest_after_metric_init_v1'
    if reported != 'missing':
        response['max_rgb_inventory'] = reported
    accepted = reported == 'missing' and inventory == 1200 or type(reported) is int and reported == inventory
    if accepted:
        client._initialize(CALIBRATION)
        assert client.initialized
    else:
        with pytest.raises(NativeWorkerError, match='RGB inventory negotiation'):
            client._initialize(CALIBRATION)
        assert not getattr(client, 'initialized', False)
    assert requests[0].get('max_rgb_inventory', 1200) == inventory
    assert ('max_rgb_inventory' in requests[0]) is (inventory > 1200)


@pytest.mark.parametrize('inventory', [0, 3001, True, None, '3000', 3000.])
def test_client_rejects_invalid_capacity_before_spawning(inventory):
    with pytest.raises(ValueError, match='max_rgb_inventory'):
        JointNativeWorkerClient('/unused', episode_id='episode', max_rgb_inventory=inventory)


@pytest.mark.parametrize('inventory', [1, 1200, 1201, 3000])
def test_client_normalizes_small_capacity_without_changing_default_wire(monkeypatch, inventory):
    from raum.perception.worker_client import NativeWorkerClient
    monkeypatch.setattr(NativeWorkerClient, '__init__', lambda *args, **kwargs: None)
    client = JointNativeWorkerClient('/unused', episode_id='episode', max_rgb_inventory=inventory,
        rgb_queue_policy='latest_after_metric_init_v1', preset='activebench_frontend_only_v1', fill_current_pose=False)
    assert client.max_rgb_inventory == max(1200, inventory)


@pytest.mark.parametrize('inventory', [1201, 3000])
def test_client_rejects_expanded_fifo_before_spawning(inventory):
    with pytest.raises(ValueError, match='expanded RGB inventory requires latest joint policy'):
        JointNativeWorkerClient('/unused', episode_id='episode', rgb_queue_policy='fifo', max_rgb_inventory=inventory)


@pytest.mark.parametrize('inventory', [None, 1, 1200, 1201, 3000, 3001, True, '3000'])
@pytest.mark.parametrize('queue', ['fifo', 'latest_after_metric_init_v1'])
def test_only_explicit_expansion_reaches_native_client(tmp_path, monkeypatch, inventory, queue):
    from types import SimpleNamespace
    from raum.policy import joint
    camera = dict(width=2, height=2, fx=2., fy=2., cx=1., cy=1.)
    calibration = dict(CALIBRATION, imu_is_si_seconds=True, frequency_hz=100, intrinsics_px=[2., 2., 1., 1.])
    options = dict(output_dir=str(tmp_path), initial_calibration=calibration,
        camera_intrinsics=camera, native_worker_path='/unused', native_python_exe='/unused',
        config_path='/unused', repo_root='/unused', episode_id='episode',
        rgb_queue_policy=queue, max_rgb_inventory=inventory, max_duration_s=300.)
    if inventory is not None and (type(inventory) is not int or inventory > 3000):
        with pytest.raises(ValueError, match='max_rgb_inventory|explicit RGB inventory'):
            joint._configuration(**options)
        return
    if inventory is not None and inventory > 1200 and queue == 'fifo':
        with pytest.raises(ValueError, match='expanded RGB inventory requires latest joint policy'):
            joint._configuration(**options)
        return
    config = joint._configuration(**options)
    assert config['max_rgb_inventory'] == (3000 if inventory is None else inventory)
    requests = []
    def client(*args, **kwargs):
        requests.append(kwargs)
        return SimpleNamespace(joint_state_root=str(tmp_path))
    monkeypatch.setattr(joint.JointSensorConsumer, 'client_class', staticmethod(client))
    monkeypatch.setattr(joint, 'JointStateStore', lambda *args, **kwargs: object())
    joint.JointSensorConsumer(config, lambda value: None)
    effective_native = max(1200, inventory) if inventory is not None else 1200
    assert requests[0].get('max_rgb_inventory', 1200) == effective_native
    assert ('max_rgb_inventory' in requests[0]) is (effective_native > 1200)
