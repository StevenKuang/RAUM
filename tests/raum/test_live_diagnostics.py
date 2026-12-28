"""Explicit shared-GPU launch admission and sparse atomic receipt identities."""
import hashlib
import json
import struct
import sys

import numpy as np
import pytest
import yaml

from raum import launch
from raum.planning import navigation as nav
from test_local_obstacle_safety import observation,header,cell


def descriptor_digest(obs):
    depth=obs['coded_depth']
    digest=hashlib.sha256(str((depth.dtype.str,depth.shape)).encode())
    digest.update(memoryview(depth).cast('B'))
    token=(obs['source_id'],nav.LocalObstacleLedger._revision(obs['payload_revision'])[1],obs['time_s'],
        np.asarray(obs['pose_c2w_cv'],dtype=np.float64).tobytes(),
        np.asarray(obs['intrinsics_px'],dtype=np.float64).tobytes(),obs['hit_cell_ids'].tobytes(),digest.digest())
    return nav.local_obstacle_descriptor_sha256(token)


def test_success_hashes_reconstruct_exact_state_and_initial_previous_identity():
    ledger=nav.LocalObstacleLedger()
    digest=hashlib.sha256()
    for value in (b'local_obstacle_state_v1',b'',b'',b'unbound',b''):
        digest.update(struct.pack('<Q',len(value)));digest.update(value)
    obs=observation(hits=[cell()])
    result=ledger.update(obs,header(),1.01)
    assert result['commit_sequence']==1 and result['previous_state_sha256']==digest.hexdigest()
    assert result['blocked_cell_ids_sha256']==hashlib.sha256(np.asarray([cell()],dtype='<i8').tobytes()).hexdigest()
    expected=nav.local_obstacle_state_hashes(ledger.cell_ids,ledger.last_hit_time_s,header(),
        obs['episode_id'],obs['gravity_transform'],measurement_time_s=obs['time_s'],
        descriptor_sha256s=[descriptor_digest(obs)])
    assert expected['state_sha256']==result['state_sha256']
    assert result['descriptor_sha256']==descriptor_digest(obs)
    assert result['commit_monotonic_s']>0
    assert result['commit_episode_time_s']==obs['time_s']+result['source_age_s']
    changed=nav.local_obstacle_state_hashes(ledger.cell_ids,ledger.last_hit_time_s+.1,header(),
        obs['episode_id'],obs['gravity_transform'],measurement_time_s=obs['time_s'],
        descriptor_sha256s=[descriptor_digest(obs)])
    assert changed['state_sha256']!=result['state_sha256']


def test_duplicate_cancellation_failure_and_owner_checkpoint_keep_commit_chain():
    ledger=nav.LocalObstacleLedger()
    first=ledger.update(observation(hits=[cell()]),header(),1.01)
    checkpoint=ledger.snapshot()
    duplicate=ledger.update(observation(hits=[cell()]),header(),1.02)
    for key in ('commit_sequence','state_sha256','previous_state_sha256','descriptor_sha256','commit_monotonic_s','commit_episode_time_s'):
        assert duplicate[key]==first[key]
    def cancel(phase):
        if phase=='local_obstacle_update_commit':raise TimeoutError('cancel')
    with pytest.raises(TimeoutError):
        ledger.update(observation(1.1,hits=[cell((4,3,2))]),header(),1.11,cancel)
    assert ledger._state is checkpoint[1] and ledger._commit_metadata==checkpoint[3]
    assert 'commit_sequence' not in ledger.last_receipt and 'state_sha256' not in ledger.last_receipt
    second=ledger.update(observation(1.1,hits=[cell((4,3,2))]),header(),1.11)
    assert second['commit_sequence']==2 and second['previous_state_sha256']==first['state_sha256']
    with pytest.raises(ValueError,match='owner'):
        nav.LocalObstacleLedger().restore(checkpoint)
    ledger.restore(checkpoint)
    assert ledger._commit_metadata==checkpoint[3]
    assert ledger.update(observation(hits=[cell()]),header(),1.02)['commit_sequence']==1


def test_telemetry_work_precedes_final_original_age_check(monkeypatch):
    ledger=nav.LocalObstacleLedger()
    before=ledger.snapshot()
    clock=[100.]
    monkeypatch.setattr(nav.time,'perf_counter',lambda:clock[0])
    original=nav.local_obstacle_state_hashes
    def expensive(*args,**kwargs):
        result=original(*args,**kwargs)
        clock[0]+=2.1
        return result
    monkeypatch.setattr(nav,'local_obstacle_state_hashes',expensive)
    result=ledger.update(observation(hits=[cell()]),header(),1.01)
    assert not result['admitted'] and result['reason']=='stale_local_observation_at_update_commit'
    assert ledger._state is before[1] and ledger._commit_metadata==before[3]
    assert 'commit_sequence' not in result and 'state_sha256' not in result


@pytest.fixture
def launcher_fixture(tmp_path,monkeypatch):
    backend=tmp_path/'backend';backend.mkdir()
    for name in ('worker.py','native.yaml','existing.so'):(backend/name).touch()
    episode=tmp_path/'episode-source.yaml'
    episode.write_text(yaml.safe_dump({'episode':{'clock_mode':'realtime_wall_v1',
        'realtime':{'max_source_age_s':2.,'action_ttl_s':2.}}}))
    config=tmp_path/'recipe.yaml'
    config.write_text(yaml.safe_dump(dict(schema='raum_launch_v1',episode=str(episode),
        runtime=dict(transport='pipe',method_python=sys.executable,habitat_python=sys.executable),
        method_options=dict(native_worker_path=str(backend/'worker.py'),config_path=str(backend/'native.yaml'),
            repo_root=str(backend)),environment=dict(RAUM_NATIVE_CACHE_MODULE=str(backend/'existing.so'),
                RAUM_NATIVE_EXPOSURE_IMU_MODULE=str(backend/'existing.so')))))
    monkeypatch.setattr(launch,'ROOT',tmp_path)
    def command(args,**kwargs):
        if args[0]=='git':return 'fixture-head\n'
        if '--query-compute-apps=pid,used_gpu_memory,gpu_uuid' in args:return '1234, 512, GPU-fixture\n'
        return '0, GPU-fixture, 24000, 1024, 22976\n'
    monkeypatch.setattr(launch.subprocess,'check_output',command)
    return config,tmp_path


def test_preparation_records_explicit_flag_but_never_passes_to_method(launcher_fixture):
    config,root=launcher_fixture
    for shared in (False,True):
        _,out,command,_=launch.prepare(config,root/str(shared),share_gpu=shared)
        receipt=json.loads((out/'submitted.json').read_text())
        execution=receipt['gpu_execution']
        assert execution['share_gpu'] is shared
        assert (execution['preparation_snapshot'] is not None) is shared
        if shared:assert execution['preparation_snapshot']['processes'][0]['pid']==1234
        options=json.loads((out/'agent-options.json').read_text())
        assert 'share_gpu' not in options and 'share-gpu' not in ' '.join(command)
        expected=dict(yaml.safe_load(config.read_text())['method_options'],observer_debug_recording=False)
        assert yaml.safe_load((out/'recipe.yaml').read_text())['method_options']==expected


@pytest.mark.parametrize('shared',[False,True])
def test_busy_gpu_refused_by_default_only_explicit_cli_flag_admits(launcher_fixture,monkeypatch,shared):
    config,root=launcher_fixture
    processes=[]
    class Host:
        def wait(self):return 0
    monkeypatch.setattr(launch.subprocess,'Popen',lambda *a,**k:processes.append((a,k)) or Host())
    monkeypatch.setattr(launch,'stop',lambda *a,**k:None)
    argv=['--config',str(config),'--out',str(root/'main')]+(['--share-gpu'] if shared else [])
    if shared:launch.main(argv)
    else:
        with pytest.raises(RuntimeError,match='existing GPU owners'):launch.main(argv)
    assert bool(processes) is shared
    receipt=json.loads((root/'main/gpu-launch.json').read_text())
    assert receipt['admitted'] is shared and receipt['snapshot']['processes'][0]['used_memory_mib']==512
