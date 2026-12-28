"""Post-reap authentication/durability failure contracts, with CPU arrays only."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat

import pytest

from raum import launch
from raum.perception import checkpoint as module


SPEC = importlib.util.spec_from_file_location('checkpoint_cpu_publication_fixture',
    Path(__file__).with_name('test_gaussian_publication.py'))
FIXTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIXTURE)


def recorded(output, *, gs=False, layout='episode/method/native_client/native', revisions=2):
    native = output / layout
    fixture = FIXTURE.PublicationFixture(native/'joint_state', enabled=gs)
    receipts = [fixture.emit(empty=not gs)[0] for _ in range(revisions)]
    journal = native/'postmetric-host-timing.jsonl'
    journal.write_text(''.join(json.dumps({key:r[key] for key in ('revision','manifest_sha256')})+'\n'
                               for r in receipts))
    return native, journal, receipts


def receipt(output):
    return json.loads(output.with_name(output.name+'-checkpoint.json').read_text())


@pytest.mark.parametrize('gs,layout', [(False,'episode/method/native_client/native'), (True,'client/native')])
def test_real_store_authentication_reused_payloads_and_original_bytes(tmp_path, monkeypatch, gs, layout):
    output = tmp_path/'run'
    native, journal, rows = recorded(output, gs=gs, layout=layout)
    before = {p:(p.read_bytes(),p.stat().st_mtime_ns) for p in output.rglob('*') if p.is_file()}
    synced = []
    original_sync = module.os.fsync
    def sync(fd):
        synced.append((Path('/proc/self/fd/%d' % fd).resolve(), stat.S_ISDIR(os.fstat(fd).st_mode)))
        original_sync(fd)
    monkeypatch.setattr(module.os, 'fsync', sync)
    result = module.checkpoint(output, remaining_owners={})
    assert result['complete'] and result['receipt_durable']
    assert result == receipt(output)
    assert result['native_publication_authentication']['committed_publications'] == 2
    assert result['native_publication_authentication']['journal_sha256'] == hashlib.sha256(journal.read_bytes()).hexdigest()
    assert result['files'] == len(before) and result['bytes'] == sum(len(b) for b,_ in before.values())
    assert all((p.read_bytes(),p.stat().st_mtime_ns) == original for p,original in before.items())
    # Every native file, including the independent anchors, is synced before
    # any output directory; the external durable receipt commits last.
    assert set(before) <= {p for p,isdir in synced if not isdir}
    first_directory = next(i for i,(_,isdir) in enumerate(synced) if isdir)
    assert all(p in before for p,isdir in synced[:first_directory])
    assert synced[-1] == (tmp_path,True)
    with pytest.raises(FileExistsError):
        module.checkpoint(output, remaining_owners={})


@pytest.mark.parametrize('damage', ['journal_sha','missing','corrupt','unanchored','no_journal','truncated','second_journal'])
def test_missing_corrupt_or_unanchored_publications_never_claim_durability(tmp_path, damage):
    output = tmp_path/'run'
    native, journal, rows = recorded(output)
    meta = json.loads(Path(rows[0]['manifest_path']).read_text())
    component = Path(meta['keyframes'][0]['components']['depth']['path'])
    if damage == 'journal_sha':
        records = [json.loads(s) for s in journal.read_text().splitlines()]
        records[0]['manifest_sha256'] = '0'*64
        journal.write_text(''.join(json.dumps(r)+'\n' for r in records))
    elif damage == 'missing': component.unlink()
    elif damage == 'corrupt': component.write_bytes(b'corrupt reused component')
    elif damage == 'unanchored': journal.write_text(journal.read_text().splitlines()[0]+'\n')
    elif damage == 'no_journal': journal.unlink()
    elif damage == 'truncated': journal.write_text(journal.read_text().rstrip())
    else:
        other = output/'other';other.mkdir();(other/journal.name).write_text(journal.read_text())
    result = module.checkpoint(output, remaining_owners={})
    assert not result['complete'] and not receipt(output)['receipt_durable']
    assert result['error']


@pytest.mark.parametrize('kind', ['symlink','fifo','hardlink'])
def test_unsafe_files_refused_before_store_load(tmp_path, monkeypatch, kind):
    output = tmp_path/'run'; output.mkdir()
    outside = tmp_path/'outside'; outside.write_text('do not sync')
    path = output/'unsafe'
    if kind == 'symlink': path.symlink_to(outside)
    elif kind == 'fifo': os.mkfifo(path)
    else: os.link(outside,path)
    monkeypatch.setattr(module, '_authenticate', lambda root: pytest.fail('unsafe tree reached authentication'))
    assert not module.checkpoint(output, remaining_owners={})['complete']
    assert 'unsafe' in receipt(output)['error']


def test_owner_snapshot_is_rechecked_and_live_process_refused(tmp_path, monkeypatch):
    output = tmp_path/'run';output.mkdir()
    monkeypatch.setattr(launch, 'owned_snapshot', lambda path: {123:'original_start'})
    monkeypatch.setattr(module, '_authenticate', lambda root: pytest.fail('live owner reached authentication'))
    result = module.checkpoint(output, remaining_owners={})
    assert not result['complete'] and result['remaining_owners'] == {'123':'original_start'}


@pytest.mark.parametrize('stage', ['file','directory','receipt_file','receipt_directory'])
def test_fsync_failures_leave_only_incomplete_receipt(tmp_path, monkeypatch, stage):
    output = tmp_path/'run'; recorded(output,revisions=1)
    original = module.os.fsync
    def sync(fd):
        path = Path('/proc/self/fd/%d' % fd).resolve()
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        failure = ((stage=='file' and not directory and path.is_relative_to(output))
            or (stage=='directory' and directory and path==output)
            or (stage=='receipt_file' and not directory and path.parent==tmp_path)
            or (stage=='receipt_directory' and directory and path==tmp_path))
        if failure: raise OSError('injected '+stage+' fsync error')
        original(fd)
    monkeypatch.setattr(module.os,'fsync',sync)
    result = module.checkpoint(output, remaining_owners={})
    assert not result['complete'] and 'injected' in result['error']
    assert not receipt(output)['complete'] and not receipt(output)['receipt_durable']


def test_failed_initialization_with_no_committed_publications_is_not_acquisition_validation(tmp_path):
    output = tmp_path/'run';output.mkdir();(output/'failure.txt').write_text('original init failure')
    result = module.checkpoint(output, remaining_owners={})
    assert result['complete']
    assert result['native_publication_authentication']['committed_publications']==0
    assert 'not_assessed' in result['acquisition_validity']


@pytest.mark.parametrize('damage', [None,'descriptor','journal_ref','alias','finite','count','finalopt','missing_payload'])
def test_terminal_export_is_exact_online_surface_copy(tmp_path, damage):
    import numpy as np
    output = tmp_path/'run'
    native, journal, rows = recorded(output, gs=True)
    # The selected source can precede the final journal row, as a late native
    # publication earns no export/deadline credit. Retain just that one pin.
    original = rows[0]
    meta = json.loads(Path(original['manifest_path']).read_text())
    descriptor = meta['gaussian_surface']
    with np.load(descriptor['path'], allow_pickle=False) as archive:
        arrays = {key:archive[key] for key in archive.files}
    arrays['quats_wxyz'] = arrays['rotations'].copy()
    directory = native/'online_gaussians';directory.mkdir()
    payload = directory/'gaussians.npz'
    report = dict(source=dict(publication=original, descriptor=descriptor),
        native_gaussian_export_available=True, online_gaussian_mapping=True,
        finite_gaussians=True, final_optimization=False, gaussian_count=2,
        gaussians_path=str(payload))
    if damage == 'descriptor': descriptor['sha256']='0'*64
    elif damage == 'journal_ref': original['manifest_sha256']='0'*64
    elif damage == 'alias': arrays['quats_wxyz'][0,0]=0
    elif damage == 'finite': arrays['centers'][0,0]=np.nan
    elif damage == 'count': report['gaussian_count']=3
    elif damage == 'finalopt': report['final_optimization']=True
    if damage != 'missing_payload':np.savez_compressed(payload, **arrays)
    (directory/'export.json').write_text(json.dumps(report)+'\n')
    result = module.checkpoint(output,remaining_owners={})
    assert result['complete'] is (damage is None)
    if damage is None:
        export = result['native_publication_authentication']['terminal_export']
        assert export['verified'] and export['source_revision']==1 and export['gaussian_count']==2
    else:
        assert not receipt(output)['complete'] and result['error']


def _sensor_links(output, *, suffix='.png'):
    source = output/'stream'/('frame_00001.png' if suffix == '.png' else 'depth_00001.npy')
    source.parent.mkdir(parents=True)
    source.write_bytes(b'original sensor encoded bytes')
    aliases = []
    for parent, role in [('method', 'worker'), ('runtime_worker', 'host'), ('', 'worker')]:
        path = output/parent/('ros-sensors-'+role)/('a'*64+suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, path)
        aliases.append(path)
    return source, aliases


@pytest.mark.parametrize('suffix', ['.png', '.npy'])
def test_complete_internal_sensor_links_preserve_per_path_inventory(tmp_path, monkeypatch, suffix):
    output = tmp_path/'run'
    source, aliases = _sensor_links(output, suffix=suffix)
    before = {path:(path.read_bytes(),path.stat().st_ino,path.stat().st_mtime_ns)
              for path in [source,*aliases]}
    synced = []
    original = module.os.fsync
    def sync(fd):
        synced.append(Path('/proc/self/fd/%d' % fd).resolve())
        original(fd)
    monkeypatch.setattr(module.os, 'fsync', sync)
    result = module.checkpoint(output, remaining_owners={})
    assert result['complete'] and result['receipt_durable']
    assert result['files'] == 4 and result['unique_files'] == 1
    assert result['bytes'] == len(source.read_bytes())*4
    assert result['unique_bytes'] == len(source.read_bytes())
    assert result['shared_sensor_inodes'] == 1
    inventory = hashlib.sha256()
    for path in sorted(before):
        inventory.update((json.dumps([str(path.relative_to(output)), len(before[path][0]),
            hashlib.sha256(before[path][0]).hexdigest()], separators=(',', ':'))+'\n').encode())
    assert result['inventory_sha256'] == inventory.hexdigest()
    assert set(before) <= set(synced)
    assert {path:(path.read_bytes(),path.stat().st_ino,path.stat().st_mtime_ns)
            for path in before} == before


@pytest.mark.parametrize('damage', ['external_alias', 'no_canonical', 'second_canonical',
    'wrong_cache_directory', 'wrong_cache_name', 'mixed_extension', 'symlink_directory'])
def test_sensor_link_groups_refuse_external_or_unrelated_aliases(tmp_path, monkeypatch, damage):
    output = tmp_path/'run'
    source, aliases = _sensor_links(output)
    if damage == 'external_alias':
        os.link(source, tmp_path/'outside.png')
    elif damage == 'no_canonical':
        source.unlink()
    elif damage == 'second_canonical':
        os.link(source, source.with_name('frame_00002.png'))
    elif damage == 'wrong_cache_directory':
        os.link(source, output/'unrelated.png')
    elif damage == 'wrong_cache_name':
        aliases[0].rename(aliases[0].with_name('not-a-content-digest.png'))
    elif damage == 'mixed_extension':
        aliases[0].rename(aliases[0].with_suffix('.npy'))
    else:
        cache = aliases[0].parent
        renamed = cache.with_name('moved-cache')
        cache.rename(renamed)
        cache.symlink_to(renamed, target_is_directory=True)
    monkeypatch.setattr(module, '_authenticate', lambda root: pytest.fail('unsafe hardlink group reached authentication'))
    result = module.checkpoint(output, remaining_owners={})
    assert not result['complete'] and not result['receipt_durable']
    assert 'unsafe' in result['error']


@pytest.mark.parametrize('mutation', ['external_link', 'replace_alias', 'content'])
def test_sensor_link_identity_mutation_after_scan_is_refused(tmp_path, monkeypatch, mutation):
    output = tmp_path/'run'
    source, aliases = _sensor_links(output)
    original = module._authenticate
    def mutate(root):
        result = original(root)
        if mutation == 'external_link':
            os.link(source, tmp_path/'outside.png')
        elif mutation == 'replace_alias':
            aliases[0].unlink()
            aliases[0].write_bytes(source.read_bytes())
        else:
            source.write_bytes(b'changed sensor payload after inventory')
        return result
    monkeypatch.setattr(module, '_authenticate', mutate)
    result = module.checkpoint(output, remaining_owners={})
    assert not result['complete'] and not result['receipt_durable']


def test_internal_hardlinked_native_components_are_still_refused(tmp_path, monkeypatch):
    output = tmp_path/'run'
    native, _, _ = recorded(output, revisions=1)
    path = next((native/'joint_state').glob('**/*.npy'))
    os.link(path, output/'native-alias.npy')
    monkeypatch.setattr(module, '_authenticate', lambda root: pytest.fail('native hardlink reached authentication'))
    assert not module.checkpoint(output, remaining_owners={})['complete']


def test_explicit_diagnostic_receipt_preserves_failed_original(tmp_path):
    output = tmp_path/'run'
    source, _ = _sensor_links(output)
    outside = tmp_path/'outside.png'
    os.link(source, outside)
    first = module.checkpoint(output, remaining_owners={})
    assert not first['complete']
    old = output.with_name(output.name+'-checkpoint.json')
    original = old.read_bytes()
    outside.unlink()
    diagnostic = tmp_path/'run-checkpoint-diagnostic01.json'
    later = module.checkpoint(output, remaining_owners={}, receipt_path=diagnostic)
    assert later['complete'] and json.loads(diagnostic.read_text()) == later
    assert old.read_bytes() == original
    with pytest.raises(FileExistsError):
        module.checkpoint(output, remaining_owners={}, receipt_path=diagnostic)
    with pytest.raises(ValueError, match='JSON sibling'):
        module.checkpoint(output, remaining_owners={}, receipt_path=output/'nested.json')


def test_full_tree_checkpoint_syncs_frontend_json_and_local_npz(tmp_path,monkeypatch):
    output=tmp_path/'run'; native,_,_=recorded(output)
    frontend=native/'frontend_pose_commits';frontend.mkdir()
    # Full-tree durability is independent of frontend schema authentication,
    # which remains the live consumer's responsibility.
    commit=frontend/'00000001.json';commit.write_text('{"commit_revision":1}')
    local=frontend/'00000001.local.npz'
    import numpy as np
    np.savez(local,depth=np.ones((2,2),dtype=np.float32))
    synced=[];original=module.os.fsync
    def sync(fd):
        synced.append(Path('/proc/self/fd/%d'%fd).resolve());return original(fd)
    monkeypatch.setattr(module.os,'fsync',sync)
    result=module.checkpoint(output,remaining_owners={})
    assert result['complete'] and result['receipt_durable']
    assert {commit,local,frontend} <= set(synced)
    assert synced.index(commit)<synced.index(frontend) and synced.index(local)<synced.index(frontend)
