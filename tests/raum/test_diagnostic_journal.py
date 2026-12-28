"""Default durability, OS-visible unified appends and final owner barrier."""
import hashlib
import json
import os
import threading
import time

import pytest

from raum.policy.joint import RaumJointAgent
from raum.policy.unified import RaumUnifiedAgent


def owner(tmp_path,cls=RaumUnifiedAgent):
    agent=cls.__new__(cls)
    agent._log_lock=threading.Lock()
    agent.ledger=tmp_path/'journal.jsonl'
    agent.ledger.touch()
    agent.planner=None;agent.planner_owner=None
    return agent


def test_old_default_fsync_and_unified_os_visible_complete_append(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(os,'fsync',lambda fd:calls.append(fd))
    old=owner(tmp_path,RaumJointAgent)
    old._record(dict(event='old',source_time_s=1.))
    assert len(calls)==1 and not hasattr(old,'finalize_diagnostics')
    current=owner(tmp_path)
    current._record(dict(event='main',source_time_s=2.))
    assert len(calls)==1
    rows=[json.loads(line) for line in current.ledger.read_text().splitlines()]
    assert [row['event'] for row in rows]==['old','main']
    assert rows[-1]['source_time_s']==2. and rows[-1]['monotonic_s']>=rows[0]['monotonic_s']


def test_final_barrier_seals_syncs_exact_full_file_and_returns_external_receipt(tmp_path,monkeypatch):
    agent=owner(tmp_path)
    agent._record(dict(event='last_owner_cleanup',source_time_s=7.))
    original=agent.ledger.read_bytes()
    calls=[];actual=os.fsync
    def sync(fd):calls.append(fd);actual(fd)
    monkeypatch.setattr(os,'fsync',sync)
    deadline=time.monotonic()+2.
    result=agent.finalize_diagnostics(deadline_monotonic_s=deadline)
    assert result['clean'] and result['sealed'] and result['within_deadline']
    assert result['rows']==1 and result['bytes']==len(original)
    assert result['sha256']==hashlib.sha256(original).hexdigest()
    assert len(calls)==2 and result['file_fsync'] and result['directory_fsync']
    assert result['original_deadline_monotonic_s']==deadline
    assert agent.ledger.read_bytes()==original
    assert agent.finalize_diagnostics(deadline_monotonic_s=deadline)==result and len(calls)==2
    with pytest.raises(RuntimeError,match='sealed'):
        agent._record(dict(event='too_late'))


@pytest.mark.parametrize('failure',['sync','expired','late','owners_live','partial_row'])
def test_failed_final_barrier_is_truthful_and_never_grants_extra_time(tmp_path,monkeypatch,failure):
    agent=owner(tmp_path)
    agent._record(dict(event='original'))
    deadline=time.monotonic()+2.
    if failure=='sync':
        monkeypatch.setattr(os,'fsync',lambda fd:(_ for _ in ()).throw(OSError('disk failure')))
    if failure=='expired':
        agent._cleanup_deadline_monotonic_s=time.monotonic()-1.
    if failure=='owners_live':agent.planner_owner=threading.get_ident()
    if failure=='partial_row':
        with agent.ledger.open('ab') as stream:stream.write(b'{')
    if failure=='late':
        clock=[time.monotonic()]
        deadline=clock[0]+.01
        monkeypatch.setattr(time,'monotonic',lambda:clock[0])
        def late(fd):clock[0]+=.02
        monkeypatch.setattr(os,'fsync',late)
    with pytest.raises((OSError,TimeoutError,RuntimeError)) as caught:
        agent.finalize_diagnostics(deadline_monotonic_s=deadline)
    receipt=caught.value.receipt
    assert not receipt['clean'] and receipt['status']=='failed'
    assert receipt['original_deadline_monotonic_s']<=deadline
    if failure in ('late','expired'):assert not receipt['within_deadline']
    if failure not in ('expired','owners_live'):
        assert receipt['sealed']
        with pytest.raises(RuntimeError,match='sealed'):agent._record(dict(event='bad'))


def test_append_failure_propagates_without_a_background_queue(tmp_path):
    agent=owner(tmp_path)
    agent.ledger.unlink();agent.ledger.mkdir()
    with pytest.raises(IsADirectoryError):agent._record(dict(event='write_failure'))
