"""Measured failed gap, using the actual original CPU selection policy."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('campaign_gap_native_policy',Path(__file__).resolve().parents[2]/'native/native_frame_selection.py')
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def test_recorded_campaign_gap_cannot_be_bridged_without_an_exposure():
    times=[231.429103827,232.637677340]
    assert times[1]-times[0]==pytest.approx(1.208573513,abs=1e-12)
    frames=[dict(source_id='recorded-'+str(i),source_index=i,time=t,role='stream',rgb_sha256=hashlib.sha256(str(i).encode()).hexdigest()) for i,t in enumerate(times)]
    policy=native.LatestRgbSelection()
    assert native.POLICY=='latest_after_metric_init_v1'
    policy.observe_completed(dict(metric_initialized=True,inertial_ba_steps=1,finite_state_status=True,
        current_pose_c2w_cv=np.eye(4).tolist(),current_pose_source_id=frames[0]['source_id'],
        current_pose_time_s=times[0],completed_monotonic_s=1.),1)
    imus=np.zeros((3,7),dtype=np.float64)
    imus[:,0]=[times[0]-.01,times[0],times[1]+.01]
    request=dict(schema='raum_latest_selection_request_v1',batch_id=1,sequence_range=[1,2],
        host_trigger_revision=1,latest_requested=True,rgb_bridge_enabled=True)
    selected,ledger=policy.choose(frames,imus,{0},request,interval_s=1.)
    assert selected==[]
    assert ledger['selection_reason']=='unbridgeable_input_gap'
    assert ledger['rgb_bridge_interval_s']==1.
    assert ledger['completed_source_gap_s']==times[1]-times[0]
    assert ledger['selected_step_gaps_s']==[]
    assert ledger['remaining_eligible_gap_s']==times[1]-times[0]
    policy.complete(ledger,frames,{0})
    assert ledger['pending']==[native.LatestRgbSelection.identity(frames[1])]
    assert not ledger['deliberately_skipped']
