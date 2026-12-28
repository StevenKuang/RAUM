"""CPU support/receipt contracts; a fake native fit checks noninterference."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch

SOURCE = Path(__file__).resolve().parents[2] / 'native/estimator/dynamics.py'
spec = importlib.util.spec_from_file_location('_raum_uncertainty_cpu_contract', SOURCE)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def geometry(n=3):
    poses = torch.zeros(n, 7)
    poses[:, 6] = 1
    return poses, torch.ones(n, 3, 4), torch.tensor([1.,1.,0.,0.])


def test_inclusive_bounds_and_homogeneous_depth_predicate():
    p,d,k = geometry()
    ii,jj = torch.tensor([0]),torch.tensor([2])
    assert native.projection_support_counts(p,d,k,ii,jj) == ([[12,12]],12)
    p[2,0] = 1
    assert native.projection_support_counts(p,d,k,ii,jj)[0] == [[9,12]]
    p[2,:3] = torch.tensor([0.,0.,-.75])
    assert native.projection_support_counts(p,d,k,ii,jj)[0] == [[1,12]]
    p[2,2] = -.7501
    assert native.projection_support_counts(p,d,k,ii,jj)[0] == [[0,12]]


def test_rotation_and_directed_source_disparity_are_not_symmetric():
    p,d,k = geometry()
    p[2,0] = 1
    d[2] = 2
    counts,_ = native.projection_support_counts(p,d,k,torch.tensor([0,2]),torch.tensor([2,0]))
    assert counts == [[9,12],[6,12]]
    p[2,:] = torch.tensor([0.,0.,0.,0.,1.,0.,0.])
    assert native.projection_support_counts(p,d,k,torch.tensor([0]),torch.tensor([2]))[0] == [[0,12]]


def test_diagnostic_does_not_add_positive_disparity_gate():
    p,d,k = geometry()
    d[0] = 0
    p[2,0] = 100
    assert native.projection_support_counts(p,d,k,torch.tensor([0]),torch.tensor([2]))[0] == [[12,0]]


@pytest.fixture
def fit(monkeypatch):
    calls = []
    def step(p,d,k,features,u,theta,a,b,*args,**kwargs):
        calls.append((a.clone(),b.clone()))
        u.add_(.03)
        theta.add_(.001)
    monkeypatch.setitem(sys.modules, 'raum_dynamics', SimpleNamespace(step=step))
    return calls


def estimator(diagnostics=False, **settings):
    owner = native.DynamicUncertainty(dict(diagnostics=diagnostics, **settings), 3, (24,32), device='cpu')
    owner.features = {i:torch.ones(384,3,4) for i in range(3)}
    owner.source_lookup = {source:dict(source_id=f'frame-{source}',time_s=stamp)
                           for source,stamp in ((10,0.),(20,.5),(30,1.))}
    owner.context = dict(input_source_index=30,input_source_id='frame-30',input_time_s=1.,publication_revision=5)
    return owner


CONTEXT = dict(phase='visual_ba_after_solve',geometry_generation=0,geometry_revision=7,
               slot_sources={0:10,1:20,2:30},slot_times={0:0.,1:.5,2:1.})


def test_no_overlap_logged_without_changing_fit_or_observed(fit,tmp_path):
    p,d,k = geometry()
    p[2,:] = torch.tensor([0.,0.,0.,0.,1.,0.,0.])
    off,on = estimator(),estimator(True)
    on.journal_path = tmp_path/'updates.jsonl'
    for owner in (off,on):
        owner.update(p,d,k,torch.tensor([0,1]),torch.tensor([2,2]),diagnostic_context=CONTEXT)
    assert torch.equal(off.uncertainties,on.uncertainties)
    assert torch.equal(off.theta,on.theta) and torch.equal(off.observed,on.observed)
    assert off.last_stats == on.last_stats and on.updates == 1
    assert off.diagnostic_count == 0 and off.last_diagnostic is None
    row = json.loads(on.journal_path.read_text())
    assert row['status']=='updated' and row['retained_edge_count']==1
    assert row['edges'][0]['recomputed_supported_pixels']==0
    assert row['edges'][0]['source']['source_id']=='frame-10'
    assert row['edges'][0]['target']['source_id']=='frame-30'
    assert row['edges'][0]['measurement_gap_s']==1.
    assert row['source_mapping_complete'] and row['geometry_revision']==7
    assert row['optimizer_or_observed_changed_by_diagnostics'] is False
    assert on.observed.tolist()==[True,False,True]


@pytest.mark.parametrize('reason',['no_edges_after_slot_gap','max_update_frames','missing_frame_features'])
def test_skips_have_source_receipts_without_fitting(fit,tmp_path,reason):
    owner=estimator(True,**({'max_update_frames':1} if reason=='max_update_frames' else {}))
    owner.journal_path=tmp_path/'updates.jsonl'
    p,d,k=geometry()
    ii,jj=torch.tensor([0]),torch.tensor([2])
    if reason=='no_edges_after_slot_gap':jj=torch.tensor([1])
    if reason=='missing_frame_features':owner.features.pop(2)
    owner.update(p,d,k,ii,jj,diagnostic_context=CONTEXT)
    row=json.loads(owner.journal_path.read_text())
    assert row['status']=='skipped' and row['skip_reason']==reason
    assert owner.updates==0 and not owner.observed.any() and not fit


def test_per_call_receipt_and_explicit_edge_truncation(fit,tmp_path):
    owner=estimator(True,max_diagnostic_edges=1)
    owner.journal_path=tmp_path/'updates.jsonl'
    p,d,k=geometry()
    for revision in (1,2):
        owner.update(p,d,k,torch.tensor([0,2]),torch.tensor([2,0]),
                     diagnostic_context=dict(CONTEXT,geometry_revision=revision))
    rows=[json.loads(line) for line in owner.journal_path.read_text().splitlines()]
    assert [r['update_id'] for r in rows]==[1,2]
    assert [r['geometry_revision'] for r in rows]==[1,2]
    assert all(r['edge_count']==2 and r['edges_truncated'] and len(r['edges'])==1 for r in rows)
    assert all(r['diagnostic_status']=='incomplete' and 'edge_receipt_truncated' in r['diagnostic_failure_reasons'] for r in rows)
    assert len(fit)==2 and all(len(a)==2 for a,b in fit)


def test_journal_refuses_to_overwrite_prior_evidence(fit,tmp_path):
    owner=estimator(True);owner.journal_path=tmp_path/'updates.jsonl'
    owner.journal_path.write_text('previous evidence\n')
    p,d,k=geometry()
    with pytest.raises(FileExistsError):
        owner.update(p,d,k,torch.tensor([0]),torch.tensor([2]),diagnostic_context=CONTEXT)
    assert owner.journal_path.read_text()=='previous evidence\n'


def test_missing_source_identity_marks_diagnostic_incomplete(fit):
    owner=estimator(True)
    owner.source_lookup.pop(30)
    p,d,k=geometry()
    owner.update(p,d,k,torch.tensor([0]),torch.tensor([2]),diagnostic_context=CONTEXT)
    assert owner.last_diagnostic['diagnostic_status']=='incomplete'
    assert owner.last_diagnostic['diagnostic_failure_reasons']==['source_mapping_incomplete']
    assert owner.last_diagnostic['edges'][0]['target']['source_id'] is None
    assert owner.observed.tolist()==[True,False,True] and len(fit)==1
