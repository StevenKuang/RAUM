"""Completed-publication schedule variant; host scalars only, no tensor imports."""
from collections.abc import Mapping
import copy
from dataclasses import asdict, dataclass
import math
import os
import re

SCHEMA = 'activebench_postmetric_schedule_v1'
BACKENDS = ('completed_full_v1', 'completed_balanced_v1')
MONO_REFINEMENT_POLICIES = ('legacy_v1', 'completed_no_jdsa_v1')
CADENCES = {'post_metric_completed_1s_v1': 1., 'post_metric_completed_0p5s_v1': .5}
LEGACY_CADENCES = ('native_3s_v1', 'post_metric_1s_v1')
ORIGINAL = {'first': (0, 1, 2, 3), 'second': (0, 1)}


def _require(value, message):
    if not value:
        raise ValueError('postmetric schedule: ' + message)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum, 'invalid ' + name)
    return value


def _time(value, name):
    _require(type(value) in (float, int) and math.isfinite(value) and value >= 0, 'invalid ' + name)
    return float(value)


@dataclass(frozen=True)
class Settings:
    policy: str
    cadence_policy: str
    gap_threshold_s: float
    mono_refinement_policy: str = 'legacy_v1'
    imu_factor_multiplier: float = 1.


@dataclass(frozen=True)
class CompletedProof:
    revision: int
    manifest_sha256: str
    input_source_index: int
    input_time_s: float
    metric_initialized: bool
    finite_state_status: bool
    inertial_ba_steps: int
    episode_id: str
    native_child_pid: int
    # throughput_v1 (2026-11-05, Publication.per_batch): tracks since this committed publication that published no
    # joint state, and the native BA counter / metric flag after the last of them. With none (0) the entry state
    # is the committed one, as before; otherwise the entry check uses the recorded post-track state, while
    # `active` and the JDSA/IMU-factor decisions still follow the committed publication's state.
    tracked_since_commit: int = 0
    entry_inertial_ba_steps: int = -1
    entry_metric_initialized: bool = False


@dataclass(frozen=True)
class Entry:
    settings: Settings
    input_source_index: int
    input_time_s: float
    metric_initialized_at_entry: bool
    inertial_ba_steps_at_entry: int
    previous_completed_proof: object
    active: bool
    effective_gap_threshold_s: float


def _imu_multiplier(value):
    _require(type(value) in (int,float) and math.isfinite(value) and value in (1.,10.,100.),
             'IMU factor multiplier must be numeric 1,10 or100')
    return float(value)


def validate_config(full_config):
    tracking = full_config.get('Tracking', {})
    backend = tracking.get('post_metric_backend_policy')
    imu_multiplier = _imu_multiplier(tracking.get('post_metric_imu_factor_multiplier',1.))
    mono = tracking.get('post_metric_mono_refinement_policy', 'legacy_v1')
    _require(type(mono) is str and mono in MONO_REFINEMENT_POLICIES, 'invalid mono refinement policy')
    cadence = tracking.get('motion_filter', {}).get('post_metric_temporal_policy', 'native_3s_v1')
    if backend is None and cadence in LEGACY_CADENCES:
        _require(imu_multiplier == 1., 'IMU factor multiplier requires completed backend/cadence')
        _require(mono == 'legacy_v1', 'mono refinement policy requires completed backend/cadence')
        return None
    _require(backend in BACKENDS and cadence in CADENCES, 'partial or incompatible backend/cadence configuration')
    return Settings(backend, cadence, CADENCES[cadence], mono, imu_multiplier)


def _ba_steps(video):
    return _integer(video.solver_stats['inertial_ba_steps'], 'native inertial BA counter')


def _proof(value, video, source, stamp, steps, metric):
    if value is None:
        return None
    fields = set(CompletedProof.__dataclass_fields__)
    optional = {'tracked_since_commit', 'entry_inertial_ba_steps', 'entry_metric_initialized'}
    _require(isinstance(value, Mapping) and fields - optional <= set(value) <= fields, 'invalid prior completed proof fields')
    proof = CompletedProof(**dict(value))
    _integer(proof.revision, 'prior revision', 1)
    _require(type(proof.manifest_sha256) is str and re.fullmatch('[0-9a-f]{64}', proof.manifest_sha256) is not None, 'invalid prior manifest SHA')
    _integer(proof.input_source_index, 'prior source index')
    _time(proof.input_time_s, 'prior source time')
    _require(type(proof.metric_initialized) is bool and type(proof.finite_state_status) is bool and proof.finite_state_status, 'invalid/nonfinite prior completed state')
    _integer(proof.inertial_ba_steps, 'prior BA counter')
    _require(type(proof.episode_id) is str and proof.episode_id and proof.episode_id == getattr(video, '_activebench_postmetric_episode_id', None), 'prior episode differs')
    _require(type(proof.native_child_pid) is int and proof.native_child_pid == os.getpid(), 'prior native child differs')
    _require(proof.input_source_index < source and proof.input_time_s < stamp, 'prior completed source/time does not precede input')
    _integer(proof.tracked_since_commit, 'tracks since commit')
    if proof.tracked_since_commit:
        _integer(proof.entry_inertial_ba_steps, 'post-track BA counter')
        _require(type(proof.entry_metric_initialized) is bool and proof.entry_inertial_ba_steps >= proof.inertial_ba_steps
                 and (proof.entry_metric_initialized or not proof.metric_initialized), 'invalid post-track entry state')
        entry_steps, entry_metric = proof.entry_inertial_ba_steps, proof.entry_metric_initialized
    else:
        _require(proof.entry_inertial_ba_steps in (-1, proof.inertial_ba_steps)
                 and proof.entry_metric_initialized in (False, proof.metric_initialized), 'entry state without tracks since commit')
        entry_steps, entry_metric = proof.inertial_ba_steps, proof.metric_initialized
    _require(entry_steps == steps and entry_metric == metric, 'prior committed/native entry state differs')
    return proof


def begin_track(video, settings, source_index, time_s, previous_completed_proof):
    if settings is None:
        video._activebench_postmetric_entry = None
        video._activebench_postmetric_execution = None
        return None
    _require(isinstance(settings, Settings) and settings.policy in BACKENDS and settings.cadence_policy in CADENCES
             and settings.gap_threshold_s == CADENCES[settings.cadence_policy]
             and type(settings.mono_refinement_policy) is str
             and settings.mono_refinement_policy in MONO_REFINEMENT_POLICIES, 'invalid settings')
    _imu_multiplier(settings.imu_factor_multiplier)
    old = getattr(video, '_activebench_postmetric_execution', None)
    _require(old is None or old['finished'], 'previous whole track was not finished')
    source = _integer(source_index, 'input source index')
    stamp = _time(time_s, 'input source time')
    metric = video.IMU_initialized
    _require(type(metric) is bool, 'native metric flag must be a host Boolean')
    steps = _ba_steps(video)
    prior = _proof(previous_completed_proof, video, source, stamp, steps, metric)
    active = bool(prior is not None and metric and steps > 0 and prior.metric_initialized and prior.inertial_ba_steps > 0)
    entry = Entry(settings, source, stamp, metric, steps, prior, active, settings.gap_threshold_s if active else 3.)
    video._activebench_postmetric_entry = entry
    video._activebench_postmetric_execution = dict(entry=entry, seal=asdict(entry), finished=False,
        motion_consumed=False, admission=None, regular_updates=[], frontend_path='not_called',
        frontend_deleted_penultimate=None, initializer_paths=[], half_only_admission=False)
    summaries = getattr(video, '_activebench_postmetric_summaries', None)
    if summaries is None:
        summaries = dict(first_activation=None, first_half_only_admission=None)
        video._activebench_postmetric_summaries = summaries
    if active and summaries['first_activation'] is None:
        summaries['first_activation'] = _entry_report(entry)
    return entry


def _state(video):
    entry = getattr(video, '_activebench_postmetric_entry', None)
    if entry is None:
        _require(getattr(video, '_activebench_postmetric_execution', None) is None, 'entry removed during whole track')
        return None
    state = getattr(video, '_activebench_postmetric_execution', None)
    _require(state is not None and state['entry'] is entry and asdict(entry) == state['seal'], 'entry replaced or mutated')
    _require(not state['finished'], 'whole track already finished')
    return state


def motion_threshold(video, source_index, time_s):
    state = _state(video)
    _require(state is not None, 'new cadence requires begin_track before motion filter')
    entry = state['entry']
    _integer(source_index, 'motion input source index')
    _time(time_s, 'motion input time')
    _require(source_index == entry.input_source_index and float(time_s) == entry.input_time_s, 'motion input differs from frozen entry')
    _require(not state['motion_consumed'], 'motion entry consumed twice')
    state['motion_consumed'] = True
    return entry


def record_admission(video, source_index, time_s, admission, flow_threshold):
    state = _state(video)
    if state is None:
        return
    entry = state['entry']
    _require(state['motion_consumed'] and source_index == entry.input_source_index and float(time_s) == entry.input_time_s, 'admission source differs from frozen entry')
    _require(admission['input_source_index'] == source_index and admission['input_time_s'] == float(time_s), 'admission receipt source differs')
    _require(all(value is None or type(value) in (str, int, float, bool) for value in admission.values()), 'admission receipt must contain bounded scalars')
    _require(all(type(value) is not float or math.isfinite(value) for value in admission.values()), 'admission has nonfinite scalars')
    row = dict(admission, flow_threshold=float(flow_threshold))
    state['admission'] = copy.deepcopy(row)
    gap = row.get('time_gap_s')
    half = (entry.active and entry.effective_gap_threshold_s == .5 and gap is not None and .5 < gap <= 1.
        and row.get('admitted') is True and row.get('time_triggered') is True and row.get('flow_triggered') is False
        and row.get('motion_known') is True and row.get('used_mean_flow') is not None and row['used_mean_flow'] <= row['flow_threshold'])
    summaries = video._activebench_postmetric_summaries
    state['half_only_admission'] = bool(half)
    if half and summaries['first_half_only_admission'] is None:
        summaries['first_half_only_admission'] = dict(_entry_report(entry), admission=copy.deepcopy(row))


def phase_indices(video, phase, original_count):
    state = _state(video)
    if state is None:
        return range(original_count)
    _require(state['motion_consumed'], 'frontend did not share motion entry')
    _require(phase in ORIGINAL and tuple(range(original_count)) == ORIGINAL[phase], 'original frontend schedule changed')
    return _effective(state['entry'])[phase]


def regular_use_mono(video, requested):
    """Change only a regular frontend argument after the original completed proof."""
    _require(type(requested) is bool, 'mono refinement request must be Boolean')
    state = _state(video)
    if (state is not None and state['entry'].active
            and state['entry'].settings.mono_refinement_policy == 'completed_no_jdsa_v1'):
        return False
    return requested


def imu_factor_scale(video, original_scale=1e-5):
    """Keep original coefficient unless an online regular completed proof owns it."""
    state = _state(video)
    if (state is not None and state['entry'].settings.imu_factor_multiplier != 1.
            and getattr(getattr(video,'args',None),'online_surface_only',False) is True
            and state['entry'].active and state['frontend_path']=='regular_update'):
        return original_scale * state['entry'].settings.imu_factor_multiplier
    return original_scale


def record_imu_factor_call(video, family, effective_scale):
    """After an actual Python factor call returns, record its passed coefficient."""
    state = _state(video)
    if state is None or state['entry'].settings.imu_factor_multiplier == 1.:
        return
    _require(family in ('preintegration','bias_random_walk','bias_prior'), 'unknown IMU factor family')
    _require(effective_scale == imu_factor_scale(video), 'actual IMU factor coefficient differs')
    calls = state.setdefault('imu_factor_calls',[])
    _require(len(calls)<256, 'unbounded IMU factor trace')
    entry=state['entry'];proof=entry.previous_completed_proof
    calls.append(dict(family=family,effective_preint_scale=effective_scale,
        effective_multiplier=entry.settings.imu_factor_multiplier if effective_scale!=1e-5 else 1.,
        input_source_index=entry.input_source_index,input_time_s=entry.input_time_s,
        previous_completed_revision=None if proof is None else proof.revision,
        previous_completed_source_index=None if proof is None else proof.input_source_index,
        frontend_path=state['frontend_path'],regular_phase=None,regular_original_index=None))


def terminal_use_mono(video, args, index):
    """Condition the online owner's final effective second-phase inertial solve."""
    if not getattr(args, 'online_surface_only', False):
        return False
    state = _state(video)
    return bool(state is not None and state['entry'].active and not video.disable_mono
        and index == _effective(state['entry'])['second'][-1])


def note_frontend(video, path):
    state = _state(video)
    if state is None:
        return
    _require(state['motion_consumed'] and path in ('no_frontend_update', 'visual_initialization', 'regular_update'), 'invalid frontend path/entry')
    state['frontend_path'] = path


def note_initializer(video, path):
    state = _state(video)
    if state is not None:
        _require(path in ('visual_initialization', 'inertial_initialization') and not state['initializer_paths'], 'invalid/repeated initializer marker')
        state['initializer_paths'].append(path)


def note_culling(video, deleted):
    state = _state(video)
    if state is not None:
        _require(type(deleted) is bool, 'invalid culling branch')
        state['frontend_deleted_penultimate'] = deleted


def regular_before(video):
    return None if _state(video) is None else _ba_steps(video)


def record_regular(video, phase, index, modes, use_mono, before, *, requested_use_mono=None):
    state = _state(video)
    if state is None:
        return
    _require(state['frontend_path'] == 'regular_update' and len(state['regular_updates']) < 6, 'invalid/unbounded regular frontend trace')
    indices = _effective(state['entry'])
    _require(phase in indices and index in indices[phase] and type(use_mono) is bool
        and isinstance(modes, list) and 1 <= len(modes) <= 2
        and all(mode in ('inertial','inertial_tracking','vision_only','vision_only_tracking') for mode in modes), 'invalid regular frontend update')
    after = _ba_steps(video)
    _require(type(before) is int and before <= after, 'regular BA counter regressed')
    row = dict(phase=phase, original_index=index, modes=list(modes), use_mono=use_mono,
        inertial_ba_steps_before=before, inertial_ba_steps_after=after, inertial_ba_steps_delta=after-before,
        graph_update_calls=len(modes))
    if state['entry'].settings.mono_refinement_policy != 'legacy_v1':
        _require(type(requested_use_mono) is bool and use_mono == regular_use_mono(video, requested_use_mono),
                 'mono refinement trace differs from resolved request')
        row.update(requested_use_mono=requested_use_mono, mono_refinement_active=state['entry'].active,
                   mono_refinement_suppressed=bool(requested_use_mono and not use_mono))
    if state['entry'].settings.imu_factor_multiplier != 1.:
        pending=[call for call in state.get('imu_factor_calls',[]) if call['regular_phase'] is None]
        for call in pending:
            call.update(regular_phase=phase,regular_original_index=index)
        row['imu_factor_call_count']=len(pending)
    state['regular_updates'].append(row)


def _effective(entry):
    if entry.active and entry.settings.policy == 'completed_balanced_v1':
        return {'first': (0, 2), 'second': (0,)}
    return ORIGINAL


def _entry_report(entry):
    report = dict(input_source_index=entry.input_source_index, input_time_s=entry.input_time_s,
        policy=entry.settings.policy, cadence_policy=entry.settings.cadence_policy, active=entry.active,
        effective_gap_threshold_s=entry.effective_gap_threshold_s,
        metric_initialized_at_entry=entry.metric_initialized_at_entry, inertial_ba_steps_at_entry=entry.inertial_ba_steps_at_entry,
        previous_completed_proof=None if entry.previous_completed_proof is None else asdict(entry.previous_completed_proof),
        original_phase_indices={k:list(v) for k,v in ORIGINAL.items()},
        effective_phase_indices={k:list(v) for k,v in _effective(entry).items()})
    if entry.settings.mono_refinement_policy != 'legacy_v1':
        report.update(mono_refinement_policy=entry.settings.mono_refinement_policy,
                      mono_refinement_active=entry.active)
    if entry.settings.imu_factor_multiplier != 1.:
        report.update(imu_factor_multiplier=entry.settings.imu_factor_multiplier,imu_factor_entry_active=entry.active)
    return report


def finish_track(video):
    state = _state(video)
    if state is None:
        return None
    _require(state['motion_consumed'] and state['admission'] is not None, 'whole track has no matching motion admission')
    _require(state['frontend_path'] in ('no_frontend_update', 'visual_initialization', 'regular_update'), 'whole track did not call frontend')
    entry = state['entry'];after = _ba_steps(video)
    _require(after >= entry.inertial_ba_steps_at_entry, 'whole-track BA counter regressed')
    if state['frontend_path'] == 'regular_update':
        _require(state['frontend_deleted_penultimate'] is not None, 'regular frontend omitted culling branch')
        indices = _effective(entry)
        expected = [('first', i) for i in indices['first']]
        if not state['frontend_deleted_penultimate']:
            expected += [('second', i) for i in indices['second']]
        _require([(row['phase'],row['original_index']) for row in state['regular_updates']] == expected, 'actual regular phase schedule differs')
    else:
        _require(not state['regular_updates'], 'nonregular frontend inherited update records')
        _require(state.get('keyframe_seed') is None, 'nonregular frontend inherited keyframe seed')
        _require(not state.get('depth_step_regularization'), 'nonregular frontend inherited depth step operands')
    summaries = video._activebench_postmetric_summaries
    report = dict(_entry_report(entry), schema=SCHEMA, inertial_ba_steps_after=after,
        inertial_ba_steps_delta=after-entry.inertial_ba_steps_at_entry,
        metric_initialized_after=bool(video.IMU_initialized), regular_updates=copy.deepcopy(state['regular_updates']),
        regular_inertial_ba_steps_delta=sum(row['inertial_ba_steps_delta'] for row in state['regular_updates']),
        frontend_path=state['frontend_path'], frontend_deleted_penultimate=state['frontend_deleted_penultimate'],
        keyframe_seed=copy.deepcopy(state.get('keyframe_seed')),
        depth_step_regularization=copy.deepcopy(state.get('depth_step_regularization', [])),
        initializer_paths=list(state['initializer_paths']), initializer_trace_scope='path marker only; initializer internals unchanged/not traced',
        admission=copy.deepcopy(state['admission']), first_activation=copy.deepcopy(summaries['first_activation']),
        half_only_admission=state['half_only_admission'], first_half_only_admission=copy.deepcopy(summaries['first_half_only_admission']))
    if entry.settings.mono_refinement_policy != 'legacy_v1':
        report['mono_refinement_suppressed_calls'] = sum(
            row['graph_update_calls'] for row in state['regular_updates'] if row['mono_refinement_suppressed'])
    if entry.settings.imu_factor_multiplier != 1.:
        calls=state.get('imu_factor_calls',[])
        report.update(imu_factor_calls=copy.deepcopy(calls),imu_factor_call_counts={
            family:sum(c['family']==family for c in calls) for family in ('preintegration','bias_random_walk','bias_prior')})
    state['finished'] = True
    return report
