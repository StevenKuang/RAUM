"""planner_process_v1 decision priority: build, catalog and offer-producer threads park at their
check points while a decision is pending or being handled (CPU scheduling contracts only).

Synthetic pure-Python work stands in for map building, catalogs and pin loads; the real check
points (GaussianRoomMap._build's evidence deadline check, GoalActionPlanner._check_recovery_deadline,
ChildGoalOwner._pin's load check) carry the yields.
"""
from collections import OrderedDict
import io
import json
import mmap
import os
import select
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning import gaussian_map as production
from raum.planning import goal_actions as planning_goal
from raum.policy import goal_process as child_module
from raum.policy.goal_process import ChildGoalOwner, DECISION_SCHEMA
from recipes import WORKING_RECIPE


def chunk(iterations=40000):
    """A few milliseconds of pure-Python work (holds the interpreter lock like map/catalog code)."""
    value = 0
    for index in range(iterations):
        value += index * index
    return value


class Finished(Exception):
    pass


def snapshot():
    return SimpleNamespace(episode_id='episode', revision=3, keyframes=[], to_legacy_snapshot=lambda: {},
        metadata=dict(estimator_instance_id='estimator', estimator_gauge_generation=1))


class Background:
    """Build, catalog and producer threads doing chunks of work between their real check points."""
    def __init__(self, owner, monkeypatch, *, priority):
        self.owner, self.priority = owner, priority
        self.stop = threading.Event()
        self.progress = dict(build=0, catalog=0, producer=0)
        self.errors = []
        self.map = production.GaussianRoomMap('.', [[-5, -5, -5], [5, 5, 5]], device='cpu',
            episode_deadline_monotonic_s=time.monotonic() + 60.)
        self.map._yield_point = owner._decision_yield if priority else None
        background = self
        def rebuild(candidate, legacy, deadline_monotonic_s):
            while not background.stop.is_set():
                chunk()
                candidate._check_deadline(deadline_monotonic_s, 'before_frame:synthetic')  # real nested check
                background.progress['build'] += 1
            raise Finished
        monkeypatch.setattr(production.R3ConEvidence, 'rebuild', rebuild)
        self.catalog = object.__new__(planning_goal.GoalActionPlanner)
        self.catalog._goal_stage_context = dict(context_kind='goal_proposal', cancel_check=None,
            _effective_deadline_monotonic_s=time.monotonic() + 60.)
        self.catalog._yield_point = owner._decision_yield if priority else None
        class Reader:
            def load(self, publication, check_cancel=None):
                while not background.stop.is_set():
                    chunk()
                    background.progress['producer'] += 1
                    if check_cancel is not None:
                        check_cancel()
                return 'pin'
        owner.reader = Reader()
        owner._pins = OrderedDict()
        owner.admission_owner = 'planner_process_v1' if priority else 'host_v1'
        self.threads = [threading.Thread(target=self._guard(target), daemon=True)
                        for target in (self._build, self._catalog, self._producer)]

    def _guard(self, target):
        def run():
            try:
                target()
            except Exception as error:
                self.errors.append(error)
        return run

    def _build(self):
        try:
            production.GaussianRoomMap._build(self.map, snapshot())
        except Finished:
            pass

    def _catalog(self):
        while not self.stop.is_set():
            chunk()
            self.catalog._check_recovery_deadline('synthetic_catalog_phase')
            self.progress['catalog'] += 1

    def _producer(self):
        self.owner._pin(dict(state_ref=dict(revision=1), payload_sha256='p' * 64))

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        deadline = time.monotonic() + 5.
        while min(self.progress.values()) < 3 and time.monotonic() < deadline:
            time.sleep(.005)
        assert min(self.progress.values()) >= 3, self.progress
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.owner.wake_parked()
        for thread in self.threads:
            thread.join(5.)
        assert not any(thread.is_alive() for thread in self.threads) and not self.errors, self.errors


def decision_owner(work_iterations):
    owner = ChildGoalOwner(out=io.StringIO())
    seen = {}
    def decide(message):
        seen['start'] = dict(background.progress) if background is not None else None
        chunk(work_iterations)
        seen['end'] = dict(background.progress) if background is not None else None
        return dict(status='completed', action=None)
    background = None
    owner._decide = decide
    def bind(value):
        nonlocal background
        background = value
    return owner, seen, bind


class Channel:
    """The real decision pipe pair and signal page; the decision thread runs before any load,
    as in the child (started at setup, before builds and catalogs)."""
    def __init__(self, owner):
        self.owner = owner
        request_read, self.request_write = os.pipe()
        self.reply_read, reply_write = os.pipe()
        owner._decision_in = os.fdopen(request_read, 'rb')
        owner._decision_out = os.fdopen(reply_write, 'wb')
        owner._decision_signal = self.signal = mmap.mmap(-1, child_module.DECISION_SIGNAL_BYTES)
        owner.start_decisions()
        self.replies = os.fdopen(self.reply_read, 'rb')
        self.seq = 0

    def ask(self):
        """Announce and write one decision as the host sender does; seconds from the announcement to
        the child completing it (the reply's reader is another process in the method, not this one)."""
        self.seq += 1
        message = dict(type='decision', schema=DECISION_SCHEMA, decision_seq=self.seq,
            request=dict(request_id='r%d' % self.seq), host_queued_monotonic_s=time.monotonic(),
            host_sent_monotonic_s=time.monotonic())
        started = time.monotonic()
        self.signal[:8] = self.seq.to_bytes(8, 'little')
        os.write(self.request_write, (json.dumps(message) + '\n').encode())
        ready, _, _ = select.select([self.reply_read], [], [], 10.)
        assert ready, 'no decision reply'
        reply = json.loads(self.replies.readline())
        return reply['child_completed_monotonic_s'] - started, reply

    def close(self):
        os.close(self.request_write)
        self.owner._decision_thread.join(5.)
        assert not self.owner._decision_thread.is_alive()
        self.owner._decision_out.close()
        self.replies.close()


def ask(owner):
    channel = Channel(owner)
    try:
        return channel.ask()
    finally:
        channel.close()


WORK = 1500000  # roughly 0.1-0.2 s of uncontended pure-Python work


def test_decision_during_long_build_catalog_and_pin_loads_is_answered_within_a_small_bound(monkeypatch):
    owner, seen, bind = decision_owner(WORK)
    alone, reply = ask(owner)
    assert reply['status'] == 'completed' and reply['timing']['yielded_s'] == {}

    owner, seen, bind = decision_owner(WORK)
    channel = Channel(owner)
    with Background(owner, monkeypatch, priority=False) as background:
        bind(background)
        contended, _ = channel.ask()
    channel.close()

    owner, seen, bind = decision_owner(WORK)
    channel = Channel(owner)
    with Background(owner, monkeypatch, priority=True) as background:
        bind(background)
        prioritised, reply = channel.ask()
        during = {role: seen['end'][role] - seen['start'][role] for role in seen['end']}
        assert all(steps <= 2 for steps in during.values()), during  # at most the chunk in progress
        yielded = reply['timing']['yielded_s']
        handling = reply['child_completed_monotonic_s'] - reply['child_received_monotonic_s']
        assert set(yielded) == {'build', 'catalog', 'producer'}
        assert all(seconds >= .5 * handling for seconds in yielded.values()), (yielded, handling)
        second, reply = channel.ask()  # a later decision parks them again (once per decision)
        assert set(reply['timing']['yielded_s']) == {'build', 'catalog', 'producer'}
    channel.close()
    assert prioritised <= 2. * alone + .05 and second <= 2. * alone + .05, (alone, prioritised, second, contended)
    assert prioritised < .8 * contended, (alone, prioritised, contended)
    totals = owner.yield_totals
    assert all(totals[role]['waits'] >= 2 and totals[role]['capped'] == 0 for role in totals), totals


def test_parking_is_bounded_once_per_decision_when_a_decision_never_completes(monkeypatch):
    monkeypatch.setattr(child_module, 'DECISION_YIELD_MAX_S', .2)
    owner = ChildGoalOwner(out=io.StringIO())
    owner._decision_begin()  # a decision that never completes
    try:
        started = time.monotonic()
        owner._decision_yield('build')
        first = time.monotonic() - started
        started = time.monotonic()
        owner._decision_yield('build')  # same decision: no second park
        second = time.monotonic() - started
    finally:
        owner._decision_end()
    assert .15 <= first < .5 and second < .05
    assert owner.yield_totals['build'] == dict(seconds=pytest.approx(first, abs=.05), waits=1, capped=1)


def test_catalog_never_parks_into_its_last_second():
    owner = ChildGoalOwner(out=io.StringIO())
    owner._decision_begin()
    try:
        started = time.monotonic()
        owner._decision_yield('catalog', started + .9)  # less than the reserve left: run on
        assert time.monotonic() - started < .05
        started = time.monotonic()
        owner._decision_end()
        owner._decision_begin()
        owner._decision_yield('catalog', started + 1.25)  # parks only until deadline - reserve
        assert .15 <= time.monotonic() - started < .5
    finally:
        owner._decision_end()


def test_stop_wakes_parked_threads():
    owner = ChildGoalOwner(out=io.StringIO())
    owner._decision_begin()
    parked = threading.Thread(target=owner._decision_yield, args=('producer',))
    parked.start()
    time.sleep(.05)
    started = time.monotonic()
    owner.stop = True
    owner.wake_parked()
    parked.join(1.)
    assert not parked.is_alive() and time.monotonic() - started < .2
    owner._decision_end()


def test_the_decision_thread_itself_never_parks():
    owner = ChildGoalOwner(out=io.StringIO())
    owner._decision_thread_ident = threading.get_ident()
    owner._decision_begin()
    started = time.monotonic()
    owner._decision_yield('build')
    assert time.monotonic() - started < .02 and 'build' not in owner.yield_totals
    owner._decision_end()


def test_default_owner_and_host_planners_have_no_yield_point(monkeypatch):
    calls = []
    owner = ChildGoalOwner(out=io.StringIO())
    owner.admission_owner = 'host_v1'
    owner.reader = SimpleNamespace(load=lambda publication, **kwargs: calls.append(kwargs) or 'pin')
    owner._pin(dict(state_ref=dict(revision=1), payload_sha256='p' * 64))
    assert calls == [{}]  # the original call, no check_cancel
    cache = production.GaussianRoomMap('.', [[-5, -5, -5], [5, 5, 5]], device='cpu')
    assert cache._yield_point is None
    cache._yield_at('before_frame:x')  # no-op
    planner = object.__new__(planning_goal.GoalActionPlanner)
    planner._goal_stage_context = dict(context_kind='goal_proposal', cancel_check=None,
                                       _effective_deadline_monotonic_s=time.monotonic() + 10.)
    planner._check_recovery_deadline('phase')  # no attribute: unchanged behaviour


def test_slow_catalog_planner_receives_the_owners_yield_point(monkeypatch, tmp_path):
    import yaml
    from pathlib import Path
    from raum.agent import build
    from raum.policy import goal_actions as policy
    options = yaml.safe_load((Path(__file__).resolve().parents[2] / WORKING_RECIPE).read_text())['method_options']
    agent = build(dict(options, output_dir=str(tmp_path / 'agent'), episode_id='episode'))
    try:
        created = []
        def slow(**kwargs):
            planner = SimpleNamespace(goal_catalog=lambda *args: ({'qualification': {'admitted': True}}, {}, {}))
            created.append(planner)
            return planner
        monkeypatch.setattr(policy, 'GoalActionPlanner', slow)
        agent.planner = SimpleNamespace(speed=1., yaw_rate=1., pitch_rate=1., close=lambda: None)
        agent.context = {'epoch_monotonic_s': 0.}
        agent.prepared_graph_key_table = None
        agent._record = lambda row: None
        job = SimpleNamespace(payload=dict(snapshot=object(), evidence=object(), accepted={},
            local_observation=None, context={}, pin=object()), job_id='job', dependency_identity=('identity',))
        agent._compute_goal_job(job)
        assert created[0]._yield_point is None  # host-run catalogs never park
        agent._catalog_yield_point = marker = lambda role, deadline: None
        agent._compute_goal_job(job)
        assert created[0]._yield_point is marker
    finally:
        agent.planner = None
        agent.close_streaming()
        agent.close_planning()


def test_decision_reuses_a_producer_authenticated_pin_without_loading(monkeypatch):
    import raum.perception.current_pose as current_pose
    monkeypatch.setattr(current_pose, 'is_validated_composite', lambda pin: pin == 'producer pin')
    owner = ChildGoalOwner(out=io.StringIO())
    publication = dict(state_ref=dict(revision=12), payload_sha256='d' * 64)
    owner._pins[(12, 'd' * 64)] = 'producer pin'
    owner._decision_reader = SimpleNamespace(load=lambda publication: pytest.fail('decision pin was reloaded'))
    owner._decision_pin_sources = []
    assert owner._decision_pin(publication) == 'producer pin'
    assert owner._decision_pin(publication) == 'producer pin'
    assert owner._decision_pin_sources == ['producer_cache', 'decision_cache']
    assert list(owner._pins) == [(12, 'd' * 64)]  # the producer's cache is only read


def announced_owner(seq):
    owner = ChildGoalOwner(out=io.StringIO())
    owner._decision_signal = signal = mmap.mmap(-1, child_module.DECISION_SIGNAL_BYTES)
    signal[:8] = seq.to_bytes(8, 'little')  # the host sender announced decision `seq`
    return owner


def test_an_announced_decision_parks_threads_before_its_thread_runs():
    owner = announced_owner(5)
    assert owner._decision_input_pending()
    waited = {}
    def parked():
        started = time.monotonic()
        owner._decision_yield('catalog')
        waited['s'] = time.monotonic() - started
    thread = threading.Thread(target=parked)
    thread.start()
    time.sleep(.1)
    assert thread.is_alive()  # parked although its decision has not begun yet
    owner._decision_begin(5)
    time.sleep(.1)
    assert thread.is_alive()  # and through the decision itself
    yielded = owner._decision_yielded()
    owner._decision_end()
    thread.join(1.)
    assert waited['s'] >= .19 and yielded['catalog'] >= .19  # credited from the check point on
    assert not owner._decision_input_pending()  # begun: no longer pending


def test_an_announced_decision_that_never_begins_is_waited_for_only_briefly(monkeypatch):
    monkeypatch.setattr(child_module, 'DECISION_START_WAIT_S', .1)
    owner = announced_owner(1)
    started = time.monotonic()
    owner._decision_yield('build')
    assert .08 <= time.monotonic() - started < .4
    assert owner.yield_totals['build']['unstarted'] == 1 and owner.yield_totals['build']['waits'] == 0
    owner = announced_owner(0)  # nothing announced: the fast path returns at once
    started = time.monotonic()
    owner._decision_yield('build')
    assert time.monotonic() - started < .01 and owner.yield_totals == {}


def test_host_announces_each_written_decision_on_the_shared_page(tmp_path):
    import sys
    import textwrap
    from raum.policy.goal_process import RemoteGoalSets
    script = tmp_path / 'child.py'
    script.write_text(textwrap.dedent('''
        import json, mmap, os, sys, time
        init = json.loads(sys.stdin.readline())
        signal = mmap.mmap(init["decision_signal_fd"], 8, access=mmap.ACCESS_READ)
        requests = os.fdopen(init["decision_fds"][0], "rb"); replies = os.fdopen(init["decision_fds"][1], "wb")
        for line in requests:
            m = json.loads(line)
            replies.write((json.dumps(dict(type="decision_reply", decision_seq=m["decision_seq"],
                announced=int.from_bytes(signal[:8], "little"))) + "\\n").encode()); replies.flush()
        for line in sys.stdin:
            pass
        sys.stdout.write(json.dumps(dict(type="closed", receipt={})) + "\\n"); sys.stdout.flush()
    '''))
    rows, failures = [], []
    goal = RemoteGoalSets(record=rows.append, fail=failures.append, decisions=True)
    goal.start(dict(config={}), stderr_path=str(tmp_path / 'err.log'), command=[sys.executable, str(script)])
    try:
        for seq in (1, 2):
            result = goal.decide(dict(request=dict(request_id='r')), wait_until_monotonic_s=time.monotonic() + 10.)
            assert result['outcome'] == 'reply' and result['reply']['announced'] == seq
    finally:
        assert goal.close(time.monotonic() + 10.)['clean_exit'] and not failures
