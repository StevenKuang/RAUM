"""Owner cleanup follows the host's cooperative-shutdown deadline even when the owner starts tearing down first.

Cluster finding (2026-11-07): the perception owner (episode deadline) and the RPC planner owner (`closing` set
just before cancel) began cleanup before the host's 58 s deadline arrived and took a local 4 s bound; on the
slower EPYC hosts the native close returned after 4.7 s and the cell was recorded unclean.
"""

import threading
import time

import pytest

from raum.perception.streaming import NativeStreamingAgent


def _agent(wait_s=5.0):
    agent = NativeStreamingAgent.__new__(NativeStreamingAgent)
    agent.condition = threading.Condition()
    agent._cleanup_deadline_monotonic_s = None
    agent.stop = False
    agent.records = []
    agent._record = agent.records.append
    agent.CLEANUP_DEADLINE_WAIT_S = wait_s
    return agent


def _cancel_later(agent, delay_s, deadline_from_now_s):
    def run():
        time.sleep(delay_s)
        agent.cancel_streaming('close', deadline_monotonic_s=time.monotonic() + deadline_from_now_s)
    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_declared_deadline_is_used_unchanged():
    agent = _agent()
    declared = time.monotonic() + 1.0
    agent.cancel_streaming('close', deadline_monotonic_s=declared)
    assert agent._owner_cleanup_deadline('native_owner') == declared
    assert agent.records[-1]['source'] == 'host_declared'


def test_owner_first_waits_for_the_host_deadline():
    agent = _agent()
    thread = _cancel_later(agent, 0.2, 58.0)
    started = time.monotonic()
    deadline = agent._owner_cleanup_deadline('goal_planner')
    thread.join()
    assert deadline == agent._cleanup_deadline_monotonic_s
    assert deadline - started > 50.0
    record = agent.records[-1]
    assert record['source'] == 'host_declared_after_wait' and 0.1 < record['waited_s'] < 2.0


def test_short_host_deadline_never_undercuts_the_former_local_bound():
    agent = _agent()
    thread = _cancel_later(agent, 0.05, 1.0)
    started = time.monotonic()
    deadline = agent._owner_cleanup_deadline('unified_display')
    thread.join()
    assert deadline == pytest.approx(started + NativeStreamingAgent.CLEANUP_LOCAL_BOUND_S, abs=0.05)


def test_no_host_deadline_falls_back_to_a_fresh_local_bound():
    agent = _agent(wait_s=0.2)
    deadline = agent._owner_cleanup_deadline('native_owner')
    waited = agent.records[-1]['waited_s']
    assert agent.records[-1]['source'] == 'local_bound_no_host_deadline' and waited >= 0.2
    assert deadline - time.monotonic() == pytest.approx(NativeStreamingAgent.CLEANUP_LOCAL_BOUND_S, abs=0.1)
