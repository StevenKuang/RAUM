"""CPU contracts of bootstrap_release metric_accepted_v1:
readiness opens at the native initializer's acceptance while the takeoff still runs; the takeoff's
superseded/expired terminal is then a journaled cut, not a failure; the default policy keeps today's
behaviour exactly (gated until the takeoff completed; any other takeoff terminal fails the run).

Built on the goal-action host stand-ins of test_init_watchdog.py (same directory, no package)."""
import pytest

from test_init_watchdog import (GOAL_ONLY, PRIMARY, RECIPE, completed_takeoff, feedback, init_field, make_host,
                                publish)

from raum.agent import build
from raum.policy import unified
from raum.policy.goal_actions import BOOTSTRAP_RELEASE_POLICIES


def active_takeoff():
    goal = completed_takeoff()
    goal['terminal'] = None
    return goal


def host(tmp_path, monkeypatch, **updates):
    agent = make_host(tmp_path, monkeypatch, **updates)
    agent.takeoff_goal = active_takeoff()
    agent.full_scan_terminal_time_s = agent.full_scan_publication_floor = None
    return agent


def test_default_policy_stays_gated_until_completion_and_fails_on_other_terminals(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    agent._observe_initialization(init_field('accepted', 1), 4, True)
    assert publish(agent, 5, [0., 0., 1.], anchor_time=29.)['ready_for_planning'] is False
    assert agent.events('bootstrap_state_gated')[-1]['reason'] == 'scan_incomplete'
    assert not agent.ever_ready and agent._bootstrap_release is None and not agent._takeoff_settled()
    with pytest.raises(RuntimeError):
        agent._takeoff_feedback(feedback(agent, 'command_expired', reason='superseded', time_s=29.5))
    assert agent.error and 'takeoff startup command_expired' in agent.error and not agent.events('bootstrap_takeoff_cut')


def test_metric_accepted_releases_at_acceptance_and_the_takeoff_cut_is_not_a_failure(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch, bootstrap_release='metric_accepted_v1')
    # pending, then rejected: gated exactly as before (scan incomplete), no release.
    agent._observe_initialization(init_field('pending', 0), 2, False)
    assert publish(agent, 3, [0., 0., .5], anchor_time=29.)['ready_for_planning'] is False
    agent._observe_initialization(init_field('rejected', 1, 26.), 4, False)
    assert publish(agent, 5, [0., 0., .8], anchor_time=29.2)['ready_for_planning'] is False
    assert [r['reason'] for r in agent.events('bootstrap_state_gated')] == ['scan_incomplete'] * 2
    assert agent._bootstrap_release is None and not agent.ever_ready
    # The publication carrying the acceptance (sink observed first, as in the consumer) is released itself.
    agent._observe_initialization(init_field('accepted', 2), 6, True)
    pub = publish(agent, 7, [0., 0., 1.], anchor_time=29.4)
    assert pub['ready_for_planning'] is True and agent.ever_ready and agent._takeoff_settled()
    release = agent.events('bootstrap_released_at_acceptance')
    assert len(release) == 1 and release[0]['native_revision'] == 7 and release[0]['initialization_revision'] == 6
    assert release[0]['anchor_measurement_time_s'] == 29.4 and release[0]['native_attempts'] == 2
    assert release[0]['trajectory_id'] == PRIMARY and release[0]['init_retry'] is None
    assert release[0]['episode_time_s'] == pytest.approx(30.) and release[0]['takeoff_cut_pending'] is True
    assert agent.full_scan_terminal_time_s == 29.4 and agent.full_scan_publication_floor == 6
    assert agent.takeoff_goal['terminal'] is None  # the takeoff command still runs
    # The first route supersedes the takeoff: journaled cut, no failure, release and floor unchanged.
    agent._takeoff_feedback(feedback(agent, 'command_expired', reason='superseded', time_s=30.3))
    assert agent.error is None and agent.takeoff_goal['terminal'] == 'command_expired'
    cut = agent.events('bootstrap_takeoff_cut')
    assert len(cut) == 1 and cut[0]['terminal'] == 'command_expired' and cut[0]['reason'] == 'superseded'
    assert cut[0]['episode_time_s'] == 30.3 and cut[0]['release']['native_revision'] == 7
    assert agent.full_scan_terminal_time_s == 29.4 and agent._takeoff_settled() and agent.ever_ready
    assert not agent.events('bootstrap_takeoff_completed')
    # Later publications are no longer gated by the bootstrap rule at all.
    assert publish(agent, 8, [0., 0., 1.], anchor_time=29.6)['ready_for_planning'] is True
    assert len(agent.events('bootstrap_released_at_acceptance')) == 1


@pytest.mark.parametrize('reason', ['lease_expired', 'episode_deadline'])
def test_lease_expiry_after_release_is_a_cut_too(tmp_path, monkeypatch, reason):
    agent = host(tmp_path, monkeypatch, bootstrap_release='metric_accepted_v1')
    agent._observe_initialization(init_field('accepted', 1), 6, True)
    assert publish(agent, 7, [0., 0., 1.], anchor_time=29.4)['ready_for_planning'] is True
    agent._takeoff_feedback(feedback(agent, 'command_expired', reason=reason, time_s=31.))
    assert agent.error is None and agent.events('bootstrap_takeoff_cut')[-1]['reason'] == reason


def test_acceptance_after_a_completed_takeoff_keeps_the_completion_floor(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, bootstrap_release='metric_accepted_v1')  # completed takeoff, floor 21 s
    agent._observe_initialization(init_field('accepted', 1), 6, True)
    assert publish(agent, 7, [0., 0., 1.], anchor_time=29.4)['ready_for_planning'] is True
    assert agent._bootstrap_release is None and not agent.events('bootstrap_released_at_acceptance')
    assert agent.full_scan_terminal_time_s == 21. and agent._takeoff_settled()


def test_no_release_before_the_takeoff_started_or_without_acceptance(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch, bootstrap_release='metric_accepted_v1')
    agent.takeoff_goal['started'] = False
    agent._observe_initialization(init_field('accepted', 1), 6, True)
    assert publish(agent, 7, [0., 0., 1.], anchor_time=29.4)['ready_for_planning'] is False
    assert agent._bootstrap_release is None
    agent.takeoff_goal['started'] = True
    agent._observe_initialization(None, 8, True)  # native predating the contract: never released early
    assert publish(agent, 9, [0., 0., 1.], anchor_time=29.5)['ready_for_planning'] is False
    assert agent._bootstrap_release is None and not agent.ever_ready


def test_release_during_a_retry_stroke(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch, bootstrap_release='metric_accepted_v1')
    stroke = active_takeoff()
    stroke.update(trajectory_id=PRIMARY + ':init_retry1:x', request_id='r3', init_retry=1,
                  command_id='takeoff-command-' + PRIMARY + ':init_retry1:x', completed_goal=completed_takeoff())
    agent.takeoff_goal = stroke
    agent._observe_initialization(init_field('accepted', 2), 6, True)
    assert publish(agent, 7, [0., 0., 1.], anchor_time=29.4)['ready_for_planning'] is True
    assert agent.events('bootstrap_released_at_acceptance')[-1]['init_retry'] == 1
    agent._takeoff_feedback(feedback(agent, 'command_expired', reason='superseded', time_s=30.3))
    assert agent.error is None and agent.events('bootstrap_takeoff_cut')[-1]['init_retry'] == 1
    assert agent._init_retry['platform_refused'] is None and agent.takeoff_goal is stroke
