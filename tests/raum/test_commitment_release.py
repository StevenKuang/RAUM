"""commitment_release single_clock_v1 (planning/goal_actions.COMMITMENT_RELEASES; stalls came from the commitment
hold).

Under commitment_switch arrival_v1 with commitment_policy replan_v1 a committed cross-room goal whose route is refused
is kept, with no new goal, while the arrival_v1 grace (10 s) or the replan_v1 hold (2 s) lasts. The default resets the
grace clock on its own expiry and at every feasible admission of the committed goal, so a hold still true on the
expiring decision renews the grace (a flight on apartment_1 at D0: refused from 237.30 s, grace expired at 248.48 s with the
hold restarted at 247.15 s, renewed at 249.85 s). single_clock_v1 keeps one clock per commitment from its first refused
admission; a one-decision feasible flip does not restart it; at the grace it releases whatever the hold says and the
admission proceeds to the feasible candidates. The real admission routine runs on test_goal_actions.py's injected
native graph; the fixture's clock stands at 101.1 s, so the time between decisions is applied to the admission clocks."""
import copy

import pytest

from raum.planning import goal_actions as goal
from test_goal_actions import admission_fixture, batch, proposal

# A flight on apartment_1 at D0, decisions 413-424: the refused admissions of the committed room-3 goal (current room
# 2), in seconds from the first refusal at 237.30 s (the goal_action_admission rows of its joint-events.jsonl).
D0_02 = (0., 1.148, 2.252, 3.207, 4.247, 5.626, 6.477, 7.395, 8.502, 9.801, 11.164, 12.55)


def elapse(value, seconds):
    """``seconds`` pass between two decisions: every admission clock (monotonic stamps) moves back by them."""
    for name in ('_commit_hold_started', '_commit_grace_started'):
        if getattr(value, name, None) is not None:
            setattr(value, name, getattr(value, name) - seconds)
    clock = getattr(value, '_commit_release_clock', None)
    if clock is not None:
        clock['started'] -= seconds
        if clock['feasible_since'] is not None:
            clock['feasible_since'] -= seconds


def committed_refused(monkeypatch, release):
    """A committed room-2 goal (position 2) from current room 1, refused at admission (and every clearance re-plan of
    replan_v1) while ``refuse['admission']``; a feasible room-1 goal (position 0); ``refuse['final']`` refuses the
    committed goal's final check only."""
    value, _, request = admission_fixture(monkeypatch)
    value.goal_admission_policy = 'first_feasible_v1'; value.goal_candidates = 'global'
    value.commitment_switch = 'arrival_v1'; value.commitment_policy = 'replan_v1'
    if release is not None:
        value.commitment_release = release
    original = batch([dict(proposal(gain=2., index=0), room=1), dict(proposal(gain=.8, index=2), room=2)])
    original['proposal_slate'] = dict(rooms=dict(current_room=1))
    value._committed_goal = copy.deepcopy(next(g for g in original['goals'] if g['position_id'] == 2))
    route, refuse = value._admission_route, dict(admission=True, final=False)

    def routed(candidate, *args, **kwargs):
        clearance = getattr(value, 'route_clearance', 'none') == 'clearance_cost_v1'
        final = value._route_heading_active          # True only for the final check (first_feasible_v1)
        value.route_clearance = 'none'               # the fixture has no clearance grid: same route
        try:
            row = route(candidate, *args, **kwargs)
        finally:
            value.route_clearance = 'clearance_cost_v1' if clearance else 'none'
        if ((refuse['admission'] and not final and (candidate['position_id'] == 2 or clearance))
                or (refuse['final'] and final and candidate['position_id'] == 2)):
            row.update(feasible=False, rejection='body_sweep_floor')
        return row
    value._admission_route = routed

    def decide(current_room=1):
        goals = copy.deepcopy(original)
        goals['proposal_slate']['rooms']['current_room'] = current_room
        receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, goals)
        return receipt
    return value, decide, refuse


def selected(receipt):
    row = receipt['room_choice']['selected_row']
    return None if row is None else receipt['rows'][row]


def replay(value, decide, times):
    receipts, previous = [], 0.
    for t in times:
        elapse(value, t - previous)
        previous = t
        receipts.append(decide())
    return receipts


def test_option_validation_forwarding_and_default():
    assert goal.COMMITMENT_RELEASES == ('none', 'single_clock_v1') and goal.ROOM_OPTION_DEFAULTS['commitment_release'] == 'none'
    assert goal.GoalActionPlanner().commitment_release == 'none'
    on = goal.GoalActionPlanner(room_segmentation='column_stack_v1', commitment_switch='arrival_v1',
                                commitment_release='single_clock_v1')
    assert on.commitment_release == 'single_clock_v1'
    assert goal.room_option_kwargs(on) == dict(room_segmentation='column_stack_v1', commitment_switch='arrival_v1',
                                               commitment_release='single_clock_v1')
    assert 'commitment_release' not in goal.room_option_kwargs(goal.GoalActionPlanner())
    with pytest.raises(ValueError, match='commitment_release must be one of none, single_clock_v1'):
        goal.GoalActionPlanner(commitment_release='two_clocks')
    for switch in ('ratio_v1', 'reached_v1'):
        with pytest.raises(ValueError, match='needs commitment_switch arrival_v1'):
            goal.GoalActionPlanner(room_segmentation='column_stack_v1', commitment_switch=switch,
                                   commitment_release='single_clock_v1')


@pytest.mark.parametrize('release', [None, 'none', 'single_clock_v1'])
def test_the_grace_expiring_during_a_replan_hold_releases_only_with_the_single_clock(monkeypatch, release):
    """The measured defect, at d0 02's decision times: the 2 s hold restarts every ~2.4 s and is true when the 10 s
    grace expires (11.164 s)."""
    value, decide, _ = committed_refused(monkeypatch, release)
    receipts = replay(value, decide, D0_02[:-1])
    assert [r['commitment_replan']['hold'] for r in receipts] == [True, True, False, True, True, False, True, True,
                                                                  False, True, True]
    assert all(selected(r) is None for r in receipts[:-1]) and value._committed_goal is not None
    last = receipts[-1]
    if release != 'single_clock_v1':
        # kept by the hold although the grace expired; the expired grace clock restarted: the next refusal is a new
        # 10 s grace (the renewal at 249.85 s)
        assert selected(last) is None and value._committed_goal['position_id'] == 2
        assert last['commitment_grace']['held'] is False and last['commitment_grace']['elapsed_s'] == pytest.approx(11.164)
        assert 'commitment_release' not in last
        elapse(value, D0_02[-1] - D0_02[-2])
        again = decide()
        assert selected(again) is None and again['commitment_grace']['held'] is True
        assert again['commitment_grace']['elapsed_s'] == 0.
        return
    assert [r['commitment_release']['reason'] for r in receipts[:-1]] == ['within_grace'] * 10
    assert all('commitment_grace' not in r for r in receipts)
    note = last['commitment_release']
    assert note == dict(policy='single_clock_v1', stage='admission', held=False, reason='clock_expired',
                        elapsed_s=pytest.approx(11.164), grace_s=10., refusals=11, replan_hold=True, kept_room=2,
                        current_room=1, goal_id=note['goal_id'])
    row = selected(last)                      # released on that decision: the feasible current-room goal is admitted
    assert row['position_id'] == 0 and row['room'] == 1 and row['feasible'] and row['final_jit_revalidation']
    assert value._committed_goal['position_id'] == 0
    assert value._commit_release_clock is None and value._commit_hold_started is None


@pytest.mark.parametrize('release', ['none', 'single_clock_v1'])
def test_a_one_decision_feasible_flip_does_not_restart_the_clock(monkeypatch, release):
    value, decide, refuse = committed_refused(monkeypatch, release)
    first = decide()                                              # the first refusal
    assert selected(first) is None
    elapse(value, 6.)
    refuse['admission'] = False
    flip = decide()                                               # admitted once (d0 02 at 256.06 s)
    assert selected(flip)['position_id'] == 2 and value._committed_goal['position_id'] == 2
    refuse['admission'] = True
    elapse(value, 4.5)
    again = decide()                                              # refused again, 10.5 s after the first refusal
    if release == 'none':
        assert 'commitment_release' not in flip
        assert selected(again) is None and again['commitment_grace']['elapsed_s'] == 0.   # the flip restarted it
        return
    assert first['commitment_release']['reason'] == 'within_grace' and first['commitment_release']['elapsed_s'] == 0.
    assert flip['commitment_release'] == dict(policy='single_clock_v1', stage='final_check', grace_s=10., held=True,
                                              reason='admitted', clock_running=True, elapsed_s=6., admitted_s=0.,
                                              refusals=1, clock_reset=False)
    note = again['commitment_release']
    assert note['reason'] == 'clock_expired' and note['elapsed_s'] == pytest.approx(10.5) and note['refusals'] == 2
    assert selected(again)['position_id'] == 0 and value._committed_goal['position_id'] == 0


def test_admissions_spanning_the_grace_reset_the_clock(monkeypatch):
    value, decide, refuse = committed_refused(monkeypatch, 'single_clock_v1')
    decide()                                                      # the first refusal: the clock runs
    refuse['admission'] = False
    receipts = replay(value, decide, (1., 6., 11.))               # admitted at 1, 6 and 11 s
    assert [r['commitment_release']['admitted_s'] for r in receipts] == [0., 5., 10.]
    assert [r['commitment_release']['clock_reset'] for r in receipts] == [False, False, True]
    assert value._commit_release_clock is None and value._committed_goal['position_id'] == 2
    refuse['admission'] = True
    elapse(value, .5)
    later = decide()                                              # a later refusal: a new clock
    assert later['commitment_release']['elapsed_s'] == 0. and later['commitment_release']['held'] is True
    assert selected(later) is None


def test_a_refusal_of_the_kept_goal_at_its_final_check_runs_the_clock(monkeypatch):
    value, decide, refuse = committed_refused(monkeypatch, 'single_clock_v1')
    refuse.update(admission=False, final=True)
    first = decide()                                              # feasible at admission, refused at the final check
    assert selected(first) is None and value._committed_goal['position_id'] == 2
    assert first['commitment_release'] == dict(policy='single_clock_v1', stage='final_check', grace_s=10., held=True,
                                               reason='final_check_refused', elapsed_s=0., refusals=1,
                                               goal_id=first['commitment_release']['goal_id'])
    elapse(value, 10.2)
    second = decide()                                             # the grace has passed: released, nothing admitted
    assert second['commitment_release']['reason'] == 'clock_expired' and second['commitment_release']['held'] is False
    assert selected(second) is None and value._committed_goal is None and value._commit_release_clock is None
    refuse.update(final=False)
    third = decide()                                              # no commitment: the best goal is admitted
    assert selected(third)['position_id'] == 0 and 'commitment_release' not in third


def test_a_released_commitment_without_a_feasible_candidate_admits_nothing(monkeypatch):
    value, decide, refuse = committed_refused(monkeypatch, 'single_clock_v1')
    decide()
    route = value._admission_route
    value._admission_route = lambda candidate, *a, **k: dict(route(candidate, *a, **k), feasible=False,
                                                             rejection='body_sweep_floor')
    elapse(value, 10.)
    receipt = decide()
    assert receipt['commitment_release']['reason'] == 'clock_expired' and selected(receipt) is None
    assert value._committed_goal is None and value._commit_release_clock is None


def test_same_room_refusals_keep_the_replan_hold_rules(monkeypatch):
    """Before the grace the single clock keeps arrival_v1's rules: in the committed goal's own room only the replan_v1
    hold keeps it (released when the hold has expired), and the clock is not restarted by the room flip."""
    value, decide, _ = committed_refused(monkeypatch, 'single_clock_v1')
    decide()                                                      # cross-room: within the grace
    elapse(value, 1.)
    held = decide(current_room=2)                                 # now in the goal's room (a door flip of the room id)
    assert held['commitment_release']['reason'] == 'replan_hold' and held['commitment_release']['elapsed_s'] == 1.
    assert selected(held) is None
    elapse(value, 1.5)                                            # the hold (2 s) has expired
    released = decide(current_room=2)
    assert released['commitment_release']['reason'] == 'same_or_unknown_room'
    assert selected(released)['position_id'] == 0


# ---- commitment_hold feasible_first_v1 (COMMITMENT_HOLDS) ----

def test_commitment_hold_option_validation_and_default():
    assert goal.COMMITMENT_HOLDS == ('stop_v1', 'feasible_first_v1', 'feasible_first_same_room_v1')
    assert goal.ROOM_OPTION_DEFAULTS['commitment_hold'] == 'stop_v1'
    assert goal.GoalActionPlanner().commitment_hold == 'stop_v1'
    assert 'commitment_hold' not in goal.room_option_kwargs(goal.GoalActionPlanner())
    on = goal.GoalActionPlanner(room_segmentation='column_stack_v1', commitment_switch='arrival_v1',
                                commitment_release='single_clock_v1', commitment_hold='feasible_first_v1')
    assert goal.room_option_kwargs(on)['commitment_hold'] == 'feasible_first_v1'
    with pytest.raises(ValueError, match='commitment_hold must be one of stop_v1, feasible_first_v1, feasible_first_same_room_v1'):
        goal.GoalActionPlanner(commitment_hold='never')
    with pytest.raises(ValueError, match='needs commitment_release single_clock_v1'):
        goal.GoalActionPlanner(room_segmentation='column_stack_v1', commitment_switch='arrival_v1',
                               commitment_hold='feasible_first_v1')


def test_feasible_first_releases_a_refused_commitment_at_once_when_another_row_is_feasible(monkeypatch):
    """The stop_v1 hold of the same situation idles for the whole grace (the test above); feasible_first_v1 flies the
    feasible current-room goal on the first refused decision and the commitment follows it."""
    value, decide, _ = committed_refused(monkeypatch, 'single_clock_v1')
    value.commitment_hold = 'feasible_first_v1'
    first = decide()
    note = first['commitment_release']
    assert note['held'] is False and note['reason'] == 'feasible_alternative' and note['held_reason'] == 'within_grace'
    row = selected(first)
    assert row['position_id'] == 0 and row['room'] == 1 and row['feasible'] and row['final_jit_revalidation']
    assert note['alternative_goal_id'] == row['goal_id']
    assert value._committed_goal['position_id'] == 0
    assert value._commit_release_clock is None and value._commit_hold_started is None


def test_feasible_first_still_holds_when_nothing_else_is_feasible(monkeypatch):
    value, decide, _ = committed_refused(monkeypatch, 'single_clock_v1')
    value.commitment_hold = 'feasible_first_v1'
    route = value._admission_route

    def none_feasible(candidate, *args, **kwargs):
        row = route(candidate, *args, **kwargs)
        row.update(feasible=False, rejection='body_sweep_occupied')
        return row
    value._admission_route = none_feasible
    receipts = replay(value, decide, D0_02[:4])
    assert all(selected(r) is None for r in receipts)
    assert [r['commitment_release']['reason'] for r in receipts] == ['within_grace'] * 4
    assert all(r['commitment_release']['held'] for r in receipts) and value._committed_goal['position_id'] == 2


def test_feasible_first_same_room_keeps_the_cross_room_grace_and_ends_the_same_room_hold(monkeypatch):
    """The committed goal is in room 2. From room 1 its refusal is the arrival_v1 grace: kept, the vehicle waits (as
    stop_v1). From room 2 itself the refusal is replan_v1's hold: released at once for the feasible other row."""
    value, decide, _ = committed_refused(monkeypatch, 'single_clock_v1')
    value.commitment_hold = 'feasible_first_same_room_v1'
    receipts = replay(value, decide, D0_02[:3])                 # current room 1, committed goal in room 2
    assert all(selected(r) is None for r in receipts)
    assert [r['commitment_release']['reason'] for r in receipts] == ['within_grace'] * 3
    assert value._committed_goal['position_id'] == 2
    value, decide, _ = committed_refused(monkeypatch, 'single_clock_v1')
    value.commitment_hold = 'feasible_first_same_room_v1'
    first = decide(current_room=2)                              # the vehicle is in the committed goal's room
    note = first['commitment_release']
    assert note['held'] is False and note['reason'] == 'feasible_alternative' and note['held_reason'] == 'replan_hold'
    row = selected(first)
    assert row['position_id'] == 0 and row['feasible'] and value._committed_goal['position_id'] == 0
    assert value._commit_release_clock is None and value._commit_hold_started is None
