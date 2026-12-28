"""keep_route_v1: re-planning toward the same target keeps the remaining previous route."""
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning import goal_actions as ga
from raum.planning.room_planner import RoomOnlinePolicy


def planner(monkeypatch, feasible=lambda cells: True):
    calls = []
    def route(self, target, cells, position_id, heading_id):
        calls.append(np.asarray(cells))
        return dict(feasible=feasible(np.asarray(cells)), rejection=None, native_path_cells=np.asarray(cells).tolist(),
                    target_pose_c2w_cv=np.asarray(target).tolist())
    monkeypatch.setattr(RoomOnlinePolicy, 'route', route)
    p = object.__new__(ga.GoalActionPlanner)
    p.route_memory, p._route_memory = 'keep_route_v1', None
    pose = np.eye(4)
    p._evidence = SimpleNamespace(voxel_map=SimpleNamespace(index_2_xyz=lambda c: np.asarray(c, float) * .1),
                                  current_pose=pose)
    return p, calls


def target(x, y):
    pose = np.eye(4)
    pose[:3, 3] = x, y, 0.
    return pose


def test_same_target_keeps_the_remaining_previous_route(monkeypatch):
    p, calls = planner(monkeypatch)
    left = np.array([[0, 0, 0], [0, 5, 0], [10, 5, 0], [20, 0, 0]])  # around an obstacle on one side
    right = np.array([[0, 0, 0], [0, -5, 0], [10, -5, 0], [20, 0, 0]])  # same length, other side
    p.remember_route(dict(native_path_cells=left.tolist(), target_pose_c2w_cv=target(2., 0.).tolist()))
    row = p.route(target(2.05, 0.), right, 0, 0)
    assert row['route_memory'] == 'kept' and np.array_equal(calls[-1], left)
    # A different target, a much shorter new route, or an infeasible old route use the new one.
    assert 'route_memory' not in p.route(target(0., 2.), right, 0, 0)
    detour = np.array([[0, 0, 0], [0, 30, 0], [20, 30, 0], [20, 0, 0]])  # 8 m vs a 2 m straight route
    straight = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]])
    p.remember_route(dict(native_path_cells=detour.tolist(), target_pose_c2w_cv=target(2., 0.).tolist()))
    row = p.route(target(2., 0.), straight, 0, 0)
    assert row['route_memory'] == 'replaced_longer' and np.array_equal(calls[-1], straight)


def test_infeasible_kept_route_falls_back_and_grid_changes_are_detected(monkeypatch):
    left = np.array([[0, 0, 0], [0, 5, 0], [10, 5, 0], [20, 0, 0]])
    right = np.array([[0, 0, 0], [0, -5, 0], [10, -5, 0], [20, 0, 0]])
    p, calls = planner(monkeypatch, feasible=lambda cells: not np.array_equal(cells, left))
    p.remember_route(dict(native_path_cells=left.tolist(), target_pose_c2w_cv=target(2., 0.).tolist()))
    row = p.route(target(2., 0.), right, 0, 0)
    assert row['route_memory'] == 'replaced_infeasible' and np.array_equal(calls[-1], right)
    p._evidence.voxel_map.index_2_xyz = lambda c: np.asarray(c, float) * .2  # grid rescaled
    assert p.route(target(2., 0.), right, 0, 0)['route_memory'] == 'grid_changed'
