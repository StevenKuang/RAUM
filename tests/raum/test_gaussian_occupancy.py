"""gaussian_v1 planning occupancy: occupied from opaque Gaussians, free from keyframe rays."""
import torch

from raum.planning.gaussian_occupancy import FREE_LO, OCCUPIED_LO, gaussian_occupancy

ORIGIN = torch.tensor([-1., -1., 0.])
SIZE = torch.tensor([.2, .2, .2])
DIM = torch.tensor([10, 10, 30])  # x, y in [-1, 1), z in [0, 6)


def cell(x, y, z):
    i = torch.floor((torch.tensor([x, y, z]) - ORIGIN) / SIZE).long()
    return int(i[0] * DIM[1] * DIM[2] + i[1] * DIM[2] + i[2])


def blob(x, y, z, count=6, opacity=.9):
    """Opaque Gaussian centres inside one cell."""
    centers = torch.tensor([x, y, z]).repeat(count, 1) + torch.linspace(-.02, .02, count)[:, None]
    return centers, torch.full((count, 1), opacity)


def wall(z, opacity=.9):
    parts = [blob(x, y, z, opacity=opacity) for x in (-.1, .1) for y in (-.1, .1)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def view(depth, camera_z=0.):
    """Camera at (0, 0, camera_z) looking +z; four rays inside the central cells."""
    directions = torch.tensor([[-.02, -.02, 1.], [.02, -.02, 1.], [-.02, .02, 1.], [.02, .02, 1.]])
    origins = torch.tensor([0., 0., camera_z]).repeat(4, 1)
    return origins, directions, torch.full((4,), float(depth))


def occupancy(centers, opacities, views):
    lo, unexplored, _ = gaussian_occupancy(centers, opacities, views, ORIGIN, SIZE, DIM,
                                           depth_range=(0., 5.))
    return lo, unexplored


def test_free_until_wall_occupied_wall_unexplored_behind():
    centers, opacities = wall(3.1)
    lo, unexplored = occupancy(centers, opacities, [view(3.1)])
    assert lo[cell(.1, .1, 1.5)] == FREE_LO and lo[cell(.1, .1, 2.7)] == FREE_LO
    assert lo[cell(.1, .1, 3.1)] == OCCUPIED_LO and not unexplored[cell(.1, .1, 3.1)]
    assert lo[cell(.1, .1, 4.1)] == 0 and unexplored[cell(.1, .1, 4.1)]


def test_beyond_range_rays_free_up_to_the_range_and_unknown_codes_add_nothing():
    empty = torch.zeros((0, 3)), torch.zeros((0, 1))
    lo, unexplored = occupancy(*empty, [view(-1.)])
    assert lo[cell(.1, .1, 4.7)] == FREE_LO and lo[cell(.1, .1, 5.5)] == 0
    lo, unexplored = occupancy(*empty, [view(-2.)])
    assert (lo == 0).all() and unexplored.all()


def test_rays_stop_at_occupied_cells_and_removed_gaussians_reopen():
    person = blob(.1, .1, 1.5)
    wall_centers, wall_opacities = wall(3.1)
    present = torch.cat([person[0], wall_centers]), torch.cat([person[1], wall_opacities])
    # A later view measured the wall (the person has left the image) but the map still holds
    # the person's Gaussians: the ray stops there, nothing behind is freed by it.
    lo, unexplored = occupancy(*present, [view(3.1)])
    assert lo[cell(.1, .1, 1.5)] == OCCUPIED_LO and lo[cell(.1, .1, 2.3)] == 0
    # Once those Gaussians are carved or pruned the same evidence frees the cells.
    lo, unexplored = occupancy(wall_centers, wall_opacities, [view(3.1)])
    assert lo[cell(.1, .1, 1.5)] == FREE_LO and lo[cell(.1, .1, 2.3)] == FREE_LO


def test_transparent_or_sparse_gaussians_do_not_occupy():
    faint = blob(.1, .1, 1.5, opacity=.2)
    sparse = blob(-.1, -.1, 1.5, count=3)
    centers, opacities = torch.cat([faint[0], sparse[0]]), torch.cat([faint[1], sparse[1]])
    lo, _ = occupancy(centers, opacities, [view(3.1)])
    assert lo[cell(.1, .1, 1.5)] == FREE_LO and lo[cell(-.1, -.1, 1.5)] == FREE_LO


def test_measured_surface_without_gaussians_is_explored_unknown():
    empty = torch.zeros((0, 3)), torch.zeros((0, 1))
    lo, unexplored = occupancy(*empty, [view(3.1)])
    surface = cell(.1, .1, 3.1)
    assert lo[surface] == 0 and not unexplored[surface]
    assert lo[cell(.1, .1, 2.7)] == FREE_LO


def test_option_reaches_the_map_kwargs_only_when_selected():
    from raum.planning.revisioned_map import RevisionedR3ConEvidenceMap
    from raum.policy.joint import VOLUME
    root = __import__('pathlib').Path(__file__).resolve().parents[2] / 'third_party/r3con'
    default = RevisionedR3ConEvidenceMap(str(root), VOLUME)
    chosen = RevisionedR3ConEvidenceMap(str(root), VOLUME, occupancy_source='gaussian_v1')
    assert 'occupancy_source' not in default._kwargs and 'occupancy_source' not in default._options
    assert chosen._kwargs['occupancy_source'] == chosen._options['occupancy_source'] == 'gaussian_v1'
    import pytest
    with pytest.raises(ValueError, match='occupancy source'):
        RevisionedR3ConEvidenceMap(str(root), VOLUME, occupancy_source='guess')


def test_admission_only_host_cache_omits_renderability_only_on_the_host(tmp_path):
    import pytest
    from types import SimpleNamespace
    from test_goal_score_lifetime_options import options
    from raum.agent import build
    from raum.policy.goal_process import map_kwargs_digest
    with pytest.raises(ValueError, match='requires goal_process'):
        build(options(tmp_path, host_planning_cache='admission_only_v1'))
    agent = build(options(tmp_path, goal_process=True, goal_production_policy='ready_state_v1', goal_candidates='global',
                          occupancy_source='gaussian_v1', host_planning_cache='admission_only_v1'))
    host = agent._planning_map_options()
    assert host['renderability'] is False and host['occupancy_source'] == 'gaussian_v1'
    captured = {}
    agent._goal_worker = SimpleNamespace(start=lambda init, stderr_path: captured.update(init) or 1)
    agent._record = lambda row: None
    agent.config['output_dir'] = str(tmp_path / 'agent')
    agent._start_goal_process()
    assert 'renderability' not in captured['map_options'] and captured['map_options']['occupancy_source'] == 'gaussian_v1'
    assert map_kwargs_digest(dict(a=1, renderability=False)) == map_kwargs_digest(dict(a=1))


def test_removed_build_duty_cap_is_rejected_not_ignored(monkeypatch):
    import pytest
    from raum.planning.gaussian_map import GaussianRoomMap
    monkeypatch.setenv('RAUM_MAP_BUILD_DUTY', '0.25')
    with pytest.raises(ValueError, match='RAUM_MAP_BUILD_DUTY was removed'):
        GaussianRoomMap()


def test_host_map_refresh_bounds_only_the_host_builder(tmp_path):
    import pytest
    from types import SimpleNamespace
    from test_goal_score_lifetime_options import options
    from raum.agent import build
    from raum.planning.gaussian_map import GaussianRoomMap
    with pytest.raises(ValueError, match='host_map_refresh_s'):
        build(options(tmp_path, host_map_refresh_s=-1.))
    with pytest.raises(ValueError, match='refresh interval'):
        GaussianRoomMap(refresh_interval_s=float('nan'))
    agent = build(options(tmp_path, goal_process=True, goal_production_policy='ready_state_v1', goal_candidates='global',
                          occupancy_source='gaussian_v1', host_planning_cache='admission_only_v1', host_map_refresh_s=2.))
    assert agent._planning_map_options()['refresh_interval_s'] == 2.
    captured = {}
    agent._goal_worker = SimpleNamespace(start=lambda init, stderr_path: captured.update(init) or 1)
    agent._record = lambda row: None
    agent.config['output_dir'] = str(tmp_path / 'agent')
    agent._start_goal_process()
    assert 'refresh_interval_s' not in captured['map_options']
