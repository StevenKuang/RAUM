"""surface_gap faces_v1: occupied cells are observed per face (range and
incidence rules); a face toward known free space that no ray has observed is a gap, e.g. the far side of a shelf
board seen from one aisle; the explore view and the route headings count a gap only from outside that face."""
import numpy as np
import pytest
import torch

from test_route_headings import HFOV, MOTION, VFOV, route

from raum.planning import route_headings as rh
from raum.planning.gaussian_occupancy import FACE_NORMALS, gap_faces, observed_faces
from raum.planning.room_planner import _MetricObservedView

PX, NX, PY, NY, PZ, NZ = (1 << f for f in range(6))


def test_observed_faces_follow_range_and_incidence():
    origin, size, dim = torch.zeros(3), torch.full((3,), .5), torch.tensor([8, 4, 4])
    cell = lambda x, y, z: int(x // .5) * 16 + int(y // .5) * 4 + int(z // .5)
    origins = torch.tensor([[.25, .25, .25], [3.75, .25, .25], [.25, .25, .25], [.25, .25, .25]])
    directions = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [1., .005, 0.], [0., 1., 0.]])
    depth = torch.tensor([2.0, 1.0, 3.0, 1.2])
    faces = observed_faces(origins, directions, depth, origin, size, dim, depth_range=(.1, 8.), max_range_m=6.)
    assert faces[cell(2.25, .25, .25)] == NX            # +x ray arrives at the -x face
    assert faces[cell(2.75, .25, .25)] == PX            # -x ray arrives at the +x face
    assert faces[cell(.25, 1.45, .25)] == NY            # +y ray: the -y face only
    far = observed_faces(origins[:1], directions[:1], depth[:1], origin, size, dim, depth_range=(.1, 8.), max_range_m=1.)
    assert int(far.sum()) == 0                           # beyond the range: nothing observed
    grazing = observed_faces(torch.tensor([[.25, .25, .25]]), torch.tensor([[1., .02, 0.]]), torch.tensor([2.]),
                             origin, size, dim, depth_range=(.1, 8.), max_range_m=6., min_cos=.1)
    assert int(grazing[cell(2.25, .25, .25)]) & PY == 0  # the -y-ward face is grazed at cos 0.02: not observed


def test_a_board_seen_from_one_aisle_has_a_gap_on_the_other_side():
    dim = torch.tensor([5, 1, 1])
    occupied = torch.tensor([False, False, True, True, False])  # x=2 board, x=3 an object touching it
    free = torch.tensor([True, True, False, False, False])      # aisle on -x known free; +x of the object unknown
    observed = torch.zeros(5, dtype=torch.uint8)
    observed[2] = NX                                            # the board seen from the -x aisle
    gaps = gap_faces(occupied, free, observed, dim)
    assert int(gaps[2]) == 0                                    # -x observed, +x touches the object: no gap
    free2 = torch.tensor([True, True, False, True, True])       # now the board alone between two known-free aisles
    occupied2 = torch.tensor([False, False, True, False, False])
    gaps2 = gap_faces(occupied2, free2, observed, dim)
    assert int(gaps2[2]) == PX                                  # the +x face toward the far aisle is the gap
    assert int(gaps2[[0, 1, 3, 4]].sum()) == 0


def _board_view():
    centers = torch.tensor([[0., 0., 2.]])
    vm = type('V', (), {})()
    vm.voxel_centers, vm.unexplored_mask = centers, torch.zeros(1, dtype=torch.bool)
    vm.occ_mask, vm.observed_range = torch.tensor([True]), torch.tensor([1.])  # observed from close by: range_v1 done
    vm.gap_faces = torch.tensor([PZ], dtype=torch.uint8)                     # but its +z face was never seen
    return vm


def test_explore_view_counts_a_gap_only_from_outside_its_face():
    vm = _board_view()
    assert _MetricObservedView(vm, torch.zeros(1, dtype=torch.bool)).receipt['surface_unobserved'] == 0  # range_v1
    view = _MetricObservedView(vm, torch.zeros(1, dtype=torch.bool), surface_gap='faces_v1')
    assert view.receipt['surface_unobserved'] == 1 and view.receipt['surface_gap'] == 'faces_v1'
    pano = torch.full((2, 8, 16), 100.)
    beyond, before = torch.tensor([0., 0., 4.]), torch.tensor([0., 0., 0.])  # +z side (outside the gap) / -z side
    pano[:, :, :] = 2.05  # the board is the first surface in every direction for both cameras (within tolerance)
    visible, _ = view.cal_visible_mask_pano(torch.stack([beyond, before]), pano)
    assert visible.tolist() == [[True], [False]]


def test_route_headings_credit_a_gap_only_from_outside_its_face():
    shape = (50, 40, 15)
    occupied = np.zeros(shape, bool)
    occupied[20:30, 32:34, 3:8] = True  # a board left of the route (y 2.4-2.8 m)
    gaps = np.zeros(shape, np.uint8)
    gaps[20:30, 32:34, 3:8] = NY        # its -y face (toward the route) unobserved
    vm = type('V', (), {})()
    vm.dim, vm.occ_mask = np.array(shape), occupied.ravel()
    vm.unexplored_mask, vm.valid_mask = np.zeros(occupied.size, bool), np.ones(occupied.size, bool)
    vm.bbox, vm.size = np.array([[-2., -4., 0.], [8., 4., 3.]]), np.array(.2)
    vm.observed_range, vm.gap_faces = np.full(occupied.size, 1.), gaps.ravel()
    view = rh.observed_view(vm, 6., 'faces_v1')
    assert view.surface_targets == 10 * 2 * 5 and view.gap_faces.max() == NY
    poses = route(4., 0.)
    _, toward = rh.plan_observe_headings(poses, view, MOTION, hfov_rad=HFOV, vfov_rad=VFOV, pauses=False)
    vm.gap_faces = np.where(gaps != 0, PY, 0).astype(np.uint8).ravel()  # now only the far (+y) face is open
    _, away = rh.plan_observe_headings(poses, rh.observed_view(vm, 6., 'faces_v1'), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                       pauses=False)
    assert toward['credited_voxels'] > 0 and away['credited_voxels'] == 0
    assert rh.observed_view(vm, 6., 'range_v1').surface_targets == 0   # range_v1: observed within 1 m, no target
