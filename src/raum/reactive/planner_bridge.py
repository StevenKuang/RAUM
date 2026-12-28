"""Planner-side bridge between the planner child and the reactive local layer (S3 integration).

The planner child admits candidate rows (planning/room_planner.py ``route`` / ``local_check``). Each row carries
``current_pose_c2w_cv`` (the planner-frame anchor pose its route was computed from) and ``projection`` with
``timed_world`` (routes.py samples {'c2w', 't' = tau since command start}), ``turn_end_s`` and ``predicted_start``.
This module turns one decision pin into a layer view and one row into the layer's admission decision, with exactly
the per-row rules of the offline replay (its ``Replay._row`` /
``Replay._turn_first``) without its GT / evaluation parts, so the live planner and the replay decide alike.

Interface (owned by the planner child; one ``DecisionBanks`` per episode):
- ``DecisionBanks(ring_path=, expectation=, params=, memory=True)``: maps the ring read-only on first use
  (``ReactiveRing.open_file``) and keeps the pin lineage: the previous ``PinnedBank`` (``pin_bank(previous_bank=)``),
  the previous ``FrameBank`` (``FrameBank.from_pinned(previous=)``, pyramid slab reuse) and one decision-8
  ``SpatialMemory`` (cleared when the pin names another stream instance; the memory also resets itself on a new
  instance). ``pin(pin, consumption_monotonic_s=)`` returns a frozen ``PinnedView`` or raises
  ``contract.ReactiveContractError`` (the caller counts refusals by ``error.code``; ``counts`` keeps them too).
- ``certify_row(view, anchor_id=, current_c2w_cv=, projection=, executing=None, floor_m=0.2, view_margin=None)``:
  the row decision dict (keys below).

Per-row rule (the replay's, ported literally):
- samples = ``plan_samples_anchor_cv(current, timed_world)`` densified at ``sample_step_m`` (0.05 m) in the anchor
  frame, placed into odo by the anchor row's ``T_odo_camera`` (the anchor = the row's controller anchor id, looked up
  in the pinned anchor/state table), traversed at episode times now + tau;
- ``QueryContext(anchor_time_s=anchor.measurement_time_s, now_s=view.now_s, body_center_odo=view.body_odo,
  anchor_sigma_v_m_s=anchor.sigma_v_m_s)``, ``FrameBank.certify``;
- 'translate' when d_cert >= floor (``max_progress_m`` = d_cert when it shortens the row); else 'turn_first' when the
  row starts with an in-place turn (projection ``turn_end_s``, or the take-over heading's
  ``route_heading.start_turn_s``: the replay's declared non-literal reading), the turn-end view (the timed pose at
  turn_end_s placed by the anchor offset, radius r_body + k sigma_t(now - anchor) with the anchor's sigma_v / sigma_a)
  covers the translation, every turn sample is certified or within ``start_tolerance_m`` of the start, and no surface
  of the newest frame lies within r_body of the body (``occ_near_body``); otherwise a refusal with the layer's reason
  ('no_turn_uncertified', 'turn_too_small', 'uncertified_unobservable', 'turn_samples_uncertified',
  'mover_at_body').

Take-over exemption (new, not in the replay; the remaining refusals of the replay were take-over starts outside
the recorded view): ``executing`` = dict(samples_odo=(K, 3) admitted densified samples of the
executing command, certified_m=its admitted d_cert[, instance=its odo stream instance]) - exactly the
``admitted_samples_odo`` / ``certified_m`` / ``instance`` of the result that admitted it. For a ``predicted_start``
row the contiguous leading samples are EXEMPT while each one
  (a) lies within ``start_tolerance_m`` of the executing certified prefix from the take-over onward (the polyline of
      the executing samples cut to arc [s0, certified_m], s0 = the arc of the row start's projection onto the
      certified prefix; the start itself must lie within the tolerance of the certified prefix),
  (b) keeps s0 + its arc along the new row <= certified_m (the exemption never reaches beyond the certified prefix),
  (c) is not OCC / DYNAMIC in the current bank (declared, conservative: a newer observation of a surface on the
      prefix overturns the old certification; the executing command's verdict would brake for it).
These samples were certified at the executing command's admission and are watched by its verdict. Non-certified
states in the run are relabelled EXEMPT; d_cert then counts from the start of the row through the exempt run and the
FREE samples after it, exactly as the layer counts (6.1). An ``instance`` that differs from the pinned stream instance
(another odo frame) disables the exemption. ``takeover_exempt_samples`` and the layer's own d_cert
(``layer_d_cert_m``) are in the receipt.

Declared interpretations (reported, not hidden):
- Body centre: the pinned table's state (the chain at its newest IMU row, ``body_age_s`` = now - its time in the
  receipt), not extrapolated to now; the replay uses the chain state at now. None (refusal 'layer_unavailable') when
  the state is pre-metric or no table is pinned.
- 'layer_unavailable' also when the pinned bank has no metric frame (the replay's ``usable`` is False without a bank,
  and its turn-first branch has no newest frame to read). With metric frames but none fresh at now the layer certifies
  nothing (status 'unavailable', d_cert 0) and the turn-first branch runs as in the replay, on the newest bank frame.
- ``view_margin`` (m): None = the replay's turn-end view radius r_body + k sigma_t(now - anchor) (dead-reckoning
  ``odometry.sigma_t``, as the replay); a number replaces the k sigma_t term by that explicit margin.
- An unusable row (no ``timed_world`` / no ``current_pose_c2w_cv``: the replay skips it) refuses with
  'no_timed_prefix'; a malformed pose with 'invalid_plan'.

Result keys: kind ('translate' | 'turn_first' | 'refuse'), admitted, d_cert_m, prefix_m, max_progress_m, turn_end_s
(turn_first only), reason (None when admitted), first_state, first_index, receipt, admitted_samples_odo ((K, 3)
float64 ndarray of the admitted command's samples: the translation up to d_cert, or the turn up to turn_end_s; None
when refused), certified_m (the admitted d_cert; None when refused), instance (the odo stream instance).

Process boundaries (pickle): the decision pin (``make_decision_pin`` / ``ReactiveClient.decision_pin``: plain dict),
``layer.LayerParams``, the expectation as a plain dict of ``expectation_from_setup`` arguments (setup_identity,
episode_id, epoch_monotonic_s, prepared_intrinsics[, prepared_size]), ``ReactiveContractError`` (``__reduce__``) and
every ``certify_row`` result (dicts, floats, one ndarray; ``receipt`` is also JSON-serialisable) cross a pipe.
``contract.ReactiveExpectation`` does not (MappingProxyType fields), nor do ``PinnedView``, ``PinnedBank``,
``FrameBank`` or ``DecisionBanks`` (mapped ring, mappingproxy, pyramid slabs): they live in the planner child.
"""
from __future__ import annotations

import collections
from collections.abc import Mapping
import dataclasses
import math
import os
import time

import numpy as np

from raum.reactive import contract as C
from raum.reactive import layer as LY
from raum.reactive import odometry as O

FLOOR_M = .2                    # admission floor (occupancy_resolution_m; replay FLOOR_M)
KINDS = ('translate', 'turn_first', 'refuse')
TAKEOVER_POLICY = 'executing_certified_prefix_v1'


# ---------------------------------------------------------------------------------------------
# Inputs crossing the process boundary
# ---------------------------------------------------------------------------------------------

def as_expectation(value):
    """A ``contract.ReactiveExpectation``, or one built from a plain dict of ``expectation_from_setup`` arguments
    (setup_identity, episode_id, epoch_monotonic_s, prepared_intrinsics[, prepared_size]): the picklable form."""
    if isinstance(value, C.ReactiveExpectation):
        return value
    if isinstance(value, Mapping) and {'setup_identity', 'episode_id', 'epoch_monotonic_s',
                                       'prepared_intrinsics'} <= set(value):
        return C.expectation_from_setup(value['setup_identity'], episode_id=value['episode_id'],
                                        epoch_monotonic_s=float(value['epoch_monotonic_s']),
                                        prepared_intrinsics=tuple(value['prepared_intrinsics']),
                                        prepared_size=tuple(value.get('prepared_size', C.PREPARED_SIZE)))
    raise C.ReactiveContractError('expectation', 'expectation must be a ReactiveExpectation or a dict of '
                                  'expectation_from_setup arguments (setup_identity, episode_id, epoch_monotonic_s, '
                                  'prepared_intrinsics)')


def as_params(value):
    """``layer.LayerParams``, or a dict of ``LayerParams.from_setup`` arguments (calibration, embodiment, overrides)."""
    if isinstance(value, LY.LayerParams):
        return value
    if isinstance(value, Mapping):
        return LY.LayerParams.from_setup(**value)
    raise TypeError('params must be layer.LayerParams or a dict of LayerParams.from_setup arguments')


# ---------------------------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class PinnedView:
    """What one decision sees: the layer bank of exactly the pinned frames (plus retained memory frames), the
    contract ``PinnedBank`` (with its anchor/state table) and the episode time of consumption."""
    bank: object          # layer.FrameBank
    pinned: object        # contract.PinnedBank
    now_s: float

    @property
    def table(self):
        return getattr(self.pinned, 'table', None)

    def anchor(self, anchor_id):
        """The pinned table row of ``anchor_id`` (``contract.TableRow``); ``anchor_unavailable`` when no table is
        pinned, the anchor left the table, or it is pre-metric."""
        table = self.table
        if table is None:
            raise C.ReactiveContractError('anchor_unavailable', 'no anchor/state table is pinned')
        return table.anchor(anchor_id)

    @property
    def body_odo(self):
        """The chain's body centre (odo) from the pinned table state when metric, else None."""
        table = self.table
        if table is None or not table.state.metric:
            return None
        return np.array(table.state.T_odo_camera[:3, 3], dtype=np.float64)

    def receipt(self):
        bank, pinned, table = self.bank, self.pinned, self.table
        newest = None if bank is None else bank.newest
        return dict(
            instance=getattr(pinned, 'instance', None), head_revision=getattr(pinned, 'head_revision', None),
            table_revision=getattr(pinned, 'table_revision', None),
            frames=0 if bank is None else len(bank.frames), retained=0 if bank is None else len(bank.retained),
            fresh=0 if bank is None else len(bank.fresh_at(self.now_s)),
            newest_age_s=None if newest is None else float(self.now_s - newest.tau),
            reused_frames=int(getattr(pinned, 'reused_frames', 0)), reused_table=bool(getattr(pinned, 'reused_table',
                                                                                                False)),
            pin_copy_s=float(pinned.copy_s) if hasattr(pinned, 'copy_s') else None,
            body_metric=self.body_odo is not None,
            body_age_s=None if table is None else float(self.now_s - table.state.time_s), now_s=float(self.now_s))


class DecisionBanks:
    """The planner child's pin lineage of one episode (see the module notes). Not thread-safe: one decision loop."""

    def __init__(self, *, ring_path, expectation, params, memory=True):
        self.ring_path = os.fspath(ring_path)
        self.expectation = as_expectation(expectation)
        self.params = as_params(params)
        self.memory = LY.SpatialMemory(self.params) if memory else None
        self._ring = None
        self._pinned = None
        self._bank = None
        self.counts = collections.Counter()

    @property
    def ring(self):
        if self._ring is None:
            try:
                self._ring = C.ReactiveRing.open_file(self.ring_path)
            except OSError as error:
                raise C.ReactiveContractError('ring', 'cannot open the reactive ring %s: %s'
                                              % (self.ring_path, error)) from None
        return self._ring

    def reset(self, reason='reset'):
        """Drop the lineage (previous pinned bank, frame bank, retained memory)."""
        self._pinned = self._bank = None
        if self.memory is not None:
            self.memory.clear()
        self.counts['lineage_reset:' + reason] += 1

    def rebind(self, *, ring_path=None, expectation=None):
        """A restarted stream (new ring / setup): close the old mapping and start a new lineage."""
        self.close()
        if ring_path is not None:
            self.ring_path = os.fspath(ring_path)
        if expectation is not None:
            self.expectation = as_expectation(expectation)
        self.reset('rebind')

    def pin(self, pin, *, consumption_monotonic_s, commits=None):
        """The view of exactly the pinned bank and table. Raises ``ReactiveContractError`` (pin_bank's refusals,
        'layer_unavailable' without a pin, 'ring' when the ring cannot be mapped); the previous lineage is kept on a
        refusal, except that a pin of another stream instance resets it."""
        try:
            if pin is None:
                raise C.ReactiveContractError('layer_unavailable', 'the decision carries no reactive pin')
            if not (isinstance(consumption_monotonic_s, (int, float)) and math.isfinite(consumption_monotonic_s)):
                raise C.ReactiveContractError('clock', 'consumption_monotonic_s must be finite')
            ring = self.ring
            instance = pin.get('instance') if isinstance(pin, Mapping) else None
            if self._pinned is not None and instance != self._pinned.instance:
                self.reset('instance')
            pinned = C.pin_bank(ring, pin, expectation=self.expectation,
                                consumption_monotonic_s=float(consumption_monotonic_s), commits=commits,
                                previous_bank=self._pinned)
        except C.ReactiveContractError as error:
            self.counts['refused:' + str(error.code)] += 1
            raise
        if self._bank is not None and pinned.snapshot() == self._pinned.snapshot():
            bank = self._bank                      # same frames, poses and table: the bank (and memory) unchanged
            self.counts['bank_reused'] += 1
        else:
            bank = LY.FrameBank.from_pinned(pinned, params=self.params, previous=self._bank, memory=self.memory)
        self._pinned, self._bank = pinned, bank
        self.counts['pins'] += 1
        return PinnedView(bank=bank, pinned=pinned,
                          now_s=float(consumption_monotonic_s) - float(self.expectation.epoch_monotonic_s))

    def sweep(self, consumer, *, consumption_monotonic_s, start_revision=None):
        """S6: hand every frame published since the last sweep (``start_revision`` on the first call: the oldest
        revision still in the ring) to ``consumer(frames)`` (KeyframeDepthArchive.harvest), validated against this
        lineage's expectation with the header's own forwarding claim (no pin evidence: these frames feed the
        planning map's rays, not a certification). Recycled or torn slots are skipped and counted. Returns the
        number of frames handed over."""
        ring = self.ring
        head = ring.read_head()
        last = getattr(self, '_swept_revision', None)
        if head.revision == 0:
            return 0
        n_slots = int(ring.n_slots) if hasattr(ring, 'n_slots') else 48
        first = (start_revision if start_revision is not None else max(1, head.revision - n_slots + 1)) \
            if last is None else last + 1
        first = max(first, head.revision - n_slots + 1, 1)
        frames = []
        for revision in range(first, head.revision + 1):
            try:
                raw = ring.read_frame(revision)
                overlay = ring.read_overlay(revision)
                frames.append(C.validate_reactive_frame(raw, expectation=self.expectation,
                                                        consumption_monotonic_s=float(consumption_monotonic_s),
                                                        commits=None, overlay=overlay))
            except C.ReactiveContractError as error:
                self.counts['sweep_skipped:' + str(error.code)] += 1
        self._swept_revision = head.revision
        if frames:
            consumer(frames)
        self.counts['swept'] += len(frames)
        return len(frames)

    def close(self):
        ring, self._ring = self._ring, None
        if ring is not None:
            ring.close()


# ---------------------------------------------------------------------------------------------
# Row helpers (ported from replay_layer.py)
# ---------------------------------------------------------------------------------------------

def place(T, pts):
    T = np.asarray(T, np.float64)
    return np.asarray(pts, np.float64) @ T[:3, :3].T + T[:3, 3]


def turn_end(projection, literal=False):
    """6.3 'the row starts with an in-place turn': projection ``turn_end_s``; for take-over rows the observe_safe_v1
    heading records its start turn as ``route_heading.start_turn_s`` instead (the replay's declared reading;
    ``literal`` reads turn_end_s only)."""
    te = projection.get('turn_end_s')
    if te is None and not literal:
        te = (projection.get('route_heading') or {}).get('start_turn_s')
    return None if te is None else float(te)


def _turn_source(projection):
    if projection.get('turn_end_s') is not None:
        return 'turn_end_s'
    return 'start_turn_s' if (projection.get('route_heading') or {}).get('start_turn_s') is not None else None


def densify_anchor(samples, step=.05):
    """Anchor-frame samples (K x 4: x, y, z, tau) densified at ``step``: (positions, tau)."""
    samples = np.asarray(samples, np.float64)
    if len(samples) == 1:
        return samples[:, :3].copy(), samples[:, 3].copy()
    return LY.densify(samples[:, :3], samples[:, 3], step)


def _point_at(Q, arc, s):
    if len(Q) == 1:
        return Q[0]
    s = min(max(float(s), 0.), float(arc[-1]))
    i = min(int(np.searchsorted(arc, s, side='right')) - 1, len(Q) - 2)
    seg = arc[i + 1] - arc[i]
    f = 0. if seg <= 0 else (s - arc[i]) / seg
    return Q[i] + f * (Q[i + 1] - Q[i])


def _cut(Q, s_lo, s_hi):
    """The polyline Q restricted to arc length [s_lo, s_hi] (ends interpolated)."""
    arc = LY.arc_length(Q)
    inner = Q[(arc > s_lo + 1e-12) & (arc < s_hi - 1e-12)]
    return np.vstack((_point_at(Q, arc, s_lo)[None], inner, _point_at(Q, arc, s_hi)[None]))


def _project(points, Q):
    """Distance of each point to the polyline Q and the arc length of its nearest point on Q."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    if len(Q) == 1:
        return np.linalg.norm(P - Q[0], axis=1), np.zeros(len(P))
    arc = LY.arc_length(Q)
    a, ab = Q[:-1], np.diff(Q, axis=0)
    ll = np.einsum('ij,ij->i', ab, ab)
    rel = P[:, None, :] - a[None]
    t = np.clip(np.einsum('nmj,mj->nm', rel, ab) / np.where(ll > 0, ll, 1.)[None], 0., 1.)
    t[:, ll <= 0] = 0.
    d = np.linalg.norm(rel - t[..., None] * ab[None], axis=2)
    j = np.argmin(d, axis=1)
    rows = np.arange(len(P))
    return d[rows, j], arc[j] + t[rows, j] * np.sqrt(ll[j])


def takeover_run(points_odo, states, executing, tolerance_m):
    """Length of the leading run of ``points_odo`` exempt under the executing command's certified prefix (module
    notes (a)-(c)) and a receipt."""
    S = np.asarray(executing['samples_odo'], np.float64).reshape(-1, 3)
    cm = float(executing['certified_m'])
    if not (len(S) and np.isfinite(S).all() and math.isfinite(cm) and cm >= 0):
        raise ValueError('executing needs finite samples_odo (K x 3, K >= 1) and certified_m >= 0')
    P = np.asarray(points_odo, np.float64)
    arc_S = LY.arc_length(S)
    cm = min(cm, float(arc_S[-1]))
    d0, s0 = _project(P[:1], _cut(S, 0., cm))
    info = dict(policy=TAKEOVER_POLICY, certified_m=cm, start_distance_m=float(d0[0]), start_arc_m=float(s0[0]))
    if d0[0] > tolerance_m + 1e-12:
        return 0, dict(info, stop='start_off_certified_prefix')
    s0 = float(s0[0])
    d, _ = _project(P, _cut(S, s0, cm))
    blocking = np.array([s in LY.BLOCKING for s in states], bool)
    ok = (d <= tolerance_m + 1e-12) & (s0 + LY.arc_length(P) <= cm + 1e-9) & ~blocking
    run = len(ok) if ok.all() else int(np.argmin(ok))
    stop = None
    if run < len(ok):
        stop = 'blocking' if blocking[run] else 'certified_end' if s0 + LY.arc_length(P)[run] > cm + 1e-9 else \
            'diverges'
    return run, dict(info, stop=stop, run=run)


def _with_exemption(cert, run):
    """``cert`` with its leading ``run`` samples EXEMPT (non-certified ones relabelled) and d_cert recounted (6.1)."""
    states = list(cert.states)
    relabelled = 0
    for k in range(run):
        if states[k] not in LY.CERTIFIED:
            states[k] = LY.EXEMPT
            relabelled += 1
    certified = np.array([s in LY.CERTIFIED for s in states], bool)
    arc = cert.arc_m
    first = None if certified.all() else int(np.argmin(certified))
    if first is None:
        d_cert = float(arc[-1]) if len(arc) else 0.
    else:
        d_cert = float(arc[first - 1]) if first else 0.
    return dataclasses.replace(cert, states=tuple(states), d_cert_m=d_cert, first_uncertified=first,
                               first_uncertified_state=None if first is None else states[first]), relabelled


def _turn_first(cert, pts, taus, current, timed_world, te, bank, T_a, anchor, now_s, body, floor_m, view_margin):
    """replay_layer.py ``Replay._turn_first`` (the radius, tolerance, near-continuity radius and minimum turn from
    the bank's parameters)."""
    params = bank.params
    extra, view = {}, None
    inplace = strict = True
    mover = False
    angle = None
    if cert.d_cert_m < floor_m - 1e-12 and te is not None:
        poses, ptau = O.anchor_poses_cv(current, timed_world)
        kk = int(np.searchsorted(ptau, float(te) + 1e-9, side='right') - 1)
        T_turn = T_a @ poses[max(kk, 0)]
        rot = poses[0][:3, :3].T @ poses[max(kk, 0)][:3, :3]
        angle = math.degrees(math.acos(min(1., max(-1., (float(np.trace(rot)) - 1.) / 2.))))
        after = taus >= float(te) - 1e-9
        trans = place(T_a, pts[after])
        if view_margin is None:
            r_nom = params.body_radius_m + params.confidence_k * O.sigma_t(
                bank.motion_offset_s(now_s, anchor.measurement_time_s), anchor.sigma_v_m_s, anchor.sigma_a_m_s2)
        else:
            r_nom = params.body_radius_m + float(view_margin)
        frame = bank.newest
        if len(trans) >= 2:
            near_m = params.near_continuity_radius_m if params.turn_view_near == 'continuity_v1' else 0.
            view = LY.turn_end_view_covers(frame.K[0], frame.size, T_turn, trans, r_nom, near_m=near_m)
        else:      # the turn reaches the end of the timed prefix: the row is the turn alone
            view = dict(covers=True, failing=[], s_near_m=None, note='no_translation_after_turn')
        turn = ~after
        turn[0] = True
        cert_ok = np.array([s in LY.CERTIFIED for s in cert.states])
        near_start = np.linalg.norm(pts - pts[0], axis=1) <= params.start_tolerance_m
        strict = bool(cert_ok[turn].all())
        inplace = bool((cert_ok | near_start)[turn].all())
        hit, nearest = bank.occ_near_body(body, params.body_radius_m)
        mover = bool(hit)
        s_tr = LY.arc_length(trans)
        extra = dict(view_covers=bool(view['covers']), view_failing=len(view['failing']),
                     view_failing_arc_m=[round(float(s_tr[i]), 3) for i in view['failing']][:12],
                     view_s_near_m=None if view['s_near_m'] is None else float(view['s_near_m']),
                     view_note=view.get('note'), turn_strict=strict, turn_inplace=inplace, mover_at_body=mover,
                     body_nearest_m=None if nearest is None else float(nearest), r_nom=float(r_nom),
                     turn_angle_deg=float(angle))
    decision = LY.turn_first_decision(cert, floor_m=floor_m, turn_end_s=te, view=view,
                                      turn_samples_certified=inplace, mover_at_body=mover, turn_angle_deg=angle,
                                      min_turn_deg=params.turn_first_min_deg)
    if decision['kind'] == 'turn_first':
        extra['turn_first_strict'] = strict
    return decision, extra


# ---------------------------------------------------------------------------------------------
# The row decision
# ---------------------------------------------------------------------------------------------

CUT_TOLERANCE_M = .01


def certify_row(view, *, anchor_id, current_c2w_cv, projection, executing=None, floor_m=FLOOR_M, view_margin=None):
    """The layer's admission decision for one planner row (module notes). Never raises for a missing layer, anchor
    or malformed row (those refuse with their reason); a malformed ``executing`` raises ValueError."""
    started = time.perf_counter()
    proj = projection if isinstance(projection, Mapping) else {}
    predicted = bool(proj.get('predicted_start'))
    te = turn_end(proj)
    receipt = dict(anchor_id=anchor_id, predicted_start=predicted, turn_source=_turn_source(proj),
                   row_turn_end_s=te, takeover_exempt_samples=0, takeover=None)
    out = dict(kind='refuse', admitted=False, d_cert_m=0., prefix_m=None, max_progress_m=None, turn_end_s=None,
               reason=None, first_state=None, first_index=None, receipt=receipt, admitted_samples_odo=None,
               certified_m=None, instance=getattr(getattr(view, 'pinned', None), 'instance', None))

    def refuse(reason, **more):
        receipt.update(more, wall_s=time.perf_counter() - started)
        out['reason'] = reason
        return out

    timed_world = proj.get('timed_world')
    if not timed_world or current_c2w_cv is None:
        return refuse('no_timed_prefix')
    try:
        samples = C.plan_samples_anchor_cv(current_c2w_cv, timed_world)
    except (C.ReactiveContractError, KeyError, TypeError, ValueError) as error:
        return refuse('invalid_plan', error=str(error)[:200])
    bank = None if view is None else view.bank
    params = bank.params if bank is not None else LY.LayerParams()
    pts, taus = densify_anchor(samples, params.sample_step_m)
    arc = LY.arc_length(pts)
    prefix = float(arc[-1])
    out['prefix_m'] = prefix
    receipt.update(n=int(len(pts)), prefix_s=float(samples[-1, 3]))
    body = None if view is None else view.body_odo
    if bank is None or bank.newest is None or body is None:
        return refuse('layer_unavailable', layer='no_metric_frames' if bank is None or bank.newest is None
                      else 'no_metric_body')
    try:
        anchor = view.anchor(anchor_id)
    except C.ReactiveContractError as error:
        return refuse('anchor_unavailable', anchor_error=error.code)
    T_a = np.asarray(anchor.T_odo_camera, np.float64)
    P = place(T_a, pts)
    now_s = float(view.now_s)
    ctx = LY.QueryContext(anchor_time_s=anchor.measurement_time_s, now_s=now_s, body_center_odo=body,
                          anchor_sigma_v_m_s=anchor.sigma_v_m_s)
    cert = bank.certify(P, now_s + taus, ctx)
    layer_d = cert.d_cert_m
    if predicted and executing is not None:
        if not isinstance(executing, Mapping):
            raise ValueError('executing must be dict(samples_odo=, certified_m=[, instance=])')
        other = executing.get('instance')
        if other is not None and out['instance'] is not None and other != out['instance']:
            receipt['takeover'] = dict(policy=TAKEOVER_POLICY, stop='instance_changed', run=0)
        else:
            run, receipt['takeover'] = takeover_run(P, cert.states, executing, params.start_tolerance_m)
            if run:
                cert, relabelled = _with_exemption(cert, run)
                receipt['takeover'].update(relabelled=relabelled)
                receipt['takeover_exempt_samples'] = int(run)
    decision, turn = _turn_first(cert, pts, taus, current_c2w_cv, timed_world, te, bank, T_a, anchor, now_s, body,
                                 floor_m, view_margin)
    kind = decision['kind']
    d = float(cert.d_cert_m)
    out.update(kind=kind, admitted=kind in ('translate', 'turn_first'), d_cert_m=d, reason=decision.get('reason'),
               first_state=cert.first_uncertified_state,
               first_index=None if cert.first_uncertified is None else int(cert.first_uncertified))
    if kind == 'translate':
        # the command ends at rest at the prefix end: a d_cert within CUT_TOLERANCE_M of it is the whole prefix (L1
        # flight 4: rows certified to 0.3 mm short of 2.40 m were sent to the cut, which cannot cut a full route)
        out['max_progress_m'] = d if d < prefix - CUT_TOLERANCE_M else None
        keep = arc <= d + 1e-9
        out['admitted_samples_odo'] = P[keep].copy()
        out['certified_m'] = d
    elif kind == 'turn_first':
        out['turn_end_s'] = float(decision['turn_end_s'])
        keep = taus <= float(decision['turn_end_s']) + 1e-9
        keep[0] = True
        out['admitted_samples_odo'] = P[keep].copy()
        out['certified_m'] = min(d, float(arc[keep][-1]))
    receipt.update(
        layer_d_cert_m=float(layer_d), status=cert.status, counts=cert.counts(), frames_used=int(cert.frames_used),
        frames_available=int(cert.frames_available), memory_frames_used=int(cert.memory_frames_used),
        retained_available=int(cert.retained_available), radius_m=dict(cert.radius_m),
        near_evaluations=int(cert.near_evaluations), pairs_evaluated=int(cert.pairs_evaluated),
        body_exempt_samples=int(cert.exempt_samples), certify_wall_s=float(cert.wall_s),
        continuity_samples=int(cert.continuity_samples), continuity_cells=int(cert.continuity_cells),
        continuity_stop=cert.continuity_stop,
        newest_age_s=None if cert.newest_age_s is None else float(cert.newest_age_s),
        anchor_age_s=float(now_s - anchor.measurement_time_s), anchor_sigma_v_m_s=float(anchor.sigma_v_m_s),
        anchor_motion_age_s=float(bank.motion_offset_s(now_s, anchor.measurement_time_s)),
        start_offset_m=float(np.linalg.norm(P[0] - body)), turn=turn, setup_source=dict(params.setup_source),
        wall_s=time.perf_counter() - started)
    return out
