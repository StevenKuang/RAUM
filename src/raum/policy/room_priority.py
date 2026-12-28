"""Bounded CPU room-priority scheduling and causal evidence contracts.

No simulator state enters this module. Candidate gains/routes are measured by
the caller's native backend, not estimated here. Missing evidence has conservative
defaults. All public receipts contain ordinary JSON-safe Python values.
"""
import math


def _json_safe(value):
    """Serialize native numpy scalars/arrays without a numpy dependency here."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("receipt field has unsupported type")


def _finite(value, *, minimum=0.):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) and result >= minimum else None


def _ids(values):
    if values is None:
        return set()
    if isinstance(values, str):
        values = [values]
    return {str(v) for v in values if v is not None and str(v)}


def _row_key(row):
    return (str(row.get("region_id", "")), str(row.get("position_id", row.get("row_id", ""))),
            str(row.get("heading_id", "")), str(row.get("row_id", "")))


def _class(row, current):
    name = row.get("priority_class")
    if name in ("static", "frontier") and row.get("region_id") == current:
        return name
    if name == "debt" and row.get("visited", False):
        return "debt"
    if name == "discovery" and row.get("region_id") != current:
        return "discovery"
    return None


def candidate_slate(rows, current_region_id, cap=12, *, ordered=False):
    """Reserve 4 static / 4 frontier / 2 debt / 2 discovery *positions*.

    This operates on position proposal rows before native heading/route expansion.
    A position identity may occur once. Unfilled reservations are filled in the
    same priority order. Caller still reserves <=4 headings and <=48 route checks.
    Ineligible proposals are excluded. Feasibility may be determined afterwards.
    """
    if cap != 12:
        raise ValueError("room_priority_v1 position contract requires cap=12")
    buckets = {k: [] for k in ("static", "frontier", "debt", "discovery")}
    seen = set()
    # ordered: keep the caller's reservation order within each class (spread frontier
    # proposals); the default sorts by row key.
    for row in (rows if ordered else sorted(rows, key=_row_key)):
        kind = _class(row, current_region_id)
        identity = str(row.get("position_id", row.get("row_id", "")))
        if not kind or not identity or not row.get("eligible", False) or identity in seen:
            continue
        seen.add(identity)
        buckets[kind].append(_json_safe(dict(row)))
    result, selected = [], set()
    quota = dict(static=4, frontier=4, debt=2, discovery=2)
    for kind, limit in quota.items():
        for row in buckets[kind][:limit]:
            identity = str(row.get("position_id", row.get("row_id")))
            selected.add(identity)
            result.append(dict(row, slate_slot_class=kind, slate_slot_reason="reserved"))
    for kind in quota:
        for row in buckets[kind]:
            if len(result) >= cap:
                break
            identity = str(row.get("position_id", row.get("row_id")))
            if identity not in selected:
                result.append(dict(row, slate_slot_class=kind, slate_slot_reason="priority_fill"))
                selected.add(identity)
    return dict(rows=result, count=len(result), capacity=cap,
                reserved_counts={k: sum(r["slate_slot_class"] == k and r["slate_slot_reason"] == "reserved" for r in result) for k in quota},
                local_missing=not any(r["slate_slot_class"] in ("static", "frontier") for r in result))


class OcclusionLedger:
    """Source/pixel-anchored debt; low reliability alone is not occlusion.

    Anchor rows: anchor_id, anchor_source_id, pixel_xy (integer x,y), region_id,
    observed=True, q>=.7, reliability_source_ids (>=2 distinct), source_time_s.
    Observation rows: anchor_id, source_id, source_time_s, valid_depth/pose_valid/
    projection_valid; predicted_depth_m and observed_depth_m create an occlusion.
    Recovery also requires background_visible/background_match/observed and
    q>=.7. Missing/removed observations only freeze debt; they cannot close it.
    Attempt rows: anchor_id, action_id, completed, success, charged_duration_s.
    New visibility evidence must name a new source with a valid matched background
    observation or valid ``alternative_unblocked`` geometric observation.
    """
    def __init__(self):
        self.anchors = {}
        self.debts = {}
        self._seen_observations = set()
        self._seen_attempts = set()
        self._region_effort = {}
        self._last_charged = 0.

    def register(self, row):
        aid, source = str(row.get("anchor_id", "")), str(row.get("anchor_source_id", ""))
        pixel = row.get("pixel_xy")
        time, q = _finite(row.get("source_time_s")), _finite(row.get("q"))
        if (not aid or not source or not isinstance(pixel, (list, tuple)) or len(pixel) != 2
            or any(type(x) is not int or x < 0 for x in pixel) or not row.get("region_id")
            or not row.get("observed", False) or q is None or q < .7 or q > 1
            or len(_ids(row.get("reliability_source_ids", []))) < 2 or time is None):
            return False
        identity = (source, tuple(pixel))
        old = self.anchors.get(aid)
        if old and (old["identity"] != identity or old["region_id"] != row["region_id"]):
            return False
        # A second ID cannot silently duplicate the same anchored source pixel.
        if any(a["identity"] == identity and key != aid for key, a in self.anchors.items()):
            return False
        if old is None:
            self.anchors[aid] = dict(identity=identity, region_id=row["region_id"],
                                     last_visible_time_s=time, source_ids=_ids(row["reliability_source_ids"]))
        return True

    def update(self, *, charged_time_s, observations=(), attempts=(), anchors=(), valid=True):
        charged = _finite(charged_time_s)
        if charged is None or charged < self._last_charged or not valid:
            return self.snapshot(self._last_charged, frozen=True)
        self._last_charged = charged
        for row in anchors:
            self.register(row)
        for obs in observations:
            aid = str(obs.get("anchor_id", ""))
            anchor = self.anchors.get(aid)
            source = str(obs.get("source_id", ""))
            time = _finite(obs.get("source_time_s"))
            key = (aid, source)
            if (anchor is None or not source or key in self._seen_observations or time is None
                or time <= anchor["last_visible_time_s"] or not obs.get("pose_valid", False)
                or not obs.get("projection_valid", False) or not obs.get("valid_depth", False)):
                continue
            predicted, observed = _finite(obs.get("predicted_depth_m"), minimum=1e-12), _finite(obs.get("observed_depth_m"), minimum=1e-12)
            if predicted is None or observed is None:
                continue
            self._seen_observations.add(key)
            blocked = predicted - observed > max(.10, .05 * predicted)
            debt = self.debts.get(aid)
            if blocked:
                if debt is None or debt["status"] == "closed":
                    debt = dict(anchor_id=aid, region_id=anchor["region_id"], status="blocked",
                                blocked_source_ids=[], recovery_source_ids=[], visibility_source_ids=[],
                                last_blocked_time_s=time, last_visible_time_s=anchor["last_visible_time_s"],
                                attempts=0, total_attempts=0, effort_s=0., cooldown_until_s=0.,
                                eligible=False, episode=1 if debt is None else debt["episode"] + 1,
                                reason="observed_foreground_in_front")
                    self.debts[aid] = debt
                debt["blocked_source_ids"] = sorted(set(debt["blocked_source_ids"]) | {source})
                debt["last_blocked_time_s"] = max(time, debt["last_blocked_time_s"])
                debt["recovery_source_ids"] = []
                debt["eligible"] = bool(obs.get("alternative_unblocked", False))
                if debt["eligible"] and debt["status"] == "deferred":
                    debt["attempts"], debt["effort_s"], debt["cooldown_until_s"] = 0, 0., charged
                    self._region_effort[debt["region_id"]] = 0.
                    debt["episode"] += 1
                    debt["visibility_source_ids"] = sorted(set(debt["visibility_source_ids"]) | {source})
                if debt["attempts"] < 3 and self._region_effort.get(debt["region_id"], 0.) < 20:
                    debt["status"] = "open" if debt["eligible"] else "blocked"
            elif debt is not None and debt["status"] != "closed" and time > debt["last_blocked_time_s"]:
                q = _finite(obs.get("q"))
                recovered = (obs.get("background_visible", False) and obs.get("background_match", False)
                             and obs.get("observed", False) and q is not None and .7 <= q <= 1)
                visibility = recovered or (obs.get("alternative_unblocked", False)
                                           and obs.get("background_match", False))
                if visibility:
                    debt["visibility_source_ids"] = sorted(set(debt["visibility_source_ids"]) | {source})
                    debt["eligible"] = True
                    if debt["status"] == "deferred":
                        debt["attempts"], debt["effort_s"], debt["cooldown_until_s"] = 0, 0., charged
                        self._region_effort[debt["region_id"]] = 0.
                        debt["episode"] += 1
                    debt["status"], debt["reason"] = "open", "new_causal_visibility_evidence"
                if recovered:
                    debt["recovery_source_ids"] = sorted(set(debt["recovery_source_ids"]) | {source})
                    debt["last_visible_time_s"] = time
                    if len(debt["recovery_source_ids"]) >= 2:
                        debt["status"], debt["eligible"], debt["reason"] = "closed", False, "two_distinct_reliable_background_sources"
                        anchor["last_visible_time_s"] = time
        for attempt in attempts:
            aid, action = str(attempt.get("anchor_id", "")), str(attempt.get("action_id", ""))
            debt = self.debts.get(aid)
            duration = _finite(attempt.get("charged_duration_s"))
            if (debt is None or debt["status"] == "closed" or not action or action in self._seen_attempts
                or not attempt.get("completed", False) or duration is None):
                continue
            self._seen_attempts.add(action)
            debt["attempts"] += 1
            debt["total_attempts"] += 1
            debt["effort_s"] += duration
            region = debt["region_id"]
            self._region_effort[region] = self._region_effort.get(region, 0.) + duration
            if not attempt.get("success", False):
                debt["cooldown_until_s"] = charged + 10.
                debt["reason"] = "failed_attempt_cooldown"
            # A reported success without two background observations is still debt.
            if debt["attempts"] >= 3 or self._region_effort[region] >= 20.:
                debt["status"], debt["eligible"] = "deferred", False
                debt["reason"] = "attempt_cap" if debt["attempts"] >= 3 else "region_effort_cap"
        return self.snapshot(charged)

    def snapshot(self, charged_time_s=None, frozen=False):
        charged = self._last_charged if charged_time_s is None else charged_time_s
        result = []
        for aid, debt in sorted(self.debts.items()):
            anchor = self.anchors[aid]
            result.append(dict(debt, anchor_source_id=anchor["identity"][0], pixel_xy=list(anchor["identity"][1]),
                               eligible=bool(not frozen and debt["eligible"] and debt["status"] == "open"
                                             and charged >= debt["cooldown_until_s"]
                                             and self._region_effort.get(debt["region_id"], 0.) < 20.)))
        return dict(debts=result, frozen=frozen, region_effort_s=dict(sorted(self._region_effort.items())))


class RoomPriorityScheduler:
    """Static current place, then eligible visited debt, then discovery.

    ``update(event, candidates)`` accepts native evaluated heading/route rows:
    row_id, position_id, heading_id, region_id, priority_class, eligible, feasible,
    gain (normalized relevant class), full_execution_s. Debt rows additionally
    require visited and anchor_id, validated against this scheduler's ledger.

    Event keys: current_region_id, revision_id, source_ids, source_time_s,
    charged_time_s, finite, metric_qualified, stable_identity, gauge_valid,
    geometry_valid; reliable_anchor_ids/reliable_cells, frontier_positive,
    unknown_boundary; completed_local_actions=[{action_id,region_id,completed,
    new_source_ids}]. Each completion must be joined to later genuinely accepted
    source IDs by the caller. Anchor/debt inputs use OcclusionLedger's contracts.
    Nonpresent evidence cannot supply completion credit. Region topology is a
    diagnostic and remains explicitly unresolved when the tracker says unknown.
    """
    def __init__(self):
        self.regions = {}
        self.current_region_id = None
        self.ledger = OcclusionLedger()
        self._seen_sources = set()
        self._seen_revisions = set()
        self._last_source_time = None
        self._last_charged_time = None

    def _enter(self, region, event, charged, sources):
        state = dict(region_id=region, status="active", reason="entered_region", visited=True,
                     entry_cohort=sorted(_ids(event.get("reliable_anchor_ids", []))),
                     retained_anchor_ids=sorted(_ids(event.get("reliable_anchor_ids", []))),
                     reliable_cells=sorted(_ids(event.get("reliable_cells", []))),
                     completed_actions=[], action_sources={}, checks=[],
                     last_progress_charged_s=charged, deferred_sources=[],
                     last_gain=None, entry_sources=sorted(sources), completion_invalidated=False)
        self.regions[region] = state
        return state

    def _valid_rows(self, candidates):
        valid, rejected = [], []
        for raw in candidates:
            row = dict(raw)
            gain, duration = _finite(row.get("gain")), _finite(row.get("full_execution_s"))
            kind = _class(row, self.current_region_id)
            reason = None
            if not row.get("row_id") or kind is None:
                reason = "invalid_candidate_identity_or_class"
            elif not row.get("eligible", False):
                reason = "ineligible"
            elif not row.get("feasible", False):
                reason = "unreachable"
            elif gain is None or duration is None:
                reason = "nonfinite_gain_or_execution"
            if reason:
                rejected.append(dict(row_id=str(row.get("row_id", "")), reason=reason))
                continue
            row.update(gain=gain, full_execution_s=duration, score=gain / (1. + duration))
            valid.append(_json_safe(row))
        return valid, rejected

    def update(self, event, candidates):
        source_time, charged = _finite(event.get("source_time_s")), _finite(event.get("charged_time_s"))
        valid = (source_time is not None and charged is not None and event.get("finite", False)
                 and event.get("metric_qualified", False) and event.get("gauge_valid", False)
                 and event.get("geometry_valid", False)
                 and event.get("revision_id") is not None and bool(_ids(event.get("source_ids", [])))
                 and (self._last_source_time is None or source_time >= self._last_source_time)
                 and (self._last_charged_time is None or charged >= self._last_charged_time))
        if not valid or not event.get("current_region_id"):
            for state in self.regions.values():
                state["checks"] = []
                state["completion_invalidated"] = True
                if state["status"] == "static_saturated":
                    state["status"] = "active"
                state["reason"] = "invalid_state_frozen"
            self.ledger.update(charged_time_s=charged, valid=False)
            return dict(selected=None, selected_class=None, reason="invalid_state_frozen", frozen=True,
                        topology_unknown=bool(event.get("topology_unknown", True)),
                        regions=self.snapshot(), debt=self.ledger.snapshot(frozen=True), rejected=[])
        self._last_source_time, self._last_charged_time = source_time, charged
        region, revision = str(event["current_region_id"]), event.get("revision_id")
        sources = _ids(event.get("source_ids", []))
        fresh_sources = sources - self._seen_sources
        fresh = revision is not None and str(revision) not in self._seen_revisions and bool(fresh_sources)
        if fresh:
            self._seen_revisions.add(str(revision))
            self._seen_sources.update(sources)
        self.current_region_id = region
        identity_reset = event.get("identity_reset", False)
        if region not in self.regions or identity_reset:
            state = self._enter(region, event, charged, sources)
        else:
            state = self.regions[region]
        stable = bool(event.get("stable_identity", False))
        if not stable:
            state["checks"], state["completion_invalidated"] = [], True
            state["status"], state["reason"] = "active", "unstable_region_identity"
        debt = self.ledger.update(charged_time_s=charged, anchors=event.get("anchors", []),
                                  observations=event.get("debt_observations", []), attempts=event.get("debt_attempts", []))
        rows, rejected = self._valid_rows(candidates)
        local = [r for r in rows if r["priority_class"] in ("static", "frontier")]
        cohort = set(state["entry_cohort"])
        retained = _ids(event.get("reliable_anchor_ids", []))
        cells = _ids(event.get("reliable_cells", []))
        previous_retained, previous_cells = set(state["retained_anchor_ids"]), set(state["reliable_cells"])
        loss = bool((cohort | previous_retained) - retained) or bool(previous_cells - cells)
        frontier = bool(event.get("frontier_positive", True))
        unknown = bool(event.get("unknown_boundary", True))
        max_gain = max((r["gain"] for r in local), default=None)
        growth = len(cells - previous_cells) / max(len(previous_cells), 1)
        if loss:
            state["checks"], state["completion_invalidated"] = [], True
            if state["status"] == "static_saturated":
                state["status"], state["reason"] = "active", "accepted_coverage_lost"
        if fresh:
            state["entry_cohort"] = sorted(cohort | retained)  # Fixed denominator only grows.
            state["retained_anchor_ids"], state["reliable_cells"] = sorted(retained), sorted(cells)
            for action in event.get("completed_local_actions", []):
                aid = str(action.get("action_id", ""))
                joined = _ids(action.get("new_source_ids", [])) & fresh_sources
                if (aid and aid not in state["completed_actions"] and action.get("completed", False)
                    and str(action.get("region_id")) == region and joined):
                    # Repeated aliases of a single accepted source cannot supply
                    # four independent completed local acquisition actions.
                    used = set().union(*(_ids(v) for v in state["action_sources"].values())) if state["action_sources"] else set()
                    if joined - used:
                        state["completed_actions"].append(aid)
                        state["action_sources"][aid] = sorted(joined)
            progress = bool(not loss and (cells - previous_cells or retained - previous_retained))
            if progress:
                state["last_progress_charged_s"] = charged
            reopen = loss or frontier or (max_gain is not None and max_gain > .02)
            if state["status"] == "static_saturated" and reopen:
                state["status"], state["reason"], state["checks"] = "active", "new_frontier_gain_or_coverage_loss", []
            if state["status"] == "static_deferred" and fresh_sources - set(state["deferred_sources"]):
                state["status"], state["reason"] = "active", "new_causal_evidence_after_deferral"
                state["last_progress_charged_s"] = charged
                state["checks"] = []
            state["completion_invalidated"] = loss or not stable
            qualified_check = (stable and not loss and len(retained) >= 16
                               and len(state["completed_actions"]) >= 4 and len(fresh_sources) >= 2
                               and local and max_gain <= .01 and growth <= .01
                               and not frontier and not unknown)
            if qualified_check:
                checks = state["checks"]
                if not checks or source_time - checks[-1]["source_time_s"] >= 1.:
                    checks.append(dict(revision_id=str(revision), source_time_s=source_time,
                                       new_source_ids=sorted(fresh_sources), max_gain=max_gain,
                                       reliable_cells=sorted(cells), coverage_gain=growth))
                    # <=1% across the full three-check interval, not each step.
                    state["checks"] = checks[-3:]
                    if len(state["checks"]) == 3:
                        first = set(state["checks"][0]["reliable_cells"])
                        interval_growth = len(cells - first) / max(len(first), 1)
                        if interval_growth <= .01:
                            state["status"], state["reason"] = "static_saturated", "three_qualified_local_checks"
                        else:
                            state["checks"] = state["checks"][-1:]
            elif state["status"] != "static_saturated":
                state["checks"] = []
        if max_gain is None:
            state["reason"] = "unreachable" if any(r["reason"] == "unreachable" for r in rejected) else "candidate_missing"
        state["last_gain"] = max_gain
        if state["status"] == "active" and charged - state["last_progress_charged_s"] >= 30.:
            state["status"], state["reason"] = "static_deferred", "30_charged_seconds_without_qualified_progress"
            state["deferred_sources"] = sorted(self._seen_sources)
            state["checks"] = []
        debt_by_id = {d["anchor_id"]: d for d in debt["debts"]}
        queues = dict(static=[], debt=[], discovery=[])
        if state["status"] == "active":
            queues["static"] = [r for r in local if r["gain"] > 0.]
        queues["debt"] = [r for r in rows if r["priority_class"] == "debt"
                          and str(r.get("region_id")) in self.regions
                          and debt_by_id.get(str(r.get("anchor_id")), {}).get("eligible", False)
                          and debt_by_id.get(str(r.get("anchor_id")), {}).get("region_id") == r.get("region_id")
                          and r["gain"] > 0.]
        queues["discovery"] = [r for r in rows if r["priority_class"] == "discovery" and r["gain"] > 0.]
        # Missing local coverage never asserts saturation. Lower work may proceed
        # only with explicit no-eligible-work/deferred queue receipts.
        selected, selected_class = None, None
        for kind in ("static", "debt", "discovery"):
            if queues[kind]:
                selected = sorted(queues[kind], key=lambda r: (-r["score"], _row_key(r)))[0]
                selected_class = kind
                break
        return dict(selected=selected, selected_class=selected_class,
                    reason="priority_selected" if selected else state["reason"], frozen=False,
                    current_region_id=region, topology_unknown=bool(event.get("topology_unknown", True)),
                    fresh_revision=fresh, new_source_ids=sorted(fresh_sources),
                    queue_counts={k: len(v) for k, v in queues.items()},
                    current_static_status=state["status"], current_static_reason=state["reason"],
                    regions=self.snapshot(), debt=debt, rejected=rejected)

    def snapshot(self):
        # Deep independent JSON copy prevents caller mutation of ledger state.
        import json
        return json.loads(json.dumps([s for _, s in sorted(self.regions.items())], allow_nan=False))
