"""Bounded exact in-process pins; caller serializes all operations with its lock.

This registry conveys operands only, never readiness or action authority. The
caller authenticates its admitted publication and original source/deadlines.
Misses use the unchanged independent disk load. No disk access, native calls,
logging, tensor transfer or source substitution occurs here.
"""
from collections import OrderedDict
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
from types import MappingProxyType
import weakref

import numpy as np

from raum.ports.realtime_protocol import StatePublication
import raum.perception.joint_state as state


def _frozen(value):
    if isinstance(value, Mapping):
        if type(value) is not MappingProxyType:
            raise ValueError('snapshot metadata has mutable mapping alias')
        return {key:_frozen(item) for key,item in value.items()}
    if isinstance(value, tuple):
        return [_frozen(item) for item in value]
    if type(value) not in (str, int, float, bool, type(None)):
        raise ValueError('snapshot metadata has mutable or unsupported alias')
    if type(value) is float and not math.isfinite(value):
        raise ValueError('nonfinite snapshot metadata')
    return value


def _path(value):
    if type(value) is not str or not Path(value).is_absolute():
        raise ValueError('absolute snapshot manifest path required')
    # Lexical normalization only: never follow a now-writable symlink or stat it.
    return os.path.normpath(value)


def _publication(publication):
    parsed=StatePublication.from_dict(publication)
    payload=parsed.to_dict()
    del payload['ready_for_planning']
    canonical=json.dumps(payload,sort_keys=True,separators=(',', ':'),allow_nan=False)
    return parsed, canonical


_metadata_bytes={}  # id(snapshot) -> (weak reference, canonical metadata byte length); snapshots are immutable


def _metadata_length(snapshot):
    entry=_metadata_bytes.get(id(snapshot))
    if entry is not None and entry[0]() is snapshot:
        return entry[1]
    length=len(json.dumps(_frozen(snapshot.metadata),sort_keys=True,separators=(',', ':'),allow_nan=False).encode())
    key=id(snapshot)
    def expired(reference):
        if _metadata_bytes.get(key,(None,))[0] is reference:
            del _metadata_bytes[key]
    try:
        _metadata_bytes[key]=(weakref.ref(snapshot,expired),length)
    except TypeError:
        pass  # a snapshot type without weak references is simply measured again next time
    return length


def _bytes(snapshot):
    metadata_length=_metadata_length(snapshot)
    _frozen(snapshot.diagnostics)
    if type(snapshot.arrays) is not MappingProxyType or type(snapshot._path_arrays) is not MappingProxyType:
        raise ValueError('snapshot component inventory has mutable alias')
    buffers={};array_ids=set()
    inventories = list(snapshot.arrays.values())
    deferred = 0
    surface = snapshot.gaussian_surface
    if isinstance(surface, state.LazyGaussianSurface) and surface.materialized() is None:
        deferred = surface.declared_bytes  # uncompressed file size bounds the decoded arrays
    elif surface is not None:
        inventories.append(surface.materialized() if isinstance(surface, state.LazyGaussianSurface) else surface)
    for inventory in inventories:
        if type(inventory) is not MappingProxyType:
            raise ValueError('snapshot source inventory has mutable alias')
        for array in inventory.values():
            if type(array) is not np.ndarray or array.flags.writeable or array.dtype.hasobject:
                raise ValueError('snapshot component is mutable or unsupported')
            backing=array
            while isinstance(backing,np.ndarray):
                backing=backing.base
            if type(backing) is not bytes:
                raise ValueError('snapshot component lacks immutable bytes backing')
            buffers[id(backing)]=len(backing)
            array_ids.add(id(array))
    for path,array in snapshot._path_arrays.items():
        if type(path) is not str or id(array) not in array_ids:
            raise ValueError('snapshot path inventory does not reference its immutable arrays')
    # Logical published metadata + distinct immutable backing payload, not RSS.
    return metadata_length+sum(buffers.values())+deferred


class SnapshotHandoff:
    """No internal lock: bind/lookup/discard/clear/stats need the caller condition.

    Cached revisions are capped. Evicted pins still held by a caller/producer are
    weakly observed and charged against the same byte budget until they die.
    Lookup returns a strong reference; the caller owns its single in-flight plan.
    Diagnostics report those external refs separately from cached revisions.
    """
    def __init__(self,episode_id,max_revisions=4,max_bytes=32*1024*1024):
        if type(episode_id) is not str or not episode_id:
            raise ValueError('nonempty handoff episode required')
        if type(max_revisions) is not int or max_revisions<1 or type(max_bytes) is not int or max_bytes<1:
            raise ValueError('positive integer handoff limits required')
        self.episode_id=episode_id;self.max_revisions=max_revisions;self.max_bytes=max_bytes
        self._pins=OrderedDict();self._retired={}
        self._latest_revision=0;self._latest_identity=None
        self._counts=dict(binds=0,hits=0,misses=0,evictions=0,discards=0,overflow=0,rejected=0)

    def _prune(self):
        self._retired={key:item for key,item in self._retired.items() if item[0]() is not None}

    def _live_bytes(self):
        self._prune()
        return sum(item[2] for item in self._pins.values())+sum(item[1] for item in self._retired.values())

    def _retire(self,item):
        _,snapshot,size=item
        self._retired[id(snapshot)]=(weakref.ref(snapshot),size)

    def bind(self,publication,snapshot):
        """Return True for exact retained pin, False for bounded overflow.

        Only the successful store-minted *object* is eligible. Schema or identity
        errors raise; no partial pin is committed. Wrappers are not supported.
        """
        try:
            pub,identity=_publication(publication)
            attest=getattr(state,'is_validated_snapshot',None)
            if type(snapshot) is not state.JointSnapshot or attest is None or not attest(snapshot):
                raise ValueError('snapshot is not an authenticated store-minted pin')
            if snapshot.episode_id!=self.episode_id:
                raise ValueError('snapshot episode differs from handoff')
            schema=snapshot.metadata['schema']
            policy=snapshot.metadata.get('depth_validity_policy',state.STRICT_POLICY)
            expected_policies={state.SCHEMA:(state.STRICT_POLICY,),state.SCHEMA_V2:state.UNKNOWN_POLICIES}.get(schema, ())
            if policy not in expected_policies or pub.payload_format!=schema:
                raise ValueError('snapshot schema/validity differs from publication')
            ref=pub.state_ref
            anchor_time=snapshot.metadata['current_pose_time_s']
            if anchor_time is None:anchor_time=snapshot.metadata['input_watermark_s']
            if (ref.revision!=snapshot.revision or pub.payload_sha256!=snapshot.manifest_sha256
                    or _path(ref.payload_ref)!=_path(snapshot.manifest_path)
                    or ref.completed_monotonic_s!=snapshot.metadata['completed_monotonic_s']
                    or ref.source_watermark_s!=snapshot.metadata['input_watermark_s']
                    or pub.planning_anchor.measurement_time_s!=anchor_time):
                raise ValueError('publication does not match exact snapshot source/identity')
            revision=ref.revision
            size=_bytes(snapshot)
            if revision in self._pins:
                if self._pins[revision][0]!=identity:
                    raise ValueError('same revision has different publication identity')
                if self._pins[revision][1].geometry_signature!=snapshot.geometry_signature:
                    raise ValueError('same revision has different geometry identity')
                self._counts['binds']+=1
                return True
            if revision<self._latest_revision:
                raise ValueError('older evicted revision cannot be rebound')
            if revision==self._latest_revision and identity!=self._latest_identity:
                raise ValueError('same revision has different publication identity')
        except (ValueError,KeyError,TypeError) as error:
            self._counts['rejected']+=1
            raise ValueError(str(error)) from error
        # A returning same pin moves from externally-held to cache-held without
        # charging it twice. No discounted sharing between distinct snapshots.
        self._prune()
        already_retired=id(snapshot) in self._retired and self._retired[id(snapshot)][0]() is snapshot
        extra=0 if already_retired else size
        if size>self.max_bytes:
            self._counts['overflow']+=1
            return False
        while self._pins and (len(self._pins)>=self.max_revisions or self._live_bytes()+extra>self.max_bytes):
            _,victim=self._pins.popitem(last=False)
            self._retire(victim);self._counts['evictions']+=1
            del victim
        if self._live_bytes()+extra>self.max_bytes:
            self._counts['overflow']+=1
            return False
        self._retired.pop(id(snapshot),None)
        self._pins[revision]=(identity,snapshot,size)
        self._latest_revision=revision;self._latest_identity=identity
        self._counts['binds']+=1
        return True

    def lookup(self,publication):
        """Return exact pin or None. This never conveys readiness/authority."""
        pub,identity=_publication(publication)
        if pub.payload_format not in (state.SCHEMA,state.SCHEMA_V2):
            if pub.payload_format!='raum_stationary_hold_v1':
                self._counts['rejected']+=1
                raise ValueError('unsupported handoff publication schema')
            self._counts['misses']+=1
            return None  # Motion-wrapper association uses original disk control.
        item=self._pins.get(pub.state_ref.revision)
        if item is None:
            self._counts['misses']+=1
            return None
        if identity!=item[0]:
            self._counts['rejected']+=1
            raise ValueError('lookup changed exact publication identity')
        self._counts['hits']+=1
        return item[1]

    def discard(self,publication):
        pub,identity=_publication(publication)
        item=self._pins.get(pub.state_ref.revision)
        if item is None:return False
        if item[0]!=identity:raise ValueError('discard changed exact publication identity')
        del self._pins[pub.state_ref.revision]
        self._retire(item);self._counts['discards']+=1
        return True

    def clear(self):
        for item in self._pins.values():self._retire(item)
        self._pins.clear()
        # Episode/revision high-water mark remains: clear cannot hide a conflict.
        self._prune()

    def stats(self):
        self._prune()
        retained=sum(item[2] for item in self._pins.values())
        external=sum(item[1] for item in self._retired.values())
        return dict(self._counts,episode_id=self.episode_id,max_revisions=self.max_revisions,
            max_bytes=self.max_bytes,retained_revisions=len(self._pins),retained_bytes=retained,
            evicted_or_discarded_pins_still_live=len(self._retired),externally_held_bytes=external,
            live_pin_bytes=retained+external,highest_bound_revision=self._latest_revision,
            byte_semantics='canonical metadata + unique immutable backing bytes per pin; conservative across pins, not RSS',
            readiness_or_authority_granted=False)
