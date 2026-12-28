"""Exact immutable native coordinate reuse; no observed graph/mask is cached."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
import threading
from types import MappingProxyType
from weakref import WeakKeyDictionary

import numpy as np

import raum.planning.navigation as NAV
import raum.planning.regions as REGIONS

_TABLE_SEALS=WeakKeyDictionary()
_TABLE_FIELDS=('header','keys','native_keys','lookup','identities','dimensions','strides','content_sha256')
_HEADER_FIELDS=('keys','lookup','keys_numeric','centers','origin','size')
_ADJACENCY_SEALS=WeakKeyDictionary()


@dataclass(frozen=True,eq=False)
class _PreparedAdjacencyProof:
    graph: object
    mapping: object
    table: object
    rows: tuple
    owner_thread: int
    catalog: object = None


def consume_prepared_adjacency(proof,mapping,header,check=None,*,keys=None,lookup=None,free=None):
    """One-call exact identity proof, or None for the original parser fallback.

    Edge tuples are retained by the seal/proof. IDs therefore cannot be reused
    to hide replacement. No tuple value equality qualifies current graph state.
    """
    if type(proof) is not _PreparedAdjacencyProof:return None
    seal=_ADJACENCY_SEALS.pop(proof,None)
    if seal is None:return None
    if (proof.owner_thread!=threading.get_ident()
            or not all(getattr(proof,name) is value for name,value in zip(
                ('graph','mapping','table','rows','owner_thread','catalog'),seal))
            or not matches_header(proof.table,header) or mapping is not proof.mapping
            or keys is not proof.table.keys or lookup is not proof.table.lookup
            or proof.graph.dense_graph is not mapping
            or type(mapping) is not defaultdict or mapping.default_factory is not list
            or len(mapping)!=len(proof.rows)):
        return None
    catalog=proof.catalog
    if catalog is not None and (type(catalog) is not REGIONS._CatalogAdjacency
            or not all(getattr(catalog,name) is value for name,value in zip(
                ('nodes','neighbors','symmetric'),seal[-1]))):
        return None
    result={} if catalog is None else None
    for index,((key,row),record) in enumerate(zip(mapping.items(),proof.rows)):
        if check is not None and index%256==0:check('room_catalog_adjacency_proof_rows')
        original_key,original_row,edges,edge_ids,canonical_key,neighbors=record
        if (key is not original_key or row is not original_row or len(row)!=len(edges)
                or tuple(map(id,row))!=edge_ids):
            return None
        if result is not None:result[canonical_key]=neighbors
    if check is not None:check('room_catalog_adjacency_proof_complete')
    if catalog is not None:
        return catalog if free is not None and free==catalog.nodes else None
    return MappingProxyType(result)


@dataclass(frozen=True,eq=False)
class GraphKeyTable:
    header: object
    keys: tuple
    native_keys: tuple
    lookup: object
    identities: object
    dimensions: tuple
    strides: tuple
    content_sha256: str


def _trusted(table):
    """Only a successfully minted immutable table proves coordinate membership."""
    if type(table) is not GraphKeyTable:return False
    seal=_TABLE_SEALS.get(table)
    if seal is None:return False
    own,header=seal
    return (all(getattr(table,name) is value for name,value in zip(_TABLE_FIELDS,own))
        and all(table.header.get(name) is value for name,value in zip(_HEADER_FIELDS,header)))


def _immutable(array):
    if type(array) is not np.ndarray or array.flags.writeable:return False
    owner=array
    while isinstance(owner,np.ndarray) and owner.base is not None:owner=owner.base
    return type(owner) is bytes


def prepare_graph_key_table(header):
    """Validate geometry only; unsupported headers return None without caching."""
    if type(header) is not MappingProxyType:return None
    names=('keys_numeric','centers','origin','size')
    if not all(name in header and _immutable(header[name]) for name in names):return None
    keys=header.get('keys');lookup=header.get('lookup');numeric=header['keys_numeric']
    if not isinstance(keys,REGIONS._UniqueValidatedKeys) or type(lookup) is not MappingProxyType:return None
    if numeric.dtype!=np.int64 or numeric.shape!=(len(keys),3) or not len(keys):return None
    if np.any(numeric<0):return None
    dim=tuple(int(x)+1 for x in numeric.max(axis=0))
    count=math.prod(dim)
    if any(x>np.iinfo(np.int32).max for x in dim) or count!=len(keys) or count>np.iinfo(np.intp).max:return None
    strides=(dim[1]*dim[2],dim[2],1)
    linear=numeric[:,0]*strides[0]+numeric[:,1]*strides[1]+numeric[:,2]
    if not np.array_equal(linear,np.arange(len(keys),dtype=np.int64)):return None
    if len(lookup)!=len(keys) or not np.array_equal(np.asarray(keys,dtype=np.int64),numeric):return None
    if any(type(k) is not tuple or len(k)!=3 or any(type(x) is not int for x in k)
            or lookup.get(k)!=i for i,k in enumerate(keys)):return None
    centers,origin,size=(header[k] for k in ('centers','origin','size'))
    if centers.shape!=(len(keys),3) or origin.shape!=(3,) or size.shape!=(3,):return None
    if not all(np.isfinite(x).all() for x in (centers,origin,size)) or np.any(size<=0):return None
    if not np.allclose(centers,origin+(numeric+.5)*size,atol=1e-5):return None
    native=tuple(tuple(row) for row in numeric)
    identities=MappingProxyType({id(key):i for i,key in enumerate(native)})
    digest=hashlib.sha256()
    for name in names:
        a=header[name];digest.update(str((name,a.dtype.str,a.shape)).encode());digest.update(a.tobytes())
    table=GraphKeyTable(header,keys,native,lookup,identities,dim,strides,digest.hexdigest())
    _TABLE_SEALS[table]=(tuple(getattr(table,name) for name in _TABLE_FIELDS),
        tuple(header[name] for name in _HEADER_FIELDS))
    return table


def matches_header(table,header):
    """Only the same current authenticated immutable header can reuse its table."""
    return _trusted(table) and table.header is header


def _reused_rows(previous,mask,eligible,degrees,neighbor_linear,center_linear,keys,native_weights,check):
    """The exact first-discovery graph, reusing edge rows of an earlier build of the same table.

    previous=(margin mask, {native key: row tuple}) of that build. A row depends only on the
    margin mask in its 3x3x3 neighbourhood, so a center whose neighbourhood is unchanged keeps
    its row (same edge tuples, values and order); others are rebuilt. Dict order follows the
    original loop: center, then each new target, in center and direction order. None (full
    rebuild) for an unusable previous build.
    """
    from scipy.ndimage import binary_dilation
    old_mask,old_rows=previous
    if (type(old_mask) is not np.ndarray or old_mask.dtype!=np.bool_ or old_mask.shape!=mask.shape
            or type(old_rows) is not MappingProxyType):return None
    stable=~binary_dilation(mask^old_mask,structure=np.ones((3,3,3),dtype=bool)).reshape(-1)[center_linear]
    flat=np.flatnonzero(eligible.reshape(-1))
    targets=neighbor_linear.reshape(-1)[flat];directions=flat%26
    ends=np.cumsum(degrees);active=np.flatnonzero(degrees)
    rows={};linear_of=center_linear.tolist()
    for index,i in enumerate(active.tolist()):
        if check is not None and index%4096==0:check('room_native_initial_graph_rows')
        linear=linear_of[i];count=int(degrees[i])
        row=old_rows.get(keys[linear]) if stable[i] else None
        if row is not None and len(row)==count:
            rows[linear]=list(row)
            continue
        start=int(ends[i])-count
        rows[linear]=list(zip(map(keys.__getitem__,targets[start:start+count]),
                              map(native_weights.__getitem__,directions[start:start+count])))
    sequence=np.empty(len(active)+len(targets),dtype=np.int64)
    heads=np.arange(len(active))+np.concatenate(([0],ends[active][:-1]))
    is_head=np.zeros(len(sequence),dtype=bool);is_head[heads]=True
    sequence[heads]=center_linear[active];sequence[~is_head]=targets
    _,first=np.unique(sequence,return_index=True)
    candidate=defaultdict(list)
    for linear in sequence[np.sort(first)].tolist():
        row=rows.get(linear)
        if row is None:return None  # every target is an active center of the symmetric mask graph
        candidate[keys[linear]]=row
    return candidate


def initial_native_edges_prepared(graph,centers,mask,table,check=None,*,adjacency_capture=None,observed_margin_mask=None,
                                  previous=None):
    """True only after full atomic commit; False leaves unsupported state untouched.

    previous: optional (margin mask, row mapping) of an earlier build with this table; unchanged
    rows are reused (_reused_rows) with an identical result. Ignored with adjacency_capture.
    """
    if check is not None:check('room_native_initial_graph_entry')
    if not _trusted(table) or not NAV._published(graph):return False
    if (graph.previous_traversable_mask is not None or type(graph.dense_graph) is not defaultdict
            or graph.dense_graph.default_factory is not list or graph.dense_graph):return False
    if type(mask) is not np.ndarray or mask.dtype!=np.bool_ or mask.shape!=table.dimensions:return False
    if not np.array_equal(graph.dim,table.dimensions) or not np.array_equal(graph.indices,table.header['keys_numeric']):return False
    centers=np.asarray(centers)
    if centers.dtype!=np.int64 or centers.ndim!=2 or centers.shape[1]!=3:return False
    # Actual source mask and exact original center order are always revalidated.
    if not np.array_equal(centers,np.argwhere(mask)):return False
    if observed_margin_mask is not None:
        if (type(observed_margin_mask) is not np.ndarray or observed_margin_mask.dtype!=np.bool_
                or observed_margin_mask.shape!=(len(table.keys),)
                or np.any(observed_margin_mask & ~mask.reshape(-1))):return False
        observed_margin_mask=np.frombuffer(observed_margin_mask.tobytes(),dtype=np.bool_)
    directions=np.asarray(graph.directions);weights=np.asarray(graph.direction_distances)
    offsets=np.array([[x,y,z] for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1)],dtype=np.int64)
    offsets=offsets[np.any(offsets!=0,axis=1)]
    if directions.dtype!=np.int64 or not np.array_equal(directions,offsets):return False
    if weights.dtype!=np.float64 or weights.shape!=(26,) or not np.isfinite(weights).all() or np.any(weights<=0):return False
    if not np.array_equal(weights,np.linalg.norm(directions*table.header['size'],axis=1)):return False
    neighbor=centers[:,None,:]+directions[None,:,:]
    inside=np.all(neighbor>=0,axis=2)&np.all(neighbor<graph.dim,axis=2)
    safe=np.clip(neighbor,0,np.asarray(graph.dim)-1)
    eligible=inside&mask[safe[:,:,0],safe[:,:,1],safe[:,:,2]]
    neighbor_linear=neighbor[:,:,0]*table.strides[0]+neighbor[:,:,1]*table.strides[1]+neighbor[:,:,2]
    center_linear=centers[:,0]*table.strides[0]+centers[:,1]*table.strides[1]+centers[:,2]
    keys=table.native_keys;candidate=defaultdict(list)
    captured={} if adjacency_capture is not None else None
    observed_adjacency={} if captured is not None and observed_margin_mask is not None else None
    # Reuse immutable native np.float64 scalars rather than materializing one
    # scalar for every edge. The numerical values/types and order stay exact.
    native_weights=tuple(weights)
    if check is not None:check('room_native_initial_graph_batch_prepare')
    degrees=np.count_nonzero(eligible,axis=1)
    if check is not None:check('room_native_initial_graph_batch_ready')
    if previous is not None and captured is None:
        candidate=_reused_rows(previous,mask,eligible,degrees,neighbor_linear,center_linear,keys,native_weights,check)
        if candidate is not None:
            if check is not None:check('room_native_initial_graph_commit')
            graph.dense_graph=candidate
            return True
        candidate=defaultdict(list)
    # At most the original 256 input rows (6,656 edges) are materialized before
    # the next cancellation check. No all-graph Python edge list is allocated.
    for first in range(0,len(center_linear),256):
        if check is not None:check('room_native_initial_graph_rows')
        stop=min(first+256,len(center_linear))
        chosen=np.flatnonzero(eligible[first:stop].reshape(-1))
        targets=neighbor_linear[first:stop].reshape(-1)[chosen]
        edges=list(zip(map(keys.__getitem__,targets),
                       map(native_weights.__getitem__,chosen%26)))
        cursor=0
        for i in range(first,stop):
            count=int(degrees[i])
            if not count:continue
            row=edges[cursor:cursor+count]
            if captured is not None:
                destinations=targets[cursor:cursor+count]
                neighbors=None
                if observed_adjacency is None:
                    neighbors=tuple(map(table.keys.__getitem__,destinations))
                elif observed_margin_mask[center_linear[i]]:
                    observed_adjacency[table.keys[center_linear[i]]]=frozenset(
                        map(table.keys.__getitem__,destinations[observed_margin_mask[destinations]]))
            cursor+=count
            key=keys[center_linear[i]]
            candidate[key]=row
            if captured is not None:
                captured[key]=(key,row,tuple(row),tuple(map(id,row)),table.keys[center_linear[i]],neighbors)
            # Preserve first-discovery insertion without per-edge temporary [].
            for target,_ in row:
                if target not in candidate:candidate[target]=[]
    proof=None
    if captured is not None:
        ordered=[]
        for index,key in enumerate(candidate):
            if check is not None and index%256==0:check('room_native_adjacency_capture_rows')
            ordered.append(captured[key])
        catalog=None
        if observed_adjacency is not None:
            nodes={key for key in observed_adjacency}
            # Complete guarded 26-neighbor construction is undirected. Its
            # induced observed subgraph remains symmetric; no second edge walk.
            catalog=REGIONS._CatalogAdjacency(nodes,{key:observed_adjacency[key] for key in nodes},True)
        proof=_PreparedAdjacencyProof(graph,candidate,table,tuple(ordered),threading.get_ident(),catalog)
        catalog_seal=None if catalog is None else (catalog.nodes,catalog.neighbors,catalog.symmetric)
        _ADJACENCY_SEALS[proof]=(graph,candidate,table,proof.rows,proof.owner_thread,catalog,catalog_seal)
    if check is not None:check('room_native_initial_graph_commit')
    # Capture errors/cancellation leave the actual native graph pointer intact.
    if proof is not None:adjacency_capture(proof)
    graph.dense_graph=candidate
    return True


def prepared_key_neighbors(graph,key,valid_lookup,canonical_keys,table,fallback,check=None):
    """Current edge validation; same header identity permits exact coordinate reuse."""
    if (not _trusted(table) or valid_lookup is not table.lookup
            or canonical_keys is not table.keys):return fallback(graph,key,valid_lookup)
    edges=graph[key]
    if type(edges) not in (list,tuple):return fallback(graph,key,valid_lookup)
    result=[]
    for i,edge in enumerate(edges):
        if check is not None and i%256==0:check('room_native_prepared_neighbor_rows')
        if type(edge) is not tuple or len(edge)!=2 or type(edge[0]) is not tuple or type(edge[1]) is not np.float64:
            return fallback(graph,key,valid_lookup)
        target,weight=edge;index=table.identities.get(id(target))
        if index is None or table.native_keys[index] is not target:return fallback(graph,key,valid_lookup)
        current_index=valid_lookup.get(target)
        if type(current_index) is not int or current_index!=index:return fallback(graph,key,valid_lookup)
        # Identity proves this coordinate belongs to the CURRENT immutable
        # issued table; current lookup membership is checked separately above.
        # Neither proves that the current graph edge or weight is valid.
        if not math.isfinite(weight) or weight<=0:raise ValueError('invalid native ownership edge weight')
        if target not in graph or target==key:raise ValueError('invalid native ownership graph endpoint')
        result.append(table.keys[index])
    # Caller still checks whole current graph symmetry and observed/prior masks.
    return sorted(set(result))
