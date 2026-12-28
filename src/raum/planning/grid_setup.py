"""Exact declared grid preparation and catalog-local native neighbor parsing.

CPU only. No source, scene, mask, graph, camera or debt is prepared in setup.
Generic/mixed edge representations use the supplied original parser unchanged.
"""
import numpy as np


def declared_grid_header(volume,resolution):
    """Original native float32 ceil/size/center/floor sequence and ij order."""
    bounds=np.asarray(volume);step=np.asarray(resolution)
    if bounds.shape!=(2,3) or step.shape not in ((),(3,)) or bounds.dtype.kind not in 'iuf' or step.dtype.kind not in 'iuf':
        raise ValueError('declared native grid requires numeric 2x3 volume and scalar/3 resolution')
    bounds=np.array(bounds,dtype=np.float32,copy=True);step=np.array(step,dtype=np.float32,copy=True)
    extents=bounds[1]-bounds[0]
    if not np.isfinite(bounds).all() or not np.isfinite(step).all() or np.any(extents<=0) or np.any(step<=0):
        raise ValueError('declared native grid calibration must be finite positive')
    dims=np.ceil(extents/step)
    if not np.isfinite(dims).all() or np.any(dims<1) or np.any(dims>np.iinfo(np.int32).max):
        raise ValueError('declared native grid dimension overflow')
    dim=dims.astype(np.int32)
    # Torch's int32 dimension tensor is promoted to float32 for this divide;
    # NumPy must receive the same explicit float32 operand (not float64 divide).
    size=extents/dim.astype(np.float32)
    grid=np.indices(tuple(int(x) for x in dim),dtype=np.int64).reshape(3,-1).T
    centers=bounds[0]+(grid.astype(np.float32)+np.float32(.5))*size
    # Do not use grid indices directly: reproduce the native floor expression.
    keys=np.floor((centers-bounds[0])/size).astype(np.int32)
    return dict(keys=keys,centers=centers,origin=bounds[0].copy(),size=size)


def prime_declared_grid(cache,volume,resolution):
    """Prime only the original exact-content validator's owned geometry header."""
    data=declared_grid_header(volume,resolution)
    header,hit,digest=cache.geometry(data)
    return dict(schema='declared_native_grid_preparation_v1',prepared=True,
        content_sha256=digest,existing_header_hit=hit,cell_count=len(header['keys']),
        grid_inputs_only=['keys','centers','origin','size'],
        scientific_masks_graph_source_or_camera_prepared=False,
        actual_native_content_check_still_required=True)


def _integer(value):
    kind=type(value)
    return kind in (np.int32,np.int64) or kind is int and value.bit_length()<=63


def _weight(value):
    return (type(value) in (int,float) or isinstance(value,np.integer)
        or isinstance(value,np.floating) and value.dtype.itemsize<=8)


def canonical_native_neighbors(graph,key,valid_lookup,canonical_keys,fallback):
    """Exact native weighted rows only; a mixed row uses original whole-key path.

    All endpoints/weights are checked before observed-free intersection by the
    caller. No adjacency or current graph state is cached here.
    """
    edges=graph[key]
    finite=getattr(fallback,'__globals__',{}).get('_finite')
    if not callable(finite) or type(edges) not in (list,tuple):
        return fallback(graph,key,valid_lookup)
    representation=None
    for edge in edges:
        if type(edge) is not tuple or len(edge)!=2 or type(edge[0]) is not tuple or len(edge[0])!=3:
            return fallback(graph,key,valid_lookup)
        target,weight=edge
        # Actual native argwhere endpoints and norm weights need only class
        # checks: int64 is intrinsically bounded; header membership below proves
        # its actual coordinate range. Avoid NumPy comparisons on every scalar.
        if (type(target[0]) is np.int64 and type(target[1]) is np.int64
                and type(target[2]) is np.int64 and type(weight) is np.float64):
            current=0
        else:
            if not all(_integer(x) for x in target) or not _weight(weight):
                return fallback(graph,key,valid_lookup)
            current=(tuple(type(x) for x in target),type(weight))
        if representation is not None and current!=representation:
            return fallback(graph,key,valid_lookup)
        representation=current
    result=[]
    for target,weight in edges:
        # Same scalar math/exception order as the held original parser.
        if not finite(weight) or weight<=0:
            raise ValueError('invalid native ownership edge weight')
        index=valid_lookup.get(target)
        if index is None or target not in graph or target==key:
            raise ValueError('invalid native ownership graph endpoint')
        result.append(canonical_keys[index])
    return sorted(set(result))
