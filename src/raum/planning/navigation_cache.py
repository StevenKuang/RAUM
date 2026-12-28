"""Sealed map-static navigation and exact native robot-allowance deltas.

Only this module mints bundles and single-use request proofs. Completed map
wrappers are never changed; the caller installs request.graph on its own clone.
"""
from dataclasses import dataclass, fields
from pathlib import Path
from types import CodeType, MappingProxyType
from weakref import WeakKeyDictionary
import hashlib
import inspect
import threading

import numpy as np

from . import navigation as NAV, graph_keys as KEYS, regions as REGIONS

_BUNDLES=WeakKeyDictionary()
_REQUESTS=WeakKeyDictionary()
_VOXEL=('voxel_lo','valid_mask','unexplored_mask','bbox','size','dim',
        'voxel_indices','voxel_centers','occ_thres','free_thres',
        'occ_structure_element','frontier_structure_element')
_GRAPH=('dim','indices','directions','direction_distances')
_METHODS=('update_graph','free_mask','occ_mask','frontier_mask','free_mask_w_margin',
          'voxel_states','inverse_log_odds','_dilate_mask')


def _array(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.asarray(value)


def _owned(value):
    return NAV._owned(_array(value))


def _check(check,name):
    if check is not None:check('navigation_cache_'+name)


def _seal(obj):
    return tuple(getattr(obj,f.name) for f in fields(obj))


def _intact(obj,registry):
    seal=registry.get(obj)
    return seal is not None and all(getattr(obj,f.name) is value for f,value in zip(fields(obj),seal))


def _identity(value):
    if type(value) is tuple:return tuple(_identity(x) for x in value)
    if type(value) not in (str,int,float,bool,type(None)):raise ValueError('mutable navigation source identity')
    if isinstance(value,float) and not np.isfinite(value):raise ValueError('nonfinite navigation source identity')
    return value


def _bindings(voxel):
    """Authenticate held file bytes and every live math binding against compilation."""
    path=Path(inspect.getsourcefile(type(voxel)))
    blob=path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=NAV._MARGIN_MODULE_SHA256:
        raise ValueError('navigation native source changed')
    module=compile(blob,str(path),'exec',dont_inherit=True)
    records=[]
    for obj,names,classname in ((voxel,_METHODS,'VoxelMap'),
            (voxel.graph,('update_graph','_add_edges_bulk'),'VoxelGrpah')):
        if type(obj).__module__!='mapping.voxel_map' or type(obj).__name__!=classname:
            raise ValueError('unsupported navigation native class')
        reference=next(c for c in module.co_consts if isinstance(c,CodeType) and c.co_name==classname)
        for name in names:
            if name in vars(obj):raise ValueError('navigation native instance override')
            binding=type(obj).__dict__[name]
            function=binding.fget if isinstance(binding,property) else binding.__func__ if isinstance(binding,staticmethod) else binding
            code=function.__code__
            expected=next(c for c in reference.co_consts if isinstance(c,CodeType) and c.co_name==name)
            if any(getattr(code,k)!=getattr(expected,k) for k in
                    ('co_code','co_consts','co_names','co_varnames','co_argcount','co_kwonlyargcount')):
                raise ValueError('navigation native binding changed')
            records.append((type(obj),name,binding,function,code))
    return tuple(records)


def _validate_bindings(voxel,records):
    for kind,name,binding,function,code in records:
        obj=voxel if kind.__name__=='VoxelMap' else voxel.graph
        if (type(obj) is not kind or name in vars(obj) or kind.__dict__.get(name) is not binding
                or function.__code__ is not code):raise ValueError('navigation native binding changed')
    # File mutation is independent of already imported class identity.
    path=Path(inspect.getsourcefile(type(voxel)))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=NAV._MARGIN_MODULE_SHA256:
        raise ValueError('navigation native source changed')


@dataclass(frozen=True,eq=False)
class NavigationBundle:
    table: object
    header: object
    masks: object
    source_identity: tuple
    state: object
    graph_state: object
    bindings: tuple
    graph: object
    observed: object
    observed_margin: object
    isolated: object
    catalog: object
    catalog_state: tuple
    components: tuple
    component_of: object


@dataclass(frozen=True,eq=False)
class NavigationRequest:
    bundle: object
    voxel: object
    graph: object
    robot_space: object
    margin: object
    catalog: object
    catalog_state: tuple
    components: tuple
    component_of: object
    owner_thread: int
    data: object


def validate_bundle(bundle,source_identity):
    if (type(bundle) is not NavigationBundle or not _intact(bundle,_BUNDLES)
            or bundle.source_identity!=_identity(source_identity)
            or not KEYS.matches_header(bundle.table,bundle.header)
            or not _catalog_valid(bundle.catalog,bundle.catalog_state)):
        raise ValueError('invalid navigation bundle or source identity')
    return bundle


def _validate_state(bundle,voxel,check=None):
    _validate_bindings(voxel,bundle.bindings)
    for obj,names,expected in ((voxel,_VOXEL,bundle.state),(voxel.graph,_GRAPH,bundle.graph_state)):
        for name in names:
            _check(check,'validate_'+name)
            actual=_array(getattr(obj,name));held=expected[name]
            if actual.dtype!=held.dtype or actual.shape!=held.shape or not np.array_equal(actual,held):
                raise ValueError('navigation map content changed: '+name)


def prepare_navigation(voxel,table=None,*,source_identity,check=None,previous=None):
    """Builder-only preparation; requires a fresh unchanged held native wrapper.

    previous: an intact bundle this module minted earlier for the same table. Its edge rows and
    observed neighbour sets are reused where the margin / observed-margin masks are unchanged
    in a cell's 3x3x3 neighbourhood; the bundle is identical to a full preparation.
    """
    _check(check,'prepare_entry')
    if previous is not None and not (type(previous) is NavigationBundle and _intact(previous,_BUNDLES)
                                     and table is not None and previous.table is table):
        previous=None
    if not NAV.native_margin_reuse_supported(voxel):raise ValueError('unsupported fresh navigation wrapper')
    bindings=_bindings(voxel)
    state=MappingProxyType({name:_owned(getattr(voxel,name)) for name in _VOXEL})
    graph_state=MappingProxyType({name:_owned(getattr(voxel.graph,name)) for name in _GRAPH})
    geometry=dict(keys=_array(voxel.voxel_indices),centers=_array(voxel.voxel_centers),
                  origin=_array(voxel.bbox)[0],size=_array(voxel.size))
    if table is None:
        header,_,_=NAV.GridCache().geometry(geometry)
        table=KEYS.prepare_graph_key_table(header)
    if table is None or not KEYS.matches_header(table,table.header):raise ValueError('unsupported navigation grid')
    header=table.header
    for name,actual in geometry.items():
        expected=header['keys_numeric' if name=='keys' else name]
        if not np.array_equal(actual,expected):raise ValueError('navigation table/grid mismatch')
    masks=MappingProxyType({name:_owned(getattr(voxel,attribute)) for name,attribute in
        (('free','free_mask'),('margin','free_mask_w_margin'),('occupied','occ_mask'),
         ('unexplored','unexplored_mask'),('frontier','frontier_mask'))})
    if (any(value.dtype!=np.bool_ or value.shape!=(len(table.keys),) for value in masks.values())
            or np.any(masks['free']&masks['occupied']&~masks['unexplored'])
            or np.any(masks['margin']&~masks['free'])):
        raise ValueError('contradictory or unaligned native navigation masks')
    observed=_owned(masks['free']&~masks['unexplored']&masks['margin'])
    mask=masks['margin'].reshape(table.dimensions)
    prior=None if previous is None else (previous.masks['margin'].reshape(table.dimensions),previous.graph)
    if not KEYS.initial_native_edges_prepared(voxel.graph,np.argwhere(mask),mask,table,check,previous=prior):
        raise ValueError('unsupported native base graph')
    graph=MappingProxyType({key:tuple(row) for key,row in voxel.graph.dense_graph.items()})
    observed_margin=observed.copy()
    candidates=np.flatnonzero(observed)
    observed_margin[candidates]=[table.keys[i] in graph for i in candidates]
    isolated=_owned(np.flatnonzero(observed&~observed_margin))
    observed_margin=_owned(observed_margin)
    nodes=frozenset(header['keys'][i] for i in np.flatnonzero(observed_margin))
    if previous is None:
        neighbors={key:frozenset(target for target,_ in graph[key] if target in nodes) for key in nodes}
    else:
        # A node's neighbour set depends on its row (margin neighbourhood) and on which of
        # its 26 neighbours are nodes (observed-margin neighbourhood).
        from scipy.ndimage import binary_dilation
        changed=(mask^prior[0])|(observed_margin^previous.observed_margin).reshape(table.dimensions)
        fresh=binary_dilation(changed,structure=np.ones((3,3,3),dtype=bool)).reshape(-1)
        old=previous.catalog.neighbors;lookup=table.lookup
        neighbors={}
        for key in nodes:  # the original iteration order
            value=None if fresh[lookup[key]] else old.get(key)
            neighbors[key]=value if value is not None else frozenset(
                target for target,_ in graph[key] if target in nodes)
    catalog=REGIONS._CatalogAdjacency(nodes,neighbors,True)
    components=tuple(frozenset(group) for group in REGIONS._components(nodes,catalog.neighbors,check))
    component_of=MappingProxyType({key:i for i,group in enumerate(components) for key in group})
    bundle=NavigationBundle(table,header,masks,_identity(source_identity),
        state,graph_state,
        bindings,graph,observed,observed_margin,isolated,catalog,_catalog_state(catalog),components,component_of)
    _check(check,'prepare_commit')
    _validate_state(bundle,voxel)
    _BUNDLES[bundle]=_seal(bundle)
    return bundle


def request_navigation(bundle,request_owned_voxel,robot_space,*,source_identity,check=None):
    validate_bundle(bundle,source_identity)
    _validate_state(bundle,request_owned_voxel,check)
    robot=np.asarray(robot_space)
    if robot.dtype!=np.bool_ or robot.shape!=bundle.observed.shape:raise ValueError('navigation robot mask must be aligned boolean')
    robot=_owned(robot);table=bundle.table
    planning=bundle.masks['margin']|robot
    extra=np.flatnonzero(robot&~bundle.masks['margin'])
    rows=dict(bundle.graph)
    affected=set(map(int,extra))
    directions=bundle.graph_state['directions'];weights=bundle.graph_state['direction_distances']
    dim=np.asarray(table.dimensions);strides=np.asarray(table.strides)
    for first in range(0,len(extra),256):
        _check(check,'delta_affected')
        neighbors=table.header['keys_numeric'][extra[first:first+256],None,:]+directions
        inside=np.all((neighbors>=0)&(neighbors<dim),axis=2)
        ids=neighbors[inside]@strides
        affected.update(map(int,ids[planning[ids]]))
    for count,index in enumerate(sorted(affected)):
        if count%256==0:_check(check,'delta_rows')
        neighbor=table.header['keys_numeric'][index]+directions
        inside=np.all((neighbor>=0)&(neighbor<dim),axis=1)
        ids=neighbor[inside]@strides;eligible=planning[ids]
        row=tuple(zip(map(table.native_keys.__getitem__,ids[eligible]),weights[inside][eligible]))
        key=table.native_keys[index]
        if row:rows[key]=row
        else:rows.pop(key,None)
    graph=MappingProxyType(rows)
    activated=tuple(table.keys[i] for i in bundle.isolated if table.keys[i] in graph)
    if not activated:
        margin=bundle.observed_margin
        catalog,components,component_of=bundle.catalog,bundle.components,bundle.component_of
    else:
        margin=bundle.observed_margin.copy()
        for key in activated:margin[table.lookup[key]]=True
        margin=_owned(margin)
        nodes=bundle.catalog.nodes|frozenset(activated)
        neighbors=dict(bundle.catalog.neighbors)
        neighbors.update((key,frozenset()) for key in activated)
        catalog=REGIONS._CatalogAdjacency(nodes,neighbors,True)
        components=tuple(sorted(bundle.components+tuple(frozenset((key,)) for key in activated),key=min))
        component_of=MappingProxyType({key:i for i,group in enumerate(components) for key in group})
    data=dict(keys=table.header['keys_numeric'],centers=table.header['centers'],origin=table.header['origin'],
              size=table.header['size'],**bundle.masks,robot_space=robot,graph=graph)
    request=NavigationRequest(bundle,request_owned_voxel,graph,robot,margin,catalog,_catalog_state(catalog),components,component_of,
                              threading.get_ident(),MappingProxyType(data))
    _check(check,'request_commit')
    _REQUESTS[request]=_seal(request)
    return request


def navigation_data(request):
    if type(request) is not NavigationRequest or not _intact(request,_REQUESTS):raise ValueError('invalid navigation request')
    return dict(request.data,_prepared_navigation=request)


def consume_navigation(request,data):
    """Consume exact references once, after caller installs graph on private clone."""
    if type(request) is not NavigationRequest or not _intact(request,_REQUESTS):raise ValueError('invalid or consumed navigation request')
    _REQUESTS.pop(request)
    bundle=request.bundle
    validate_bundle(bundle,bundle.source_identity)
    if (threading.get_ident()!=request.owner_thread or request.voxel.graph.dense_graph is not request.graph
            or data.get('_prepared_navigation') is not request
            or any(data.get(name) is not value for name,value in request.data.items())):
        raise ValueError('navigation request owner or data changed')
    _validate_state(bundle,request.voxel)
    header=bundle.header;masks=bundle.masks
    if not _catalog_valid(request.catalog,request.catalog_state):raise ValueError('navigation catalog changed')
    result=dict(keys=header['keys'],keys_numeric=header['keys_numeric'],lookup=header['lookup'],
        centers=header['centers'],origin=header['origin'],size=header['size'],
        raw=NAV._owned(masks['free']&~masks['unexplored']),
        occupied=NAV._owned(masks['occupied']&~masks['unexplored']),occupied_all=masks['occupied'],
        margin=request.margin,robot_space=request.robot_space,unexplored=masks['unexplored'],
        frontier=NAV._owned(masks['frontier']&request.margin),graph=request.graph,grid_header=header,
        robot_prior_or_unknown_count=len(request.graph)-int(request.margin.sum()),adjacency_proof=None,
        geometry_cache=dict(hit=True,content_sha256=bundle.table.content_sha256),
        catalog_adjacency=request.catalog,observed_components=request.components,
        observed_component_of=request.component_of,_prepared_navigation=request)
    _PUBLISHED_REQUESTS[request]=_seal(request)
    _PUBLISHED[request]=(MappingProxyType({k:v for k,v in result.items() if k!='_prepared_navigation'}),(request.components,request.component_of))
    return result


_PUBLISHED=WeakKeyDictionary()
def _catalog_state(catalog):
    return (catalog.nodes,catalog.neighbors,catalog.symmetric)


def _catalog_valid(catalog,seal):
    return all(getattr(catalog,name) is value for name,value in
        zip(('nodes','neighbors','symmetric'),seal))


def prepared_components(nav,catalog):
    request=nav.get('_prepared_navigation')
    seal=_PUBLISHED.get(request) if type(request) is NavigationRequest else None
    if seal is None or not _catalog_valid(catalog,request.catalog_state):return None
    expected,cached=seal
    if (catalog is not request.catalog or any(nav.get(name) is not value for name,value in expected.items())
            or not _intact(request,_PUBLISHED_REQUESTS)):
        return None
    return cached


_PUBLISHED_REQUESTS=WeakKeyDictionary()
