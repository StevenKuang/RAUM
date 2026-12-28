"""Exact immutable grid headers and catalog-local navigation; CPU-safe imports."""
import ast
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
import struct
import time
from pathlib import Path
import textwrap
from types import CodeType
from types import MappingProxyType

import numpy as np

import raum.planning.regions as REGIONS

NATIVE_GRAPH_AST_SHA256='f5556561135c0d84961ce11de117e40b5791f57593d467bac83528675ccc9e20'
_published_classes={}
_margin_bindings={}
_margin_module_codes={}
_MARGIN_MODULE_SHA256='fdd871d93beee1f9e5631b14d7746171e44a1adbe23a0ed8157e41fa87911c43'
_MARGIN_SOURCE_DIGESTS={
    'update_graph':'1c0672ebbd5d686c82d25b69116e4ff61c201a2b6f19b3897309c8196380aefe',
    'free_mask_w_margin':'4704c443cfbbdfbc0bf995afd4e388984993d5160dd2db0f33cd540713ae3447',
    'graph_update_graph':'0a6ebe2ca0c4a7b15c76d4fa6f48fabd87d75db82d37973dfd5f667be42d4650'}


def _held_margin_binding(function,name):
    """Check held source math and the live bytecode, not just its file location."""
    code=getattr(function,'__code__',None)
    token=(function,code)
    if token not in _margin_bindings:
        valid=False
        try:
            source=textwrap.dedent(inspect.getsource(function))
            node=ast.parse(source).body[0]
            canonical=ast.parse(source).body[0]
            for child in ast.walk(canonical):
                if getattr(child,'type_params',None)==[]:delattr(child,'type_params')
            options={'include_attributes':False}
            if 'show_empty' in inspect.signature(ast.dump).parameters:options['show_empty']=True
            digest=hashlib.sha256(ast.dump(canonical,**options).encode()).hexdigest()
            path=Path(inspect.getsourcefile(function))
            blob=path.read_bytes()
            if hashlib.sha256(blob).hexdigest()!=_MARGIN_MODULE_SHA256:return False
            if path not in _margin_module_codes:
                # CPython 3.12 generates global calls using the enclosing
                # module's import bindings. Compile that actual module without
                # executing it; an isolated function is not a valid reference.
                _margin_module_codes[path]=compile(blob,str(path),'exec',dont_inherit=True)
            class_name='VoxelGrpah' if name=='graph_update_graph' else 'VoxelMap'
            class_code=next(value for value in _margin_module_codes[path].co_consts
                if isinstance(value,CodeType) and value.co_name==class_name)
            reference=next(value for value in class_code.co_consts
                if isinstance(value,CodeType) and value.co_name==node.name)
            fields=('co_code','co_consts','co_names','co_varnames','co_argcount','co_kwonlyargcount')
            valid=(digest==_MARGIN_SOURCE_DIGESTS[name]
                and all(getattr(code,key)==getattr(reference,key) for key in fields))
        except (AttributeError,OSError,TypeError,SyntaxError,StopIteration,KeyError):
            pass
        _margin_bindings[token]=valid
    return _margin_bindings[token]


def native_margin_reuse_supported(voxel):
    """Only the unchanged fresh native wrapper may receive a same-call margin."""
    kind=type(voxel)
    if kind.__module__!='mapping.voxel_map' or kind.__name__!='VoxelMap':return False
    if 'update_graph' in vars(voxel):return False
    update=kind.__dict__.get('update_graph')
    margin=kind.__dict__.get('free_mask_w_margin')
    if (not isinstance(margin,property) or getattr(voxel.update_graph,'__func__',None) is not update
            or not _held_margin_binding(update,'update_graph')
            or not _held_margin_binding(margin.fget,'free_mask_w_margin')):return False
    graph=voxel.graph
    graph_update=type(graph).__dict__.get('update_graph')
    return (graph.previous_traversable_mask is None and not graph.dense_graph
        and type(graph.dense_graph) is defaultdict and graph.dense_graph.default_factory is list
        and 'update_graph' not in vars(graph) and '_add_edges_bulk' not in vars(graph)
        and getattr(graph.update_graph,'__func__',None) is graph_update
        and _held_margin_binding(graph_update,'graph_update_graph')
        and _published(graph))


def _owned(array,dtype=None):
    array=np.asarray(array,dtype=dtype)
    return np.frombuffer(array.tobytes(order='C'),dtype=array.dtype).reshape(array.shape)


class GridCache:
    """One exact-content header; masks, graph, source and gauge are never cached."""
    def __init__(self):
        self.digest=None
        self.header=None

    def geometry(self,data):
        digest=hashlib.sha256();owned={}
        for name in ('keys','centers','origin','size'):
            value=np.asarray(data[name]);blob=value.tobytes(order='C')
            digest.update(json.dumps((name,value.dtype.str,value.shape),separators=(',',':')).encode())
            digest.update(blob)
            owned[name]=np.frombuffer(blob,dtype=value.dtype).reshape(value.shape)
        token=digest.hexdigest()
        if token==self.digest:
            return self.header,True,token
        keys=REGIONS.validated_keys(owned['keys']);centers=_owned(owned['centers'],float)
        if centers.shape!=(len(keys),3) or not np.isfinite(centers).all() or len(set(keys))!=len(keys):
            raise ValueError('native voxel centers/keys must be finite aligned and unique')
        origin,size=_owned(owned['origin'],float),_owned(owned['size'],float)
        if origin.shape!=(3,) or size.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite(size).all() or np.any(size<=0):
            raise ValueError('native grid calibration invalid')
        if not np.allclose(centers,origin+(owned['keys']+.5)*size,atol=1e-5):
            raise ValueError('native voxel centers disagree with grid calibration')
        keys=REGIONS._UniqueValidatedKeys(keys)
        header=dict(keys=keys,keys_numeric=_owned(np.asarray(keys,dtype=np.int64)),centers=centers,origin=origin,size=size,
            lookup=MappingProxyType({key:i for i,key in enumerate(keys)}))
        self.digest,self.header=token,MappingProxyType(header)
        return self.header,False,token


def catalog_adjacency(nav,neighbors,check=None):
    """Own current free adjacency once; preserve native endpoint validation."""
    if 'catalog_adjacency' in nav:
        return nav['catalog_adjacency']
    free={nav['keys'][i] for i in np.flatnonzero(nav['margin'])}
    prepared=None
    proof=nav.pop('adjacency_proof',None)
    if proof is not None:
        from raum.planning.graph_keys import consume_prepared_adjacency
        prepared=consume_prepared_adjacency(proof,nav['graph'],nav.get('grid_header'),check,
            keys=nav['keys'],lookup=nav['lookup'],free=free)
    if type(prepared) is REGIONS._CatalogAdjacency:
        if check is not None:check('room_catalog_adjacency_commit')
        nav['adjacency_proof_reused']=True
        nav['catalog_adjacency']=prepared
        return prepared
    adjacency={}
    for i,key in enumerate(free):
        if check is not None and i%256==0:check('room_catalog_adjacency')
        current=prepared[key] if prepared is not None else neighbors(nav['graph'],key,nav['lookup'])
        adjacency[key]=frozenset(current)&free
    symmetric=True
    for i,(key,entries) in enumerate(adjacency.items()):
        if check is not None and i%256==0:check('room_catalog_symmetry')
        if any(key not in adjacency[other] for other in entries):
            symmetric=False
            break
    if check is not None:check('room_catalog_adjacency_commit')
    value=REGIONS._CatalogAdjacency(free,adjacency,symmetric)
    nav['adjacency_proof_reused']=prepared is not None
    nav['catalog_adjacency']=value
    return value


def _graph_ast_sha256(source):
    """Keep the held pre-3.12 identity across empty type-parameter AST fields.

    Only the empty field introduced by CPython 3.12 is omitted. Nonempty type
    parameters and every other syntax field still participate in the guard.
    CPython 3.13 otherwise hides empty fields by default, so request them there.
    """
    tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    for child in ast.walk(node):
        if getattr(child,'type_params',None)==[]:
            delattr(child,'type_params')
    options={'include_attributes':False}
    if 'show_empty' in inspect.signature(ast.dump).parameters:
        options['show_empty']=True
    return hashlib.sha256(ast.dump(node,**options).encode()).hexdigest()


def _published(graph):
    kind=type(graph)
    if kind not in _published_classes:
        try:
            token=_graph_ast_sha256(inspect.getsource(kind))
            _published_classes[kind]=token==NATIVE_GRAPH_AST_SHA256
        except (OSError,TypeError,SyntaxError,StopIteration):
            _published_classes[kind]=False
    return _published_classes[kind]


def initial_native_edges(graph,centers,mask,check=None):
    """Published initial26-neighbor math, exact insertion order, atomic pointer."""
    if graph.previous_traversable_mask is not None or graph.dense_graph or mask.dtype!=np.bool_:
        raise ValueError('exact native initial graph requires fresh empty boolean graph')
    if check is not None:check('room_native_initial_graph_entry')
    centers=np.asarray(centers)
    neighbor=centers[:,None,:]+graph.directions[None,:,:]
    inside=np.all(neighbor>=0,axis=2)&np.all(neighbor<graph.dim,axis=2)
    safe=np.clip(neighbor,0,np.asarray(graph.dim)-1)
    eligible=inside&mask[safe[:,:,0],safe[:,:,1],safe[:,:,2]]
    candidate=defaultdict(list)
    for i,center in enumerate(centers):
        if check is not None and i%256==0:check('room_native_initial_graph_rows')
        chosen=np.flatnonzero(eligible[i])
        if not len(chosen):continue
        key=tuple(center)
        candidate[key]=[(tuple(neighbor[i,j]),graph.direction_distances[j]) for j in chosen]
        # Future placeholders preserve native dictionary insertion order. Every
        # nonisolated future center overwrites its transient reverse links.
        for target,_ in candidate[key]:candidate.setdefault(target,[])
    if check is not None:check('room_native_initial_graph_commit')
    graph.dense_graph=candidate


def update_native_graph(voxel,robot_space,check=None,key_table=None,margin_mask=None,adjacency_capture=None,observed_margin_mask=None):
    """Scoped initial-only adapter; all native incremental code stays unchanged."""
    if margin_mask is not None:
        if not native_margin_reuse_supported(voxel):
            raise ValueError('prepared margin requires the unchanged fresh native wrapper')
        import torch
        if (not isinstance(margin_mask,torch.Tensor) or not isinstance(robot_space,torch.Tensor)
                or margin_mask.dtype!=torch.bool or robot_space.dtype!=torch.bool
                or margin_mask.shape!=robot_space.shape or margin_mask.ndim!=1
                or margin_mask.numel()!=voxel.voxel_lo.numel() or margin_mask.device!=robot_space.device
                or margin_mask.device!=voxel.voxel_lo.device):
            raise ValueError('prepared native margin/robot masks must be aligned boolean tensors')
    graph=voxel.graph
    if (graph.previous_traversable_mask is not None or graph.dense_graph
            or not isinstance(graph.dense_graph,defaultdict) or graph.dense_graph.default_factory is not list
            or '_add_edges_bulk' in graph.__dict__ or not _published(graph)):
        voxel.update_graph(robot_space)
        return False
    had_override='_add_edges_bulk' in graph.__dict__
    previous=graph.__dict__.get('_add_edges_bulk')
    original=graph._add_edges_bulk
    used=False
    def initial(centers,mask):
        nonlocal used
        if mask.dtype==np.bool_:
            if key_table is not None:
                from raum.planning.graph_keys import initial_native_edges_prepared
                capture_options={} if adjacency_capture is None else dict(adjacency_capture=adjacency_capture)
                if observed_margin_mask is not None:capture_options['observed_margin_mask']=observed_margin_mask
                prepared=initial_native_edges_prepared(graph,centers,mask,key_table,check,**capture_options)
            else:
                prepared=False
            if not prepared:initial_native_edges(graph,centers,mask,check)
            used=True
            return
        return original(centers,mask)
    graph._add_edges_bulk=initial
    try:
        if margin_mask is None:
            voxel.update_graph(robot_space)
        else:
            # Exact two expressions of the held native VoxelMap.update_graph.
            # The native property was evaluated once by this prepare's owner.
            planning_mask=margin_mask+robot_space
            graph.update_graph(planning_mask.cpu().numpy())
    finally:
        if had_override:graph._add_edges_bulk=previous
        else:del graph._add_edges_bulk
    return used


def _local_digest(domain, parts):
    digest=hashlib.sha256()
    for part in (domain.encode('ascii'),*parts):
        digest.update(struct.pack('<Q',len(part)))
        digest.update(part)
    return digest.hexdigest()


def local_obstacle_descriptor_sha256(token):
    """Hash the validated existing token; its final field is the depth digest.

    Token fields: source UTF8, canonical revision digest, original time, float64
    SE3 bytes, float64 K bytes, int64 hit bytes, existing coded-depth digest.
    No image scan occurs here. Arrays in the token use native endian internally;
    convert their byte fields explicitly for the canonical wire identity.
    """
    source,revision,stamp,pose,intrinsics,hits,depth_digest=token
    return _local_digest('local_obstacle_descriptor_v1',(
        source.encode('utf8'),revision,struct.pack('<d',stamp),
        np.frombuffer(pose,dtype=np.float64).astype('<f8',copy=False).tobytes(),
        np.frombuffer(intrinsics,dtype=np.float64).astype('<f8',copy=False).tobytes(),
        np.frombuffer(hits,dtype=np.int64).astype('<i8',copy=False).tobytes(),depth_digest))


def local_obstacle_state_hashes(cell_ids,last_hit_time_s,grid_header=None,episode_id=None,
                                gravity_transform=None,*,measurement_time_s=None,
                                descriptor_sha256s=()):
    """Canonical sparse checkpoint identities for offline verification.

    SHA256 parts have an unsigned little-endian uint64 byte-length prefix.
    State parts: sorted IDs <i8, corresponding original hit times <f8, either
    'unbound' or 'bound', then bound origin/size <f8, dimensions <i8, episode
    UTF8, gravity 4x4 <f8; optional measurement time <f8 (empty for None), then
    sorted unique processed descriptor digest bytes. Domains are versioned.
    The initial previous identity is this function on empty/unbound operands.
    """
    ids=np.asarray(cell_ids,dtype='<i8').tobytes(order='C')
    times=np.asarray(last_hit_time_s,dtype='<f8').tobytes(order='C')
    parts=[ids,times,b'unbound' if grid_header is None else b'bound']
    if grid_header is not None:
        origin,size,dim=LocalObstacleLedger._grid(grid_header)
        parts.extend((origin.astype('<f8',copy=False).tobytes(),size.astype('<f8',copy=False).tobytes(),
            dim.astype('<i8',copy=False).tobytes(),episode_id.encode('utf8'),
            np.asarray(gravity_transform,dtype='<f8').tobytes(order='C')))
    parts.append(b'' if measurement_time_s is None else struct.pack('<d',measurement_time_s))
    parts.extend(bytes.fromhex(value) for value in sorted(set(descriptor_sha256s)))
    return dict(blocked_cell_ids_sha256=hashlib.sha256(ids).hexdigest(),
        state_sha256=_local_digest('local_obstacle_state_v1',parts))


class LocalObstacleLedger:
    """Sparse planner-only hits; unknown pixels never retire blocking evidence.

    A fully checked update commits independently of later ROI policy rollback.
    State contains immutable small arrays/metadata, never an image or map clone.
    """
    def __init__(self, *, max_cells=65536, max_pixels=1048576, max_route_cells=65536, max_age_s=2.,
                 confirmation='single_v1', retirement='footprint_v1'):
        if any(type(x) is not int or x <= 0 for x in (max_cells,max_pixels,max_route_cells)):
            raise ValueError('local obstacle limits must be positive integers')
        # 2 s is the original bound; longer bounds are explicit method variants (up
        # to 8 s for static-scene experiments; moving obstacles need a short bound).
        if type(max_age_s) not in (int,float) or not math.isfinite(max_age_s) or not 0 < max_age_s <= 8.:
            raise ValueError('local obstacle age must be positive and at most eight seconds')
        self.max_cells,self.max_pixels,self.max_route_cells=max_cells,max_pixels,max_route_cells
        self.max_age_s=float(max_age_s)
        # two_frame_v1: a cell blocks only once hit by two different source frames within
        # max_age_s (or re-hit while blocking); single-frame hits stay pending. A single noisy
        # depth pixel otherwise blocked a 0.2 m cell (measured on apartment_1: 99% of the
        # cells that blocked doorway routes were free in the scene).
        # multiview_v1: per frame a hit needs MULTIVIEW_FOOTPRINT of the pixels its cell face
        # projects to (at least one), and confirmation needs a second hit whose camera sees the
        # cell at MULTIVIEW_PARALLAX_DEG or more from the first; repeated depth error from
        # near-identical viewpoints stays pending.
        if confirmation not in ('single_v1','two_frame_v1','multiview_v1'):
            raise ValueError('local obstacle confirmation must be single_v1, two_frame_v1 or multiview_v1')
        self.confirmation=confirmation
        # How a newer frame retires existing cells (the newest observation wins, no time expiry).
        # footprint_v1: the cell's whole projected footprint (min-pyramid tiles, fully in view) lies beyond it.
        # ray_v1: one of the frame's rays passes through the cell's core before its own surface (free-space carving;
        # never-retired phantom hits closed a doorway for 235 s).
        if retirement not in ('footprint_v1','ray_v1'):
            raise ValueError('local obstacle retirement must be footprint_v1 or ray_v1')
        self.retirement=retirement
        self._pending=(_owned(np.empty(0,dtype=np.int64)),_owned(np.empty(0,dtype=np.float64)),
                       _owned(np.empty((0,3),dtype=np.float64)))
        self._state=(_owned(np.empty(0,dtype=np.int64)),_owned(np.empty(0,dtype=np.float64)),None,None,frozenset())
        self._commit_metadata=dict(commit_sequence=0,previous_state_sha256=None,descriptor_sha256=None,
            hash_schema='local_obstacle_commit_v1',blocked_cell_ids_encoding='sorted_unique_int64_le_c_order',
            **local_obstacle_state_hashes(self._state[0],self._state[1]))
        self._descriptor_hashes=MappingProxyType({})
        self.last_receipt=dict(admitted=False,reason='missing_local_observation',independent_safety_observation_commit=True)

    @property
    def cell_ids(self):return self._state[0]
    @property
    def grid(self):
        """(origin, size, dim) of the grid the committed hits index (raveled C order), None before the first commit."""
        binding=self._state[2]
        if binding is None:return None
        return np.frombuffer(binding[0],np.float64),np.frombuffer(binding[1],np.float64),np.frombuffer(binding[2],np.int64)
    @property
    def last_hit_time_s(self):return self._state[1]
    @property
    def last_measurement_time_s(self):return self._state[3]
    @property
    def invalid_reason(self):return None if self.last_receipt.get('admitted') else self.last_receipt.get('reason')
    def snapshot(self):
        """Owner-only shallow checkpoint for diagnostics; catalog never restores it."""
        return (self,self._state,dict(self.last_receipt),MappingProxyType(dict(self._commit_metadata)),self._descriptor_hashes)

    def restore(self,snapshot):
        if type(snapshot) is not tuple or len(snapshot)!=5 or snapshot[0] is not self:
            raise ValueError('local snapshot belongs to another ledger owner')
        state,receipt,metadata,hashes=snapshot[1],dict(snapshot[2]),dict(snapshot[3]),snapshot[4]
        self._state,self.last_receipt,self._commit_metadata,self._descriptor_hashes=state,receipt,metadata,hashes

    @staticmethod
    def _revision(value):
        budget=[0]
        def normalized(item,depth=0):
            budget[0]+=1
            if depth>12 or budget[0]>2048:raise ValueError('oversized_local_payload_revision')
            if item is None or type(item) in (str,bool):return item
            if type(item) is int or isinstance(item,np.integer):
                if int(item).bit_length()>64:raise ValueError('oversized_local_payload_revision')
                return int(item)
            if type(item) is float or isinstance(item,np.floating):
                if not math.isfinite(item):raise ValueError('nonfinite_local_payload_revision')
                return float(item)
            if isinstance(item,Mapping):
                if any(type(key) is not str for key in item):raise ValueError('nonstring_local_payload_revision_key')
                return {key:normalized(item[key],depth+1) for key in sorted(item)}
            if isinstance(item,(list,tuple)):return [normalized(child,depth+1) for child in item]
            raise ValueError('unsupported_local_payload_revision')
        result=normalized(value)
        encoded=json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        if len(encoded)>65536:raise ValueError('oversized_local_payload_revision')
        return result,hashlib.sha256(encoded).digest()

    @staticmethod
    def _grid(header):
        origin,size=np.asarray(header['origin'],dtype=float),np.asarray(header['size'],dtype=float)
        if 'dim' in header:dim=np.asarray(header['dim'])
        else:
            keys=np.asarray(header['keys_numeric'])
            if keys.ndim!=2 or keys.shape[1]!=3 or not len(keys):raise ValueError('missing local grid dimensions')
            dim=keys[-1]+1
            if int(np.prod(dim))!=len(keys) or np.any(keys[0]!=0):raise ValueError('local grid is not complete native C order')
        if (origin.shape!=(3,) or size.shape!=(3,) or dim.shape!=(3,) or dim.dtype.kind not in 'iu'
                or not np.isfinite(origin).all() or not np.isfinite(size).all() or np.any(size<=0)
                or np.any(dim<=0) or math.prod(map(int,dim))>np.iinfo(np.int64).max
                or not np.isfinite(origin+size*dim).all()):
            raise ValueError('invalid local grid calibration')
        return origin,size,dim.astype(np.int64,copy=False)

    @staticmethod
    def _se3(value):
        matrix=np.asarray(value,dtype=float)
        if (matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1],atol=1e-7)
                or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-5)
                or not np.isclose(np.linalg.det(matrix[:3,:3]),1.,atol=1e-5)):
            raise ValueError('invalid local full SE3')
        return matrix

    @staticmethod
    def _immutable(value):
        if type(value) is not np.ndarray or value.flags.writeable:return False
        base=value
        while isinstance(base,np.ndarray) and base.base is not None:base=base.base
        return type(base) is bytes

    @staticmethod
    def _check(check,name):
        if check is not None:check('local_obstacle_'+name)

    def _reject(self,reason,started,**extra):
        self.last_receipt=dict(admitted=False,reason=reason,blocked_cell_count=len(self.cell_ids),
            independent_safety_observation_commit=True,wall_s=time.perf_counter()-started,**extra)
        return dict(self.last_receipt)

    def _fresh(self,header,now_s):
        if not self.last_receipt.get('admitted'):return self.invalid_reason
        if type(now_s) not in (int,float,np.float64,np.float32) or not math.isfinite(now_s):return 'invalid_local_consumption_time'
        if self.last_measurement_time_s is None or not 0 <= now_s-self.last_measurement_time_s <= self.max_age_s:
            return 'stale_or_future_local_observation'
        origin,size,dim=self._grid(header)
        if (origin.tobytes(),size.tobytes(),dim.tobytes())!=self._state[2][:3]:return 'changed_local_grid'
        return None

    MULTIVIEW_FOOTPRINT,MULTIVIEW_PARALLAX_DEG=.25,5.
    # ray_v1: samples every RAY_STEP_M of camera z, up to RAY_SURFACE_MARGIN_M before the ray's surface (a code -1 ray,
    # measured beyond the producer's range, is free up to RAY_FREE_RANGE_M = latest_local_observation's 5 m); a
    # sample retires a cell only inside its core, RAY_CORE_M or more from every face.
    RAY_STEP_M,RAY_SURFACE_MARGIN_M,RAY_FREE_RANGE_M,RAY_CORE_M=.05,.2,5.,.05

    def _ray_free(self,cells,depth,pose,K,origin,size,dim,check):
        """ray_v1 retirement: (keep mask, phases). Unknown (-2) pixels never retire a cell."""
        self._check(check,'clearing_entry')
        started=time.perf_counter()
        keep=np.ones(len(cells),dtype=bool)
        code=np.asarray(depth,dtype=np.float64)
        rays=(code>0)|(code==-1.)
        if not len(cells) or not rays.any():
            return keep,dict(clearing_wall_s=time.perf_counter()-started,ray_samples=0)
        y,x=np.indices(code.shape)
        reach=np.where(code>0,code,self.RAY_FREE_RANGE_M)[rays]-self.RAY_SURFACE_MARGIN_M
        directions=np.column_stack(((x[rays]-K[2])/K[0],(y[rays]-K[3])/K[1],np.ones(int(rays.sum()))))
        steps=np.arange(self.RAY_STEP_M,self.RAY_FREE_RANGE_M,self.RAY_STEP_M)
        free=np.zeros(len(cells),dtype=bool);samples=0
        dims=tuple(int(v) for v in dim);core=np.asarray(self.RAY_CORE_M/np.asarray(size,dtype=float))
        for first in range(0,len(directions),512):
            self._check(check,'clearing_batch')
            ok=steps[None,:]<=reach[first:first+512,None]
            points=(directions[first:first+512,None,:]*steps[None,:,None])[ok]
            samples+=len(points)
            world=points@pose[:3,:3].T+pose[:3,3]
            fractional=(world-origin)/size;keys=np.floor(fractional).astype(np.int64)
            inside=((keys>=0)&(keys<dim)).all(axis=1)&(np.abs(fractional-keys-.5)<=.5-core).all(axis=1)
            if inside.any():
                seen=np.unique(np.ravel_multi_index(keys[inside].T,dims))
                free|=np.isin(cells,seen,assume_unique=True)
        keep&=~free
        self._check(check,'clearing_complete')
        return keep,dict(clearing_wall_s=time.perf_counter()-started,ray_samples=int(samples))

    def _retire(self,cells,depth,pose,K,origin,size,dim,check):
        if self.retirement=='ray_v1':return self._ray_free(cells,depth,pose,K,origin,size,dim,check)
        return self._free_covered(cells,depth,pose,K,origin,size,dim,check)

    def _supported(self,hits,depth,pose,K,origin,size,dim):
        """Hits whose cell holds >= MULTIVIEW_FOOTPRINT of its projected face pixels (>= 1).

        Recomputed from the frame's own coded depth with the producer's float32 projection;
        a provided hit without recomputed points is kept (fail closed)."""
        y,x=np.indices(depth.shape,dtype=np.float32);valid=depth>0;z=depth[valid]
        k=np.asarray(K,dtype=np.float32)
        camera=np.column_stack(((x[valid]-k[2])/k[0]*z,(y[valid]-k[3])/k[1]*z,z)).astype(np.float32)
        frame=np.asarray(pose,dtype=np.float32)
        points=camera@frame[:3,:3].T+frame[:3,3]
        keys=np.floor((points-np.asarray(origin,np.float32))/np.asarray(size,np.float32)).astype(np.int64)
        inside=((keys>=0)&(keys<np.asarray(dim))).all(axis=1)
        cells,counts=np.unique(np.ravel_multi_index(keys[inside].T,tuple(int(v) for v in dim)),return_counts=True)
        centers=np.asarray(origin,np.float64)+(np.stack(np.unravel_index(cells,tuple(int(v) for v in dim)),1)+.5)*np.asarray(size,np.float64)
        distance=np.maximum(np.linalg.norm(centers-np.asarray(pose,np.float64)[:3,3],axis=1),1e-6)
        expected=(float(np.mean(k[:2]))*float(np.mean(size))/distance)**2
        supported=cells[counts>=np.maximum(1.,self.MULTIVIEW_FOOTPRINT*expected)]
        return np.isin(hits,supported,assume_unique=True)|~np.isin(hits,cells,assume_unique=True)

    def _free_covered(self,cells,depth,pose,K,origin,size,dim,check):
        """Conservative full projected footprint via min pyramid, <=4 tiles/cell."""
        self._check(check,'clearing_entry')
        started=time.perf_counter()
        valid=np.isfinite(depth)&(depth>0)
        current=np.where(valid,depth,-np.inf)
        pyramid=[current]
        while max(current.shape)>1:
            self._check(check,'pyramid_level')
            h,w=current.shape
            padded=np.pad(current,((0,h%2),(0,w%2)),constant_values=-np.inf)
            current=np.minimum(np.minimum(padded[0::2,0::2],padded[0::2,1::2]),
                               np.minimum(padded[1::2,0::2],padded[1::2,1::2]))
            pyramid.append(current)
        pyramid_wall=time.perf_counter()-started
        keep=np.ones(len(cells),dtype=bool)
        corners=np.asarray([[x,y,z] for x in (0.,1.) for y in (0.,1.) for z in (0.,1.)])
        height,width=depth.shape
        for first in range(0,len(cells),2048):
            self._check(check,'clearing_batch')
            ids=cells[first:first+2048]
            keys=np.column_stack(np.unravel_index(ids,tuple(dim)))
            world=origin+(keys[:,None,:]+corners[None,:,:])*size
            camera=(world-pose[:3,3])@pose[:3,:3]
            z=camera[:,:,2]
            positive=(z>1e-8).all(axis=1)
            safe=np.where(z>1e-8,z,1.)
            u=K[0]*camera[:,:,0]/safe+K[2];v=K[1]*camera[:,:,1]/safe+K[3]
            lo_u,hi_u=u.min(axis=1),u.max(axis=1)
            lo_v,hi_v=v.min(axis=1),v.max(axis=1)
            left=np.ceil(lo_u-.5-1e-6).astype(np.int64);right=np.floor(hi_u+.5+1e-6).astype(np.int64)
            top=np.ceil(lo_v-.5-1e-6).astype(np.int64);bottom=np.floor(hi_v+.5+1e-6).astype(np.int64)
            inside=(positive&(lo_u>=-.5)&(hi_u<=width-.5)&(lo_v>=-.5)&(hi_v<=height-.5)
                    &(left>=0)&(right<width)&(top>=0)&(bottom<height)&(left<=right)&(top<=bottom))
            selected=np.flatnonzero(inside)
            if not len(selected):continue
            longest=np.maximum(right[selected]-left[selected]+1,bottom[selected]-top[selected]+1)
            levels=np.ceil(np.log2(longest)).astype(np.int64)
            for level in np.unique(levels):
                row=selected[levels==level];scale=1<<int(level)
                x0,x1=left[row]//scale,right[row]//scale
                y0,y1=top[row]//scale,bottom[row]//scale
                if np.any(x1-x0>1) or np.any(y1-y0>1):raise ValueError('local min-pyramid footprint exceeds four tiles')
                layer=pyramid[int(level)]
                minimum=np.minimum(np.minimum(layer[y0,x0],layer[y0,x1]),np.minimum(layer[y1,x0],layer[y1,x1]))
                free=minimum>z[row].max(axis=1)+1e-5
                keep[first+row[free]]=False
        self._check(check,'clearing_complete')
        return keep,dict(pyramid_wall_s=pyramid_wall,clearing_wall_s=time.perf_counter()-started)

    def update(self,observation,grid_header,now_s,check=None):
        started=time.perf_counter();old=self._state
        try:
            self._check(check,'update_entry')
            if observation is None:raise ValueError('missing_local_observation')
            origin,size,dim=self._grid(grid_header)
            stamp=float(observation['time_s'])
            if not math.isfinite(stamp) or stamp<0 or not math.isfinite(now_s) or not 0 <= now_s-stamp <= self.max_age_s:
                raise ValueError('stale_or_future_local_observation')
            episode=observation['episode_id']
            if not isinstance(episode,str) or not episode:raise ValueError('missing_local_episode_identity')
            gravity=self._se3(observation['gravity_transform'])
            binding=(origin.tobytes(),size.tobytes(),dim.tobytes(),episode,gravity.tobytes())
            if old[2] is not None and old[2]!=binding:raise ValueError('changed_local_grid_episode_or_gravity')
            for name,expected in (('grid_origin',origin),('grid_size',size),('grid_dim',dim)):
                if not np.array_equal(np.asarray(observation[name]),expected):raise ValueError('local_descriptor_grid_mismatch')
            pose=self._se3(observation['pose_c2w_cv']);K=np.asarray(observation['intrinsics_px'],dtype=float)
            if K.shape!=(4,) or not np.isfinite(K).all() or np.any(K[:2]<=0):raise ValueError('invalid_local_intrinsics')
            depth=observation['coded_depth'];hits=observation['hit_cell_ids']
            if (not self._immutable(depth) or depth.dtype!=np.float32 or depth.ndim!=2 or not depth.size
                    or depth.size>self.max_pixels or not depth.flags.c_contiguous or not np.isfinite(depth).all()
                    or observation.get('depth',depth) is not depth):raise ValueError('invalid_or_oversized_immutable_local_depth')
            if observation.get('depth_encoding')!='native_surface_positive_free_-1_unknown_-2':raise ValueError('unsupported_local_depth_encoding')
            if (type(hits) is not np.ndarray or hits.dtype!=np.int64 or hits.ndim!=1 or not self._immutable(hits)
                    or len(hits)>self.max_cells or (len(hits) and (hits[0]<0 or hits[-1]>=math.prod(map(int,dim))))
                    or np.any(np.diff(hits)<=0)):raise ValueError('invalid_or_oversized_local_hit_cells')
            source=observation['source_id'];revision,revision_digest=self._revision(observation['payload_revision'])
            if not isinstance(source,str) or not source:raise ValueError('invalid_local_source_identity')
            if old[3] is not None and stamp<old[3]:raise ValueError('older_local_measurement_rejected')
            depth_hash=hashlib.sha256(str((depth.dtype.str,depth.shape)).encode())
            depth_hash.update(memoryview(depth).cast('B'))
            token=(source,revision_digest,stamp,pose.tobytes(),K.tobytes(),hits.tobytes(),depth_hash.digest())
            def operands_unchanged():
                current_origin,current_size,current_dim=self._grid(grid_header)
                return (self._state is old and observation['coded_depth'] is depth
                    and observation.get('depth',depth) is depth and observation['hit_cell_ids'] is hits
                    and float(observation['time_s'])==stamp and observation['source_id']==source
                    and observation['episode_id']==episode
                    and observation.get('depth_encoding')=='native_surface_positive_free_-1_unknown_-2'
                    and self._revision(observation['payload_revision'])[1]==revision_digest
                    and self._se3(observation['pose_c2w_cv']).tobytes()==token[3]
                    and np.asarray(observation['intrinsics_px'],dtype=float).tobytes()==token[4]
                    and self._se3(observation['gravity_transform']).tobytes()==binding[4]
                    and (current_origin.tobytes(),current_size.tobytes(),current_dim.tobytes())==binding[:3]
                    and all(np.array_equal(np.asarray(observation[name]),expected) for name,expected in
                        (('grid_origin',origin),('grid_size',size),('grid_dim',dim))))
            if token in old[4]:
                self._check(check,'duplicate_consumption')
                if not operands_unchanged():raise ValueError('local_operands_or_owner_changed_during_update')
                final_now=now_s+time.perf_counter()-started
                if not 0 <= final_now-stamp <= self.max_age_s:raise ValueError('stale_local_observation_at_duplicate_return')
                self.last_receipt=dict(admitted=True,reason='duplicate_noop',duplicate=True,source_id=source,
                    payload_revision=revision,time_s=stamp,
                    source_age_s=final_now-stamp,blocked_cell_count=len(old[0]),cleared_cell_count=0,
                    independent_safety_observation_commit=True,wall_s=time.perf_counter()-started,
                    duplicate_descriptor_sha256=self._descriptor_hashes[token],**self._commit_metadata)
                return dict(self.last_receipt)
            newer=old[3] is None or stamp>old[3]
            tokens=frozenset((token,)) if newer else old[4]|{token}
            if len(tokens)>64:raise ValueError('local_same_time_revision_capacity')
            keep=np.ones(len(old[0]),dtype=bool);phases={}
            if newer and len(old[0]):keep,phases=self._retire(old[0],depth,pose,K,origin,size,dim,check)
            retained=old[0][keep];times=old[1][keep]
            pending=self._pending;blocking=hits;confirmation={}
            if self.confirmation!='single_v1':
                pc,pt,pcam=self._pending
                camera=pose[:3,3].astype(np.float64)
                candidates=hits
                if self.confirmation=='multiview_v1':
                    candidates=hits[self._supported(hits,depth,pose,K,origin,size,dim)]
                alive=(stamp-pt)<=self.max_age_s
                earlier=alive&(pt<stamp)
                confirmed=np.isin(candidates,old[0],assume_unique=True)
                position=np.searchsorted(pc,candidates)
                listed=position<len(pc)
                listed[listed]=pc[position[listed]]==candidates[listed]
                listed[listed]=earlier[position[listed]]
                if self.confirmation=='two_frame_v1':
                    confirmed|=listed
                elif listed.any():
                    centers=origin.astype(np.float64)+(np.stack(np.unravel_index(candidates[listed],tuple(int(v) for v in dim)),1)+.5)*size
                    a=centers-pcam[position[listed]];b=centers-camera
                    cosine=np.sum(a*b,1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)
                    confirmed[np.flatnonzero(listed)]|=cosine<=math.cos(math.radians(self.MULTIVIEW_PARALLAX_DEG))
                blocking=candidates[confirmed]
                # Pending: earlier unconfirmed hits keep their first camera so parallax can accrue.
                rest=alive&~np.isin(pc,blocking,assume_unique=True)
                rest_cells,rest_times,rest_cams=pc[rest],pt[rest],pcam[rest]
                if newer and len(rest_cells):
                    keep_pending,_=self._retire(rest_cells,depth,pose,K,origin,size,dim,check)
                    keep_pending|=np.isin(rest_cells,candidates,assume_unique=True)
                    rest_cells,rest_times,rest_cams=rest_cells[keep_pending],rest_times[keep_pending],rest_cams[keep_pending]
                fresh=candidates[~confirmed&~np.isin(candidates,rest_cells,assume_unique=True)]
                pending_cells=np.concatenate([rest_cells,fresh]);order=np.argsort(pending_cells)
                pending=(_owned(pending_cells[order]),
                    _owned(np.concatenate([rest_times,np.full(len(fresh),stamp)])[order]),
                    _owned(np.concatenate([rest_cams,np.repeat(camera[None],len(fresh),0)])[order]))
                confirmation=dict(confirmation=self.confirmation,raw_hit_cell_count=len(hits),
                    supported_hit_cell_count=len(candidates),
                    confirmed_hit_cell_count=len(blocking),pending_cell_count=len(pending[0]))
            cells=np.union1d(retained,blocking)
            if len(cells)>self.max_cells:raise ValueError('local_blocked_cell_capacity')
            stamps=np.empty(len(cells),dtype=np.float64)
            stamps[np.searchsorted(cells,retained)]=times
            stamps[np.searchsorted(cells,blocking)]=stamp
            candidate=(_owned(cells),_owned(stamps),binding,stamp,tokens)
            descriptor_digest=local_obstacle_descriptor_sha256(token)
            descriptor_hashes=dict(self._descriptor_hashes) if not newer else {}
            descriptor_hashes[token]=descriptor_digest
            metadata=dict(commit_sequence=self._commit_metadata['commit_sequence']+1,
                previous_state_sha256=self._commit_metadata['state_sha256'],descriptor_sha256=descriptor_digest,
                hash_schema='local_obstacle_commit_v1',blocked_cell_ids_encoding='sorted_unique_int64_le_c_order',
                **local_obstacle_state_hashes(cells,stamps,grid_header,episode,gravity,
                    measurement_time_s=stamp,descriptor_sha256s=descriptor_hashes.values()))
            descriptor_hashes=MappingProxyType(descriptor_hashes)
            receipt=dict(admitted=True,reason='updated',duplicate=False,source_id=source,
                payload_revision=revision,time_s=stamp,
                source_age_s=now_s-stamp,blocked_cell_count=len(cells),hit_cell_count=len(hits),**confirmation,
                cleared_cell_count=int(np.count_nonzero(~keep & ~np.isin(old[0],hits))),
                same_time_union_only=not newer,independent_safety_observation_commit=True,
                **({'retirement':self.retirement} if self.retirement!='footprint_v1' else {}),
                scope='planner voxel-center constraint; not swept physical body clearance',
                wall_s=time.perf_counter()-started,**phases,**metadata)
            self._check(check,'update_commit')
            if not operands_unchanged():
                raise ValueError('local_operands_or_owner_changed_during_update')
            commit_monotonic_s=time.monotonic()
            final_now=now_s+time.perf_counter()-started
            if not 0 <= final_now-stamp <= self.max_age_s:
                raise ValueError('stale_local_observation_at_update_commit')
            receipt['source_age_s']=final_now-stamp
            metadata.update(commit_monotonic_s=commit_monotonic_s,commit_episode_time_s=final_now)
            receipt.update(commit_monotonic_s=commit_monotonic_s,commit_episode_time_s=final_now)
            self._state,self.last_receipt,self._commit_metadata,self._descriptor_hashes,self._pending=(
                candidate,receipt,metadata,descriptor_hashes,pending)
            return dict(receipt)
        except (ValueError,TypeError,KeyError,OverflowError) as error:
            return self._reject(str(error),started)
        except BaseException:
            self._reject('local_update_cancelled',started)
            raise

    def filter_allowance(self,robot_space,native_occupied,grid_header,now_s,check=None,*,start_prior=None):
        started=time.perf_counter();state=self._state;self._check(check,'allowance_entry')
        reason=self._fresh(grid_header,now_s)
        robot,occupied=np.asarray(robot_space),np.asarray(native_occupied)
        _,_,dim=self._grid(grid_header)
        if robot.dtype!=np.bool_ or occupied.dtype!=np.bool_ or robot.shape!=occupied.shape or robot.shape!=(math.prod(map(int,dim)),):
            raise ValueError('local allowance/native occupied must be complete aligned bool masks')
        result=robot.copy()
        if reason:result[:]=False
        indices=np.flatnonzero(robot)
        blocked=np.isin(indices,self.cell_ids,assume_unique=True)
        reject=occupied[indices]|blocked
        result[indices[reject]]=False
        added=0
        if start_prior is not None:
            if type(start_prior) is not CurrentStartPrior:raise ValueError('invalid_current_start_prior')
            start_prior.validate(grid_header)
            if not reason:
                added=int(not result[start_prior.cell_id]);result[start_prior.cell_id]=True
        self._check(check,'allowance_complete')
        reason=reason or self._fresh(grid_header,now_s+time.perf_counter()-started)
        if self._state is not state:reason='local_ledger_changed_during_allowance'
        if reason:result[:]=False
        receipt=dict(admitted=reason is None,reason=reason,input_allowance_count=len(indices),
            clipped_native_occupied=int(occupied[indices].sum()),clipped_local_hits=int(blocked.sum()),
            output_allowance_count=0 if reason else int(len(indices)-reject.sum())+added,
            current_prior_only_no_trail=True,wall_s=time.perf_counter()-started)
        if start_prior is not None:
            receipt['current_start_prior']=dict(start_prior.receipt(),applied=reason is None)
        return result,receipt

    def check_route(self,points,native_occupied,grid_header,now_s,check=None,*,start_prior=None,body_cells=0,body_local=True,
                    stop_cells=None):
        """body_cells (reactive_v1, 2026-11-05): the route cells dilated by this many cells (Chebyshev) are also
        tested against the native occupied cells and the recent depth hits (the body's clearance, not the centre
        line only: 18 of 30 platform refusals hit occupied cells next to the centre line); ring cells within
        body_cells of the route's start cell are exempt (the vehicle is already there and may leave).

        stop_cells (stop_memory ahead_v1, planning/stop_memory.py): the active platform-stop cells of this grid, held
        outside this ledger's state; a route whose checked supercover (same points, same start-cell exemption)
        contains one is refused (recent_stop_route_supercover, after the native and local-hit reasons)."""
        started=time.perf_counter();state=self._state;self._check(check,'route_entry')
        if type(body_cells) is not int or not 0<=body_cells<=2:raise ValueError('body_cells must be 0, 1 or 2')
        reason=self._fresh(grid_header,now_s)
        result=dict(admitted=False,reason=reason,scope='complete segment voxel supercover; voxel-center path only',
            original_depth_time_s=self.last_measurement_time_s,consumption_time_s=float(now_s),
            checked_cell_count=0,physical_body_clearance=False)
        if start_prior is not None:
            if type(start_prior) is not CurrentStartPrior:raise ValueError('invalid_current_start_prior')
            start_prior.validate(grid_header)
            result['current_start_prior']=dict(start_prior.receipt(),applied=False)
        if not reason:
            origin,size,dim=self._grid(grid_header);occupied=np.asarray(native_occupied)
            if occupied.dtype!=np.bool_ or occupied.shape!=(math.prod(map(int,dim)),):raise ValueError('invalid local route native occupied mask')
            try:cells=segment_supercover(points,origin,size,dim,self.max_route_cells,check,start_prior=start_prior)
            except ValueError as error:result['reason']=str(error)
            else:
                native=occupied[cells];local=np.isin(cells,self.cell_ids,assume_unique=True)
                stop=None if stop_cells is None else np.isin(cells,np.asarray(stop_cells,dtype=np.int64))
                if start_prior is not None:
                    initial=cells==start_prior.cell_id
                    native=native&~initial;local=local&~initial
                    if stop is not None:stop=stop&~initial
                    result['current_start_prior']['applied']=bool(np.any(initial))
                result.update(checked_cell_count=len(cells),native_occupied_conflict_count=int(native.sum()),
                    local_hit_conflict_count=int(local.sum()),conflict_cell_ids=cells[native|local][:16].tolist(),
                    admitted=not np.any(native|local),reason='native_occupied_route_supercover' if np.any(native)
                        else 'recent_local_hit_route_supercover' if np.any(local) else None)
                if stop is not None:
                    result.update(stop_conflict_count=int(stop.sum()),stop_conflict_cell_ids=cells[stop][:16].tolist())
                    if result['admitted'] and np.any(stop):
                        result.update(admitted=False,reason='recent_stop_route_supercover')
                if body_cells and result['admitted']:
                    ring,start_block=body_ring(cells,dim,body_cells,points[0],origin,size)
                    ring=ring[~np.isin(ring,start_block)]
                    ring_native=occupied[ring]
                    # body_local False (dilate_native_v1): the recent depth hits are checked on the centre line only;
                    # 8 s of noisy hits dilated by a 0.2 m cell closed doors and aisles (apartment_1 / interior_0044).
                    ring_local=np.isin(ring,self.cell_ids,assume_unique=True) if body_local else np.zeros(len(ring),bool)
                    hit=ring[ring_native|ring_local]
                    result.update(body_cells=body_cells,body_ring_cell_count=len(ring),body_conflict_count=len(hit),
                        body_native_conflict_count=int(ring_native.sum()),body_local_conflict_count=int(ring_local.sum()),
                        body_conflict_cell_ids=hit[:16].tolist(),physical_body_clearance=True)
                    if len(hit):result.update(admitted=False,reason='native_occupied_body_clearance' if np.any(ring_native)
                        else 'recent_local_hit_body_clearance')
        self._check(check,'route_complete')
        final_now=now_s+time.perf_counter()-started
        final_reason=self._fresh(grid_header,final_now)
        if self._state is not state:final_reason='local_ledger_changed_during_route'
        if final_reason:result.update(admitted=False,reason=final_reason)
        result['consumption_time_s']=final_now
        result['wall_s']=time.perf_counter()-started
        return result


@dataclass(frozen=True)
class CurrentStartPrior:
    """Request-owned single point-camera permission, never observed free evidence."""
    cell_id: int
    cell: tuple
    position: tuple
    _grid: tuple = field(repr=False)
    _pose: bytes = field(repr=False)
    _identity: bytes = field(repr=False)

    def validate(self,header,current_SE3=None,identity=None):
        grid=LocalObstacleLedger._grid(header)
        if tuple(value.tobytes() for value in grid)!=self._grid:
            raise ValueError('current_start_prior_grid_mismatch')
        pose=LocalObstacleLedger._se3(np.frombuffer(self._pose,dtype=float).reshape(4,4))
        key=tuple(map(int,np.floor((pose[:3,3]-grid[0])/grid[1])))
        if (type(self.cell_id) is not int or type(self.cell) is not tuple or type(self.position) is not tuple
                or self.cell!=key or any(k<0 or k>=n for k,n in zip(key,grid[2]))
                or self.cell_id!=int(np.ravel_multi_index(key,tuple(grid[2])))
                or np.asarray(self.position,dtype=float).tobytes()!=pose[:3,3].tobytes()):
            raise ValueError('current_start_prior_fields_mismatch')
        if current_SE3 is not None and LocalObstacleLedger._se3(current_SE3).tobytes()!=self._pose:
            raise ValueError('current_start_prior_pose_mismatch')
        if identity is not None and LocalObstacleLedger._revision(identity)[1]!=hashlib.sha256(self._identity).digest():
            raise ValueError('current_start_prior_identity_mismatch')

    def receipt(self):
        return dict(cell_id=self.cell_id,cell=list(self.cell),position=list(self.position),
            identity_sha256=hashlib.sha256(self._identity).hexdigest(),pose_sha256=hashlib.sha256(self._pose).hexdigest(),
            grid_sha256=hashlib.sha256(b''.join(self._grid)).hexdigest(),
            semantics='unobserved_current_camera_control_prior',observed_free=False,
            contributes_observed_region=False,physical_body_clearance=False,
            scope='initial_contiguous_start_cell_residence_only')


def make_current_start_prior(header,current_SE3,identity_tuple):
    if type(identity_tuple) is not tuple:raise ValueError('current_start_prior_identity_must_be_tuple')
    origin,size,dim=LocalObstacleLedger._grid(header)
    pose=LocalObstacleLedger._se3(current_SE3)
    position=pose[:3,3];key=np.floor((position-origin)/size)
    if np.any(key<0) or np.any(key>=dim):raise ValueError('current_start_prior_outside_grid')
    cell=tuple(map(int,key))
    identity=json.dumps(LocalObstacleLedger._revision(identity_tuple)[0],sort_keys=True,
                        separators=(',',':'),allow_nan=False).encode()
    return CurrentStartPrior(int(np.ravel_multi_index(cell,tuple(dim))),cell,tuple(map(float,position)),
        tuple(value.tobytes() for value in (origin,size,dim)),pose.tobytes(),
        identity)


def body_ring(cells,dim,k,start,origin,size):
    """Cells within k (Chebyshev) of the route cells but not on it, and the block within k of the start cell."""
    dim=np.asarray(dim,dtype=np.int64);keys=np.stack(np.unravel_index(np.asarray(cells,dtype=np.int64),tuple(dim)),1)
    offsets=np.stack(np.meshgrid(*[np.arange(-k,k+1)]*3,indexing='ij'),-1).reshape(-1,3)
    def ids(base):
        near=(base[:,None,:]+offsets[None]).reshape(-1,3)
        near=near[np.all((near>=0)&(near<dim),axis=1)]
        return np.unique(np.ravel_multi_index(near.T,tuple(dim)))
    start_key=np.floor((np.asarray(start,dtype=float)-np.asarray(origin,dtype=float))/np.asarray(size,dtype=float)).astype(np.int64)
    ring=np.setdiff1d(ids(keys),cells,assume_unique=True)
    return ring,ids(start_key[None])


def segment_supercover(points,origin,size,dim,max_cells=65536,check=None,*,start_prior=None):
    """All closed cells touched by every segment, including face/edge contacts."""
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('invalid_local_route_points')
    if start_prior is not None and points[0].tobytes()!=np.asarray(start_prior.position,dtype=float).tobytes():
        raise ValueError('current_start_prior_route_start_mismatch')
    grid=(points-origin)/size;sample=[];budget=0
    departed=False
    segments=zip(grid[:-1],grid[1:]) if len(grid)>1 else [(grid[0],grid[0])]
    for index,(a,b) in enumerate(segments):
        if check is not None and index%32==0:check('local_obstacle_route_segments')
        delta=b-a;crossings=[np.array([0.,1.])]
        span=int(np.ceil(np.abs(delta)).sum())+4
        if span>max_cells or budget+span>max_cells:raise ValueError('local_route_work_capacity')
        budget+=span
        for axis in range(3):
            if abs(delta[axis])<1e-14:continue
            planes=np.arange(math.ceil(min(a[axis],b[axis])-1e-9),math.floor(max(a[axis],b[axis])+1e-9)+1)
            t=(planes-a[axis])/delta[axis]
            crossings.append(t[(t>0)&(t<1)])
        t=np.unique(np.concatenate(crossings));mid=(t[:-1]+t[1:])*.5
        times=np.concatenate((t,mid))
        if start_prior is not None:times.sort()
        samples=a+times[:,None]*delta
        if start_prior is not None:
            # Same closed-cell tolerance as the supercover below; adjacent cells
            # remain in the complete conflict inventory, including boundary hits.
            contact=np.all((samples>=np.asarray(start_prior.cell)-1e-8)&
                           (samples<=np.asarray(start_prior.cell)+1+1e-8),axis=1)
            outside=np.flatnonzero(~contact)
            if (departed and np.any(contact)) or (len(outside) and np.any(contact[outside[0]+1:])):
                raise ValueError('current_start_prior_route_recontact')
            departed=departed or bool(len(outside))
        sample.append(samples)
    p=np.vstack(sample);rounded=np.rint(p);boundary=np.abs(p-rounded)<=1e-8
    base=np.floor(p).astype(np.int64);cells=[]
    for bits in ((x,y,z) for x in (0,1) for y in (0,1) for z in (0,1)):
        keys=np.where(boundary,rounded.astype(np.int64)-1+bits,base)
        if np.any(keys<0) or np.any(keys>=dim):raise ValueError('local_route_touches_outside_grid')
        cells.append((keys[:,0]*dim[1]+keys[:,1])*dim[2]+keys[:,2])
    result=np.unique(np.concatenate(cells))
    if len(result)>max_cells:raise ValueError('local_route_cell_capacity')
    return result
