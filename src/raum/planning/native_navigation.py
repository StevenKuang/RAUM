"""Private native graph history for an explicit original-planning control.

Geometry and observation arrays remain shared read-only. Only the native graph
is copied and subsequently owned by the single planning thread. No observation
or free-space authority is created by this adapter.
"""
import copy
import threading
import numpy as np


def _array(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.asarray(value)


def _grid(voxel):
    bounds,size,dim=(_array(getattr(voxel,key)) for key in ('bbox','size','dim'))
    if (bounds.shape!=(2,3) or size.shape!=(3,) or dim.shape!=(3,)
            or not all(np.isfinite(v).all() for v in (bounds,size,dim))
            or np.any(bounds[1]<=bounds[0]) or np.any(size<=0) or np.any(dim<=0)
            or np.any(dim!=np.floor(dim))):
        raise ValueError('Invalid actual native navigation grid')
    values=dict(bounds=bounds.tolist(),size_m=size.tolist(),dimensions=dim.astype(int).tolist())
    identity=(tuple(bounds.reshape(-1)),tuple(size),tuple(dim),type(voxel),type(voxel.graph))
    return identity,values


def _gauge(value):
    if (not isinstance(value,(tuple,list)) or len(value)!=3
            or any(type(x) is not str or not x for x in value[:2])
            or type(value[2]) is not int or value[2]<0):
        raise ValueError('Expected exact episode/estimator-instance/gauge-generation identity')
    return tuple(value)


class NativeNavigationHistory:
    """One owner, one private incremental graph; never mutate a cache graph.

    checkout does not run update_graph. The unmodified native planner does so on
    the returned true VoxelMap. Its robot-space allowance remains planning-only.
    Any actual gauge/grid/type change starts from a deep copy of the new source
    graph. Repeated same-grid/gauge calls retain the previous native mutations.
    """
    def __init__(self):
        self._owner=None;self._gauge=None;self._grid=None;self._graph=None
        self._lock=threading.Lock();self._checkouts=0

    def checkout(self,evidence,*,gauge_identity):
        with self._lock:
            current=threading.get_ident()
            if self._owner is not None and self._owner!=current:
                raise RuntimeError('Native navigation history requires its original planner owner thread')
            gauge=_gauge(gauge_identity);voxel=evidence.voxel_map
            grid,header=_grid(voxel)
            reason=('initial' if self._graph is None else 'gauge_changed' if gauge!=self._gauge
                    else 'grid_or_native_type_changed' if grid!=self._grid else None)
            if reason is not None:
                graph=copy.deepcopy(voxel.graph)
                if type(graph) is not type(voxel.graph) or graph is voxel.graph:
                    raise ValueError('Native graph copy did not retain private original class')
                self._graph=graph
            self._owner=current;self._gauge=gauge;self._grid=grid;self._checkouts+=1
            request=copy.copy(voxel);request.graph=self._graph
            if type(request) is not type(voxel) or request is voxel:
                raise ValueError('Native VoxelMap request copy changed class/ownership')
            receipt=dict(schema='native_navigation_history_checkout_v1',checkout=self._checkouts,
                owner_thread=current,gauge_identity=list(gauge),grid=header,reset=reason is not None,
                reset_reason=reason,incremental_history_reused=reason is None,
                native_voxel_class=type(voxel).__module__+'.'+type(voxel).__qualname__,
                native_graph_class=type(voxel.graph).__module__+'.'+type(voxel.graph).__qualname__,
                graph_nodes_before_plan=len(self._graph.dense_graph),
                observation_arrays_copied=0,observation_masks_changed=False,
                source_graph_shared=False,robot_space_semantics='Original native planning allowance, never an observed-free measurement')
            return request,receipt
