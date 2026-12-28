"""Explicit estimator-gravity-frame planning prior, never observed free space."""
import numpy as np

_DEFAULT=((-10.,-10.,-4.),(10.,10.,4.))


def _has_bool(value):
    if isinstance(value,(bool,np.bool_)):return True
    if isinstance(value,(list,tuple,np.ndarray)):
        return any(_has_bool(item)for item in value) if np.ndim(value)>0 else isinstance(value.item(),(bool,np.bool_))
    return False


def normalize_planning_volume(value=None):
    value=_DEFAULT if value is None else value
    try:
        if _has_bool(value):raise ValueError('Boolean planning bounds are not coordinates')
        array=np.asarray(value)
        if array.shape!=(2,3)or array.dtype.kind not in 'iuf':raise ValueError('Planning volume must be numeric 2x3 bounds')
        array=array.astype(np.float64)
        if not np.isfinite(array).all()or not np.all(array[1]>array[0]):raise ValueError('Planning volume needs finite ordered noncollapsed bounds')
        return array.tolist()
    except (TypeError,OverflowError)as exc:
        raise ValueError('Invalid planning volume')from exc


def is_default_planning_volume(value):
    return normalize_planning_volume(value)==[list(row)for row in _DEFAULT]


def within_planning_volume(position,volume):
    bounds=np.asarray(normalize_planning_volume(volume))
    try:
        if _has_bool(position):return False
        point=np.asarray(position)
        return bool(point.shape==(3,)and point.dtype.kind in 'iuf'and np.isfinite(point).all()
                    and np.all(point>=bounds[0])and np.all(point<bounds[1]))
    except (TypeError,ValueError):return False
