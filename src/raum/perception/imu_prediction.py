"""Bounded pure-NumPy prediction from a completed inertial base.

This validates mathematical inputs, not producer/received-prefix authenticity.
It supplies conditional increment noise, never a total pose-error certificate.
"""
import hashlib
import json
import math
from collections.abc import Mapping
from types import MappingProxyType
import time

import numpy as np

BASE_SCHEMA = 'activebench_completed_inertial_base_v1'
SCHEMA = 'activebench_imu_pose_prediction_v1'
CONVENTION = 'T_ab_maps_b_to_a; camera_opencv; seconds; gyro_rad_s; accel_m_s2; velocity_world_body'
NOISE_KEYS = ('frequency','gyroscope_noise_density','accelerometer_noise_density','gyroscope_random_walk','accelerometer_random_walk')
AUX_KEYS = ('R_world_gravity','gravity_initial_m_s2','gravity_world_m_s2','T_camera_body')
BASE_KEYS = {'schema','native_revision','episode_id','native_child_pid','keyframe_slot','source_id','source_index','source_time_s',
    'input_watermark_s','inertial_ba_steps','T_world_camera','velocity_world_body_m_s','gyro_bias_body_rad_s','acc_bias_body_m_s2',
    'T_camera_body','R_world_gravity','gravity_initial_m_s2','gravity_world_m_s2','calibration_sha256','noise','native_options',
    'state_storage_dtype','native_aux_dtypes','base_covariance_available','convention'}
MAX_ROWS = 204
MAX_GAP_S = .010000001


def _require(value,message):
    if not value:raise ValueError(message)


def _number(value,name):
    _require(isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,(bool,np.bool_))
             and math.isfinite(value),name+' must be a finite nonboolean number')
    return float(value)


def _json_bytes(value,check_cancel=None):
    """Bound traversal before serialization; retain literal JSON numeric types."""
    nodes=0
    def visit(item,depth=0):
        nonlocal nodes
        nodes+=1
        _require(nodes<=4096 and depth<=32,'base/calibration JSON bound')
        if check_cancel is not None and nodes%32==0:check_cancel()
        if isinstance(item,Mapping):
            _require(len(item)<=256 and all(type(k) is str and len(k)<=512 for k in item),'JSON mapping keys/bound')
            return {k:visit(v,depth+1) for k,v in item.items()}
        if isinstance(item,(list,tuple)):
            _require(len(item)<=256,'JSON sequence bound')
            return [visit(v,depth+1) for v in item]
        if type(item) is str:_require(len(item)<=8192,'JSON string bound');return item
        _require(item is None or type(item) in (int,float,bool),'expected JSON-native base/calibration values')
        if type(item) in (int,float):_require(math.isfinite(item),'nonfinite JSON value')
        return item
    result=json.dumps(visit(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    _require(len(result)<=65536,'base/calibration JSON bytes bound')
    return result


def calibration_sha256(calibration):
    return hashlib.sha256(_json_bytes(calibration)).hexdigest()


def _array(value,shape,name):
    a=np.asarray(value)
    _require(a.shape==shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),name+' finite numeric shape')
    return a.astype(np.float64)


def _rotation(value,name):
    r=_array(value,(3,3),name)
    _require(np.allclose(r.T@r,np.eye(3),rtol=0,atol=1e-4) and abs(np.linalg.det(r)-1)<=1e-4,name+' must be SO3 within native storage tolerance')
    return r


def _se3(value,name):
    t=_array(value,(4,4),name)
    _require(np.array_equal(t[3],[0,0,0,1]),name+' homogeneous row')
    _rotation(t[:3,:3],name+' rotation')
    return t


def _freeze(value):
    if isinstance(value,np.ndarray):return np.frombuffer(value.tobytes(order='C'),dtype=value.dtype).reshape(value.shape)
    if isinstance(value,dict):return MappingProxyType({k:_freeze(v) for k,v in value.items()})
    if isinstance(value,list):return tuple(_freeze(v) for v in value)
    return value


def _hat(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def _exp(v):
    theta=float(np.linalg.norm(v));w=_hat(v);squared=theta*theta
    if theta<1e-8:
        a=1-squared/6+squared*squared/120;b=.5-squared/24+squared*squared/720
    else:a=math.sin(theta)/theta;b=2*(math.sin(theta/2)/theta)**2
    return np.eye(3)+a*w+b*(w@w)


def _right_j(v):
    theta=float(np.linalg.norm(v))
    if theta<1e-5:return np.eye(3)  # Exact held corrected native branch.
    w=_hat(v);squared=theta*theta
    return np.eye(3)-w*((1-math.cos(theta))/squared)+(w@w)*((theta-math.sin(theta))/(squared*theta))


def _average(left,right,base,target,first,last):
    t0,t1=left[0],right[0];tab=t1-t0
    if first and last and target<t1:
        alpha0=(base-t0)/tab;alpha1=(target-t0)/tab
        return target-base,left[1:]+(right[1:]-left[1:])*(.5*(alpha0+alpha1)),'corrected_single_pair'
    if first:
        tini=t0-base
        return tini+tab,(left[1:]+right[1:]-(right[1:]-left[1:])*(tini/tab))*.5,'first'
    if last:
        tend=target-t1
        return tab+tend,(left[1:]+right[1:]+(right[1:]-left[1:])*(tend/tab))*.5,'last'
    return tab,(left[1:]+right[1:])*.5,'interior'


def _validate(base,calibration,check_cancel):
    base_bytes=_json_bytes(base,check_cancel);cal_bytes=_json_bytes(calibration,check_cancel)
    b=json.loads(base_bytes);c=json.loads(cal_bytes)
    _require(set(b)==BASE_KEYS and b['schema']==BASE_SCHEMA,'completed inertial base schema/fields')
    for name,minimum in (('native_revision',1),('native_child_pid',1),('keyframe_slot',0),('source_index',0),('inertial_ba_steps',1)):
        _require(type(b[name]) is int and minimum<=b[name]<=2**31-1,name+' integer range')
    _require(type(b['episode_id']) is str and 0<len(b['episode_id'])<=256,'episode identity')
    _require(b['source_id']=='stream:%06d'%b['source_index'],'source/index identity')
    stamp=_number(b['source_time_s'],'source time');watermark=_number(b['input_watermark_s'],'input watermark')
    _require(0<=stamp<=watermark,'base source/input chronology')
    _require(b['state_storage_dtype']=='float32' and b['base_covariance_available'] is False and b['convention']==CONVENTION,'base precision/covariance/convention')
    _require(isinstance(b['native_aux_dtypes'],dict) and set(b['native_aux_dtypes'])==set(AUX_KEYS),'auxiliary dtype fields')
    for value in b['native_aux_dtypes'].values():_require(value in ('float32','float64'),'native auxiliary floating dtype')
    pose=_se3(b['T_world_camera'],'T_world_camera');tcb=_se3(b['T_camera_body'],'T_camera_body')
    rwg=_rotation(b['R_world_gravity'],'R_world_gravity')
    initial=_array(b['gravity_initial_m_s2'],(3,),'gravity_initial_m_s2');gravity=_array(b['gravity_world_m_s2'],(3,),'gravity_world_m_s2')
    _require(np.linalg.norm(initial)>0 and np.allclose(rwg@initial,gravity,rtol=1e-6,atol=1e-6),'native gravity coherence')
    for key in ('velocity_world_body_m_s','gyro_bias_body_rad_s','acc_bias_body_m_s2'):_array(b[key],(3,),key)
    _require(b['calibration_sha256']==hashlib.sha256(cal_bytes).hexdigest(),'calibration canonical SHA mismatch')
    for key,value in (('sensor_frame','camera_opencv'),('time_unit','seconds'),('gyro_unit','rad/s'),('accel_unit','m/s^2')):
        _require(c.get(key)==value,'calibration '+key)
    _require(c.get('imu_is_si_seconds') is True and np.array_equal(_se3(c['T_camera_body'],'calibrated T_camera_body'),tcb),'calibration SI/extrinsic')
    _require(isinstance(b['noise'],dict) and set(b['noise'])==set(NOISE_KEYS),'noise fields')
    for key in NOISE_KEYS:
        noise=_number(b['noise'][key],'noise '+key);declared=_number(c['config'][key],'calibration noise '+key)
        _require(noise==declared and (noise==100 if key=='frequency' else noise>=0),'actual/calibrated noise mismatch '+key)
    options=b['native_options']
    _require(isinstance(options,dict) and set(options)=={'use_uniform_imu_weights','fix_bias_after_init','imu_is_si_seconds'}
             and all(type(v) is bool for v in options.values()) and options['imu_is_si_seconds'] is True,'native options')
    return b,c,base_bytes,cal_bytes,pose,tcb,gravity


def validate_imu_base(base,*,calibration,check_cancel=None):
    """Return an immutable, fully math-validated base without IMU integration.

    This is not producer/process/snapshot authentication. The caller separately
    binds the export to its actual committed publication and native owner.
    """
    if check_cancel is not None:check_cancel()
    validated=_validate(base,calibration,check_cancel)[0]
    if check_cancel is not None:check_cancel()
    return _freeze(validated)


# Longest IMU-only propagation from a completed native base. While flying, the
# native base is often >1 s old by the time a new frame arrives.
IMU_PREDICTION_HORIZON_S = 2.0
IMU_PREDICTION_MAX_ROWS = 404  # 100 Hz rows bracketing the horizon


def predict_imu_pose(base,imu_rows,*,target_time_s,calibration,max_base_age_s=IMU_PREDICTION_HORIZON_S,check_cancel=None):
    """Predict without extrapolation; caller separately authenticates receipt times.

    Input rows must be a bounded real numeric NumPy Nx7 array. They are copied to
    private immutable bytes before arithmetic. A supplied right endpoint may be
    later than target only if the caller already received that actual row.
    """
    started=time.perf_counter();cpu=time.process_time();cancel_checks=0
    def check():
        nonlocal cancel_checks
        cancel_checks+=1
        if check_cancel is not None:check_cancel()
    check()
    horizon=_number(max_base_age_s,'max_base_age_s');target=_number(target_time_s,'target_time_s')
    _require(0<horizon<=IMU_PREDICTION_HORIZON_S,'maximum base age must be positive and within the prediction horizon')
    b,c,base_bytes,cal_bytes,pose,tcb,gravity=_validate(base,calibration,check)
    base_time=float(b['source_time_s']);duration=target-base_time
    _require(0<=duration<=horizon,'target precedes base or exceeds bounded horizon')
    _require(isinstance(imu_rows,np.ndarray) and imu_rows.ndim==2 and imu_rows.shape[1]==7 and len(imu_rows)<=MAX_ROWS
             and imu_rows.dtype.kind in 'fi' and imu_rows.dtype.itemsize<=8,'bounded real numeric Nx7 IMU required')
    check();raw=np.frombuffer(imu_rows.tobytes(order='C'),dtype=imu_rows.dtype).reshape(imu_rows.shape)
    _require(np.isfinite(raw).all(),'nonfinite IMU rows')
    rows=raw.astype(np.float64);times=rows[:,0];gaps=np.diff(times)
    _require(np.all(times>=0) and np.all(gaps>0) and np.all(gaps<=MAX_GAP_S),'IMU timestamps must increase without missing/gapped rows')
    received_hash=hashlib.sha256(_json_bytes(dict(dtype=raw.dtype.str,shape=list(raw.shape)))+raw.tobytes()).hexdigest()
    if duration>0:
        _require(len(rows)>=2 and times[0]<=base_time and times[-1]>=target,'missing received endpoint bracket; extrapolation forbidden')
        left=int(np.searchsorted(times,base_time,side='right')-1);right=int(np.searchsorted(times,target,side='left'))
        _require(0<=left<right<len(rows),'received bracket index bounds')
        used=rows[left:right+1];used_raw=raw[left:right+1]
        endpoints=dict(base=dict(row_indices=[left,left+1],times_s=[float(times[left]),float(times[left+1])],fraction=float((base_time-times[left])/(times[left+1]-times[left]))),
                       target=dict(row_indices=[right-1,right],times_s=[float(times[right-1]),float(times[right])],fraction=float((target-times[right-1])/(times[right]-times[right-1]))))
    else:left=right=None;used=rows[:0];used_raw=raw[:0];endpoints=None
    used_header=dict(dtype=raw.dtype.str,shape=list(used_raw.shape),base_time_s=b['source_time_s'],target_time_s=target_time_s if type(target_time_s) in (int,float) else target)
    used_hash=hashlib.sha256(_json_bytes(used_header)+used_raw.tobytes()).hexdigest()
    noise=b['noise'];frequency=float(noise['frequency']);root=math.sqrt(frequency)
    measurement=np.diag([float(noise['gyroscope_noise_density']*root)**2]*3+[float(noise['accelerometer_noise_density']*root)**2]*3)
    walk=np.diag([float(noise['gyroscope_random_walk']/root)**2]*3+[float(noise['accelerometer_random_walk']/root)**2]*3)
    bg=np.asarray(b['gyro_bias_body_rad_s']);ba=np.asarray(b['acc_bias_body_m_s2'])
    rotation=np.eye(3);velocity=np.zeros(3);position=np.zeros(3);covariance=np.zeros((15,15));integrated=0.;steps=[]
    for index in range(len(used)-1):
        check();dt,average,branch=_average(used[index],used[index+1],base_time,target,index==0,index==len(used)-2)
        _require(dt>0 and math.isfinite(dt),'nonpositive integration step')
        integrated+=dt;gyro=average[:3]-bg;acc=average[3:]-ba;previous=rotation.copy();acc_w=previous@acc
        half_dt_sq=.5*(dt*dt);delta=_exp(dt*gyro);jacobian=_right_j(dt*gyro)
        position+=velocity*dt;position+=acc_w*half_dt_sq;velocity+=acc_w*dt;rotation=rotation@delta
        a=np.eye(9);a[:3,:3]=delta.T;a[3:6,:3]=-(previous*dt)@_hat(acc);a[6:9,:3]=-(previous*half_dt_sq)@_hat(acc);a[6:9,3:6]=np.eye(3)*dt
        bn=np.zeros((9,6));bn[:3,:3]=jacobian*dt;bn[3:6,3:]=previous*dt;bn[6:9,3:]=previous*half_dt_sq
        covariance[:9,:9]=a@covariance[:9,:9]@a.T+bn@measurement@bn.T;covariance[9:,9:]+=walk
        steps.append(dict(raw_pair_indices=[left+index,left+index+1],dt_s=float(dt),endpoint_branch=branch,rightJ_identity=bool(np.linalg.norm(dt*gyro)<1e-5)))
    check();_require(abs(integrated-duration)<=1e-12,'literal interval/integrated dT mismatch')
    _require(np.isfinite(covariance).all(),'nonfinite process covariance')
    asymmetry=float(np.max(np.abs(covariance-covariance.T)));eigenvalues=np.linalg.eigvalsh(covariance)
    lower=-1e-12*max(1.,float(np.max(np.abs(eigenvalues))))
    _require(asymmetry<=1e-12 and eigenvalues[0]>=lower,'conditional covariance symmetry/PSD failed')
    if duration==0:predicted=pose.copy();world_velocity=np.asarray(b['velocity_world_body_m_s'],dtype=float).copy()
    else:
        body=pose@tcb;r0=body[:3,:3];p0=body[:3,3];v0=np.asarray(b['velocity_world_body_m_s'],dtype=float)
        future=np.eye(4);future[:3,:3]=r0@rotation;future[:3,3]=p0+v0*duration+.5*gravity*duration**2+r0@position
        predicted=future@np.linalg.inv(tcb);world_velocity=v0+gravity*duration+r0@velocity
    _require(np.isfinite(predicted).all() and np.isfinite(world_velocity).all(),'nonfinite prediction')
    check()
    return _freeze(dict(schema=SCHEMA,pose_kind='imu_propagated',no_new_observation=duration==0,
        new_inertial_prediction=duration>0,T_world_camera=predicted,velocity_world_body_m_s=world_velocity,
        delta_rotation=rotation,delta_velocity=velocity,delta_position=position,dT=duration,
        base_time_s=base_time,target_time_s=target,base_age_s=duration,conditional_process_covariance=covariance,
        conditional_covariance_state_order=['rotation','velocity','position','gyro_bias','acc_bias'],base_covariance_available=False,
        uncertainty_assumptions=dict(conditional_on_fixed_base_pose_velocity_bias_gravity=True,base_and_cross_covariance_unavailable=True,
            covariance_frame='native mixed tangent: right-local endpoint rotation error; velocity/position increments in base-body axes; bias errors in body sensor axes',
            no_total_pose_error_bound=True,no_information_matrix_inversion=True,nominal_bias_walk_per_integrated_raw_pair=True),
        calibration_sha256=hashlib.sha256(cal_bytes).hexdigest(),base_sha256=hashlib.sha256(base_bytes).hexdigest(),
        received_imu_sha256=received_hash,used_interval_sha256=used_hash,
        used_row_indices=list(range(left,right+1)) if left is not None else [],used_interval_rows=used_raw,
        endpoints=endpoints,received_right_support_time_s=float(times[right]) if right is not None else None,
        source_base_ref=dict(episode_id=b['episode_id'],native_revision=b['native_revision'],native_child_pid=b['native_child_pid'],
            source_id=b['source_id'],source_index=b['source_index'],keyframe_slot=b['keyframe_slot']),
        provenance=dict(pure_math_only=True,producer_authentication_established=False,received_host_availability_authenticated=False,
            no_visual_tracking_or_geometry_credit=True,integration_performed=duration>0),
        diagnostics=dict(steps=steps,integrated_dT_s=integrated,received_rows=len(raw),used_rows=len(used),
            covariance_max_asymmetry=asymmetry,covariance_min_eigenvalue=float(eigenvalues[0]),covariance_psd_lower_bound=lower,
            cancellation_checks=cancel_checks,wall_s=time.perf_counter()-started,process_cpu_s=time.process_time()-cpu)))
