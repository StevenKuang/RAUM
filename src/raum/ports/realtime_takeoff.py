from dataclasses import dataclass

import math

from types import MappingProxyType

CAPABILITY = 'continuous_takeoff_control_v1'

YAW_CONVENTION = 'camera_pose_world_yaw_pitch_v1'

PROFILE_IDS = ('takeoff_020m_6s_v1', 'takeoff_020m_4s_v1',
               'takeoff_020m_4s_cw_v1', 'vertical_cycle_040_020_4s_cw_v1')

EXTENDED_PROFILE_ID = 'takeoff_020m_4s_yaw720_40s_v1'

VERTICAL_ONLY_PROFILE_ID = 'vertical_cycle_040_020_4s_v1'

VERTICAL_X4_PROFILE_ID = 'vertical_cycle_x4_040_020_4s_v1'
TALL_PROFILE_ID = 'vertical_cycle_100_040_4s_cw_v1'
# Ends back at the start height: the planner's start-cell prior covers the post-takeoff
# camera (the tall profile above ended 0.4 m up, outside any observed free cell).
TALL_RETURN_PROFILE_ID = 'vertical_cycle_100_040_000_4s_cw_v1'
# Smaller return-to-start cycles: the takeoff fallback ladder below the tall cycle when
# the start has less headroom (e.g. a start on a table, or a low ceiling).
MID_RETURN_PROFILE_ID = 'vertical_cycle_070_030_000_4s_cw_v1'
SMALL_RETURN_PROFILE_ID = 'vertical_cycle_040_020_000_4s_cw_v1'
MIXED_AXIS_PROFILE_ID = 'mixed_axis_100_040_020_21s_cw_v1'
PITCH_EXCITATION_PROFILE_ID = 'vertical_cycle_100_040_pitch10_21s_cw_v1'

ALL_PROFILE_IDS = PROFILE_IDS + (EXTENDED_PROFILE_ID, VERTICAL_ONLY_PROFILE_ID, VERTICAL_X4_PROFILE_ID, TALL_PROFILE_ID,
                                  TALL_RETURN_PROFILE_ID, MID_RETURN_PROFILE_ID, SMALL_RETURN_PROFILE_ID, MIXED_AXIS_PROFILE_ID, PITCH_EXCITATION_PROFILE_ID)

@dataclass(frozen=True)
class TakeoffControlReply:
    kind: str
    trajectory_id: str = None
    profile: str = None
    sequence: int = None

    def __post_init__(self):
        expected = {'takeoff_start': {'trajectory_id','profile'}, 'takeoff_renew': {'trajectory_id','sequence'},
                    'takeoff_cancel': {'trajectory_id'}, 'takeoff_return': {'trajectory_id'}, 'no_command': set()}
        if not isinstance(self.kind,str) or self.kind not in expected:
            raise ValueError('unsupported takeoff control kind')
        if {k for k in ('trajectory_id','profile','sequence') if getattr(self,k) is not None} != expected[self.kind]:
            raise ValueError('takeoff control fields do not match kind')
        if self.trajectory_id is not None and (not isinstance(self.trajectory_id,str) or not self.trajectory_id):
            raise ValueError('trajectory_id must be nonempty string')
        if self.profile is not None and self.profile not in ALL_PROFILE_IDS:
            raise ValueError('unknown takeoff profile')
        if self.sequence is not None and (isinstance(self.sequence,bool) or not isinstance(self.sequence,int) or self.sequence < 1):
            raise ValueError('takeoff renewal sequence must be positive integer')

    @classmethod
    def start(cls, trajectory_id, profile='takeoff_020m_6s_v1'): return cls('takeoff_start',trajectory_id,profile)
    @classmethod
    def renew(cls, trajectory_id, sequence): return cls('takeoff_renew',trajectory_id,sequence=sequence)
    @classmethod
    def no_command(cls): return cls('no_command')
    @classmethod
    def cancel(cls, trajectory_id): return cls('takeoff_cancel',trajectory_id)
    @classmethod
    def return_to_origin(cls, trajectory_id):
        """After the takeoff `trajectory_id` ended: one smooth vertical leg back to the takeoff origin height."""
        return cls('takeoff_return',trajectory_id)
    def to_dict(self): return {k:v for k,v in vars(self).items() if v is not None}
    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload,dict) or 'kind' not in payload or set(payload)-{'kind','trajectory_id','profile','sequence'} or any(v is None for v in payload.values()):
            raise ValueError('takeoff control needs exact nonnull fields')
        return cls(**payload)

@dataclass(frozen=True)
class TakeoffProfile:
    profile_id: str
    lift_duration_s: float
    height_m: float = .2
    rest_s: float = 2.
    yaw_duration_s: float = 19.
    duration_s: float = 21.

    @property
    def peak_vertical_speed(self): return self.height_m*1.875/self.lift_duration_s
    @property
    def peak_yaw_rate(self): return math.radians(20.)
    def to_dict(self):
        return dict(vars(self),peak_vertical_speed_m_s=self.peak_vertical_speed,
                    peak_vertical_acceleration_m_s2=self.height_m*10*math.sqrt(3)/3/self.lift_duration_s**2,
                    peak_yaw_rate_rad_s=self.peak_yaw_rate,peak_yaw_acceleration_rad_s2=math.radians(30.),
                    world_up_axis='+Y',yaw_convention=YAW_CONVENTION)
    def state(self, elapsed):
        if not math.isfinite(elapsed): raise ValueError('takeoff elapsed must be finite')
        tau=float(elapsed)-self.rest_s
        u=min(1.,max(0.,tau/self.lift_duration_s))
        q=u**3*(10+u*(-15+6*u))
        height=self.height_m*q
        vertical_v=self.height_m*30*u*u*(1-u)**2/self.lift_duration_s
        vertical_a=self.height_m*60*u*(1-u)*(1-2*u)/self.lift_duration_s**2
        if tau<=0:
            yaw=yaw_v=yaw_a=0.
        elif tau<1:
            yaw=20*(tau**3-.5*tau**4);yaw_v=20*(3*tau*tau-2*tau**3);yaw_a=120*tau*(1-tau)
        elif tau<18:
            yaw=10+20*(tau-1);yaw_v=20.;yaw_a=0.
        elif tau<19:
            v=tau-18
            yaw=350+20*(v-v**3+.5*v**4);yaw_v=20*(1-3*v*v+2*v**3);yaw_a=-120*v*(1-v)
        else:
            yaw=360.;yaw_v=yaw_a=0.
        return dict(height_m=height,vertical_velocity_m_s=vertical_v,vertical_acceleration_m_s2=vertical_a,
                    yaw_rad=math.radians(yaw),yaw_rate_rad_s=math.radians(yaw_v),yaw_acceleration_rad_s2=math.radians(yaw_a))

@dataclass(frozen=True)
class ClockwiseTakeoffProfile(TakeoffProfile):
    """The historical lift with the physically clockwise world +Y yaw sign."""
    def state(self, elapsed):
        result = super().state(elapsed)
        for key in ('yaw_rad', 'yaw_rate_rad_s', 'yaw_acceleration_rad_s2'):
            result[key] = -result[key]
        return result

    def to_dict(self):
        return dict(super().to_dict(), yaw_direction='clockwise_from_positive_Y',
                    yaw_sign=-1, total_vertical_travel_m=self.height_m)

@dataclass(frozen=True)
class VerticalCycleProfile(ClockwiseTakeoffProfile):
    """Four C2 quintic legs; turning heights are never estimator inputs."""
    height_knots = ((2., 0.), (6., .4), (10., .2), (14., .4), (18., .2))
    total_vertical_travel_m = 1.

    @property
    def peak_vertical_speed(self): return .4 * 1.875 / 4.

    def state(self, elapsed):
        result = super().state(elapsed)
        height, velocity, acceleration = 0., 0., 0.
        for (start, left), (end, right) in zip(self.height_knots[:-1], self.height_knots[1:]):
            if elapsed >= end:
                height = right
                continue
            if elapsed > start:
                u = (float(elapsed) - start) / (end - start)
                delta = right - left
                height = left + delta * u**3 * (10 + u * (-15 + 6*u))
                velocity = delta * 30*u*u*(1-u)**2 / (end-start)
                acceleration = delta * 60*u*(1-u)*(1-2*u) / (end-start)**2
            break
        result.update(height_m=height, vertical_velocity_m_s=velocity,
                      vertical_acceleration_m_s2=acceleration)
        return result

    def to_dict(self):
        return dict(super().to_dict(), height_knots_s_m=[list(k) for k in self.height_knots],
                    max_height_m=.4, total_vertical_travel_m=self.total_vertical_travel_m,
                    peak_vertical_acceleration_m_s2=.4*10*math.sqrt(3)/3/4.**2)

PROFILES = MappingProxyType({
    PROFILE_IDS[0]: TakeoffProfile(PROFILE_IDS[0], 6.),
    PROFILE_IDS[1]: TakeoffProfile(PROFILE_IDS[1], 4.),
    PROFILE_IDS[2]: ClockwiseTakeoffProfile(PROFILE_IDS[2], 4.),
    PROFILE_IDS[3]: VerticalCycleProfile(PROFILE_IDS[3], 4.),
})

@dataclass(frozen=True)
class ExtendedYawTakeoffProfile(TakeoffProfile):
    """Exact H4 prefix, then a second positive 19-second C2 yaw sweep."""
    yaw_duration_s: float = 38.
    duration_s: float = 40.

    def state(self, elapsed):
        original = PROFILES[PROFILE_IDS[1]]
        if elapsed <= original.duration_s:
            return original.state(elapsed)
        result = original.state(original.duration_s)
        # Start the old yaw law at its end-of-rest boundary, without a new rest.
        appended = original.state(float(elapsed) - original.duration_s + original.rest_s)
        for key in ('yaw_rad', 'yaw_rate_rad_s', 'yaw_acceleration_rad_s2'):
            result[key] = appended[key] + (result[key] if key == 'yaw_rad' else 0.)
        return result

    def to_dict(self):
        original = PROFILES[PROFILE_IDS[1]]
        return dict(super().to_dict(), prefix_profile_id=original.profile_id,
                    prefix_duration_s=original.duration_s, prefix_parameters=original.to_dict(),
                    appended_yaw_duration_s=original.yaw_duration_s,
                    total_yaw_rad=4*math.pi, yaw_direction='positive_world_Y', yaw_sign=1,
                    total_vertical_travel_m=self.height_m)

@dataclass(frozen=True)
class VerticalOnlyCycleProfile(VerticalCycleProfile):
    """The same vertical cycle without any yaw; it ends with the last leg."""
    yaw_duration_s: float = 0.
    duration_s: float = 18.

    @property
    def peak_yaw_rate(self): return 0.

    def state(self, elapsed):
        result = super().state(elapsed)
        result.update(yaw_rad=0., yaw_rate_rad_s=0., yaw_acceleration_rad_s2=0.)
        return result

    def to_dict(self):
        return dict(super().to_dict(), peak_yaw_acceleration_rad_s2=0.,
                    yaw_direction=None, yaw_sign=0)

@dataclass(frozen=True)
class VerticalX4CycleProfile(VerticalOnlyCycleProfile):
    """Four up/down cycles without yaw: the alternating vertical acceleration
    separates accelerometer bias from metric scale for inertial initialization."""
    height_knots = ((2., 0.), (6., .4), (10., .2), (14., .4), (18., .2), (22., .4), (26., .2), (30., .4), (34., .2))
    total_vertical_travel_m = 1.8
    duration_s: float = 34.

@dataclass(frozen=True)
class TallVerticalCycleProfile(VerticalCycleProfile):
    """The clockwise vertical cycle with 2.5x the strokes (1.0/0.4 m turning heights):
    2.8 m of vertical travel for inertial scale; peak speed 0.47 m/s within 0.5 m/s."""
    height_knots = ((2., 0.), (6., 1.), (10., .4), (14., 1.), (18., .4))
    total_vertical_travel_m = 2.8

    @property
    def peak_vertical_speed(self): return 1. * 1.875 / 4.

    def to_dict(self):
        return dict(super().to_dict(), max_height_m=1., peak_vertical_speed_m_s=self.peak_vertical_speed,
                    peak_vertical_acceleration_m_s2=1.*10*math.sqrt(3)/3/4.**2)


@dataclass(frozen=True)
class TallReturnCycleProfile(TallVerticalCycleProfile):
    """The tall cycle whose last leg returns to the start height (3.2 m of travel)."""
    height_knots = ((2., 0.), (6., 1.), (10., .4), (14., 1.), (18., 0.))
    total_vertical_travel_m = 3.2


@dataclass(frozen=True)
class MidReturnCycleProfile(TallVerticalCycleProfile):
    """0.7/0.3 m strokes returning to the start height (2.2 m of travel)."""
    height_knots = ((2., 0.), (6., .7), (10., .3), (14., .7), (18., 0.))
    total_vertical_travel_m = 2.2

    @property
    def peak_vertical_speed(self): return .7 * 1.875 / 4.

    def to_dict(self):
        return dict(super().to_dict(), max_height_m=.7, peak_vertical_speed_m_s=self.peak_vertical_speed,
                    peak_vertical_acceleration_m_s2=.7*10*math.sqrt(3)/3/4.**2)


@dataclass(frozen=True)
class SmallReturnCycleProfile(TallVerticalCycleProfile):
    """0.4/0.2 m strokes returning to the start height (1.4 m of travel)."""
    height_knots = ((2., 0.), (6., .4), (10., .2), (14., .4), (18., 0.))
    total_vertical_travel_m = 1.4

    @property
    def peak_vertical_speed(self): return .4 * 1.875 / 4.

    def to_dict(self):
        return dict(super().to_dict(), max_height_m=.4, peak_vertical_speed_m_s=self.peak_vertical_speed,
                    peak_vertical_acceleration_m_s2=.4*10*math.sqrt(3)/3/4.**2)


@dataclass(frozen=True)
class MixedAxisCycleProfile(TallVerticalCycleProfile):
    """Same21s yaw; two vertical strokes then sequential X/Z excitation."""
    height_knots = ((2., 0.), (6., 1.), (10., .4), (12., .4),
                    (14., .4), (16., .4), (18., .4))
    horizontal_knots = ((2., 0., 0.), (6., 0., 0.), (10., 0., 0.),
                        (12., .2, 0.), (14., 0., 0.), (16., 0., .2), (18., 0., 0.))
    total_vertical_travel_m = 1.6
    total_translation_travel_m = 2.4

    def state(self, elapsed):
        result = super().state(elapsed)
        x = z = vx = vz = ax = az = 0.
        for (start, left_x, left_z), (end, right_x, right_z) in zip(
                self.horizontal_knots[:-1], self.horizontal_knots[1:]):
            if elapsed >= end:
                x, z = right_x, right_z
                continue
            if elapsed > start:
                duration = end-start
                u = (float(elapsed)-start)/duration
                q = u**3*(10+u*(-15+6*u))
                v = 30*u*u*(1-u)**2/duration
                a = 60*u*(1-u)*(1-2*u)/duration**2
                dx, dz = right_x-left_x, right_z-left_z
                x, z = left_x+dx*q, left_z+dz*q
                vx, vz, ax, az = dx*v, dz*v, dx*a, dz*a
            break
        result.update(x_offset_m=x, z_offset_m=z, x_velocity_m_s=vx,
                      z_velocity_m_s=vz, x_acceleration_m_s2=ax, z_acceleration_m_s2=az)
        return result

    def to_dict(self):
        return dict(super().to_dict(), height_m=.4,
                    horizontal_knots_s_x_z_m=[list(k) for k in self.horizontal_knots],
                    horizontal_axes='fixed world +X and +Z; not camera-relative',
                    terminal_offset_world_m=[0., .4, 0.],
                    total_translation_travel_m=self.total_translation_travel_m,
                    total_horizontal_travel_m=.8,
                    peak_horizontal_speed_m_s=.2*1.875/2.,
                    peak_horizontal_acceleration_m_s2=.2*10*math.sqrt(3)/3/2.**2,
                    simultaneous_translational_axes=False)


@dataclass(frozen=True)
class PitchExcitationCycleProfile(TallVerticalCycleProfile):
    """Original Tall translation/yaw with independent C2 pitch excitation."""
    pitch_knots = ((10., 0.), (12., math.radians(10.)), (14., 0.),
                   (16., -math.radians(10.)), (18., 0.))
    pitch_offset_range_rad = (-math.radians(10.), math.radians(10.))

    @property
    def peak_pitch_rate(self): return math.radians(10.)*1.875/2.

    def state(self, elapsed):
        result = super().state(elapsed)
        offset = rate = acceleration = 0.
        for (start, left), (end, right) in zip(self.pitch_knots[:-1], self.pitch_knots[1:]):
            if elapsed >= end:
                offset = right
                continue
            if elapsed > start:
                duration = end-start
                u = (float(elapsed)-start)/duration
                delta = right-left
                offset = left+delta*u**3*(10+u*(-15+6*u))
                rate = delta*30*u*u*(1-u)**2/duration
                acceleration = delta*60*u*(1-u)*(1-2*u)/duration**2
            break
        result.update(pitch_offset_rad=offset, pitch_rate_rad_s=rate,
                      pitch_acceleration_rad_s2=acceleration)
        return result

    def to_dict(self):
        return dict(super().to_dict(), pitch_knots_s_rad=[list(k) for k in self.pitch_knots],
                    pitch_offset_range_rad=list(self.pitch_offset_range_rad),
                    peak_pitch_rate_rad_s=self.peak_pitch_rate,
                    peak_pitch_acceleration_rad_s2=math.radians(10.)*10*math.sqrt(3)/3/2.**2,
                    pitch_convention='CameraPose pitch offset from actual start; positive looks up')


PROFILES = MappingProxyType({**PROFILES,
    EXTENDED_PROFILE_ID: ExtendedYawTakeoffProfile(EXTENDED_PROFILE_ID, 4.),
    VERTICAL_ONLY_PROFILE_ID: VerticalOnlyCycleProfile(VERTICAL_ONLY_PROFILE_ID, 4.),
    VERTICAL_X4_PROFILE_ID: VerticalX4CycleProfile(VERTICAL_X4_PROFILE_ID, 4.),
    TALL_PROFILE_ID: TallVerticalCycleProfile(TALL_PROFILE_ID, 4.),
    TALL_RETURN_PROFILE_ID: TallReturnCycleProfile(TALL_RETURN_PROFILE_ID, 4.),
    MID_RETURN_PROFILE_ID: MidReturnCycleProfile(MID_RETURN_PROFILE_ID, 4.),
    SMALL_RETURN_PROFILE_ID: SmallReturnCycleProfile(SMALL_RETURN_PROFILE_ID, 4.),
    MIXED_AXIS_PROFILE_ID: MixedAxisCycleProfile(MIXED_AXIS_PROFILE_ID, 4.),
    PITCH_EXCITATION_PROFILE_ID: PitchExcitationCycleProfile(PITCH_EXCITATION_PROFILE_ID, 4.),
})

def get_profile(name):
    try: return PROFILES[name]
    except (KeyError,TypeError): raise ValueError('unknown takeoff profile') from None
