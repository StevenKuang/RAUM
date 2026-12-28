from dataclasses import dataclass

import math

CAPABILITY = 'continuous_scan_control_v1'

YAW_CONVENTION = 'camera_pose_world_yaw_pitch_v1'

@dataclass(frozen=True)
class ScanControlReply:
    kind: str
    scan_id: str = None
    yaw_rad: float = None
    yaw_rate_rad_s: float = None
    sequence: int = None

    def __post_init__(self):
        expected = {'scan_start': {'scan_id','yaw_rad','yaw_rate_rad_s'},
                    'scan_renew': {'scan_id','sequence'}, 'scan_cancel': {'scan_id'}, 'no_command': set()}
        if not isinstance(self.kind,str) or self.kind not in expected:
            raise ValueError('unsupported scan control kind')
        present = {k for k in ('scan_id','yaw_rad','yaw_rate_rad_s','sequence') if getattr(self,k) is not None}
        if present != expected[self.kind]:
            raise ValueError('scan control fields do not match kind')
        if self.scan_id is not None and (not isinstance(self.scan_id,str) or not self.scan_id):
            raise ValueError('scan_id must be nonempty string')
        if self.kind == 'scan_start':
            for name, value in (('yaw_rad',2*math.pi),('yaw_rate_rad_s',math.pi/3)):
                actual = getattr(self,name)
                if isinstance(actual,bool) or not isinstance(actual,(float,int)) or not math.isfinite(actual) or actual != value:
                    raise ValueError('continuous scan requires fixed ' + name)
        if self.sequence is not None and (isinstance(self.sequence,bool) or not isinstance(self.sequence,int) or self.sequence < 1):
            raise ValueError('scan renewal sequence must be positive integer')

    @classmethod
    def start(cls, scan_id, yaw_rad=2*math.pi, yaw_rate_rad_s=math.pi/3):
        return cls('scan_start',scan_id,yaw_rad,yaw_rate_rad_s)
    @classmethod
    def renew(cls, scan_id, sequence): return cls('scan_renew',scan_id,sequence=sequence)
    @classmethod
    def cancel(cls, scan_id): return cls('scan_cancel',scan_id)
    @classmethod
    def no_command(cls): return cls('no_command')
    def to_dict(self):
        return {k:v for k,v in vars(self).items() if v is not None}
    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload,dict) or 'kind' not in payload:
            raise ValueError('scan control must be an object with kind')
        known={'kind','scan_id','yaw_rad','yaw_rate_rad_s','sequence'}
        if set(payload)-known or any(v is None for v in payload.values()):
            raise ValueError('unknown or null scan control fields')
        return cls(**payload)
