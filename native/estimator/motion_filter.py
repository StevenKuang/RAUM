import cv2
import torch
import lietorch
import numpy as np
import time
import copy
import math
import warnings
warnings.filterwarnings("ignore")
import geom.projective_ops as pops

from modules.corr import CorrBlock
from modules.trt_runner import FeatureEncoderTrtRunner
from mono_priors import MoGePrior
class MotionFilter:
    """ This class is used to filter incoming frames, extract features, and extract depth and normal """

    def __init__(self, net, video, config, disable_mono, device="cuda:0"):
        import native_post_metric as post_metric

        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update
        self.disable_mono = disable_mono
        self.video = video
        # The upstream Omnidata prior (and with it the default 'omnidata') is not part of this release.
        self.mono_model = config.get("mono_model", "moge2")
        if self.mono_model == 'omnidata':
            raise ValueError("mono_model 'omnidata' is not part of this release; use moge2 (RAUM's prior) or moge3")
        if self.mono_model not in ('moge', 'moge2', 'moge3'):
            raise ValueError(f'Unknown mono_model: {self.mono_model}')
        self.moge_prior = MoGePrior(self.mono_model, config.get('MoGe'), device) if not disable_mono else None
        self.prior_call_s = []
        
        self.thresh = config["Tracking"]["motion_filter"]["thresh"]
        self.preserve_temporal_coverage = config['Tracking']['motion_filter'].get('preserve_temporal_coverage', False)
        if type(self.preserve_temporal_coverage) is not bool:
            raise ValueError('Tracking.motion_filter.preserve_temporal_coverage must be a Boolean')
        self.post_metric_settings = post_metric.validate_config(config)
        self.post_metric_temporal_policy = config['Tracking']['motion_filter'].get('post_metric_temporal_policy', 'native_3s_v1')
        if self.post_metric_temporal_policy not in ('native_3s_v1', 'post_metric_1s_v1', *post_metric.CADENCES):
            raise ValueError('unsupported post_metric_temporal_policy: ' + str(self.post_metric_temporal_policy))
        self.post_metric_temporal = dict(policy=self.post_metric_temporal_policy,
            first_activation=None, first_temporal_only_admission=None, active_track_total=0, last=None)
        self.admission_support_policy = config['Tracking']['motion_filter'].get('admission_support_policy', 'none')
        if self.admission_support_policy not in ('none', 'reference_exact_zero_unknown_v1'):
            raise ValueError('unsupported admission_support_policy: ' + str(self.admission_support_policy))
        self.reference_support = None
        self.reference_source_index = self.reference_time_s = self._reference_fmap = None
        self.motion_admission = dict(policy=self.admission_support_policy, frames_seen_total=0,
            admitted_total=0, flow_triggered_total=0, time_triggered_total=0,
            empty_reference_total=0, nonfinite_used_score_total=0, last=None)
        self.init_thresh = config["Tracking"]["motion_filter"]["init_thresh"] if "init_thresh" in config["Tracking"]["motion_filter"] else self.thresh
        self.device = device

        self.count = 0
        self.deltas = [0]

        # mean, std for image normalization
        self.MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.STDV = torch.as_tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]

        self.feature_encoder_trt = FeatureEncoderTrtRunner.try_create()
        
    @torch.cuda.amp.autocast(enabled=True)
    def context_encoder(self, image):
        """ context features """
        net, inp = self.cnet(image).split([128,128], dim=2)
        return net.tanh().squeeze(0), inp.relu().squeeze(0)

    @torch.cuda.amp.autocast(enabled=True)
    def feature_encoder(self, image):
        """ features for correlation volume """
        if self.feature_encoder_trt is not None:
            return self.feature_encoder_trt(image).squeeze(0).clone() #have to clone, otherwise strange behavior, very few keyframe
        else:
            return self.fnet(image).squeeze(0)

    @torch.cuda.amp.autocast(enabled=True)
    @torch.no_grad()
    def prior_extractor(self, im_tensor, intrinsics=None):
        if self.disable_mono:
            return None, None
        torch.cuda.synchronize()
        start = time.perf_counter()
        depth, normal = self.moge_prior(im_tensor, intrinsics)
        torch.cuda.synchronize()
        self.prior_call_s.append(time.perf_counter() - start)
        return depth, normal

    def prior_report(self):
        result = self.moge_prior.report() if self.moge_prior else {'provider': self.mono_model}
        result.update(disabled=self.disable_mono, call_s_including_lazy_load=self.prior_call_s)
        return result

    def admission_report(self):
        """Bounded scalar receipt; masks and the existing delta history stay internal."""
        report = copy.deepcopy(self.motion_admission)
        if self.post_metric_temporal_policy != 'native_3s_v1':
            report['post_metric_temporal'] = copy.deepcopy(self.post_metric_temporal)
        return report

    def _temporal_threshold_at_entry(self, source_index, timestamp):
        # Only existing host flags/counters: no tensor reads or CUDA work.
        if getattr(self, 'post_metric_settings', None) is not None:
            import native_post_metric as post_metric
            frozen = post_metric.motion_threshold(self.video, source_index, timestamp)
            metric, steps = frozen.metric_initialized_at_entry, frozen.inertial_ba_steps_at_entry
            active, threshold = frozen.active, frozen.effective_gap_threshold_s
        else:
            metric = bool(getattr(self.video, 'IMU_initialized', False))
            steps = int(getattr(self.video, 'solver_stats', {}).get('inertial_ba_steps', 0))
            active = self.post_metric_temporal_policy == 'post_metric_1s_v1' and metric and steps > 0
            threshold = 1 if active else 3
        entry = dict(input_source_index=int(source_index), input_time_s=float(timestamp),
            metric_initialized_at_entry=metric, inertial_ba_steps_at_entry=steps,
            effective_gap_threshold_s=threshold, active=active,
            preserve_coverage=getattr(self, 'preserve_temporal_coverage', False))
        # The frontend must use this frozen admission interval, not flags that
        # may change during the following bundle-adjustment update.
        self.video.motion_admission_temporal = entry.copy()
        report = self.post_metric_temporal
        report['last'] = entry
        report['active_track_total'] += int(active)
        if active and report['first_activation'] is None:
            report['first_activation'] = entry.copy()
        return threshold

    def _bind_admitted_reference(self, source_index, timestamp, image):
        if self.admission_support_policy == 'none':
            return
        if image.ndim != 4 or image.shape[:2] != (1, 3) or image.dtype != torch.uint8:
            raise ValueError('motion admission requires prepared uint8 RGB 1x3xHxW')
        if image.shape[-2] % 8 or image.shape[-1] % 8:
            raise ValueError('prepared reference RGB must match the native /8 grid')
        self.reference_support = image[0, :, ::8, ::8].ne(0).any(dim=0).detach().clone()
        self.reference_source_index, self.reference_time_s = int(source_index), float(timestamp)
        self._reference_fmap = self.fmap

    def _reference_score(self, delta):
        if self.admission_support_policy == 'none':
            return delta.norm(dim=-1).mean().item(), None, None
        count = self.video.counter.value
        if (not count or self.reference_support is None or self._reference_fmap is not self.fmap
                or self.reference_source_index != int(self.video.tstamp[count-1].item())
                or self.reference_time_s != float(self.video.kf_stamps[count-1])):
            raise ValueError('motion admission feature/reference identity mismatch')
        mask = self.reference_support
        if (mask.dtype != torch.bool or mask.ndim != 2 or delta.ndim < 3
                or delta.shape[-1] != 2 or delta.shape[-3:-1] != mask.shape
                or any(size != 1 for size in delta.shape[:-3])):
            raise ValueError('motion admission reference/delta grid mismatch')
        supported, total = int(mask.sum().item()), mask.numel()
        if supported == total:
            # Preserve the original reduction, including dtype/order, exactly.
            return delta.norm(dim=-1).mean().item(), supported, total
        if supported == 0:
            return None, supported, total
        norms = delta.norm(dim=-1)
        grid = norms[(0,) * (norms.ndim-2)]
        return grid[mask.to(grid.device)].mean().item(), supported, total

    def _record_admission(self, source_index, timestamp, *, initial=False, reference=None,
                          raw=None, used=None, supported=None, total=None, gap=None,
                          flow=False, temporal=False, admitted=False):
        report = self.motion_admission
        report['admitted_total'] += int(admitted)
        report['flow_triggered_total'] += int(flow)
        report['time_triggered_total'] += int(temporal)
        report['empty_reference_total'] += int(not initial and supported == 0)
        report['last'] = dict(input_source_index=int(source_index), input_time_s=float(timestamp),
            reference_source_index=reference[0] if reference else None,
            reference_time_s=reference[1] if reference else None, initial_frame=initial,
            supported_pixels=supported, total_pixels=total,
            raw_mean_flow=raw if raw is not None and math.isfinite(raw) else None,
            used_mean_flow=used if used is not None and math.isfinite(used) else None,
            motion_known=used is not None and math.isfinite(used), time_gap_s=gap,
            flow_triggered=flow, time_triggered=temporal, admitted=admitted)
        temporal_report = self.post_metric_temporal
        if (temporal_report['first_temporal_only_admission'] is None
                and temporal_report['last']['active'] and admitted and temporal and not flow
                and gap is not None and 1 < gap <= 3):
            temporal_report['first_temporal_only_admission'] = dict(temporal_report['last'],
                time_gap_s=float(gap), reference_source_index=reference[0], reference_time_s=reference[1])
        if getattr(self, 'post_metric_settings', None) is not None:
            import native_post_metric as post_metric
            post_metric.record_admission(self.video, int(source_index), float(timestamp), report['last'], self.thresh)

    @torch.cuda.amp.autocast(enabled=True)
    @torch.no_grad()
    def track(self, t, tstamp, image, intrinsics=None, is_last=False, pose=None, gt_depth=None):
        """ main update operation - run on every frame in video """
        temporal_threshold = self._temporal_threshold_at_entry(t, tstamp)
        self.motion_admission['frames_seen_total'] += 1
        # print(f"[INFO] Tracking frame {t} at t={tstamp:.3f} with {image.shape[-2]}x{image.shape[-1]} image")
        ht = image.shape[-2] // 8
        wd = image.shape[-1] // 8
        prior_intrinsics = intrinsics.clone()
        intrinsics = intrinsics / 8.0
        # All public image readers provide RGB, as do trajectory filling and GS.
        inputs = image.to(self.device)[None] / 255.0
        inputs_for_prior = inputs.clone()  # MoGe normalizes raw RGB internally
        inputs = inputs.sub_(self.MEAN).div_(self.STDV) # same in droid-slam, just following it
        # extract features
        gmap = self.feature_encoder(inputs)

        ### always add first frame to the depth video ###
        if self.video.counter.value == 0:
            depth, normal = self.prior_extractor(inputs_for_prior[0], prior_intrinsics)
            net, inp = self.context_encoder(inputs[:,[0]])
            self.net, self.inp, self.fmap = net, inp, gmap
            self.video.append(t, image[0], pose, 1.0, depth, normal, intrinsics, gmap, net[0], inp[0], tstamp)
            self._bind_admitted_reference(t, tstamp, image)
            self._record_admission(t, tstamp, initial=True, admitted=True)
        ### only add new keyframe if there is enough motion or time difference is too long ###
        else:                
            # index correlation volume
            coords0 = pops.coords_grid(ht, wd, device=self.device)[None,None]
            corr = CorrBlock(self.fmap[None,[0]], gmap[None,[0]])(coords0)

            # approximate flow magnitude using 1 update iteration
            _, delta, weight = self.update(self.net[None], self.inp[None], corr)

            raw_mean = delta.norm(dim=-1).mean().item()
            self.deltas.append(raw_mean)
            used_mean, supported, total = self._reference_score(delta)
            latest = self.video.counter.value-1
            reference = (int(self.video.tstamp[latest].item()), float(self.video.kf_stamps[latest]))
            gap = tstamp - self.video.kf_stamps[latest]
            if used_mean is not None and not math.isfinite(used_mean):
                self.motion_admission['nonfinite_used_score_total'] += 1
                if self.admission_support_policy != 'none':
                    self._record_admission(t, tstamp, reference=reference, raw=raw_mean, used=used_mean,
                        supported=supported, total=total, gap=float(gap))
                    self.motion_admission['last'].update(admitted=None, flow_triggered=None, time_triggered=None)
                    raise FloatingPointError('nonfinite used motion admission score')
            flow_triggered = used_mean is not None and used_mean > self.thresh
            time_triggered = gap > temporal_threshold

            # NOTE: can consider before initialization use larger thresh ( use init_thresh)            
            # NOTE: (tstamp - self.video.kf_stamps[self.video.counter.value-1]) > 3 for imu, dT cannot be too long since IMU integration cannot be too long
            # print('time diff', (tstamp - self.video.kf_stamps[self.video.counter.value-1]), 'delta', delta.norm(dim=-1).mean().item())
            if flow_triggered or time_triggered:
                self.count = 0
                net, inp = self.context_encoder(inputs[:,[0]])
                self.net, self.inp, self.fmap = net, inp, gmap
                depth, normal = self.prior_extractor(inputs_for_prior[0], prior_intrinsics)
                self.video.append(t, image[0], pose, None, depth, normal, intrinsics, gmap, net[0], inp[0], tstamp)
                self._bind_admitted_reference(t, tstamp, image)
            else:
                self.count += 1
            self._record_admission(t, tstamp, reference=reference, raw=raw_mean, used=used_mean,
                supported=supported, total=total, gap=float(gap), flow=flow_triggered,
                temporal=bool(time_triggered), admitted=bool(flow_triggered or time_triggered))
                    
