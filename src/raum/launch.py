"""Prepare and run the qualified method recipe, with an optional RViz viewer.

Only configuration and process ownership live here. The method factory is in
agent.py; ActiveBench owns simulator, acquisition, control and transport.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / 'configs/raum.yaml'


def source_summary(root):
    """Fingerprint the actual Python source in the launch snapshot once, including local edits."""
    digest = hashlib.sha256()
    count = 0
    for part in ("src", "native", "third_party/r3con"):
        for path in sorted((root / part).rglob("*.py")):
            if path.is_symlink() or {"__pycache__", "build", "dist"}.intersection(path.relative_to(root).parts):
                continue
            name = path.relative_to(root).as_posix().encode()
            data = path.read_bytes()
            digest.update(len(name).to_bytes(4, "big") + name)
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
            count += 1
    return dict(python_files=count, sha256=digest.hexdigest())


def revision(root):
    """A source archive and a working copy are both valid launch inputs."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def expand(value):
    """~ and $VAR / ${VAR} of one recipe value against the launcher's own environment (the project's path roots,
    ActiveBench docs/BENCHMARK.md; activebench.configuration.expand_text: an unset root falls back to its default,
    any other unresolved variable raises). A value without either is returned unchanged."""
    from activebench.configuration import expand_text
    return expand_text(str(value))


def absolute(value):
    path = Path(expand(value))
    return path.absolute() if path.is_absolute() else (ROOT / path).absolute()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recipe_environment(recipe):
    """The recipe's `environment:` values as the child gets them: expanded against the launcher's own environment
    (before the inherited ACTIVEBENCH_* / RAUM_NATIVE_* variables are removed), so a recipe can write ${ACTIVEBENCH_DATA}/..."""
    return {key: expand(value) for key, value in recipe['environment'].items()}


def environment(recipe):
    values = recipe_environment(recipe)
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('ACTIVEBENCH_', 'RAUM_NATIVE_')):
            del env[key]
    env.update(values)
    env['ACTIVEBENCH_EXPERIMENT_OWNER'] = 'raum-' + uuid.uuid4().hex
    env['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    return env


def gpu_snapshot():
    """Read ownership/memory only; never signal or change a GPU process."""
    result=dict(observed_monotonic_s=time.monotonic(),processes=[],gpus=[],query_errors=[])
    for kind,fields in (('processes','pid,used_gpu_memory,gpu_uuid'),
                        ('gpus','index,uuid,memory.total,memory.used,memory.free')):
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-compute-apps='+fields
                if kind=='processes' else '--query-gpu='+fields,
                '--format=csv,noheader,nounits'],text=True)
            for line in raw.splitlines():
                if not line.strip():continue
                values=[value.strip() for value in line.split(',')]
                if kind=='processes':
                    pid,used,identity=values
                    result[kind].append(dict(pid=int(pid),used_memory_mib=None if used=='N/A' else float(used),gpu_uuid=identity))
                else:
                    index,identity,total,used,free=values
                    result[kind].append(dict(index=int(index),gpu_uuid=identity,total_memory_mib=float(total),
                        used_memory_mib=float(used),free_memory_mib=float(free)))
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            result['query_errors'].append(dict(query=kind,error_type=type(error).__name__,error=str(error)))
    return result


def validate_source_age_contract(episode, method_options):
    """Accept the original 2s recipe or the explicit 300s campaign contract.

    This does not replace the subsequent current-pose, anchor, scheduling and
    method-policy validations in prepare(). No episode settings are rewritten.
    """
    settings = episode.get('episode', {})
    timing = settings.get('realtime', {})
    age, ttl = timing.get('max_source_age_s'), timing.get('action_ttl_s')
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (age, ttl)):
        raise ValueError('source age and action TTL must be finite numbers')
    if age == 2 and ttl >= 2:
        return 'old_two_seconds_v1'
    duration = settings.get('max_sim_time')
    if (age == 300 and ttl == 300 and type(duration) in (int, float)
            and math.isfinite(duration) and (duration == 300 or
                method_options.get('planning_policy') == 'native_r3con_plan_v1' and 0 < duration <= 300)
            and timing.get('pose_source_age_policy') == 'no_upper_bound_v1'
            and method_options.get('pose_source_age_policy') == 'no_upper_bound_v1'):
        return 'campaign_budget_source_age_v1'
    raise ValueError('requires the qualified 2s age recipe or explicit 300s no-upper-bound campaign contract')


def prepare(config=DEFAULT_CONFIG, output=None, transport=None, *, map_view=False, share_gpu=False,
            debug_recording=False, lightweight_recording=False, ros_sensor_payloads=False):
    """Write a fresh immutable recipe/source receipt; no solver/GPU imports."""
    if type(share_gpu) is not bool:
        raise ValueError('share_gpu must be an explicit boolean')
    if type(debug_recording) is not bool:
        raise ValueError('debug_recording must be an explicit boolean')
    if type(lightweight_recording) is not bool:
        raise ValueError('lightweight_recording must be an explicit boolean')
    config = absolute(config)
    recipe = yaml.safe_load(config.read_text())
    if recipe['schema'] != 'raum_launch_v1':
        raise ValueError('unsupported launch recipe')
    runtime = recipe['runtime']
    selected_transport = transport or runtime['transport']
    if selected_transport not in ('pipe', 'ros2_v1'):
        raise ValueError('unsupported transport')
    if ros_sensor_payloads and selected_transport != 'ros2_v1':
        raise ValueError('ROS sensor messages require ros2_v1')
    episode_path = absolute(recipe['episode'])
    # Portable episodes (${ACTIVEBENCH_ROOT}/... paths, ActiveBench docs/BENCHMARK.md) are frozen with their paths
    # expanded into the run directory: the Habitat child runs without the ACTIVEBENCH_* environment (environment()).
    # The receipt keeps the portable source path and its sha256 (episode_source, episode_sha256).
    from activebench.configuration import expand_values
    episode = expand_values(yaml.safe_load(episode_path.read_text()))
    if episode['episode']['clock_mode'] != 'realtime_wall_v1':
        raise ValueError('the current method requires realtime_wall_v1')
    timing = episode['episode']['realtime']
    source_age_contract = validate_source_age_contract(episode, recipe['method_options'])
    prefix = recipe['method_options'].get('action_execution_prefix_s', .5)
    if prefix > timing['action_ttl_s'] - .5:
        raise ValueError('action execution prefix must end 0.5 s before the action TTL')
    runtime_pose_age = timing.get('pose_source_age_policy', 'bounded_v1')
    method_pose_age = recipe['method_options'].get('pose_source_age_policy', 'bounded_v1')
    if runtime_pose_age not in ('bounded_v1', 'no_upper_bound_v1') or runtime_pose_age != method_pose_age:
        raise ValueError('runtime and method pose source age policies must agree and be supported')
    explicit_pose_age = ('pose_source_age_policy' in timing or 'pose_source_age_policy' in recipe['method_options'])
    options_for_age = recipe['method_options']
    phase_policy = options_for_age.get('frontend_phase_policy', 'final_only_v1')
    if phase_policy not in ('final_only_v1','first_vi_phase_probe_v1','first_vi_phase_v1'):
        raise ValueError('unsupported frontend phase policy')
    if phase_policy != 'final_only_v1':
        native_config = yaml.safe_load(absolute(options_for_age['config_path']).read_text())
        if (options_for_age.get('goal_action_policy') != 'goal_action_split_v1'
                or options_for_age.get('goal_production_policy', 'rpc_v1') != 'rpc_v1'
                or options_for_age.get('native_pose_publication_policy') != 'frontend_pose_commit_v1'
                or options_for_age.get('gaussian_surface') is not True
                or options_for_age.get('local_obstacle_safety') is not True
                or method_pose_age != 'no_upper_bound_v1' or timing.get('decision_hz') != 2
                or options_for_age.get('snapshot_handoff_max_bytes') != 512*1024*1024
                or timing.get('planning_state_policy') != 'freshest_valid_anchor_v1'
                or timing.get('scheduling') != 'overlap' or selected_transport != 'ros2_v1'
                or native_config.get('Tracking',{}).get('post_metric_backend_policy') != 'completed_balanced_v1'
                or native_config.get('Mapping',{}).get('shared_surface') is not True):
            raise ValueError('first VI phase requires the qualified completed-balanced rpc/no-upper/2Hz/512MiB recipe')
    native_control = options_for_age.get('planning_policy') == 'native_r3con_plan_v1'
    if native_control and (source_age_contract != 'campaign_budget_source_age_v1'
            or options_for_age.get('goal_action_policy') is not None
            or options_for_age.get('gaussian_surface') is not True
            or options_for_age.get('local_obstacle_safety') is not True
            or phase_policy != 'final_only_v1'):
        raise ValueError('native R3CON control requires explicit campaign age/TTL, Gaussian/local safety and no goal split')
    if explicit_pose_age and (not native_control and options_for_age.get('goal_action_policy') != 'goal_action_split_v1'
            or options_for_age.get('goal_production_policy', 'rpc_v1') not in ('rpc_v1', 'ready_state_v1')
            or options_for_age.get('gaussian_surface') is not True
            or options_for_age.get('local_obstacle_safety') is not True
            or options_for_age.get('native_pose_publication_policy') != 'frontend_pose_commit_v1'
            or timing.get('planning_state_policy') != 'freshest_valid_anchor_v1'
            or timing.get('scheduling') != 'overlap' or selected_transport != 'ros2_v1'):
        raise ValueError('pose source age policy requires the qualified goal/action rpc current-pose recipe')
    output = absolute(output) if output else absolute(runtime['output_root']) / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '-' + uuid.uuid4().hex[:8])
    if output.exists():
        raise FileExistsError('choose a new run directory: ' + str(output))
    options = recipe['method_options'].copy()
    # Persist the selected launch mode in both effective option receipts.
    options['observer_debug_recording'] = debug_recording
    recipe['method_options']['observer_debug_recording'] = debug_recording
    if debug_recording or (map_view and recipe.get('viewer', {}).get('estimated_map', False)):
        # Optional copies remain charged to the original decision deadline.
        # Debug recording can be headless; normal map viewing retains previews.
        options['observer_map_export'] = True
        recipe['method_options']['observer_map_export'] = True
    for key in ('native_worker_path', 'config_path', 'repo_root'):
        options[key] = str(absolute(options[key]))
    method_python = absolute(runtime['method_python'])
    habitat_python = absolute(runtime['habitat_python'])
    if ros_sensor_payloads:
        ros_python = absolute(runtime.get('ros_python', runtime['method_python']))
        if not ros_python.is_file():
            raise FileNotFoundError(ros_python)
    options['native_python_exe'] = str(method_python)
    env = environment(recipe)
    for path in (method_python, habitat_python, Path(options['native_worker_path']),
                 Path(options['config_path']), Path(env['RAUM_NATIVE_CACHE_MODULE']),
                 Path(env['RAUM_NATIVE_EXPOSURE_IMU_MODULE'])):
        if not path.is_file():
            raise FileNotFoundError(path)
    if map_view or debug_recording:
        env['ACTIVEBENCH_OBSERVER_ACTORS'] = '1'
    output.mkdir(parents=True)
    (output / 'episode.yaml').write_text(yaml.safe_dump(episode, sort_keys=False))
    (output / 'recipe.yaml').write_text(yaml.safe_dump(recipe, sort_keys=False))
    (output / 'agent-options.json').write_text(json.dumps(options, indent=2) + '\n')
    command = [str(habitat_python), '-m', 'activebench', 'run', '--config',
        str(output / 'episode.yaml'), '--agent', 'raum', '--agent-python',
        str(method_python), '--agent-options', json.dumps(options, separators=(',', ':')),
        '--realtime-transport', selected_transport, '--out', str(output / 'episode')]
    if ros_sensor_payloads:
        command.extend(['--ros-python', str(ros_python), '--ros-sensor-payloads'])
    selected_env = {key: value for key, value in env.items() if
        key.startswith(('ACTIVEBENCH_', 'RAUM_NATIVE_', 'ROS_', 'RMW_')) or key in
        ('PYTHONPATH', 'PATH', 'LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
         'MKL_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE', 'CUDA_VISIBLE_DEVICES')}
    receipt = dict(schema='raum_run_preparation_v1', directory=str(output),
        config=str(config), config_sha256=digest(config), episode_source=str(episode_path),
        episode_sha256=digest(episode_path), environment=selected_env,
        transport=selected_transport, argv=command, native_execution='same_process',
        ros_sensor_payloads=ros_sensor_payloads,
        debug_recording=debug_recording, source_age_contract=source_age_contract,
        git_commit=revision(ROOT),
        source_revisions=json.loads(os.environ.get("RAUM_SOURCE_REVISIONS", "{}")),
        sources=None if lightweight_recording else source_summary(ROOT),
        native_config_sha256=digest(options['config_path']),
        gpu_execution=dict(share_gpu=share_gpu,
            scope='shared GPU functional diagnostic; contended timings are not performance evidence' if share_gpu
                else 'exclusive GPU required at execution',
            preparation_snapshot=gpu_snapshot() if share_gpu else None),
        scope='Engineering qualification recipe; no reconstruction-quality claim')
    if lightweight_recording:
        receipt.update(recording_policy='lightweight', full_source_freeze=False,
            authenticated_terminal_checkpoint=False,
            scope='Exploratory run with configuration identities only. No authenticated checkpoint.')
    (output / 'submitted.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return recipe, output, command, env


def owned_snapshot(output):
    """Emergency ownership proof: inherited run tag plus Linux start time."""
    try:
        owner = json.loads((output / 'submitted.json').read_text())['environment']['ACTIVEBENCH_EXPERIMENT_OWNER']
    except (OSError, ValueError, KeyError):
        return {}
    tag = ('ACTIVEBENCH_EXPERIMENT_OWNER=' + owner).encode()
    result = {}
    for directory in Path('/proc').glob('[0-9]*'):
        try:
            if tag in (directory / 'environ').read_bytes().split(b'\0'):
                result[int(directory.name)] = (directory / 'stat').read_text().rsplit(')', 1)[1].split()[19]
        except (OSError, IndexError):
            pass
    return result


def signal_owned(identities, sig):
    for pid, start in identities.items():
        try:
            if Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()[19] == start:
                os.kill(pid, sig)
        except (OSError, IndexError):
            pass


def stop(process, output=None):
    if process is None:
        return
    timed_out = False
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=9.)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            process.wait(timeout=2.)
    # A dead host does not prove its children exited. The viewer has a separate tag.
    owned = owned_snapshot(output) if output else {}
    if owned:
        signal_owned(owned, signal.SIGINT)
        deadline = time.monotonic() + 2.
        while owned_snapshot(output) and time.monotonic() < deadline:
            time.sleep(.05)
        signal_owned(owned_snapshot(output), signal.SIGKILL)
    elif timed_out and not output:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if output:
        remaining = owned_snapshot(output)
        receipt = dict(emergency=timed_out or bool(owned),
            normal_qualification=(process.returncode == 0
                and not (output / 'launcher-interrupted.json').exists()
                and not (timed_out or owned or remaining)),
            owned_pid_starttimes=owned, remaining_pid_starttimes=remaining,
            host_returncode=process.returncode)
        (output / 'launcher-cleanup.json').write_text(json.dumps(receipt, indent=2) + '\n')


def release_shared_memory(output):
    """Free this run's shared_memory_v1 joint-state root after every run process exited.

    The native worker archives at close and marks the root ARCHIVED; a root without that mark
    (a failed run, or a close cut at its deadline after copying only part of the root) is
    merged into this run's native joint_state directory first (no evidence is dropped), then
    RAM is released. Only this run's episode is touched: a concurrent run's live root must
    survive."""
    import shutil
    from raum.perception.joint_client import SHARED_MEMORY_ROOT
    events = Path(output) / 'episode' / 'runtime-events.jsonl'
    if not SHARED_MEMORY_ROOT.is_dir() or not events.is_file():
        return
    owned = set()
    with events.open() as stream:
        for line in stream:
            try:
                episode_id = json.loads(line).get('episode_id')
            except ValueError:
                continue
            if isinstance(episode_id, str) and episode_id:
                owned.add(episode_id)
    archive = Path(output) / 'episode' / 'method' / 'native_client' / 'native' / 'joint_state'
    for episode in (SHARED_MEMORY_ROOT / name for name in sorted(owned)):
        if not episode.is_dir():
            continue
        root = episode / 'joint_state'
        if root.is_dir() and not (root / 'ARCHIVED').exists():
            shutil.copytree(root, archive, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.partial'))
            (archive / 'UNARCHIVED_RUN_COPY').write_text(str(root))
        shutil.rmtree(episode, ignore_errors=True)
    # The host's composite pose store under composite_store_policy shared_memory_v1 (same convention).
    from raum.perception.current_pose import SHARED_COMPOSITE_ROOT
    composite_archive = Path(output) / 'episode' / 'method' / 'current_pose'
    for episode in (SHARED_COMPOSITE_ROOT / name for name in sorted(owned)):
        if not episode.is_dir():
            continue
        root = episode / 'current_pose'
        if root.is_dir() and not (root / 'ARCHIVED').exists():
            shutil.copytree(root, composite_archive, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.*.tmp'))
            (composite_archive / 'UNARCHIVED_RUN_COPY').write_text(str(root))
        shutil.rmtree(episode, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out', type=Path, help='new directory; defaults to timestamped Data run')
    parser.add_argument('--prepare-only', action='store_true', help='configuration/source receipt only; no GPU')
    parser.add_argument('--transport', choices=('pipe', 'ros2_v1'))
    parser.add_argument('--ros-sensor-payloads', action='store_true',
                        help='use the standard ActiveBench ROS sensor messages')
    parser.add_argument('--rviz', action='store_true')
    parser.add_argument('--keep-viewer', action='store_true')
    parser.add_argument('--debug-recording', action='store_true',
        help='retain all generated candidate/KF diagnostic bundles for offline playback')
    parser.add_argument('--lightweight-recording', action='store_true',
        help='keep configs and normal exports; skip bulk source hashing and authenticated terminal checkpoint')
    parser.add_argument('--share-gpu', action='store_true',
        help='explicit shared GPU functional diagnostic; contended timings are not performance evidence')
    args = parser.parse_args(argv)
    recipe, output, command, env = prepare(args.config, args.out, args.transport, map_view=args.rviz,
        share_gpu=args.share_gpu, debug_recording=args.debug_recording,
        lightweight_recording=args.lightweight_recording, ros_sensor_payloads=args.ros_sensor_payloads)
    print('Run: ' + str(output), flush=True)
    if args.prepare_only:
        print('Prepared only; no native work or process started.', flush=True)
        return
    if env.get('ROS_DISTRO') != 'jazzy' and (args.transport or recipe['runtime']['transport']) == 'ros2_v1':
        raise RuntimeError('source env.sh before ROS execution')
    if args.rviz and not (env.get('DISPLAY') or env.get('WAYLAND_DISPLAY')):
        raise RuntimeError('RViz requires a desktop DISPLAY/WAYLAND_DISPLAY')
    snapshot=gpu_snapshot()
    gpu_receipt=dict(share_gpu=args.share_gpu,snapshot=snapshot,
        scope='shared GPU functional diagnostic; contended timings are not performance evidence' if args.share_gpu
            else 'exclusive GPU execution',
        admitted=not snapshot['query_errors'] and (args.share_gpu or not snapshot['processes']))
    (output/'gpu-launch.json').write_text(json.dumps(gpu_receipt,indent=2)+'\n')
    if snapshot['query_errors']:
        raise RuntimeError('GPU ownership inspection failed: '+str(snapshot['query_errors']))
    if snapshot['processes'] and not args.share_gpu:
        raise RuntimeError('Inspect existing GPU owners before starting: '+str(snapshot['processes']))
    host = viewer = None
    try:
        with (output / 'runtime.log').open('x') as runtime_log, (output / 'viewer.log').open('x') as viewer_log:
            host = subprocess.Popen(command, env=env, cwd=ROOT, start_new_session=True,
                                    stdout=runtime_log, stderr=subprocess.STDOUT)
            if args.rviz:
                settings = recipe['viewer']
                viewer_command = ['/usr/bin/python3', '-m', 'activebench.visualization',
                    '--episode', str(output / 'episode'), '--mesh', str(absolute(settings['mesh'])),
                    '--intrinsics', *map(str, settings['intrinsics']), '--estimated',
                    '--estimate-decoder', 'raum.visualization:decode_current_pose', '--rviz']
                if args.debug_recording:
                    viewer_command.append('--diagnostic-images')
                if settings.get('reference_view') is not None:  # [x, y, z, distance] in scene_gt_zup
                    viewer_command.extend(['--rviz-reference-view', *map(str, settings['reference_view'])])
                if settings.get('estimated_map', False):
                    viewer_command.extend(['--map-decoder', 'raum.visualization:GaussianDisplayReader',
                                           '--rviz-view', 'both'])
                viewer = subprocess.Popen(viewer_command,
                    env={**env, 'ACTIVEBENCH_EXPERIMENT_OWNER':
                         env['ACTIVEBENCH_EXPERIMENT_OWNER'] + '-viewer'},
                    cwd=ROOT, start_new_session=True, stdout=viewer_log, stderr=subprocess.STDOUT)
            code = host.wait()
            print('Runtime exit: ' + str(code) + '; evidence: ' + str(output), flush=True)
            if code:
                raise SystemExit(code)
            if viewer and viewer.poll() is not None and viewer.returncode:
                raise RuntimeError('Viewer failed; inspect ' + str(output / 'viewer.log'))
            if viewer and args.keep_viewer:
                print('Acquisition ended; final view frozen. Ctrl+C closes viewer.', flush=True)
                viewer.wait()
    except KeyboardInterrupt:
        print('Stopping owned runtime/viewer.', file=sys.stderr)
        (output / 'launcher-interrupted.json').write_text(json.dumps(
            dict(interrupted=True, normal_qualification=False, exit_code=130), indent=2) + '\n')
        raise SystemExit(130)
    finally:
        try:
            try:
                try:
                    stop(host, output)
                finally:
                    stop(viewer)
            finally:
                # A dead host does not prove the method finished its close-time archive:
                # release only after stop() ended every owned process.
                release_shared_memory(output)
        finally:
            # Terminal persistence is outside both acquisition and method close.
            # Preserve any runtime/interrupt/cleanup exception already in flight.
            pending_error = sys.exc_info()[0] is not None
            if recipe.get('method_options', {}).get('persistence_policy', 'per_publication') == 'end_of_run':
                try:
                    if args.lightweight_recording:
                        receipt = dict(schema='raum_terminal_persistence_v1', recording_policy='lightweight',
                            authenticated_checkpoint=False, full_tree_sync=False,
                            host_returncode=host.returncode if host is not None else None,
                            remaining_owned_pids=sorted(owned_snapshot(output)),
                            scope='Normal runtime exports retained; no terminal content authentication or full-tree sync')
                        (output / 'terminal-persistence.json').write_text(json.dumps(receipt, indent=2) + '\n')
                    else:
                        from raum.perception.checkpoint import checkpoint
                        receipt = checkpoint(output, remaining_owners=owned_snapshot(output))
                        if not receipt['complete']:
                            raise RuntimeError('Terminal checkpoint incomplete: ' + str(receipt.get('error')))
                except Exception as error:
                    if not pending_error:
                        raise
                    print('Terminal checkpoint error; original run failure retained: ' + str(error), file=sys.stderr)


if __name__ == '__main__':
    main()
