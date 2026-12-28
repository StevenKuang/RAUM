#!/usr/bin/env python3
"""Prepare or launch one packaged RAUM episode.

Edit a copy of configs/raum.yaml and pass --config to change method settings.
Scene and activity level always select the corresponding ActiveBench episode.
The image resolves installation paths without changing algorithm options.
"""
import argparse
from datetime import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT if (ROOT / "scenes").is_dir() else Path(
    os.environ.get("ACTIVEBENCH_ROOT", ROOT.parent / "ActiveBench")).expanduser().resolve()
if not (PLATFORM / "scenes").is_dir():
    sys.exit("Place ActiveBench beside RAUM or set ACTIVEBENCH_ROOT to its checkout.")
sys.path[:0] = [str(ROOT / "src"), str(PLATFORM / "src")]
from activebench.runtime import conda_python  # noqa: E402

RECIPE = ROOT / 'configs' / 'raum.yaml'
LEVELS = ('d0', 'd1', 'd2', 'd3')
HABITAT_GS_PYTHON = conda_python('habitat-gs')


def scenes():
    return sorted(path.parent.name for path in PLATFORM.glob('scenes/*/scene.yaml'))


def gaussian_stage(scene):
    stage = yaml.safe_load((PLATFORM / "scenes" / scene / "scene.yaml").read_text())
    return stage["simulator"].startswith("habitat-gs")


def cell_recipe(scene, level, native_record=None, *, config=None):
    """Use parsed values so that comments, YAML formatting and key order are immaterial."""
    path = Path(config or RECIPE)
    recipe = yaml.safe_load(path.read_text())
    if not isinstance(recipe, dict) or recipe.get("schema") != "raum_launch_v1":
        raise ValueError(f"{path} must contain a RAUM launch recipe")
    for key in ("runtime", "method_options", "environment"):
        if not isinstance(recipe.get(key), dict):
            raise ValueError(f"Missing {key} in {path}")
    if scene not in scenes() or level not in LEVELS:
        raise ValueError("Choose a packaged scene and activity level")
    episode = Path("scenes") / scene / "episodes" / f"{scene}__{level}__s0.yaml"
    if not (PLATFORM / episode).is_file():
        raise ValueError(f"Missing packaged episode {episode}")
    recipe["episode"] = str(episode if PLATFORM == ROOT else PLATFORM / episode)
    if gaussian_stage(scene):
        recipe["runtime"]["habitat_python"] = os.environ.get("HABITAT_GS_PYTHON", HABITAT_GS_PYTHON)
    if native_record is not None:
        worker = Path("src/raum/native") / native_record / "native_terminal_worker.py"
        if not native_record.isidentifier() or not (ROOT / worker).is_file():
            raise ValueError(f"Missing native record {native_record!r}. Run docker/raum.sh setup.")
        recipe["method_options"]["native_worker_path"] = str(worker)
    return yaml.safe_dump(recipe, sort_keys=False)


def image_recipe(text, scene):
    """Use the interpreters and assets of the public image. Keep the estimator options intact."""
    recipe = yaml.safe_load(text)
    method = '/opt/venvs/active-recon-ros312/bin/python'
    habitat = ('/opt/conda/envs/habitat-gs/bin/python' if gaussian_stage(scene)
               else '/opt/venvs/habitat-ros312/bin/python')
    recipe['runtime'].update(habitat_python=habitat, method_python=method, output_root='/out/raum_runs')
    recipe['method_options']['native_python_exe'] = method
    recipe['environment'].update(
        HF_HOME='/data/methods/raum/hf', HF_HUB_OFFLINE='1', TORCH_HOME='/data/methods/raum/torch',
        RAUM_NATIVE_CACHE_MODULE='/opt/raum-native/cache/build/raum_backends_native_profile.cpython-312-x86_64-linux-gnu.so',
        RAUM_NATIVE_EXPOSURE_IMU_MODULE='/opt/raum-native/imu/build/imu_integrator_cpp.cpython-312-x86_64-linux-gnu.so')
    recipe.pop('viewer', None)  # The image is headless.
    return yaml.safe_dump(recipe, sort_keys=False)


def campaign_config(recipe):
    """Translate a prepared launch recipe to the public campaign interface."""
    from raum.launch import absolute, recipe_environment
    options = dict(recipe['method_options'])
    for key in ('native_worker_path', 'config_path', 'repo_root'):
        options[key] = str(absolute(options[key]))
    options['native_python_exe'] = str(absolute(recipe['runtime']['method_python']))
    options['observer_debug_recording'] = False
    # The paper episodes and RAUM's default both use 0. ActiveBench supplies the seed at reset.
    if options.pop('seed') != 0:
        raise ValueError('the paper campaign requires seed 0')
    env = recipe_environment(recipe)
    # This selector is owned by docker/paper_env.sh for every method in the campaign.
    if env.pop('ACTIVEBENCH_OWNER_GC_POLICY') != 'freeze_no_full_v1':
        raise ValueError('the recipe needs a different platform GC policy')
    return dict(schema_version=1, methods={'raum': dict(agent='raum', python=options['native_python_exe'],
                                                       options=options)}, method_environments={'raum': env})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scene', choices=scenes())
    parser.add_argument('level', choices=LEVELS)
    parser.add_argument('--config', type=Path, default=RECIPE, help='method recipe, relative to the checkout or absolute')
    parser.add_argument('--out', type=Path, help='new flight name, timestamped by default')
    parser.add_argument('--prepare-only', action='store_true', help='launcher receipt only; no GPU work')
    parser.add_argument('--ros-sensor-payloads', action='store_true',
                        help='send sensor messages over ROS as in ActiveBench campaigns')
    parser.add_argument('--recipe-only', action='store_true', help='write <out>.recipe.yaml and stop')
    parser.add_argument('--native-record', metavar='NAME',
                        help='fly on the native record src/raum/native/NAME (the record of your own build, '
                             'written by scripts/freeze_raum_abi.py) instead of the one the recipe names')
    parser.add_argument('--image', action='store_true',
                        help='use the public container paths and its abi312_multiarch_v1 record')
    parser.add_argument('--campaign-config', action='store_true',
                        help='with --recipe-only also write <out>.methods.yaml for campaign-ros')
    args = parser.parse_args(argv)
    if args.image:
        if args.native_record not in (None, 'abi312_multiarch_v1'):
            parser.error('--image requires the abi312_multiarch_v1 record of this build')
        args.native_record = 'abi312_multiarch_v1'
    if args.recipe_only and args.prepare_only:
        parser.error('choose --recipe-only or --prepare-only')
    if args.recipe_only and args.ros_sensor_payloads:
        parser.error('the campaign already selects its own ROS message transport')
    if args.campaign_config and not args.recipe_only:
        parser.error('--campaign-config requires --recipe-only')
    out = args.out or Path(f"raum-{args.scene}-{args.level}-{datetime.now():%Y%m%d-%H%M%S-%f}")
    if args.image:
        out = Path("/out") / out
        if out.parent != Path("/out") or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", out.name):
            parser.error("Use a new flight name made of letters, digits, dots, underscores or hyphens")
    out = out.absolute()
    if out.exists() or out.is_symlink():
        parser.error('%s exists' % out)
    recipe = out.parent / (out.name + '.recipe.yaml')
    methods = out.parent / (out.name + '.methods.yaml')
    if recipe.exists() or (args.campaign_config and methods.exists()):
        parser.error('configuration exists. Choose a new --out path.')
    try:
        text = cell_recipe(args.scene, args.level, args.native_record, config=args.config)
        if args.image:
            text = image_recipe(text, args.scene)
            if args.ros_sensor_payloads:
                # The Gaussian simulator has a separate interpreter. Both
                # scene families use the same ROS bridge as docker/fly.sh.
                setup = yaml.safe_load(text)
                setup["runtime"]["ros_python"] = "/opt/venvs/habitat-ros312/bin/python"
                text = yaml.safe_dump(setup, sort_keys=False)
        if args.campaign_config:
            settings = campaign_config(yaml.safe_load(text))
        out.parent.mkdir(parents=True, exist_ok=True)
        with recipe.open('x') as stream:
            stream.write(text)
        if args.campaign_config:
            with methods.open('x') as stream:
                yaml.safe_dump(settings, stream, sort_keys=False)
            print(methods)
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.recipe_only:
        print(recipe)
        return 0
    command = [sys.executable, '-m', 'raum', '--config', str(recipe), '--out', str(out)]
    if args.prepare_only:
        command.append('--prepare-only')
    if args.ros_sensor_payloads:
        command.append('--ros-sensor-payloads')
    return subprocess.call(command, cwd=str(ROOT))


if __name__ == '__main__':
    sys.exit(main())
