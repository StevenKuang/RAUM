"""Exercise the same source guard and host-side helpers a new checkout uses."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "docker/methods/raum/build"


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_container_source_gate_and_corruption(tmp_path):
    pins = tmp_path / "pins"
    pins.mkdir()
    shutil.copyfile(ROOT / "src/raum/native/abi312_v1/manifest.json", pins / "abi312_v1-manifest.json")
    shutil.copyfile(ROOT / "third_party/r3con/SOURCE_MAP.json", pins / "r3con-SOURCE_MAP.json")
    native = tmp_path / "native"
    shutil.copytree(ROOT / "native", native, ignore=shutil.ignore_patterns(
        "pretrained_models", "__pycache__", "build", "*.egg-info"))
    command = [sys.executable, "-I", str(BUILD / "verify_sources.py"), "--estimator", str(native),
               "--r3con", str(ROOT / "third_party/r3con"), "--pins", str(pins)]
    report = json.loads(subprocess.check_output(command))
    assert report["ok"], report["problems"]
    tool = script("freeze_raum_abi")
    template = tool.load_legacy(ROOT)
    inputs = template["manifest"]["build_inputs"]
    assert tool.gated_native_sources(report["native"], tmp_path, ROOT, template)["files"] == len(inputs)
    inputs[next(iter(inputs))] = "0" * 64
    with pytest.raises(tool.FreezeError, match="build inputs changed"):
        tool.gated_native_sources(report["native"], tmp_path, ROOT, template)
    for filename in ("cache_bindings.cpp", "sparse_block.cpp"):
        source = native / "native_variants/assembly_cache/source/src" / filename
        saved = source.read_bytes()
        source.write_bytes(saved + b"\n")
        failed = subprocess.run(command, capture_output=True, check=False)
        assert failed.returncode != 0
        problems = json.loads(failed.stdout)["problems"]
        assert any("sha256 differs" in msg and filename in msg for msg in problems)
        source.write_bytes(saved)


def test_fetch_checks_bytes_and_preserves_destinations(tmp_path, monkeypatch):
    stage = script("stage_raum_assets")
    target = tmp_path / "weights" / "data.bin"
    url = "https://example.org/data.bin"
    source = b"weight"
    identity = hashlib.sha256(source).hexdigest()
    data = b"broken"
    monkeypatch.setattr(stage.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(data))

    def copy():
        stage.copy_verified(url, target, identity, len(source))

    with pytest.raises(SystemExit, match="sha256"):
        copy()
    assert not list(target.parent.iterdir())
    data = source
    copy()
    assert target.read_bytes() == source
    target.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        copy()
    assert target.read_bytes() == b"keep"


def test_source_overlay_uses_live_code_and_excludes_private_files(tmp_path):
    prepare = script("prepare_checkout")
    benchmark, method = tmp_path / "platform", tmp_path / "method"
    for root, name in ((benchmark, "activebench"), (method, "raum")):
        (root / "src" / name).mkdir(parents=True)
        (root / "src" / name / "__init__.py").write_text("")
        (root / "README.md").write_text(name)
        (root / "THIRD_PARTY.md").write_text(name)
        for args in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=Test", "-c", "user.email=test@example.org",
                      "commit", "-qm", "example"]):
            subprocess.run(["git", *args], cwd=root, check=True)
        (root / "outside.txt").write_text("private")
    out = tmp_path / "combined"
    prepare.prepare(benchmark, method, out)
    assert (out / "README.md").read_text() == "activebench"
    assert (out / "RAUM_THIRD_PARTY.md").read_text() == "raum"
    assert not (out / "outside.txt").exists()
    assert (out / "src/raum/__init__.py").exists()
    with pytest.raises(FileExistsError):
        prepare.prepare(benchmark, method, out)
    with pytest.raises(ValueError, match="outside both"):
        prepare.prepare(benchmark, method, method / "combined")
    (benchmark / "README.md").write_text("local edits")
    (method / "src/raum/new.py").write_text("value = 4")
    (method / "configs").mkdir()
    (method / "configs/custom.yaml").write_text("value: 5")
    second = tmp_path / "second"
    records = prepare.prepare(benchmark, method, second)
    assert records["ActiveBench"]["modified"] and records["RAUM"]["modified"]
    assert (second / "README.md").read_text() == "local edits"
    assert (second / "src/raum/new.py").read_text() == "value = 4"
    assert (second / "configs/custom.yaml").read_text() == "value: 5"
    assert not (second / ".git").exists()
    assert not (out / "src/raum/new.py").exists()


def test_image_paths_preserve_estimator_settings(monkeypatch):
    from activebench import __file__ as source
    from activebench.realtime_campaign import validate_method_environments
    monkeypatch.setenv("ACTIVEBENCH_ROOT", str(Path(source).resolve().parents[2]))
    launcher = script("raum_flight")
    for scene, simulator in [("apartment_1", "/opt/venvs/habitat-ros312/bin/python"),
                             ("interior_0637", "/opt/conda/envs/habitat-gs/bin/python")]:
        original = launcher.cell_recipe(scene, "d0")
        before = yaml.safe_load(original)
        recipe = yaml.safe_load(launcher.image_recipe(original, scene))
        assert recipe["runtime"]["habitat_python"] == simulator
        assert recipe["episode"] == before["episode"]
        method = "/opt/venvs/active-recon-ros312/bin/python"
        assert recipe["method_options"] == dict(before["method_options"], native_python_exe=method)
        assert recipe["environment"]["HF_HUB_OFFLINE"] == "1"
        catalog = launcher.campaign_config(recipe)
        assert catalog["methods"]["raum"]["python"] == method
        validate_method_environments(catalog["method_environments"], catalog["methods"])
        assert "ACTIVEBENCH_OWNER_GC_POLICY" not in catalog["method_environments"]["raum"]
        assert "seed" not in catalog["methods"]["raum"]["options"]
        assert catalog["methods"]["raum"]["options"]["initial_calibration"] == before["method_options"]["initial_calibration"]
        recipe["method_options"]["seed"] = 1
        with pytest.raises(ValueError, match="seed"):
            launcher.campaign_config(recipe)


def test_common_selection_and_invalid_streams():
    score = script("score_flight")
    assert score.selection([{"time": t} for t in (0.1, 0.9, 1.1, 1.95, 2.2)]) == [0, 2, 4]
    for stamps in ([], [1, 1], [1, 0], [1, float("nan")]):
        with pytest.raises(ValueError):
            score.selection([{"time": t} for t in stamps])

def test_score_requires_a_map_available_before_the_deadline():
    score = script("score_flight")
    clock = dict(deadline_monotonic_s=400.0, final_sim_time=300)
    record = dict(source=dict(available_monotonic_s=399.5), acquisition_deadline_monotonic_s=400.0,
                  available_within_acquisition_budget=True, final_optimization=False)
    assert score.check_deadline(clock, record) == 0.5
    for changes in (dict(source=dict(available_monotonic_s=400.01)),
                    dict(source=dict(available_monotonic_s=float("nan"))),
                    dict(acquisition_deadline_monotonic_s=401.0),
                    dict(available_within_acquisition_budget=False), dict(final_optimization=True)):
        with pytest.raises(ValueError, match="deadline"):
            score.check_deadline(clock, dict(record, **changes))


def test_public_asset_catalog_needs_no_installation_sidecars(tmp_path, monkeypatch):
    stage = script("stage_raum_assets")
    entry = dict(id="model", kind="weights", target="blobs/file", public_url="https://example.org/model",
                 bytes=4, sha256=hashlib.sha256(b"data").hexdigest(), links={"hub/model": "../blobs/file"})
    index = tmp_path / "weights.json"
    index.write_text(json.dumps([entry]))
    monkeypatch.setattr(stage, "WEIGHTS", index)
    monkeypatch.setattr(stage.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"data"))
    folder = tmp_path / "data"
    assert stage.main(["--fetch", "--dest", str(folder)]) == 0
    assert {x.name for x in folder.iterdir()} == {"hub", "blobs"}
    assert stage.main(["--verify-only", "--dest", str(folder)]) == 0
    monkeypatch.setattr(stage.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    assert stage.main(["--fetch", "--dest", str(folder)]) == 0
    (folder / "blobs/file").write_bytes(b"xxxx")
    assert stage.verify_assets(folder, [entry]) == ["blobs/file"]
    with pytest.raises(SystemExit, match="different identity"):
        stage.main(["--fetch", "--dest", str(folder)])
    (folder / "blobs/file").write_bytes(b"data")
    (folder / "hub/model").unlink()
    (folder / "hub/model").symlink_to("../blobs/wrong")
    assert stage.verify_assets(folder, [entry]) == ["hub/model"]


def test_engine_record_checks_runtime_device_inputs_and_bytes(tmp_path):
    spec = importlib.util.spec_from_file_location("build_trt_engines", BUILD.parent / "build_trt_engines.py")
    engines = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engines)
    gpu = {"name": "test GPU", "compute_capability": "12.0"}
    entries = {}
    for name, options in engines.ENGINES.items():
        (tmp_path / name).write_bytes(b"data")
        entries[name] = dict(sha256=hashlib.sha256(b"data").hexdigest(), bytes=4,
                             onnx_sha256=engines.onnx_pins()[options["onnx"]])
    receipt = dict(schema="raum_trt_engines_v1", gpu=gpu, tensorrt_version="10.13.3.9", torch_cuda="12.8",
                   engines=entries)
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    engines.verify_engines(tmp_path, gpu, "10.13.3.9", "12.8")
    for device, trt, cuda in ((dict(gpu, name="other"), "10.13.3.9", "12.8"),
                              (dict(gpu, compute_capability="9.0"), "10.13.3.9", "12.8"),
                              (gpu, "10.0", "12.8"), (gpu, "10.13.3.9", "12.1")):
        with pytest.raises(ValueError, match="mismatch"):
            engines.verify_engines(tmp_path, device, trt, cuda)
    name = next(iter(entries))
    (tmp_path / name).write_bytes(b"xxxx")
    with pytest.raises(ValueError, match="identity"):
        engines.verify_engines(tmp_path, gpu, "10.13.3.9", "12.8")
    (tmp_path / name).write_bytes(b"data")
    entries[name]["onnx_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="identity"):
        engines.verify_engines(tmp_path, gpu, "10.13.3.9", "12.8")


def test_custom_recipe_keeps_requested_settings_and_uses_packaged_episode(tmp_path, monkeypatch):
    from activebench import __file__ as source
    monkeypatch.setenv("ACTIVEBENCH_ROOT", str(Path(source).resolve().parents[2]))
    launcher = script("raum_flight")
    settings = yaml.safe_load(launcher.RECIPE.read_text())
    settings["episode"] = "ignore-this-user-path"
    settings["method_options"]["action_execution_prefix_s"] = 5.0
    path = tmp_path / "edited.yaml"
    path.write_text("# local changes\n" + yaml.safe_dump(settings, sort_keys=True))
    recipe = yaml.safe_load(launcher.cell_recipe("apartment_1", "d3", config=path))
    assert recipe["episode"].endswith("scenes/apartment_1/episodes/apartment_1__d3__s0.yaml")
    assert recipe["method_options"] == settings["method_options"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="launch recipe"):
        launcher.cell_recipe("apartment_1", "d3", config=path)
