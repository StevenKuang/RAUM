#!/usr/bin/env python3
"""Isolated opt-in initializer linearization; never edits native source files."""
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import marshal
import math
import os
from pathlib import Path
import sys
import time

NATIVE = Path(__file__).resolve().parent
BA_PATH = NATIVE / 'estimator/geom/ba.py'
CACHED_PATH = NATIVE / 'native_cached_worker.py'
BA_SHA = 'bb4fb49ab76a71100e9ada61a6d34b989d0a635f09822ecf7c497426fb342282'
FUNCTION_SHA = '2ea13ac4665bacd722569c6022e123fb60027ced1202b628bbc6746952111812'
CACHED_SHA = '0faf83f1e3f7235ba80c3bbd61932b9c337d0d56327dea973354fa5811121d4f'
POLICY_ENV = 'RAUM_NATIVE_INITIALIZATION_LINEARIZATION_POLICY'
POLICIES = ('native', 'initializer_log_scale_consistent_v1')
INITIALIZERS = ('InitializeGravityDirectionDynamic', 'InitializeVeloBiasGdir', 'InitializeFullInertialBA')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def policy(value):
    require(value in POLICIES, 'unsupported initialization linearization policy')
    return value


def source_function(path=BA_PATH):
    require(sha(path) == BA_SHA, 'unknown native BA source hash')
    text = Path(path).read_text(); tree = ast.parse(text)
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_preint_factors']
    require(len(matches) == 1, 'unique native initializer assembly required')
    node = matches[0]; source = ast.get_source_segment(text, node)
    require(digest(source) == FUNCTION_SHA, 'unknown initializer function source hash')
    return node, source


def corrected_ast(path=BA_PATH):
    """Only: Python scale keyword, CPP scale argument, one Js log chain factor."""
    original, source = source_function(path)
    changed = copy.deepcopy(original)
    calls = [n for n in ast.walk(changed) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == 'inter' and n.func.attr == 'jacobian']
    require(len(calls) == 2, 'unexpected native Jacobian call count')
    python_call = next((n for n in calls if len(n.args) == 5 and not n.keywords), None)
    cpp_call = next((n for n in calls if len(n.args) == 6 and isinstance(n.args[-1], ast.Constant) and n.args[-1].value == 1.), None)
    require(python_call is not None and cpp_call is not None, 'unknown native Jacobian argument convention')
    python_call.keywords.append(ast.keyword(arg='scale', value=ast.Name(id='scale', ctx=ast.Load())))
    cpp_call.args[-1] = ast.Name(id='scale', ctx=ast.Load())
    loop = next(n for n in changed.body if isinstance(n, ast.For))
    places = [i for i, n in enumerate(loop.body) if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == 'wo_pose']
    require(len(places) == 1, 'unknown native assembly insertion boundary')
    position = places[0]
    chain = ast.parse('Js = Js * scale').body[0]
    ast.copy_location(chain, loop.body[position]); loop.body.insert(position, chain)
    inverse = copy.deepcopy(changed)
    for call in [n for n in ast.walk(inverse) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == 'inter' and n.func.attr == 'jacobian']:
        if len(call.args) == 5:
            require(len(call.keywords) == 1 and call.keywords[0].arg == 'scale', 'unexpected AST edit')
            call.keywords.clear()
        else:
            call.args[-1] = ast.Constant(value=1.)
    inverse_loop = next(n for n in inverse.body if isinstance(n, ast.For))
    require(ast.dump(inverse_loop.body[position], include_attributes=False) == ast.dump(chain, include_attributes=False), 'unexpected scale-chain AST')
    inverse_loop.body.pop(position)
    require(ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False), 'unapproved semantic AST edit')
    ast.fix_missing_locations(changed)
    return changed, dict(original_function_sha256=digest(source), corrected_function_ast_sha256=digest(ast.dump(changed, include_attributes=False)),
        corrected_function_source_sha256=digest(ast.unparse(changed)), permitted_semantic_edits=[
            'Python inter.jacobian receives scale=scale', 'CPP inter.jacobian last argument receives scale',
            'Js multiplied once by scale before assembling log-scale column'], AST_inverse_identity_verified=True)


def install(module, selected, *, path=BA_PATH):
    selected = policy(selected)
    original_ast, original_source = source_function(path)
    require(Path(module.__file__).resolve() == Path(path).resolve(), 'wrong imported BA module')
    original = module.get_preint_factors
    require(digest(inspect.getsource(original).rstrip()) == FUNCTION_SHA, 'loaded initializer callable is not the held original')
    require(original.__globals__ is module.__dict__, 'wrong initializer global namespace')
    original_cpp = module.get_preint_factors_cpp
    proof = dict(policy=selected, original_ba_path=str(Path(path).resolve()), original_ba_sha256=BA_SHA,
        original_function_sha256=digest(original_source), original_callable_preserved=selected == 'native',
        regular_cpp_callable_preserved=True, scope='GDir=True initializer assembly only; GDir=False dispatches original; batched regular BA untouched',
        worker_path=str(Path(__file__).resolve()), worker_sha256=sha(__file__), extra_CUDA_copies=False,
        scale_records=[], initializer_calls=0 if selected != 'native' else None, native_off_has_no_call_wrapper=selected == 'native')
    installed = original
    if selected != 'native':
        corrected, change_proof = corrected_ast(path)
        namespace = dict(module.__dict__)
        exec(compile(ast.Module(body=[corrected], type_ignores=[]), str(path), 'exec'), namespace)
        adapted = namespace['get_preint_factors']
        proof.update(change_proof, adapted_code_sha256=hashlib.sha256(marshal.dumps(adapted.__code__)).hexdigest())
        def initializer_only(poses_bw, velos_w, biass_w, preints, Rwg, ii, jj, GDir=False, wo_pose=False, scale=1, preint_scale=1e-5):
            if not GDir:
                return original(poses_bw, velos_w, biass_w, preints, Rwg, ii, jj,
                                GDir=GDir, wo_pose=wo_pose, scale=scale, preint_scale=preint_scale)
            proof['initializer_calls'] += 1
            if type(scale) in (int, float) and math.isfinite(scale):
                proof['scale_records'].append(scale)
            else:
                proof['scale_records'].append(None)
            return adapted(poses_bw, velos_w, biass_w, preints, Rwg, ii, jj,
                           GDir=GDir, wo_pose=wo_pose, scale=scale, preint_scale=preint_scale)
        installed = initializer_only
        module.get_preint_factors = installed
    require(module.get_preint_factors_cpp is original_cpp, 'regular CPP callable changed')
    for name in INITIALIZERS:
        require(getattr(module, name).__globals__.get('get_preint_factors') is installed, 'initializer imported symbol binding mismatch: ' + name)
    proof['initializer_global_bindings_verified'] = list(INITIALIZERS)
    proof['installed_callable_code_sha256'] = hashlib.sha256(marshal.dumps(installed.__code__)).hexdigest()
    return dict(proof=proof, original=original, original_cpp=original_cpp, installed=installed, module=module)


def verify_live_binding(state, video_module=None):
    module, installed = state['module'], state['installed']
    require(module.get_preint_factors is installed and module.get_preint_factors_cpp is state['original_cpp'], 'live math callable binding changed')
    for name in INITIALIZERS:
        require(getattr(module, name).__globals__['get_preint_factors'] is installed, 'live initializer binding changed')
    if video_module is not None:
        require(video_module._get_preint_factors is state['original_cpp'], 'regular native CPP alias changed or unsupported fallback')
        state['proof']['actual_regular_video_alias_verified'] = True


def worker_class(cached):
    """Subclass the original cached worker; retain its first-track sidecars."""
    class ScaleWorker(cached.NativeWorker):
        def init(self, request):
            selected = policy(os.environ.get(POLICY_ENV, 'native'))
            require('initialization_linearization_policy' not in request, 'math policy is an immutable driver environment selector')
            result = super().init(request)
            sys.path.insert(0, str(NATIVE / 'estimator'))
            import geom.ba as ba
            self._linearization = install(ba, selected)
            self._linearization['proof'].update(cached_worker_path=str(CACHED_PATH), cached_worker_sha256=CACHED_SHA,
                original_cache_binding_checks_preserved=True)
            self._math_receipt('initialized')
            return result
        def attach_stage_observers(self):
            result = super().attach_stage_observers()
            video_module = sys.modules[type(self.slam.video).__module__]
            verify_live_binding(self._linearization, video_module)
            self._math_receipt('first_track_bindings')
            return result
        def _math_receipt(self, phase):
            if getattr(self, '_linearization', None) is None or self.output is None:
                return
            verify_live_binding(self._linearization)
            require(sha(BA_PATH) == BA_SHA and sha(CACHED_PATH) == CACHED_SHA, 'math/cache source changed while worker live')
            proof = dict(self._linearization['proof'], schema='initializer_linearization_policy_v1', phase=phase)
            path = Path(self.output) / 'linearization-policy.json'
            stage = path.with_name('linearization-policy-' + phase + '.json')
            if stage.exists():
                prior = json.loads(stage.read_text())
                require({k: v for k, v in prior.items() if k != 'receipt_emit_monotonic_s'} == proof,
                        'immutable math stage receipt changed')
            else:
                with stage.open('x') as stream:
                    json.dump(dict(proof, receipt_emit_monotonic_s=time.monotonic()), stream, indent=2, allow_nan=False)
                    stream.write('\n')
            proof['receipt_emit_monotonic_s'] = time.monotonic()
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(proof, indent=2, allow_nan=False) + '\n')
            temporary.replace(path)
        def close(self, request):
            try:
                return super().close(request)
            finally:
                self._math_receipt('closed')
    return ScaleWorker


def load_cached():
    policy(os.environ.get(POLICY_ENV, 'native'))
    require(sha(CACHED_PATH) == CACHED_SHA, 'unknown cached worker source hash')
    sys.path.insert(0, str(NATIVE))
    spec = importlib.util.spec_from_file_location('_held_cached_scale_worker', CACHED_PATH)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    require(module.WORKER_MODE == 'native', 'scale variant requires native cached worker mode')
    return module


def main():
    cached = load_cached()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno()); sys.stdout = sys.stderr
    worker = worker_class(cached)()
    try:
        cached._native.serve(worker, sys.stdin, protocol)
    finally:
        worker.close({})


if __name__ == '__main__':
    main()
