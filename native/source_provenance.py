"""Strict provenance for ordinary-file optional MoGe sources; no model math."""
import hashlib
import json
from pathlib import Path

MOGE_MANIFEST_SHA256 = 'd7c86ffb3667e25f8f530bc0c8522fac786fa5c748cab2042ceb7098baf34e7e'


def verify_moge_source(source, expected_commit):
    source = Path(source).resolve()
    path = source / 'source_manifest.json'
    raw = path.read_bytes()
    if len(raw) > 2 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != MOGE_MANIFEST_SHA256:
        raise RuntimeError('unknown vendored MoGe source manifest')
    manifest = json.loads(raw)
    if manifest.get('schema') != 'raum_moge_source_snapshot_v1' or manifest.get('commit') != expected_commit:
        raise RuntimeError('vendored MoGe revision differs from the pinned source')
    for relative, expected in manifest['files'].items():
        actual = (source / relative).resolve()
        if not actual.is_relative_to(source) or hashlib.sha256(actual.read_bytes()).hexdigest() != expected:
            raise RuntimeError('vendored MoGe source identity mismatch: ' + relative)
    return manifest['commit']
