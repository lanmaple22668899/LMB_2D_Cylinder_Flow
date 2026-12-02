"""Keep frozen snapshots protected without pinning an unrelated live project."""
import hashlib
import json

import pytest
import run_experiment


@pytest.fixture
def source_tree(tmp_path, monkeypatch):
    base = tmp_path/'experiment'
    snapshot = base/'original'
    external = tmp_path/'live_source'
    snapshot.mkdir(parents=True)
    external.mkdir()
    data = b'Re = 200.0\n'
    (snapshot/'config.py').write_bytes(data)
    (external/'config.py').write_bytes(data)
    manifest = dict(source=str(external), files={
        'config.py': dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))})
    (base/'source_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    monkeypatch.setattr(run_experiment, 'BASE', base)
    return snapshot, external


def test_external_config_can_change(source_tree):
    snapshot, external = source_tree
    (external/'config.py').write_text('Re = 100.0\n', encoding='utf-8')
    assert run_experiment.verify_sources() == 1
    with pytest.raises(ValueError, match='Source integrity check failed'):
        run_experiment.verify_sources(check_external=True)


def test_external_source_is_not_required(source_tree):
    snapshot, external = source_tree
    (external/'config.py').unlink()
    external.rmdir()
    assert run_experiment.verify_sources() == 1
    with pytest.raises(FileNotFoundError):
        run_experiment.verify_sources(check_external=True)


def test_snapshot_modification_is_rejected(source_tree):
    snapshot, external = source_tree
    (snapshot/'config.py').write_text('Re = 50.0\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Source integrity check failed'):
        run_experiment.verify_sources()


def test_missing_snapshot_is_rejected(source_tree):
    snapshot, external = source_tree
    (snapshot/'config.py').unlink()
    with pytest.raises(FileNotFoundError):
        run_experiment.verify_sources()


def test_strict_audit_accepts_matching_sources(source_tree):
    assert run_experiment.verify_sources(check_external=True) == 1
