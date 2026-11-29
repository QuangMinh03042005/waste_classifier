"""Test backup checkpoint: copy an toàn, checksum, manifest và restore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.training import backup as backup_module
from src.training.backup import (
    MANIFEST_NAME,
    BackupError,
    CheckpointBackup,
    restore_snapshot,
    sha256_file,
    verify_snapshot,
)


def make_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "rq2_mobilenetv3s_full_s42"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "predictions").mkdir()
    (run_dir / "run.json").write_text('{"run_id": "rq2_full_s42"}', encoding="utf-8")
    (run_dir / "config.yaml").write_text("experiment: demo\n", encoding="utf-8")
    (run_dir / "plan.yaml").write_text("plan_id: demo\n", encoding="utf-8")
    (run_dir / "history.jsonl").write_text('{"epoch": 1}\n', encoding="utf-8")
    (run_dir / "metrics.json").write_text('{"best_val": {}}', encoding="utf-8")
    (run_dir / "predictions" / "test.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (run_dir / "checkpoints" / "last.pt").write_bytes(b"last-checkpoint-bytes")
    (run_dir / "checkpoints" / "best.pt").write_bytes(b"best-checkpoint-bytes")
    return run_dir


def make_backup(tmp_path: Path, run_dir: Path, **overrides) -> CheckpointBackup:
    config = {
        "enabled": True,
        "destination": str(tmp_path / "backup"),
        "every_n_epochs": 1,
    }
    config.update(overrides)
    return CheckpointBackup(config, run_id=run_dir.name, run_dir=run_dir)


def test_disabled_backup_is_noop(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    backup = CheckpointBackup({}, run_id=run_dir.name, run_dir=run_dir)

    result = backup.backup(1)

    assert backup.enabled is False
    assert result.status == "disabled"
    assert backup.info()["status"] == "disabled"
    assert not (tmp_path / "backup").exists()


def test_missing_destination_raises(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)

    with pytest.raises(BackupError, match="destination"):
        CheckpointBackup({"enabled": True}, run_id=run_dir.name, run_dir=run_dir)


def test_backup_copies_and_verifies(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    backup = make_backup(tmp_path, run_dir)

    result = backup.backup(7, reason="epoch")

    assert result.ok is True
    snapshot = result.snapshot_dir
    assert snapshot is not None and snapshot.is_dir()
    assert verify_snapshot(snapshot) == []

    manifest = json.loads((snapshot / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["status"] == "ok"
    assert manifest["epoch"] == 7
    assert manifest["reason"] == "epoch"
    assert manifest["run_id"] == run_dir.name
    assert manifest["created_at"]

    paths = {entry["path"] for entry in manifest["files"]}
    assert "checkpoints/last.pt" in paths
    assert "checkpoints/best.pt" in paths
    assert "history.jsonl" in paths
    for entry in manifest["files"]:
        source = run_dir / entry["path"]
        target = snapshot / entry["path"]
        assert entry["bytes"] == source.stat().st_size
        assert entry["sha256"] == sha256_file(source)
        assert target.read_bytes() == source.read_bytes()

    assert backup.info()["status"] == "ok"
    assert backup.info()["last_snapshot"] == str(snapshot)


def test_snapshot_without_checkpoint_fails(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text("{}", encoding="utf-8")
    backup = make_backup(tmp_path, run_dir)

    result = backup.backup(1)

    assert result.status == "failed"
    assert "checkpoint" in str(result.error)
    assert backup.last_snapshot is None


def test_copy_failure_is_recorded_without_raising(tmp_path: Path, monkeypatch) -> None:
    run_dir = make_run_dir(tmp_path)
    backup = make_backup(tmp_path, run_dir)

    def failing_copy(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(backup_module.shutil, "copyfile", failing_copy)

    result = backup.backup(3)

    assert result.status == "failed"
    assert "disk full" in str(result.error)
    assert (run_dir / "checkpoints" / "last.pt").read_bytes() == b"last-checkpoint-bytes"
    manifest = json.loads((result.snapshot_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"


def test_checksum_mismatch_is_detected(tmp_path: Path, monkeypatch) -> None:
    run_dir = make_run_dir(tmp_path)
    backup = make_backup(tmp_path, run_dir)
    real_copy = backup_module.shutil.copyfile

    def corrupt_copy(source, target):
        real_copy(source, target)
        if str(target).endswith("last.pt"):
            Path(target).write_bytes(b"corrupted")

    monkeypatch.setattr(backup_module.shutil, "copyfile", corrupt_copy)

    result = backup.backup(1)

    assert result.status == "failed"
    assert "checksum" in str(result.error)


def test_verify_detects_tampering(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    backup = make_backup(tmp_path, run_dir)
    result = backup.backup(1)
    assert result.snapshot_dir is not None

    with (result.snapshot_dir / "checkpoints" / "last.pt").open("ab") as handle:
        handle.write(b"tampered")

    errors = verify_snapshot(result.snapshot_dir)
    assert any("size lệch" in error or "sha256 lệch" in error for error in errors)


def test_restore_snapshot_roundtrip(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    backup = make_backup(tmp_path, run_dir)
    result = backup.backup(2)
    assert result.snapshot_dir is not None

    restored = restore_snapshot(result.snapshot_dir, tmp_path / "restored")

    assert (restored / "checkpoints" / "last.pt").read_bytes() == b"last-checkpoint-bytes"
    assert (restored / "run.json").is_file()
    assert verify_snapshot(result.snapshot_dir) == []

    with pytest.raises(BackupError, match="không rỗng"):
        restore_snapshot(result.snapshot_dir, restored)


def test_restore_rejects_corrupted_snapshot(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    backup = make_backup(tmp_path, run_dir)
    result = backup.backup(2)
    assert result.snapshot_dir is not None

    (result.snapshot_dir / "checkpoints" / "last.pt").write_bytes(b"broken")

    with pytest.raises(BackupError, match="không hợp lệ"):
        restore_snapshot(result.snapshot_dir, tmp_path / "restored")
