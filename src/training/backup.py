"""Backup checkpoint an toàn cho training (tuỳ chọn, mặc định tắt).

Sao chép checkpoint/log từ run dir sang một thư mục đích (local hoặc Drive)
theo từng epoch, xác minh kích thước và SHA-256 trước khi đánh dấu thành công.
Mỗi snapshot là một thư mục riêng, không ghi đè snapshot cũ, nên có thể dùng để
khôi phục khi Colab bị ngắt. Không upload gì lên W&B.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BACKUP_FILES = (
    "run.json",
    "config.yaml",
    "plan.yaml",
    "history.jsonl",
    "metrics.json",
    "predictions/test.csv",
    "checkpoints/last.pt",
    "checkpoints/best.pt",
)
CHECKPOINT_FILES = ("checkpoints/last.pt", "checkpoints/best.pt")
MANIFEST_NAME = "manifest.json"


class BackupError(RuntimeError):
    """Lỗi cấu hình, copy hoặc xác minh checksum của backup."""


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Tính SHA-256 của file theo từng chunk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class BackupResult:
    """Kết quả một lần backup."""

    status: str
    snapshot_dir: Path | None = None
    files: tuple[dict[str, Any], ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class CheckpointBackup:
    """Sao chép run dir sang snapshot mới, kiểm tra checksum trước khi chốt.

    Config:
        backup:
          enabled: true
          destination: /content/experiments_backup/rq2_safe
          every_n_epochs: 1
    """

    config: Mapping[str, Any]
    run_id: str
    run_dir: Path
    enabled: bool = field(init=False)
    destination: Path | None = field(init=False, default=None)
    every_n_epochs: int = field(init=False, default=1)
    last_snapshot: Path | None = field(init=False, default=None)
    last_status: str = field(init=False, default="disabled")
    error: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.config = dict(self.config or {})
        self.run_id = str(self.run_id)
        self.run_dir = Path(self.run_dir)
        self.enabled = bool(self.config.get("enabled", False))
        self.every_n_epochs = max(1, int(self.config.get("every_n_epochs", 1)))
        if not self.enabled:
            return

        destination = self.config.get("destination")
        if not destination:
            raise BackupError(
                "backup.destination phải được đặt khi backup.enabled=true "
                "(ví dụ /content/experiments_backup/rq2_safe)."
            )
        self.destination = Path(str(destination)).expanduser()
        self.last_status = "pending"

    def backup(self, epoch: int, *, reason: str = "epoch") -> BackupResult:
        """Tạo snapshot mới và trả kết quả; không raise khi lỗi runtime."""
        if not self.enabled or self.destination is None:
            return BackupResult(status="disabled")

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"{reason}_e{int(epoch):04d}_{stamp}"
        snapshot = self.destination / self.run_id / name
        started_at = datetime.now(UTC).isoformat()
        files: list[dict[str, Any]] = []
        error: str | None = None

        try:
            snapshot.mkdir(parents=True, exist_ok=False)
            for relative in BACKUP_FILES:
                source = self.run_dir / relative
                if not source.is_file():
                    continue
                files.append(self._copy_verified(source, snapshot / relative, relative))
            if not any(entry["path"] in CHECKPOINT_FILES for entry in files):
                raise BackupError("không tìm thấy checkpoints/last.pt hoặc best.pt để backup")
        except (OSError, BackupError) as exc:
            error = f"{type(exc).__name__}: {exc}"

        status = "ok" if error is None else "failed"
        manifest = {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "epoch": int(epoch),
            "reason": str(reason),
            "created_at": started_at,
            "source_dir": str(self.run_dir),
            "snapshot_dir": str(snapshot),
            "status": status,
            "error": error,
            "files": files,
        }
        if snapshot.is_dir():
            try:
                self._write_manifest(snapshot, manifest)
            except (OSError, BackupError) as exc:
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"
                manifest["status"] = status
                manifest["error"] = error

        self.last_status = status
        self.error = error
        if status == "ok":
            self.last_snapshot = snapshot
            return BackupResult(status=status, snapshot_dir=snapshot, files=tuple(files))
        return BackupResult(
            status=status,
            snapshot_dir=snapshot if snapshot.is_dir() else None,
            files=tuple(files),
            error=error,
        )

    def _copy_verified(self, source: Path, target: Path, relative: str) -> dict[str, Any]:
        """Copy một file và xác minh size + SHA-256 trước khi trả metadata."""
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        source_size = source.stat().st_size
        target_size = target.stat().st_size
        source_hash = sha256_file(source)
        target_hash = sha256_file(target)
        if source_size != target_size or source_hash != target_hash:
            raise BackupError(
                f"checksum lệch {relative}: {source_size}->{target_size} bytes, "
                f"sha256 {source_hash[:12]}->{target_hash[:12]}"
            )
        return {"path": relative, "bytes": target_size, "sha256": target_hash}

    def _write_manifest(self, snapshot: Path, manifest: dict[str, Any]) -> None:
        path = snapshot / MANIFEST_NAME
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        json.loads(path.read_text(encoding="utf-8"))

    def info(self) -> dict[str, Any]:
        """Metadata JSON-serializable để ghi vào `run.json`."""
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "every_n_epochs": self.every_n_epochs,
            "status": self.last_status,
        }
        if self.destination is not None:
            payload["destination"] = str(self.destination)
        if self.last_snapshot is not None:
            payload["last_snapshot"] = str(self.last_snapshot)
        if self.error:
            payload["error"] = self.error
        return payload


def verify_snapshot(snapshot_dir: Path) -> list[str]:
    """Kiểm tra snapshot theo manifest; trả danh sách lỗi (rỗng = hợp lệ)."""
    snapshot = Path(snapshot_dir)
    manifest_path = snapshot / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"thiếu {MANIFEST_NAME}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"manifest không đọc được: {exc}"]

    errors: list[str] = []
    if manifest.get("status") != "ok":
        errors.append(f"manifest status={manifest.get('status')!r}: {manifest.get('error')}")
    files = manifest.get("files") or []
    if not files:
        errors.append("manifest không có file nào")
    for entry in files:
        relative = entry.get("path")
        if not relative:
            errors.append("manifest thiếu path")
            continue
        path = snapshot / relative
        if not path.is_file():
            errors.append(f"thiếu file {relative}")
            continue
        size = path.stat().st_size
        if size != entry.get("bytes"):
            errors.append(f"size lệch {relative}: {size} != {entry.get('bytes')}")
        if sha256_file(path) != entry.get("sha256"):
            errors.append(f"sha256 lệch {relative}")
    return errors


def restore_snapshot(snapshot_dir: Path, destination: Path) -> Path:
    """Khôi phục snapshot đã verify vào một run dir rỗng (dùng cho --resume)."""
    snapshot = Path(snapshot_dir)
    destination = Path(destination)
    errors = verify_snapshot(snapshot)
    if errors:
        raise BackupError("snapshot không hợp lệ: " + "; ".join(errors))
    if destination.exists() and any(destination.iterdir()):
        raise BackupError(f"thư mục đích không rỗng: {destination}")

    manifest = json.loads((snapshot / MANIFEST_NAME).read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        source = snapshot / entry["path"]
        target = destination / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if target.stat().st_size != entry["bytes"] or sha256_file(target) != entry["sha256"]:
            raise BackupError(f"khôi phục lỗi checksum: {entry['path']}")
    return destination
