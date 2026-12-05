"""Test tích hợp training engine trên dữ liệu nhỏ."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml
from PIL import Image

from src.training import backup as backup_module
from src.training.backup import verify_snapshot
from src.training.runner import run_training


def make_data(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data"
    rows: list[dict] = []
    for split in ("train", "val", "test"):
        for label, color in (("glass", (20, 40, 60)), ("paper", (200, 180, 160))):
            for index in range(2):
                relative = f"raw/fake/{label}/{split}_{index}.jpg"
                image_path = data / relative
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (48, 48), color=color).save(image_path)
                rows.append(
                    {
                        "path": relative,
                        "dataset": "realwaste",
                        "label": label,
                        "raw_label": label.capitalize(),
                        "split": split,
                        "group_id": f"g_{split}_{label}_{index}",
                    }
                )

    split_csv = tmp_path / "split.csv"
    with split_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return data, split_csv


def make_config(
    tmp_path: Path,
    data: Path,
    split_csv: Path,
    *,
    evaluate_test: bool = False,
    wandb: dict | None = None,
    backup: dict | None = None,
) -> Path:
    config = {
        "experiment": "rq1_runner_test",
        "rq": "rq1",
        "seed": 42,
        "data": {
            "root": str(data),
            "split_csv": str(split_csv),
            "image_size": 32,
            "batch_size": 2,
            "num_workers": 0,
            "augmentation": False,
            "class_weighting": False,
        },
        "model": {
            "name": "custom_cnn",
            "num_classes": 5,
            "channels": [8, 16, 32, 64],
            "convs_per_stage": [1, 1, 1, 1],
            "dropout": 0.1,
        },
        "training": {
            "epochs": 2,
            "optimizer": "adamw",
            "lr": 0.001,
            "weight_decay": 0.0001,
            "scheduler": "cosine",
            "early_stopping_patience": 5,
            "monitor": "val_macro_f1",
            "amp": False,
            "evaluate_test": evaluate_test,
        },
    }
    if wandb is not None:
        config["wandb"] = wandb
    if backup is not None:
        config["backup"] = backup
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_run_training_end_to_end(tmp_path: Path, plan_factory) -> None:
    data, split_csv = make_data(tmp_path)
    config_path = make_config(tmp_path, data, split_csv)
    plan_path = plan_factory(
        baseline="rq1_runner_test",
        variants=[{"experiment": "rq1_runner_other", "change": "x", "fixed": ["y"]}],
        seeds=[42],
    )

    result = run_training(
        config_path=config_path,
        plan_path=plan_path,
        seed=42,
        limit_batches=1,
        experiments_root=tmp_path / "experiments",
    )

    run_dir = result.run_dir
    assert run_dir.is_dir()
    assert (run_dir / "best.pt").is_file() or (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "checkpoints" / "last.pt").is_file()
    assert (run_dir / "metrics.json").is_file()

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test"] is None
    assert metrics["best_val"]["macro_f1"] >= 0.0
    assert metrics["class_names"] == ["cardboard", "glass", "metal", "paper", "plastic"]

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["plan"]["plan_id"] == "rq1_demo"
    assert run["model"]["name"] == "custom_cnn"
    assert "wandb" not in run
    assert "backup" not in run

    history = [
        json.loads(line)
        for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    epoch_records = [record for record in history if "phase" in record]
    assert len(epoch_records) == 4  # 2 epoch x (train, val)
    val_records = [record for record in epoch_records if record["phase"] == "val"]
    assert "per_class_f1" in val_records[0]


def test_run_training_with_test_evaluation(tmp_path: Path, plan_factory) -> None:
    data, split_csv = make_data(tmp_path)
    config_path = make_config(tmp_path, data, split_csv, evaluate_test=True)
    plan_path = plan_factory(
        baseline="rq1_runner_test",
        variants=[{"experiment": "rq1_runner_other", "change": "x", "fixed": ["y"]}],
        seeds=[42],
    )

    result = run_training(
        config_path=config_path,
        plan_path=plan_path,
        seed=42,
        limit_batches=1,
        experiments_root=tmp_path / "experiments",
    )

    assert result.test is not None
    predictions = result.run_dir / "predictions" / "test.csv"
    assert predictions.is_file()
    rows = list(csv.DictReader(predictions.open(encoding="utf-8")))
    assert len(rows) == 2  # limit 1 batch x batch size 2
    assert "prob_glass" in rows[0]


def test_wandb_disabled_is_recorded_in_metadata(tmp_path: Path, plan_factory) -> None:
    data, split_csv = make_data(tmp_path)
    config_path = make_config(
        tmp_path,
        data,
        split_csv,
        wandb={"enabled": False, "project": "waste-classifier"},
    )
    plan_path = plan_factory(
        baseline="rq1_runner_test",
        variants=[{"experiment": "rq1_runner_other", "change": "x", "fixed": ["y"]}],
        seeds=[42],
    )

    result = run_training(
        config_path=config_path,
        plan_path=plan_path,
        seed=42,
        limit_batches=1,
        experiments_root=tmp_path / "experiments",
    )

    run = json.loads((result.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["wandb"]["enabled"] is False
    assert run["wandb"]["status"] == "disabled"
    assert "url" not in run["wandb"]


def test_wandb_failure_keeps_local_artifacts(tmp_path: Path, plan_factory, monkeypatch) -> None:
    def failing_init(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=failing_init))

    data, split_csv = make_data(tmp_path)
    config_path = make_config(
        tmp_path,
        data,
        split_csv,
        wandb={"enabled": True, "project": "waste-classifier", "mode": "online"},
    )
    plan_path = plan_factory(
        baseline="rq1_runner_test",
        variants=[{"experiment": "rq1_runner_other", "change": "x", "fixed": ["y"]}],
        seeds=[42],
    )

    result = run_training(
        config_path=config_path,
        plan_path=plan_path,
        seed=42,
        limit_batches=1,
        experiments_root=tmp_path / "experiments",
    )

    run_dir = result.run_dir
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "checkpoints" / "best.pt").is_file()

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["wandb"]["status"] == "failed"
    assert "network down" in run["wandb"]["error"]["message"]

    events = [
        json.loads(line)
        for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    errors = [event for event in events if event.get("event") == "wandb_error"]
    assert len(errors) == 1
    assert errors[0]["stage"] == "init"


def test_backup_enabled_creates_verified_snapshots(tmp_path: Path, plan_factory) -> None:
    backup_root = tmp_path / "backup"
    data, split_csv = make_data(tmp_path)
    config_path = make_config(
        tmp_path,
        data,
        split_csv,
        backup={
            "enabled": True,
            "destination": str(backup_root),
            "every_n_epochs": 1,
        },
    )
    plan_path = plan_factory(
        baseline="rq1_runner_test",
        variants=[{"experiment": "rq1_runner_other", "change": "x", "fixed": ["y"]}],
        seeds=[42],
    )

    result = run_training(
        config_path=config_path,
        plan_path=plan_path,
        seed=42,
        limit_batches=1,
        experiments_root=tmp_path / "experiments",
    )

    run = json.loads((result.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["backup"]["status"] == "ok"
    destination = Path(run["backup"]["last_snapshot"]).parent
    snapshots = sorted(destination.iterdir())
    # 2 epoch + 1 final
    assert len(snapshots) == 3
    for snapshot in snapshots:
        assert verify_snapshot(snapshot) == []

    events = [
        json.loads(line)
        for line in (result.run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    completed = [event for event in events if event.get("event") == "backup_completed"]
    assert len(completed) == 3


def test_backup_failure_does_not_break_training(tmp_path: Path, plan_factory, monkeypatch) -> None:
    def failing_copy(source, target):
        raise OSError("drive unavailable")

    monkeypatch.setattr(backup_module.shutil, "copyfile", failing_copy)

    data, split_csv = make_data(tmp_path)
    config_path = make_config(
        tmp_path,
        data,
        split_csv,
        backup={
            "enabled": True,
            "destination": str(tmp_path / "backup"),
            "every_n_epochs": 1,
        },
    )
    plan_path = plan_factory(
        baseline="rq1_runner_test",
        variants=[{"experiment": "rq1_runner_other", "change": "x", "fixed": ["y"]}],
        seeds=[42],
    )

    result = run_training(
        config_path=config_path,
        plan_path=plan_path,
        seed=42,
        limit_batches=1,
        experiments_root=tmp_path / "experiments",
    )

    run_dir = result.run_dir
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "checkpoints" / "best.pt").is_file()

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["backup"]["status"] == "failed"
    assert "drive unavailable" in run["backup"]["error"]

    events = [
        json.loads(line)
        for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    failed = [event for event in events if event.get("event") == "backup_failed"]
    assert failed
    assert all("drive unavailable" in event["error"] for event in failed)
