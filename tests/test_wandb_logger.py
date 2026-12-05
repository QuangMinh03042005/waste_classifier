"""Test wrapper W&B: no-op, logging theo epoch và xử lý lỗi mạng."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from src.training.wandb_logger import WandbLogger


class _FakeRun:
    def __init__(self, *, fail_log: bool = False, fail_finish: bool = False) -> None:
        self.logged: list[dict] = []
        self.finished = False
        self.fail_log = fail_log
        self.fail_finish = fail_finish
        self.url = "https://wandb.ai/demo/waste-classifier/runs/abc123"

    def log(self, payload: dict, step: int | None = None) -> None:
        if self.fail_log:
            raise RuntimeError("network down")
        self.logged.append({"payload": payload, "step": step})

    def finish(self) -> None:
        if self.fail_finish:
            raise RuntimeError("finish timeout")
        self.finished = True


class _FakeTable:
    def __init__(self, *, columns: list[str], data: list[list]) -> None:
        self.columns = columns
        self.data = data


def _fake_module(run: _FakeRun) -> SimpleNamespace:
    def init(**kwargs):
        run.init_kwargs = kwargs
        return run

    return SimpleNamespace(init=init, Table=_FakeTable)


def test_disabled_logger_is_noop() -> None:
    logger = WandbLogger({}, run_id="demo", run_config={})

    assert logger.enabled is False
    assert logger.status == "disabled"
    assert logger.info()["status"] == "disabled"
    assert "url" not in logger.info()

    logger.log_epoch(1, {}, {}, learning_rate=0.1)
    logger.log_summary({}, None, {})
    logger.finish()


def test_enabled_logger_logs_metrics_and_metadata(monkeypatch) -> None:
    run = _FakeRun()
    monkeypatch.setitem(sys.modules, "wandb", _fake_module(run))

    logger = WandbLogger(
        {"enabled": True, "project": "waste-classifier", "mode": "offline"},
        run_id="rq2_mobilenetv3s_full_s42",
        run_config={"experiment": "rq2_mobilenetv3s_full", "seed": 42},
        metadata={"run_id": "rq2_mobilenetv3s_full_s42", "seed": 42, "git_commit": "abc"},
    )

    assert logger.status == "running"
    assert run.init_kwargs["mode"] == "offline"
    assert run.init_kwargs["project"] == "waste-classifier"
    assert run.init_kwargs["name"] == "rq2_mobilenetv3s_full_s42"
    assert run.init_kwargs["config"]["git_commit"] == "abc"
    assert run.init_kwargs["config"]["seed"] == 42
    assert logger.info()["url"].startswith("https://wandb.ai/")

    logger.log_epoch(
        3,
        {"loss": 1.0, "accuracy": 0.5, "macro_f1": 0.4},
        {
            "loss": 0.9,
            "accuracy": 0.6,
            "balanced_accuracy": 0.55,
            "macro_f1": 0.5,
            "per_class": {
                "glass": {"precision": 0.5, "recall": 0.4, "f1": 0.44},
                "paper": {"precision": 0.7, "recall": 0.6, "f1": 0.64},
            },
            "confusion_matrix": [[1, 2], [3, 4]],
        },
        learning_rate=0.0005,
        class_names=("glass", "paper"),
    )

    record = run.logged[0]
    assert record["step"] == 3
    payload = record["payload"]
    assert payload["learning_rate"] == 0.0005
    assert payload["train/loss"] == 1.0
    assert payload["val/macro_f1"] == 0.5
    assert payload["val/balanced_accuracy"] == 0.55
    assert payload["val/recall/glass"] == 0.4
    assert payload["val/f1/paper"] == 0.64
    assert payload["val/confusion_matrix"] == [[1, 2], [3, 4]]
    assert payload["val/confusion_matrix_table"].columns == ["true\\pred", "glass", "paper"]

    logger.log_summary(
        {"epoch": 3, "macro_f1": 0.5, "loss": 0.9},
        {"macro_f1": 0.45, "accuracy": 0.6, "per_class": {"glass": {"recall": 0.4}}},
        {"params": 100, "train_time_sec": 12.5},
        early_stopped=True,
        epochs_run=3,
        epochs_planned=50,
    )
    summary = run.logged[1]["payload"]
    assert summary["summary/best_epoch"] == 3
    assert summary["summary/best_val_macro_f1"] == 0.5
    assert summary["summary/early_stopped"] is True
    assert summary["summary/epochs_run"] == 3
    assert summary["test/macro_f1"] == 0.45
    assert "test/per_class" not in summary

    logger.finish()
    assert run.finished is True
    assert logger.status == "finished"
    assert logger.info()["status"] == "finished"
    assert json.dumps(logger.info())


def test_init_failure_is_recorded_without_raising(monkeypatch) -> None:
    def failing_init(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=failing_init))

    logger = WandbLogger(
        {"enabled": True, "project": "waste-classifier"},
        run_id="demo",
        run_config={"seed": 42},
    )

    assert logger.status == "failed"
    assert logger.error is not None
    assert logger.error["stage"] == "init"
    assert "network down" in logger.error["message"]
    assert logger.info()["status"] == "failed"
    assert logger.info()["error"]["type"] == "RuntimeError"

    logger.log_epoch(1, {}, {}, learning_rate=0.1)
    logger.log_summary({}, None, {})
    logger.finish()
    assert logger.status == "failed"


def test_log_failure_disables_logger(monkeypatch) -> None:
    run = _FakeRun(fail_log=True)
    monkeypatch.setitem(sys.modules, "wandb", _fake_module(run))

    logger = WandbLogger(
        {"enabled": True},
        run_id="demo",
        run_config={},
    )
    logger.log_epoch(1, {"loss": 1.0}, {"loss": 0.9, "macro_f1": 0.5}, learning_rate=0.1)

    assert logger.status == "failed"
    assert logger.error is not None
    assert logger.error["stage"] == "log_epoch"
    assert "network down" in logger.error["message"]

    logger.log_epoch(2, {}, {"macro_f1": 0.6}, learning_rate=0.1)
    assert logger.error["stage"] == "log_epoch"
    logger.finish()
    assert run.finished is False


def test_finish_failure_is_recorded(monkeypatch) -> None:
    run = _FakeRun(fail_finish=True)
    monkeypatch.setitem(sys.modules, "wandb", _fake_module(run))

    logger = WandbLogger({"enabled": True}, run_id="demo", run_config={})
    logger.finish()

    assert logger.status == "failed"
    assert logger.error is not None
    assert logger.error["stage"] == "finish"
    assert "finish timeout" in logger.error["message"]
    assert logger.info()["status"] == "failed"


def test_confusion_table_skipped_without_class_names(monkeypatch) -> None:
    run = _FakeRun()
    monkeypatch.setitem(sys.modules, "wandb", _fake_module(run))

    logger = WandbLogger({"enabled": True}, run_id="demo", run_config={})
    logger.log_epoch(
        1,
        {"loss": 1.0},
        {"loss": 0.9, "macro_f1": 0.5, "confusion_matrix": [[1, 0], [0, 1]]},
        learning_rate=0.1,
    )

    payload = run.logged[0]["payload"]
    assert payload["val/confusion_matrix"] == [[1, 0], [0, 1]]
    assert "val/confusion_matrix_table" not in payload
