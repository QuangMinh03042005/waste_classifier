"""Logging tuỳ chọn lên Weights & Biases (W&B).

Mặc định tắt: chỉ hoạt động khi config có block `wandb.enabled: true`. Khi tắt
hoặc khi W&B lỗi, logger không ảnh hưởng tới training và artifact local.
Chỉ log metrics/metadata; không upload dataset, ảnh hay checkpoint.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_PROJECT = "waste-classifier"


class WandbLogger:
    """Bọc `wandb.init/log/finish`; no-op khi tắt hoặc khi gặp lỗi."""

    def __init__(
        self,
        config: Mapping[str, Any] | None,
        *,
        run_id: str,
        run_config: Mapping[str, Any],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = dict(config or {})
        self.enabled = bool(self.config.get("enabled", False))
        self.run: Any = None
        self.url: str | None = None
        self.error: dict[str, str] | None = None
        self.status = "running" if self.enabled else "disabled"
        self._wandb: Any = None

        if not self.enabled:
            return

        try:
            import wandb

            self._wandb = wandb
            tags = list(self.config.get("tags") or [])
            mode = os.environ.get("WANDB_MODE") or str(self.config.get("mode", "online"))
            wandb_config = dict(run_config)
            for key, value in dict(metadata or {}).items():
                if value is not None:
                    wandb_config[key] = value
            self.run = wandb.init(
                project=str(self.config.get("project", DEFAULT_PROJECT)),
                entity=self.config.get("entity") or None,
                name=str(self.config.get("name") or run_id),
                config=wandb_config,
                tags=tags,
                mode=mode,
                reinit=True,
            )
            self.url = self._resolve_url()
        except Exception as exc:  # noqa: BLE001 - W&B là tính năng tuỳ chọn
            self._fail("init", exc)

    def _resolve_url(self) -> str | None:
        for attribute in ("url", "get_url"):
            value = getattr(self.run, attribute, None)
            if callable(value):
                value = value()
            if isinstance(value, str) and value:
                return value
        return None

    def _fail(self, stage: str, exc: BaseException) -> None:
        """Ghi nhận lỗi W&B, tắt logger nhưng không làm hỏng training."""
        self.status = "failed"
        self.error = {
            "stage": stage,
            "type": type(exc).__name__,
            "message": str(exc),
        }
        self.run = None

    def log_epoch(
        self,
        epoch: int,
        train_metrics: Mapping[str, Any],
        val_metrics: Mapping[str, Any],
        *,
        learning_rate: float,
        class_names: Sequence[str] | None = None,
    ) -> None:
        """Log metric của một epoch, gồm per-class và confusion matrix của validation."""
        if self.run is None:
            return

        payload: dict[str, Any] = {
            "epoch": int(epoch),
            "learning_rate": float(learning_rate),
        }
        for phase, metrics in (("train", train_metrics), ("val", val_metrics)):
            for name in ("loss", "accuracy", "balanced_accuracy", "macro_f1"):
                if metrics.get(name) is not None:
                    payload[f"{phase}/{name}"] = float(metrics[name])

        per_class = val_metrics.get("per_class") or {}
        for class_name, values in per_class.items():
            for metric in ("precision", "recall", "f1"):
                if metric in values:
                    payload[f"val/{metric}/{class_name}"] = float(values[metric])

        matrix = val_metrics.get("confusion_matrix")
        if matrix:
            payload["val/confusion_matrix"] = [list(row) for row in matrix]
            table = self._confusion_table(matrix, class_names)
            if table is not None:
                payload["val/confusion_matrix_table"] = table

        try:
            self.run.log(payload, step=int(epoch))
        except Exception as exc:  # noqa: BLE001 - W&B là tính năng tuỳ chọn
            self._fail("log_epoch", exc)

    def _confusion_table(
        self,
        matrix: Sequence[Sequence[int]],
        class_names: Sequence[str] | None,
    ) -> Any:
        """Tạo bảng confusion matrix nếu W&B hỗ trợ; không gửi ảnh."""
        if not class_names or self._wandb is None:
            return None
        table_class = getattr(self._wandb, "Table", None)
        if table_class is None:
            return None
        rows = [
            [name, *[int(value) for value in row]]
            for name, row in zip(class_names, matrix, strict=False)
        ]
        return table_class(columns=["true\\pred", *class_names], data=rows)

    def log_summary(
        self,
        best_val: Mapping[str, Any],
        test: Mapping[str, Any] | None,
        efficiency: Mapping[str, Any],
        *,
        early_stopped: bool = False,
        epochs_run: int | None = None,
        epochs_planned: int | None = None,
    ) -> None:
        """Log tổng kết run: best epoch, Macro-F1, early stopping và chi phí."""
        if self.run is None:
            return

        payload: dict[str, Any] = {
            "summary/best_epoch": best_val.get("epoch"),
            "summary/best_val_macro_f1": best_val.get("macro_f1"),
            "summary/best_val_loss": best_val.get("loss"),
            "summary/early_stopped": bool(early_stopped),
            "summary/epochs_run": epochs_run,
            "summary/epochs_planned": epochs_planned,
            "params": efficiency.get("params"),
            "train_time_sec": efficiency.get("train_time_sec"),
        }
        if test:
            for key, value in test.items():
                if isinstance(value, (int, float)):
                    payload[f"test/{key}"] = value

        try:
            self.run.log({key: value for key, value in payload.items() if value is not None})
        except Exception as exc:  # noqa: BLE001 - W&B là tính năng tuỳ chọn
            self._fail("log_summary", exc)

    def finish(self) -> None:
        """Đóng run W&B và chốt trạng thái cuối."""
        if self.run is None:
            return
        try:
            self.run.finish()
            self.status = "finished"
        except Exception as exc:  # noqa: BLE001 - W&B là tính năng tuỳ chọn
            self._fail("finish", exc)
        finally:
            self.run = None

    def info(self) -> dict[str, Any]:
        """Metadata JSON-serializable để ghi vào `run.json` phục vụ truy xuất."""
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "status": self.status,
            "project": str(self.config.get("project", DEFAULT_PROJECT)),
        }
        if self.url:
            payload["url"] = self.url
        if self.error:
            payload["error"] = dict(self.error)
        return payload
