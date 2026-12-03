"""Tổng hợp kết quả screening optimizer RQ1 (validation-only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "mobilenet_v3_small": "MobileNetV3_small",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root: Path) -> pd.DataFrame:
    """Đọc các run optimizer screening và trả bảng phẳng."""
    rows = []
    for run_dir in sorted(root.glob("rq1_opt_*_s42")):
        run = _load_json(run_dir / "run.json")
        metrics = _load_json(run_dir / "metrics.json")
        config = run.get("config") or {}
        training = config.get("training") or {}
        model_cfg = config.get("model") or {}
        best = metrics.get("best_val") or {}
        model_name = str(model_cfg.get("name", "unknown"))
        rows.append(
            {
                "run_id": run.get("run_id", run_dir.name),
                "model": MODEL_LABELS.get(model_name, model_name),
                "model_raw": model_name,
                "optimizer": str(training.get("optimizer", "")),
                "lr": float(training.get("lr", 0.0)),
                "val_macro_f1": float(best.get("macro_f1", float("nan"))),
                "val_loss": float(best.get("loss", float("nan"))),
                "best_epoch": best.get("epoch"),
                "duration_min": round(float(run.get("duration_sec", 0.0)) / 60, 1),
                "status": run.get("status"),
                "has_test": bool(metrics.get("test")),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    baseline = (
        frame[frame["optimizer"] == "adamw"]
        .set_index("model")["val_macro_f1"]
        .to_dict()
    )
    frame["delta_vs_adamw"] = frame.apply(
        lambda row: row["val_macro_f1"] - baseline.get(row["model"], float("nan")),
        axis=1,
    )
    return frame.sort_values(["model", "val_macro_f1"], ascending=[True, False])


def build_markdown(frame: pd.DataFrame) -> str:
    """Sinh báo cáo markdown ngắn."""
    lines = [
        "# RQ1 — Screening optimizer (validation-only)",
        "",
        "Sinh bởi `scripts/summarize_optimizer_screen.py`.",
        "Không đánh giá test; chỉ dùng để kiểm tra độ nhạy của kết luận RQ1.",
        "",
        "| Model | Optimizer | LR | Val Macro-F1 | Δ vs AdamW | Best epoch | Duration (phút) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in frame.iterrows():
        delta = row["delta_vs_adamw"]
        delta_text = "—" if pd.isna(delta) else f"{delta:+.4f}"
        lines.append(
            f"| {row['model']} | {row['optimizer']} | {row['lr']:.6g} | "
            f"{row['val_macro_f1']:.4f} | {delta_text} | {row['best_epoch']} | "
            f"{row['duration_min']:.1f} |"
        )
    lines += ["", "## Nhận xét", ""]
    for model, group in frame.groupby("model"):
        spread = group["val_macro_f1"].max() - group["val_macro_f1"].min()
        best = group.sort_values("val_macro_f1", ascending=False).iloc[0]
        baseline = group[group["optimizer"] == "adamw"]
        if baseline.empty:
            lines.append(f"- {model}: không có baseline AdamW.")
            continue
        base_value = float(baseline["val_macro_f1"].iloc[0])
        delta = float(best["val_macro_f1"]) - base_value
        lines.append(
            f"- **{model}**: spread {spread:.4f}; tốt nhất là "
            f"{best['optimizer']} lr={best['lr']:.6g} ({best['val_macro_f1']:.4f}), "
            f"Δ so với AdamW {delta:+.4f}."
        )
    lines += [
        "",
        "## Giới hạn",
        "",
        "- 1 seed (42), 30 epoch; chỉ validation, không test.",
        "- Không dùng kết quả này để chọn model cuối hay thay bảng RQ1.",
        "- Nếu optimizer khác biệt >0.01, chỉ ghi nhận độ nhạy; muốn đổi protocol "
        "phải chạy lại final và công bố test reuse.",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tổng hợp optimizer screening.")
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=Path("experiments/_optimizer_screen"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/RQ1/optimizer_screen.md"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    frame = collect(args.experiments_root.resolve())
    if frame.empty:
        print("Không có run optimizer screening.")
        return 1
    content = build_markdown(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content + "\n", encoding="utf-8")
    args.output.with_suffix(".csv").write_text(
        frame.to_csv(index=False),
        encoding="utf-8",
    )
    print(content)
    print(f"Đã ghi {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
