"""Test tổng hợp optimizer screening."""

from __future__ import annotations

import pandas as pd

from scripts.summarize_optimizer_screen import build_markdown


def test_build_markdown_contains_delta() -> None:
    frame = pd.DataFrame(
        [
            {
                "model": "Custom CNN",
                "optimizer": "adamw",
                "lr": 0.001,
                "val_macro_f1": 0.80,
                "delta_vs_adamw": 0.0,
                "best_epoch": 30,
                "duration_min": 15.0,
            },
            {
                "model": "Custom CNN",
                "optimizer": "sgd",
                "lr": 0.01,
                "val_macro_f1": 0.79,
                "delta_vs_adamw": -0.01,
                "best_epoch": 29,
                "duration_min": 15.0,
            },
        ]
    )
    markdown = build_markdown(frame)
    assert "Screening optimizer" in markdown
    assert "Custom CNN" in markdown
    assert "-0.0100" in markdown
    assert "Giới hạn" in markdown
