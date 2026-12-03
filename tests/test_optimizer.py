"""Test chọn optimizer trong runner."""

from __future__ import annotations

import pytest
import torch

from src.models import build_custom_cnn
from src.training.runner import _make_optimizer


def test_make_optimizer_supports_adamw_sgd_rmsprop() -> None:
    model = build_custom_cnn()
    for name, expected in (
        ("adamw", torch.optim.AdamW),
        ("sgd", torch.optim.SGD),
        ("rmsprop", torch.optim.RMSprop),
    ):
        optimizer = _make_optimizer(model, 1e-3, 1e-4, optimizer=name)
        assert isinstance(optimizer, expected)


def test_make_optimizer_rejects_unknown() -> None:
    model = build_custom_cnn()
    with pytest.raises(ValueError, match="Optimizer"):
        _make_optimizer(model, 1e-3, 1e-4, optimizer="lamb")
