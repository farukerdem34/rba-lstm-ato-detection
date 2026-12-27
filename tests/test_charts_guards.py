"""Focused regression tests for Streamlit chart edge-case guards and shared defaults."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.utils import charts


def test_render_anomaly_timeline_skips_missing_window_idx(monkeypatch) -> None:
    captured: list[dict] = []
    monkeypatch.setattr(charts.st, "echarts_chart", lambda option, **_: captured.append(option))

    # anomaly_idx=1 is within len(df)==3, but absent from window_idx ([10, 20, 30]).
    df = pd.DataFrame(
        {
            "window_idx": [10, 20, 30],
            "mse": [0.1, 0.2, 0.3],
            "status": ["Normal", "Normal", "Normal"],
        }
    )
    charts.render_anomaly_timeline(df, threshold=0.5, sigma=3.0, anomaly_idx=1)

    assert len(captured) == 1
    assert "markPoint" not in captured[0]["series"][0]


def test_render_loss_curve_empty_history_returns_early(monkeypatch) -> None:
    called = False

    def _spy(*_args, **_kwargs) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(charts.st, "echarts_chart", _spy)
    charts.render_loss_curve([])
    assert not called


def test_render_error_distribution_empty_arrays_returns_early(monkeypatch) -> None:
    called = False

    def _spy(*_args, **_kwargs) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(charts.st, "echarts_chart", _spy)
    charts.render_error_distribution(np.array([]), np.array([]), threshold=0.5)
    assert not called
