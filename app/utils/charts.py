"""Reusable Apache ECharts builders for RBA-LSTM visualizations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def render_anomaly_timeline(
    window_df: pd.DataFrame,
    threshold: float,
    sigma: float,
    ato_idx: int | None = None,
    scoring_mode: str = "mse",
    height: int = 380,
    key: str = "anomaly_timeline",
) -> None:
    """Render test-set anomaly scores with threshold and ATO highlight."""
    score_col = "score" if "score" in window_df.columns else "mse"
    is_maha = scoring_mode.lower() == "mahalanobis"
    series_name = "Mahalanobis Mesafesi" if is_maha else "Reconstruction MSE"
    y_axis_name = "Mahalanobis" if is_maha else "MSE"

    chart_df = window_df[["window_idx", score_col, "status"]].copy()
    chart_df["window_label"] = chart_df["window_idx"].astype(str)

    series_item: dict = {
        "type": "line",
        "name": series_name,
        "showSymbol": False,
        "encode": {
            "x": "window_label",
            "y": score_col,
            "tooltip": ["window_idx", score_col, "status"],
        },
        "markLine": {
            "symbol": ["none", "none"],
            "lineStyle": {"type": "dashed", "width": 2, "color": "#DC2626"},
            "label": {"formatter": f"Eşik ({sigma:.1f}σ): {threshold:.4f}"},
            "data": [{"yAxis": round(float(threshold), 6)}],
        },
    }

    if ato_idx is not None and 0 <= ato_idx < len(chart_df):
        ato_val = float(chart_df.loc[chart_df["window_idx"] == ato_idx, score_col].iloc[0])
        series_item["markPoint"] = {
            "symbol": "pin",
            "symbolSize": 46,
            "itemStyle": {"color": "#DC2626"},
            "data": [
                {
                    "name": "ATO",
                    "coord": [str(ato_idx), ato_val],
                    "value": "ATO",
                }
            ],
        }

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 24, "top": 40, "bottom": 64},
        "dataset": {"source": chart_df},
        "xAxis": {"type": "category", "name": "Pencere", "nameLocation": "middle", "nameGap": 28},
        "yAxis": {"type": "value", "name": y_axis_name},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 8}],
        "series": [series_item],
    }

    takeaway = (
        f"Test seti boyunca {series_name} değerleri; {sigma:.1f} sigma eşiği {threshold:.4f}"
        + (f" ve ATO olayı {ato_idx}. pencerede" if ato_idx is not None else "")
    )
    st.echarts_chart(option, height=height, key=key, alt=takeaway)


def render_loss_curve(
    history: list[dict],
    best_epoch: int | None = None,
    height: int = 320,
    key: str = "loss_curve",
) -> None:
    """Render Train vs Validation MSE across training epochs."""
    hist_df = pd.DataFrame(history)
    hist_df["epoch_label"] = hist_df["epoch"].astype(str)

    val_series: dict = {
        "type": "line",
        "name": "Validation MSE",
        "encode": {"x": "epoch_label", "y": "val_mse"},
    }
    if best_epoch is not None:
        val_series["markLine"] = {
            "symbol": ["none", "none"],
            "lineStyle": {"type": "dashed", "color": "#059669"},
            "label": {"formatter": f"En iyi epoch ({best_epoch})"},
            "data": [{"xAxis": str(best_epoch)}],
        }

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 24, "top": 36, "bottom": 40},
        "dataset": {"source": hist_df},
        "xAxis": {"type": "category", "name": "Epoch", "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "name": "MSE"},
        "series": [
            {
                "type": "line",
                "name": "Train MSE",
                "encode": {"x": "epoch_label", "y": "train_mse"},
            },
            val_series,
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=f"Eğitim ve doğrulama MSE kayıp eğrisi, {len(hist_df)} epoch boyunca",
    )


def render_error_distribution(
    val_errors: np.ndarray,
    test_errors: np.ndarray,
    threshold: float,
    scoring_mode: str = "mse",
    bins: int = 24,
    height: int = 320,
    key: str = "error_dist",
) -> None:
    """Render binned histogram comparing Validation (normal) vs Test anomaly scores."""
    x_axis_name = "Mahalanobis Aralığı" if scoring_mode.lower() == "mahalanobis" else "MSE Aralığı"
    combined = np.concatenate([val_errors, test_errors])
    lo = float(np.min(combined))
    hi = float(np.percentile(combined, 99.5))
    if hi <= lo:
        hi = lo + 1e-4
    edges = np.linspace(lo, hi, bins + 1)

    val_counts, _ = np.histogram(np.clip(val_errors, lo, hi), bins=edges)
    test_counts, _ = np.histogram(np.clip(test_errors, lo, hi), bins=edges)
    labels = [f"{edges[i]:.3f}" for i in range(bins)]

    dist_df = pd.DataFrame(
        {
            "bin": labels,
            "Validation (Normal)": val_counts.astype(int),
            "Test": test_counts.astype(int),
        }
    )

    # Locate the closest bin label for the threshold markLine
    thresh_idx = int(np.clip(np.searchsorted(edges, threshold) - 1, 0, bins - 1))

    option = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 48, "right": 24, "top": 36, "bottom": 48},
        "dataset": {"source": dist_df},
        "xAxis": {
            "type": "category",
            "name": x_axis_name,
            "nameLocation": "middle",
            "nameGap": 30,
        },
        "yAxis": {"type": "value", "name": "Pencere Sayısı"},
        "series": [
            {
                "type": "bar",
                "name": "Validation (Normal)",
                "encode": {"x": "bin", "y": "Validation (Normal)"},
                "markLine": {
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "width": 2, "color": "#DC2626"},
                    "label": {"formatter": f"Eşik ≈ {threshold:.3f}"},
                    "data": [{"xAxis": labels[thresh_idx]}],
                },
            },
            {
                "type": "bar",
                "name": "Test",
                "encode": {"x": "bin", "y": "Test"},
            },
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt="Doğrulama ve test yeniden yapılandırma hata dağılımı karşılaştırması",
    )


def render_sigma_sensitivity(
    sweep_df: pd.DataFrame,
    current_sigma: float,
    height: int = 300,
    key: str = "sigma_sensitivity",
) -> None:
    """Render False Alarm Rate (%) sensitivity across sigma threshold values."""
    df = sweep_df.copy()
    df["sigma_label"] = df["sigma"].map(lambda v: f"{v:.2f}")
    closest_idx = int((df["sigma"] - current_sigma).abs().idxmin())
    closest_label = str(df.loc[closest_idx, "sigma_label"])

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 24, "top": 36, "bottom": 40},
        "dataset": {"source": df},
        "xAxis": {"type": "category", "name": "Sigma (σ)", "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "name": "Oran (%)"},
        "series": [
            {
                "type": "line",
                "name": "Yanlış Alarm Oranı (FAR %)",
                "encode": {"x": "sigma_label", "y": "far_pct"},
                "markLine": {
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": "#1D4ED8"},
                    "label": {"formatter": f"Seçili σ={current_sigma:.1f}"},
                    "data": [{"xAxis": closest_label}],
                },
            },
            {
                "type": "line",
                "name": "ATO Tespit (%)",
                "step": "end",
                "encode": {"x": "sigma_label", "y": "ato_detected"},
            },
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt="Sigma eşiği değişimine göre yanlış alarm oranı ve ATO tespit durumu",
    )


def render_split_breakdown(
    train_rows: int,
    val_rows: int,
    test_rows: int,
    height: int = 160,
    key: str = "split_breakdown",
) -> None:
    """Render chronological Train / Val / Test split sizes as a horizontal bar chart."""
    df = pd.DataFrame(
        {
            "split": ["Train (Normal)", "Validation (Normal)", "Test (Buffer + ATO)"],
            "sessions": [train_rows, val_rows, test_rows],
        }
    )
    option = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 140, "right": 32, "top": 12, "bottom": 28},
        "dataset": {"source": df},
        "xAxis": {"type": "value", "name": "Oturum"},
        "yAxis": {"type": "category", "inverse": True},
        "series": [
            {
                "type": "bar",
                "name": "Oturum Sayısı",
                "encode": {"x": "sessions", "y": "split"},
                "label": {"show": True, "position": "right"},
            }
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=f"Kronolojik veri bölünmesi: Train {train_rows}, Validation {val_rows}, Test {test_rows} oturum",
    )
