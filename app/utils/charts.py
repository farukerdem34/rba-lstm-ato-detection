"""Reusable Apache ECharts builders for RBA-LSTM visualizations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.utils.i18n import t


def render_anomaly_timeline(
    window_df: pd.DataFrame,
    threshold: float,
    sigma: float,
    anomaly_idx: int | None = None,
    scoring_mode: str = "mse",
    height: int = 380,
    key: str = "anomaly_timeline",
) -> None:
    """Render test-set anomaly scores with threshold and top labeled anomaly highlight."""
    score_col = "score" if "score" in window_df.columns else "mse"
    is_maha = scoring_mode.lower() == "mahalanobis"
    series_name = t("charts.mahalanobis_distance") if is_maha else t("charts.reconstruction_mse")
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
            "label": {"formatter": t("charts.threshold_label", sigma=sigma, threshold=threshold)},
            "data": [{"yAxis": round(float(threshold), 6)}],
        },
    }

    if anomaly_idx is not None and 0 <= anomaly_idx < len(chart_df):
        anom_val = float(chart_df.loc[chart_df["window_idx"] == anomaly_idx, score_col].iloc[0])
        series_item["markPoint"] = {
            "symbol": "pin",
            "symbolSize": 46,
            "itemStyle": {"color": "#DC2626"},
            "data": [
                {
                    "name": "Anomaly",
                    "coord": [str(anomaly_idx), anom_val],
                    "value": "ANOM",
                }
            ],
        }

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 24, "top": 40, "bottom": 64},
        "dataset": {"source": chart_df},
        "xAxis": {"type": "category", "name": t("charts.window_axis"), "nameLocation": "middle", "nameGap": 28},
        "yAxis": {"type": "value", "name": y_axis_name},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 8}],
        "series": [series_item],
    }

    takeaway = t("charts.timeline_alt", series_name=series_name, sigma=sigma, threshold=threshold) + (
        t("charts.timeline_alt_ato", ato_idx=anomaly_idx) if anomaly_idx is not None else ""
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
        "name": t("charts.val_mse"),
        "encode": {"x": "epoch_label", "y": "val_mse"},
    }
    if best_epoch is not None:
        val_series["markLine"] = {
            "symbol": ["none", "none"],
            "lineStyle": {"type": "dashed", "color": "#059669"},
            "label": {"formatter": t("charts.best_epoch_label", epoch=best_epoch)},
            "data": [{"xAxis": str(best_epoch)}],
        }

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 24, "top": 36, "bottom": 40},
        "dataset": {"source": hist_df},
        "xAxis": {"type": "category", "name": t("charts.epoch_axis"), "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "name": "MSE"},
        "series": [
            {
                "type": "line",
                "name": t("charts.train_mse"),
                "encode": {"x": "epoch_label", "y": "train_mse"},
            },
            val_series,
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=t("charts.loss_curve_alt", epochs=len(hist_df)),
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
    x_axis_name = t("charts.mahalanobis_range") if scoring_mode.lower() == "mahalanobis" else t("charts.mse_range")
    val_series_name = t("charts.val_normal_series")
    test_series_name = t("charts.test_series")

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
            "val_count": val_counts.astype(int),
            "test_count": test_counts.astype(int),
        }
    )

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
        "yAxis": {"type": "value", "name": t("charts.window_count_axis")},
        "series": [
            {
                "type": "bar",
                "name": val_series_name,
                "encode": {"x": "bin", "y": "val_count"},
                "markLine": {
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "width": 2, "color": "#DC2626"},
                    "label": {"formatter": t("charts.threshold_approx", threshold=threshold)},
                    "data": [{"xAxis": labels[thresh_idx]}],
                },
            },
            {
                "type": "bar",
                "name": test_series_name,
                "encode": {"x": "bin", "y": "test_count"},
            },
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=t("charts.error_dist_alt"),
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
        "xAxis": {"type": "category", "name": t("charts.sigma_axis"), "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "name": t("charts.rate_pct_axis")},
        "series": [
            {
                "type": "line",
                "name": t("charts.far_series"),
                "encode": {"x": "sigma_label", "y": "far_pct"},
                "markLine": {
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": "#1D4ED8"},
                    "label": {"formatter": t("charts.selected_sigma_label", sigma=current_sigma)},
                    "data": [{"xAxis": closest_label}],
                },
            },
            {
                "type": "line",
                "name": t("charts.ato_detect_series"),
                "step": "end",
                "encode": {"x": "sigma_label", "y": "ato_detected"},
            },
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=t("charts.sigma_sensitivity_alt"),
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
            "split": [t("charts.split_train"), t("charts.split_val"), t("charts.split_test")],
            "sessions": [train_rows, val_rows, test_rows],
        }
    )
    option = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 140, "right": 32, "top": 12, "bottom": 28},
        "dataset": {"source": df},
        "xAxis": {"type": "value", "name": t("charts.session_axis")},
        "yAxis": {"type": "category", "inverse": True},
        "series": [
            {
                "type": "bar",
                "name": t("charts.session_count_series"),
                "encode": {"x": "sessions", "y": "split"},
                "label": {"show": True, "position": "right"},
            }
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=t("charts.split_breakdown_alt", train=train_rows, val=val_rows, test=test_rows),
    )


def render_siem_live_timeline(
    stream_df: pd.DataFrame,
    thresholds: dict[str, float],
    scoring_mode: str = "mse",
    *,
    adaptive_threshold: bool = False,
    log_scale: bool = False,
    height: int = 340,
    key: str = "siem_live_timeline",
) -> None:
    """Render live streaming anomaly scores with 4-tier threshold lines and alert markers."""
    is_maha = scoring_mode.lower() == "mahalanobis"
    series_name = t("charts.mahalanobis_distance") if is_maha else t("charts.reconstruction_mse")
    y_axis_name = "Mahalanobis" if is_maha else "MSE"

    cols = ["event_idx", "score", "tier", "source"]
    has_thr_col = adaptive_threshold and "threshold" in stream_df.columns
    has_outcome_col = "outcome" in stream_df.columns and bool((stream_df["outcome"] != "").any())
    if has_thr_col:
        cols.append("threshold")
    if has_outcome_col:
        cols.append("outcome")
    chart_df = stream_df[cols].copy()
    chart_df["event_label"] = chart_df["event_idx"].astype(str)

    floor = 1e-6
    if log_scale:
        chart_df["score"] = chart_df["score"].clip(lower=floor)
        if has_thr_col:
            chart_df["threshold"] = chart_df["threshold"].clip(lower=floor)

    mark_lines: list[dict] = []
    tier_styles = [
        ("MFA", "#D97706"),
        ("ALERT", "#DC2626"),
        ("BLOCK", "#7C2D12"),
    ]
    for tier_name, color in tier_styles:
        if has_thr_col and tier_name == "ALERT":
            continue  # Drawn as an evolving dashed series instead of a flat line
        val = thresholds.get(tier_name)
        if val is not None and np.isfinite(val):
            y_val = max(floor, float(val)) if log_scale else float(val)
            mark_lines.append(
                {
                    "yAxis": round(y_val, 6),
                    "lineStyle": {"type": "dashed", "width": 1.5, "color": color},
                    "label": {"formatter": f"{tier_name} ({val:.4f})", "color": color},
                }
            )

    mark_points: list[dict] = []
    if not has_outcome_col:
        high_rows = chart_df[chart_df["tier"].isin(["ALERT", "BLOCK"])]
        for _, row in high_rows.tail(25).iterrows():
            color = "#7C2D12" if row["tier"] == "BLOCK" else "#DC2626"
            mark_points.append(
                {
                    "name": str(row["tier"]),
                    "coord": [str(row["event_label"]), float(row["score"])],
                    "value": str(row["tier"]),
                    "itemStyle": {"color": color},
                }
            )

    tooltip_fields = ["event_idx", "score", "tier", "source"]
    if has_outcome_col:
        tooltip_fields.append("outcome")

    mark_areas: list[list[dict]] = []
    mfa_thr = thresholds.get("MFA")
    alert_thr = thresholds.get("ALERT")
    block_thr = thresholds.get("BLOCK")
    if (
        mfa_thr is not None
        and alert_thr is not None
        and block_thr is not None
        and np.isfinite(mfa_thr)
        and np.isfinite(alert_thr)
        and np.isfinite(block_thr)
        and float(block_thr) > 0.0
    ):
        mfa_v = max(floor, float(mfa_thr)) if log_scale else max(0.0, float(mfa_thr))
        alert_v = max(mfa_v, float(alert_thr))
        block_v = max(alert_v, float(block_thr))
        max_score = float(chart_df["score"].max()) if len(chart_df) > 0 else block_v
        min_score = float(chart_df["score"].min()) if len(chart_df) > 0 else mfa_v

        if log_scale:
            y_bottom = max(floor, min(min_score, mfa_v) * 0.5)
            y_top = max(max_score * 1.4, block_v * 1.8)
        else:
            y_bottom = 0.0
            y_top = max(max_score * 1.12, block_v * 1.25)

        zone_specs = [
            ("ALLOW", y_bottom, mfa_v, "rgba(22, 163, 74, 0.10)", "#15803D"),
            ("MFA", mfa_v, alert_v, "rgba(217, 119, 6, 0.12)", "#B45309"),
            ("ALERT", alert_v, block_v, "rgba(220, 38, 38, 0.12)", "#B91C1C"),
            ("BLOCK", block_v, y_top, "rgba(124, 45, 18, 0.15)", "#7C2D12"),
        ]
        for z_name, z_lo, z_hi, fill_rgba, text_color in zone_specs:
            if z_hi > z_lo:
                mark_areas.append(
                    [
                        {
                            "name": z_name,
                            "yAxis": round(z_lo, 6),
                            "itemStyle": {"color": fill_rgba},
                            "label": {
                                "show": True,
                                "position": "insideRight",
                                "color": text_color,
                                "fontSize": 11,
                                "fontWeight": "bold",
                            },
                        },
                        {"yAxis": round(z_hi, 6)},
                    ]
                )

    series_item: dict = {
        "type": "line",
        "name": series_name,
        "showSymbol": True,
        "symbolSize": 5,
        "encode": {
            "x": "event_label",
            "y": "score",
            "tooltip": tooltip_fields,
        },
        "markLine": {
            "symbol": ["none", "none"],
            "data": mark_lines,
        },
    }
    if mark_areas:
        series_item["markArea"] = {
            "silent": True,
            "data": mark_areas,
        }
    if mark_points:
        series_item["markPoint"] = {
            "symbol": "circle",
            "symbolSize": 10,
            "label": {"show": False},
            "data": mark_points,
        }

    series_list: list[dict] = [series_item]
    if has_thr_col:
        last_thr = float(stream_df["threshold"].iloc[-1])
        series_list.append(
            {
                "type": "line",
                "name": f"{t('siem.adaptive_threshold_series')} ({last_thr:.4f})",
                "showSymbol": False,
                "lineStyle": {"type": "dashed", "width": 2, "color": "#DC2626"},
                "itemStyle": {"color": "#DC2626"},
                "encode": {"x": "event_label", "y": "threshold"},
            }
        )
    if has_outcome_col:
        for code, color, symbol, size in (
            ("TP", "#16A34A", "diamond", 11),
            ("FP", "#F59E0B", "triangle", 11),
            ("FN", "#9333EA", "rect", 10),
        ):
            subset = chart_df[chart_df["outcome"] == code]
            series_list.append(
                {
                    "type": "scatter",
                    "name": code,
                    "symbol": symbol,
                    "symbolSize": size,
                    "z": 5,
                    "itemStyle": {"color": color, "borderColor": "#FFFFFF", "borderWidth": 1},
                    "data": [
                        [str(r["event_label"]), float(r["score"])]
                        for _, r in subset.iterrows()
                    ],
                }
            )

    option = {
        "animation": False,
        "legend": {"show": True, "top": 0},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 60, "right": 36, "top": 34, "bottom": 42},
        "dataset": {"source": chart_df},
        "xAxis": {
            "type": "category",
            "name": t("charts.siem_event_axis"),
            "nameLocation": "middle",
            "nameGap": 26,
        },
        "yAxis": {
            "type": "log" if log_scale else "value",
            "name": f"{y_axis_name} (log)" if log_scale else y_axis_name,
        },
        "series": series_list,
    }

    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=t("charts.siem_timeline_alt", count=len(chart_df), mode=y_axis_name),
    )
