"""Zero-dependency per-feature anomaly attribution with dynamic EN/TR reason templates."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

FEATURE_TEMPLATES_EN: dict[str, str] = {
    "fast_country_switch": "Rapid country switch (impossible travel signal)",
    "country_changed": "Country changed compared to previous event",
    "asn_changed": "ASN/network provider changed compared to previous event",
    "device_changed": "Device type changed compared to previous event",
    "prev_failed": "Previous event failed",
    "recent_fail_rate": "Elevated recent failure rate",
    "log_time_delta": "Unusual time interval since previous event",
    "hour_sin": "Unusual time of day (cyclical hour deviation)",
    "hour_cos": "Unusual time of day (cyclical hour deviation)",
    "weekday_sin": "Unusual day-of-week pattern",
    "weekday_cos": "Unusual day-of-week pattern",
    "is_weekend": "Deviation from weekday/weekend habit",
    "causal_hour_zscore": "High deviation from entity's historical hour profile",
    "is_private_ip": "Change between private and public IP range",
    "outcome": "Unexpected event outcome",
    "is_legacy_or_auto_ua": "Legacy OS or automation/bot User-Agent signature",
    "log_event_count_1h": "Unusual event frequency over the last 1 hour",
    "log_event_count_24h": "Unusual event volume over the last 24 hours",
    "log_failed_count_1h": "Elevated failed events over the last 1 hour",
    "log_failed_count_24h": "Elevated failed events over the last 24 hours",
    "log_distinct_ip_24h": "Many distinct IP addresses in the last 24 hours",
    "log_distinct_country_24h": "Multiple distinct countries in the last 24 hours",
    "is_new_ip": "Previously unseen IP address for this entity",
    "is_new_ip_subnet_16": "Previously unseen /16 IP subnet",
    "is_new_asn": "Previously unseen ASN network",
    "is_new_country": "Previously unseen country",
    "is_new_city": "Previously unseen city",
    "is_new_user_agent": "Previously unseen User-Agent signature",
    "is_new_browser_family": "Previously unseen browser family",
    "is_new_os_family": "Previously unseen OS family",
    "is_new_device": "Previously unseen device type",
}

FEATURE_TEMPLATES_TR: dict[str, str] = {
    "fast_country_switch": "Kısa sürede ülke değişikliği (imkansız seyahat sinyali)",
    "country_changed": "Önceki olaya göre farklı ülke",
    "asn_changed": "Önceki olaya göre farklı ASN/ağ sağlayıcısı",
    "device_changed": "Önceki olaya göre farklı cihaz tipi",
    "prev_failed": "Bir önceki işlem başarısız olmuş",
    "recent_fail_rate": "Son olaylarda yüksek başarısızlık oranı",
    "log_time_delta": "Önceki olaydan bu yana alışılmadık süre aralığı",
    "hour_sin": "Alışılmadık saat (döngüsel zaman sapması)",
    "hour_cos": "Alışılmadık saat (döngüsel zaman sapması)",
    "weekday_sin": "Alışılmadık haftanın günü paterni",
    "weekday_cos": "Alışılmadık haftanın günü paterni",
    "is_weekend": "Hafta sonu / hafta içi alışkanlığından sapma",
    "causal_hour_zscore": "Varlığın geçmiş saat profilinden yüksek sapma",
    "is_private_ip": "Özel / genel IP bloğu alışkanlığında değişim",
    "outcome": "Olay başarı durumunda beklenmedik sonuç",
    "is_legacy_or_auto_ua": "Eski işletim sistemi veya otomasyon/bot User-Agent imzası",
    "log_event_count_1h": "Son 1 saatte alışılmadık olay sıklığı",
    "log_event_count_24h": "Son 24 saatte alışılmadık olay yoğunluğu",
    "log_failed_count_1h": "Son 1 saatte artan başarısız olay sayısı",
    "log_failed_count_24h": "Son 24 saatte artan başarısız olay sayısı",
    "log_distinct_ip_24h": "Son 24 saatte çok sayıda farklı IP adresi",
    "log_distinct_country_24h": "Son 24 saatte birden fazla farklı ülke",
    "is_new_ip": "Daha önce görülmemiş IP adresi",
    "is_new_ip_subnet_16": "Daha önce görülmemiş /16 IP alt ağı",
    "is_new_asn": "Daha önce görülmemiş ASN ağı",
    "is_new_country": "Daha önce görülmemiş ülke",
    "is_new_city": "Daha önce görülmemiş şehir",
    "is_new_user_agent": "Daha önce görülmemiş User-Agent imzası",
    "is_new_browser_family": "Daha önce görülmemiş tarayıcı ailesi",
    "is_new_os_family": "Daha önce görülmemiş işletim sistemi ailesi",
    "is_new_device": "Daha önce görülmemiş cihaz tipi",
}


def feature_reason_text(feature_name: str, *, lang: str = "en") -> str:
    """Return a plain-language explanation for any generic or semantic engineered feature."""
    is_tr = str(lang).lower().startswith("tr")
    templates = FEATURE_TEMPLATES_TR if is_tr else FEATURE_TEMPLATES_EN
    if feature_name in templates:
        return templates[feature_name]

    if feature_name.startswith("is_new_"):
        entity = feature_name.removeprefix("is_new_").replace("_", " ")
        return f"Daha önce görülmemiş '{entity}' değeri" if is_tr else f"Previously unseen '{entity}' value"
    if feature_name.startswith("hist_freq_"):
        entity = feature_name.removeprefix("hist_freq_").replace("_", " ")
        return (
            f"'{entity}' geçmiş kullanım sıklığında sapma"
            if is_tr
            else f"Deviation in historical frequency of '{entity}'"
        )
    if feature_name.endswith("_changed"):
        entity = feature_name.removesuffix("_changed").replace("_", " ")
        return f"Önceki olaya göre '{entity}' değişti" if is_tr else f"'{entity}' changed since previous event"
    if feature_name.startswith("causal_z_"):
        entity = feature_name.removeprefix("causal_z_").replace("_", " ")
        return (
            f"'{entity}' değerinde geçmiş profile göre yüksek sapma (Z-skoru)"
            if is_tr
            else f"High Z-score deviation from entity's historical '{entity}' baseline"
        )
    if feature_name.startswith("delta_"):
        entity = feature_name.removeprefix("delta_").replace("_", " ")
        return (
            f"'{entity}' değerinde ani adım değişimi"
            if is_tr
            else f"Abrupt step change in '{entity}'"
        )
    if feature_name.startswith("log_distinct_") and feature_name.endswith("_24h"):
        entity = feature_name.removeprefix("log_distinct_").removesuffix("_24h").replace("_", " ")
        return (
            f"Son 24 saatte çok sayıda farklı '{entity}'"
            if is_tr
            else f"High number of distinct '{entity}' values in last 24h"
        )
    if feature_name.startswith("log_"):
        entity = feature_name.removeprefix("log_").replace("_", " ")
        return f"Alışılmadık '{entity}' büyüklüğü" if is_tr else f"Unusual '{entity}' magnitude"
    return f"'{feature_name}' özelliğinde beklenmedik sapma" if is_tr else f"Unexpected deviation in '{feature_name}'"


def scaler_from_meta(meta: dict[str, Any]) -> StandardScaler | None:
    """Reconstruct a Train/warmup-fitted StandardScaler safely from metadata JSON (no pickle)."""
    mean = meta.get("scaler_mean")
    scale = meta.get("scaler_scale")
    if mean is None or scale is None:
        return None
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(mean, dtype=np.float64)
    scaler.scale_ = np.asarray(scale, dtype=np.float64)
    scaler.var_ = (
        np.asarray(meta["scaler_var"], dtype=np.float64)
        if meta.get("scaler_var") is not None
        else scaler.scale_ ** 2
    )
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


def load_scaler(data_dir: str) -> StandardScaler | None:
    """Reconstruct the Train-fitted StandardScaler safely from meta.json (no pickle)."""
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return scaler_from_meta(meta)


def select_timestep_sq_errors(
    sq_errors: np.ndarray,
    *,
    alignment: str = "last_step",
) -> np.ndarray:
    """Align per-timestep squared errors (seq_len, n_features) to a 1D feature vector."""
    arr = np.asarray(sq_errors, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D squared error array, got shape {arr.shape}.")
    if alignment == "last_step":
        return arr[-1]
    if alignment == "full_window":
        return np.mean(arr, axis=0)
    raise ValueError(f"Unsupported alignment {alignment!r}. Expected 'last_step' or 'full_window'.")


def explain_window(
    sq_errors_row: np.ndarray,
    num_cols: list[str],
    raw_values_row: np.ndarray | None = None,
    top_k: int = 3,
    *,
    lang: str = "en",
    val_feat_log_mean: np.ndarray | None = None,
    val_feat_log_std: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Return top-k contributing features and plain-language reasons for one window."""
    errs = np.asarray(sq_errors_row, dtype=np.float64)
    total = float(np.sum(errs))
    k = min(max(1, top_k), len(num_cols), len(errs))

    use_equalized = val_feat_log_mean is not None and val_feat_log_std is not None
    if use_equalized:
        mu = np.asarray(val_feat_log_mean, dtype=np.float64)
        std = np.maximum(np.asarray(val_feat_log_std, dtype=np.float64), 1e-4)
        eq_z = np.maximum(0.0, (np.log(errs + 1e-9) - mu) / std)
        eq_total = float(np.sum(eq_z))
        top_indices = np.argsort(eq_z if eq_total > 1e-12 else errs)[::-1][:k]
    else:
        eq_z = None
        eq_total = 0.0
        top_indices = np.argsort(errs)[::-1][:k]

    reasons: list[dict[str, Any]] = []
    for idx in top_indices:
        i_idx = int(idx)
        col = num_cols[i_idx]
        sq_err = float(errs[i_idx])
        share_pct = (sq_err / total * 100.0) if total > 1e-12 else 0.0
        raw_val = float(raw_values_row[i_idx]) if raw_values_row is not None else None
        entry: dict[str, Any] = {
            "feature": col,
            "sq_error": sq_err,
            "share_pct": round(share_pct, 1),
            "raw_value": round(raw_val, 4) if raw_val is not None else None,
            "reason": feature_reason_text(col, lang=lang),
        }
        if use_equalized and eq_z is not None:
            z_val = float(eq_z[i_idx])
            influence_pct = (z_val / eq_total * 100.0) if eq_total > 1e-12 else 0.0
            entry["equalized_z"] = round(z_val, 4)
            entry["feature_influence"] = round(influence_pct, 1)
        reasons.append(entry)
    return reasons


def explain_all_windows(
    test_last_sq_errors: np.ndarray,
    num_cols: list[str],
    test_last_inputs: np.ndarray | None = None,
    scaler: Any | None = None,
    top_k: int = 3,
    *,
    lang: str = "en",
    val_feat_log_mean: np.ndarray | None = None,
    val_feat_log_std: np.ndarray | None = None,
) -> list[list[dict[str, Any]]]:
    """Compute top-k feature attributions for every test window."""
    sq_errs = np.asarray(test_last_sq_errors, dtype=np.float64)
    raw_matrix: np.ndarray | None = None
    if test_last_inputs is not None:
        arr = np.asarray(test_last_inputs, dtype=np.float64)
        raw_matrix = scaler.inverse_transform(arr) if scaler is not None else arr

    explanations: list[list[dict[str, Any]]] = []
    for i in range(len(sq_errs)):
        raw_row = raw_matrix[i] if raw_matrix is not None else None
        explanations.append(
            explain_window(
                sq_errs[i],
                num_cols,
                raw_row,
                top_k=top_k,
                lang=lang,
                val_feat_log_mean=val_feat_log_mean,
                val_feat_log_std=val_feat_log_std,
            )
        )
    return explanations
