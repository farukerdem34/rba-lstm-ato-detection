"""Zero-dependency per-feature anomaly attribution and Turkish reason templates."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

FEATURE_TEMPLATES: dict[str, str] = {
    "fast_country_switch": "Kısa sürede ülke değişikliği (imkansız seyahat sinyali)",
    "country_changed": "Önceki oturuma göre farklı ülkeden giriş",
    "asn_changed": "Önceki oturuma göre farklı ASN/ağ sağlayıcısı",
    "device_changed": "Önceki oturuma göre farklı cihaz tipi",
    "prev_login_failed": "Bir önceki giriş denemesi başarısız olmuş",
    "recent_fail_rate_5": "Son oturumlarda yüksek başarısız giriş oranı",
    "log_time_delta": "Önceki girişten bu yana alışılmadık süre aralığı",
    "hour_sin": "Alışılmadık giriş saati (döngüsel zaman sapması)",
    "hour_cos": "Alışılmadık giriş saati (döngüsel zaman sapması)",
    "weekday_sin": "Alışılmadık haftanın günü paterni",
    "weekday_cos": "Alışılmadık haftanın günü paterni",
    "is_weekend": "Hafta sonu / hafta içi alışkanlığından sapma",
    "causal_hour_zscore": "Kullanıcının geçmiş saat profilinden yüksek sapma",
    "is_private_ip": "Özel / genel IP bloğu alışkanlığında değişim",
    "Login Successful": "Giriş başarı durumunda beklenmedik sonuç",
    "is_legacy_or_auto_ua": "Eski işletim sistemi veya otomasyon/bot User-Agent imzası",
    "log_login_count_1h": "Son 1 saatte alışılmadık giriş sıklığı",
    "log_login_count_24h": "Son 24 saatte alışılmadık giriş yoğunluğu",
    "log_failed_count_1h": "Son 1 saatte artan başarısız giriş sayısı",
    "log_failed_count_24h": "Son 24 saatte artan başarısız giriş sayısı",
    "log_distinct_ip_24h": "Son 24 saatte çok sayıda farklı IP adresi",
    "log_distinct_country_24h": "Son 24 saatte birden fazla farklı ülke",
    "is_new_ip_address": "Kullanıcının daha önce görülmemiş bir IP adresinden girişi",
    "is_new_ip_subnet_16": "Daha önce görülmemiş /16 IP alt ağından giriş",
    "is_new_asn": "Kullanıcının daha önce görülmemiş bir ASN ağından girişi",
    "is_new_country": "Kullanıcının daha önce görülmemiş bir ülkeden girişi",
    "is_new_city": "Kullanıcının daha önce görülmemiş bir şehirden girişi",
    "is_new_user_agent_string": "Daha önce görülmemiş User-Agent imzası",
    "is_new_browser_family": "Daha önce görülmemiş tarayıcı ailesi",
    "is_new_os_family": "Daha önce görülmemiş işletim sistemi ailesi",
    "is_new_device_type": "Daha önce görülmemiş cihaz tipi",
    "hist_freq_ip_address": "Bu IP adresinin geçmiş kullanım sıklığında sapma",
    "hist_freq_ip_subnet_16": "Bu IP alt ağının geçmiş kullanım sıklığında sapma",
    "hist_freq_asn": "Bu ASN ağının geçmiş kullanım sıklığında sapma",
    "hist_freq_country": "Bu ülkenin geçmiş kullanım sıklığında sapma",
    "hist_freq_city": "Bu şehrin geçmiş kullanım sıklığında sapma",
    "hist_freq_user_agent_string": "Bu User-Agent imzasının geçmiş sıklığında sapma",
    "hist_freq_browser_family": "Bu tarayıcının geçmiş kullanım sıklığında sapma",
    "hist_freq_os_family": "Bu işletim sisteminin geçmiş kullanım sıklığında sapma",
    "hist_freq_device_type": "Bu cihaz tipinin geçmiş kullanım sıklığında sapma",
}


def feature_reason_text(feature_name: str) -> str:
    """Return a plain-language Turkish explanation for a numeric feature name."""
    if feature_name in FEATURE_TEMPLATES:
        return FEATURE_TEMPLATES[feature_name]
    if feature_name.startswith("is_new_"):
        entity = feature_name.removeprefix("is_new_").replace("_", " ")
        return f"Daha önce görülmemiş '{entity}' değeri"
    if feature_name.startswith("hist_freq_"):
        entity = feature_name.removeprefix("hist_freq_").replace("_", " ")
        return f"'{entity}' geçmiş kullanım sıklığında sapma"
    return f"'{feature_name}' özelliğinde beklenmedik sapma"


def load_scaler(data_dir: str) -> StandardScaler | None:
    """Reconstruct the Train-fitted StandardScaler safely from meta.json (no pickle)."""
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    mean = meta.get("scaler_mean")
    scale = meta.get("scaler_scale")
    if mean is None or scale is None:
        return None
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(mean, dtype=np.float64)
    scaler.scale_ = np.asarray(scale, dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = int(len(scaler.mean_))
    return scaler


def explain_window(
    sq_errors_row: np.ndarray,
    num_cols: list[str],
    raw_values_row: np.ndarray | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return top-k contributing features and Turkish reason strings for one window."""
    errs = np.asarray(sq_errors_row, dtype=np.float64)
    total = float(np.sum(errs))
    k = min(max(1, top_k), len(num_cols), len(errs))
    top_indices = np.argsort(errs)[::-1][:k]

    reasons: list[dict[str, Any]] = []
    for idx in top_indices:
        col = num_cols[int(idx)]
        sq_err = float(errs[int(idx)])
        share_pct = (sq_err / total * 100.0) if total > 1e-12 else 0.0
        raw_val = float(raw_values_row[int(idx)]) if raw_values_row is not None else None
        reasons.append({
            "feature": col,
            "sq_error": sq_err,
            "share_pct": round(share_pct, 1),
            "raw_value": round(raw_val, 4) if raw_val is not None else None,
            "reason": feature_reason_text(col),
        })
    return reasons


def explain_all_windows(
    test_last_sq_errors: np.ndarray,
    num_cols: list[str],
    test_last_inputs: np.ndarray | None = None,
    scaler: Any | None = None,
    top_k: int = 3,
) -> list[list[dict[str, Any]]]:
    """Compute top-k per-feature explanations for every test window."""
    sq_errs = np.asarray(test_last_sq_errors, dtype=np.float64)
    raw_inputs = None
    if test_last_inputs is not None and scaler is not None:
        try:
            raw_inputs = scaler.inverse_transform(np.asarray(test_last_inputs, dtype=np.float64))
        except Exception:
            raw_inputs = None

    explanations: list[list[dict[str, Any]]] = []
    for i in range(len(sq_errs)):
        raw_row = raw_inputs[i] if raw_inputs is not None else None
        explanations.append(explain_window(sq_errs[i], num_cols, raw_row, top_k=top_k))
    return explanations


def format_explanation_summary(reasons: list[dict[str, Any]], max_items: int = 3) -> str:
    """Format top-k reason dicts into a concise Turkish summary string."""
    parts = [f"{r['reason']} (%{r['share_pct']:.1f})" for r in reasons[:max_items]]
    return " · ".join(parts)
