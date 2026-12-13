"""Four-tier Risk-Based Authentication (RBA) decision engine with max-protective rule escalation.

Rules are strictly post-inference and are NEVER used as model training labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

from core.evaluate import compute_empirical_percentiles


class AlertTier(IntEnum):
    ALLOW = 0
    MFA = 1
    ALERT = 2
    BLOCK = 3


TIER_LABELS_EN: dict[str, str] = {
    "ALLOW": "ALLOW (Permit)",
    "MFA": "MFA (Step-up Auth)",
    "ALERT": "ALERT (Review)",
    "BLOCK": "BLOCK (Deny)",
}

TIER_LABELS_TR: dict[AlertTier, str] = {
    AlertTier.ALLOW: "ALLOW (İzin Ver)",
    AlertTier.MFA: "MFA (Ek Doğrulama)",
    AlertTier.ALERT: "ALERT (İnceleme)",
    AlertTier.BLOCK: "BLOCK (Engelle)",
}

RULE_LABELS_EN: dict[str, str] = {
    "fast_switch_new_asn": "Rule: Fast country switch + new ASN network",
    "fast_switch_new_country": "Rule: Impossible travel + new country",
    "high_fail_rate": "Rule: High failed login rate / brute-force signal",
    "legacy_ua_new_net": "Rule: Legacy OS or automation UA + new network",
}


@dataclass(frozen=True)
class DecisionConfig:
    mode: str = "sigma"  # "sigma" | "percentile"
    sigma_mfa: float = 2.0
    sigma_alert: float = 3.0
    sigma_block: float = 4.5
    pct_mfa: float = 0.90
    pct_alert: float = 0.98
    pct_block: float = 0.995
    enable_rule_escalation: bool = True

    def __post_init__(self) -> None:
        if not (self.sigma_mfa < self.sigma_alert < self.sigma_block):
            raise ValueError(
                f"Sigma eşikleri artan sırada olmalıdır: "
                f"sigma_mfa ({self.sigma_mfa}) < sigma_alert ({self.sigma_alert}) < sigma_block ({self.sigma_block})."
            )
        if not (0.0 < self.pct_mfa < self.pct_alert < self.pct_block <= 1.0):
            raise ValueError(
                f"Yüzdelik eşikleri (0, 1] aralığında artan sırada olmalıdır: "
                f"pct_mfa ({self.pct_mfa}) < pct_alert ({self.pct_alert}) < pct_block ({self.pct_block})."
            )

    @classmethod
    def from_sigma(
        cls,
        sigma: float,
        *,
        mode: str = "sigma",
        enable_rule_escalation: bool = True,
    ) -> "DecisionConfig":
        """Build a valid 4-tier config centered on sigma_alert=sigma."""
        sigma_alert = float(sigma)
        sigma_mfa = round(max(sigma_alert * 0.5, sigma_alert - 1.0), 4)
        if sigma_mfa >= sigma_alert:
            sigma_mfa = round(sigma_alert - 0.1, 4)
        sigma_block = round(sigma_alert + 1.5, 4)
        return cls(
            mode=mode,
            sigma_mfa=sigma_mfa,
            sigma_alert=sigma_alert,
            sigma_block=sigma_block,
            enable_rule_escalation=enable_rule_escalation,
        )


def _ml_tier_from_score(
    score: float,
    percentile: float,
    val_mean: float,
    val_std: float,
    cfg: DecisionConfig,
    thresholds: dict[str, float] | None = None,
) -> AlertTier:
    if thresholds is not None:
        if score > thresholds["BLOCK"]:
            return AlertTier.BLOCK
        if score > thresholds["ALERT"]:
            return AlertTier.ALERT
        if score > thresholds["MFA"]:
            return AlertTier.MFA
        return AlertTier.ALLOW

    if cfg.mode == "percentile":
        if percentile >= cfg.pct_block:
            return AlertTier.BLOCK
        if percentile >= cfg.pct_alert:
            return AlertTier.ALERT
        if percentile >= cfg.pct_mfa:
            return AlertTier.MFA
        return AlertTier.ALLOW

    # Default: sigma-based thresholds (strict '>' matches evaluate_predictions)
    if score > val_mean + cfg.sigma_block * val_std:
        return AlertTier.BLOCK
    if score > val_mean + cfg.sigma_alert * val_std:
        return AlertTier.ALERT
    if score > val_mean + cfg.sigma_mfa * val_std:
        return AlertTier.MFA
    return AlertTier.ALLOW


def _evaluate_rules(features: dict[str, Any] | None) -> tuple[AlertTier, list[str]]:
    """Evaluate deterministic post-inference RBA security rules (max-protective)."""
    if not features:
        return AlertTier.ALLOW, []

    rule_tier = AlertTier.ALLOW
    triggered: list[str] = []

    fast_switch = float(features.get("fast_country_switch", 0.0) or 0.0)
    is_new_asn = float(features.get("is_new_asn", 0.0) or 0.0)
    is_new_country = float(features.get("is_new_country", 0.0) or 0.0)
    is_new_ip = float(features.get("is_new_ip_address", 0.0) or 0.0)
    fail_rate = float(features.get("recent_fail_rate_5", 0.0) or 0.0)
    failed_1h = float(features.get("failed_count_1h", 0.0) or 0.0)
    if failed_1h == 0.0 and "log_failed_count_1h" in features:
        failed_1h = float(np.expm1(max(0.0, float(features.get("log_failed_count_1h", 0.0) or 0.0))))
    legacy_ua = float(features.get("is_legacy_or_auto_ua", 0.0) or 0.0)

    if fast_switch >= 0.5 and is_new_asn >= 0.5:
        rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.ALERT)))
        triggered.append("fast_switch_new_asn")

    if fast_switch >= 0.5 and is_new_country >= 0.5:
        rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.ALERT)))
        triggered.append("fast_switch_new_country")

    if fail_rate >= 0.6 or failed_1h >= 3.0:
        rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.MFA)))
        triggered.append("high_fail_rate")

    if legacy_ua >= 0.5 and (is_new_ip >= 0.5 or is_new_asn >= 0.5):
        rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.ALERT)))
        triggered.append("legacy_ua_new_net")

    return rule_tier, triggered


def decide_window(
    score: float,
    percentile: float,
    val_mean: float,
    val_std: float,
    *,
    features: dict[str, Any] | None = None,
    config: DecisionConfig | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Produce a 4-tier RBA decision for a single login window."""
    cfg = config or DecisionConfig()
    ml_tier = _ml_tier_from_score(score, percentile, val_mean, val_std, cfg, thresholds=thresholds)

    triggered_rules: list[str] = []
    final_tier = ml_tier
    if cfg.enable_rule_escalation:
        rule_tier, triggered_rules = _evaluate_rules(features)
        final_tier = AlertTier(max(int(ml_tier), int(rule_tier)))

    return {
        "tier": final_tier.name,
        "tier_level": int(final_tier),
        "tier_label": TIER_LABELS_TR[final_tier],
        "ml_tier": ml_tier.name,
        "escalated": int(final_tier) > int(ml_tier),
        "triggered_rules": triggered_rules,
        "score": float(score),
        "percentile": float(percentile),
    }


def decide_batch(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    *,
    feature_rows: list[dict[str, Any]] | None = None,
    config: DecisionConfig | None = None,
) -> list[dict[str, Any]]:
    """Produce 4-tier RBA decisions for all test windows."""
    cfg = config or DecisionConfig()
    scores = np.asarray(test_errors, dtype=np.float64)
    val_arr = np.asarray(val_errors, dtype=np.float64)
    val_mean = float(np.mean(val_arr))
    val_std = float(np.std(val_arr))
    percentiles = compute_empirical_percentiles(scores, val_arr)

    decisions: list[dict[str, Any]] = []
    for i in range(len(scores)):
        feat = feature_rows[i] if (feature_rows is not None and i < len(feature_rows)) else None
        decisions.append(
            decide_window(
                float(scores[i]),
                float(percentiles[i]),
                val_mean,
                val_std,
                features=feat,
                config=cfg,
            )
        )
    return decisions


def build_feature_rows_from_scaled(
    test_last_inputs: np.ndarray,
    num_cols: list[str],
    scaler: Any | None = None,
) -> list[dict[str, float]] | None:
    """Reconstruct per-window last-step feature dicts from scaled inputs for rule evaluation.

    Returns None when scaler is unavailable so raw-threshold rules are skipped rather than
    evaluating Z-scores against raw feature thresholds.
    """
    if scaler is None:
        return None
    arr = scaler.inverse_transform(np.asarray(test_last_inputs, dtype=np.float64))
    return [
        {col: float(arr[i, j]) for j, col in enumerate(num_cols)}
        for i in range(len(arr))
    ]


def summarize_decisions(decisions: list[dict[str, Any]]) -> dict[str, int]:
    """Count decisions per AlertTier and total rule escalations."""
    counts = {tier.name: 0 for tier in AlertTier}
    escalated = 0
    for d in decisions:
        counts[d["tier"]] = counts.get(d["tier"], 0) + 1
        if d.get("escalated"):
            escalated += 1
    counts["escalated"] = escalated
    return counts
