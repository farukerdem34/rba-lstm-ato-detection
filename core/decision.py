"""Four-tier decision engine with capability-gated semantic rules and declarative custom rules.

Rules are strictly post-inference max-protective escalations and are NEVER used as training labels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

from core.evaluate import compute_empirical_percentiles
from core.schema import CustomRuleSpec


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
    "high_fail_rate": "Rule: High failure rate / brute-force burst",
    "legacy_ua_new_net": "Rule: Legacy OS or automation UA + new network",
}

RULE_LABELS_TR: dict[str, str] = {
    "fast_switch_new_asn": "Kural: Kısa sürede ülke değişikliği + yeni ASN ağı",
    "fast_switch_new_country": "Kural: İmkansız seyahat + daha önce görülmemiş ülke",
    "high_fail_rate": "Kural: Yüksek başarısız giriş oranı / brute-force sinyali",
    "legacy_ua_new_net": "Kural: Eski işletim sistemi veya otomasyon UA + yeni ağ",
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
                f"Sigma thresholds must be strictly increasing: "
                f"sigma_mfa ({self.sigma_mfa}) < sigma_alert ({self.sigma_alert}) < sigma_block ({self.sigma_block})."
            )
        if not (0.0 < self.pct_mfa < self.pct_alert < self.pct_block <= 1.0):
            raise ValueError(
                f"Percentile thresholds must be strictly increasing in (0, 1]: "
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

    if score > val_mean + cfg.sigma_block * val_std:
        return AlertTier.BLOCK
    if score > val_mean + cfg.sigma_alert * val_std:
        return AlertTier.ALERT
    if score > val_mean + cfg.sigma_mfa * val_std:
        return AlertTier.MFA
    return AlertTier.ALLOW


def _evaluate_builtin_rules(features: dict[str, Any]) -> tuple[AlertTier, list[str]]:
    """Evaluate capability-gated built-in semantic rules (skipped cleanly when features are absent)."""
    rule_tier = AlertTier.ALLOW
    triggered: list[str] = []

    if "fast_country_switch" in features and "is_new_asn" in features:
        if float(features["fast_country_switch"] or 0.0) >= 0.5 and float(features["is_new_asn"] or 0.0) >= 0.5:
            rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.ALERT)))
            triggered.append("fast_switch_new_asn")

    if "fast_country_switch" in features and "is_new_country" in features:
        if float(features["fast_country_switch"] or 0.0) >= 0.5 and float(features["is_new_country"] or 0.0) >= 0.5:
            rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.ALERT)))
            triggered.append("fast_switch_new_country")

    if "recent_fail_rate" in features or "failed_count_1h" in features or "log_failed_count_1h" in features:
        fail_rate = float(features.get("recent_fail_rate", 0.0) or 0.0)
        failed_1h = float(features.get("failed_count_1h", 0.0) or 0.0)
        if failed_1h == 0.0 and "log_failed_count_1h" in features:
            failed_1h = float(np.expm1(max(0.0, float(features.get("log_failed_count_1h", 0.0) or 0.0))))
        if fail_rate >= 0.6 or failed_1h >= 3.0:
            rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.MFA)))
            triggered.append("high_fail_rate")

    if "is_legacy_or_auto_ua" in features and ("is_new_ip" in features or "is_new_asn" in features):
        legacy_ua = float(features.get("is_legacy_or_auto_ua", 0.0) or 0.0)
        is_new_ip = float(features.get("is_new_ip", 0.0) or 0.0)
        is_new_asn = float(features.get("is_new_asn", 0.0) or 0.0)
        if legacy_ua >= 0.5 and (is_new_ip >= 0.5 or is_new_asn >= 0.5):
            rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.ALERT)))
            triggered.append("legacy_ua_new_net")

    return rule_tier, triggered


def _evaluate_custom_rules(
    features: dict[str, Any],
    custom_rules: Sequence[CustomRuleSpec] | None,
) -> tuple[AlertTier, list[str]]:
    """Evaluate declarative CustomRuleSpec rules from DatasetProfile (capability-gated)."""
    if not custom_rules:
        return AlertTier.ALLOW, []

    rule_tier = AlertTier.ALLOW
    triggered: list[str] = []
    for rule in custom_rules:
        if not all(cond.feature in features for cond in rule.conditions):
            continue
        results = [
            cond.evaluate(float(features[cond.feature] or 0.0))
            for cond in rule.conditions
        ]
        matched = all(results) if rule.combinator == "all" else any(results)
        if matched:
            target = AlertTier[rule.tier]
            rule_tier = AlertTier(max(int(rule_tier), int(target)))
            triggered.append(rule.rule_id)
    return rule_tier, triggered


def _evaluate_rules(
    features: dict[str, Any] | None,
    custom_rules: Sequence[CustomRuleSpec] | None = None,
) -> tuple[AlertTier, list[str]]:
    if not features:
        return AlertTier.ALLOW, []
    b_tier, b_trig = _evaluate_builtin_rules(features)
    c_tier, c_trig = _evaluate_custom_rules(features, custom_rules)
    return AlertTier(max(int(b_tier), int(c_tier))), b_trig + c_trig


def decide_window(
    score: float,
    percentile: float,
    val_mean: float,
    val_std: float,
    *,
    features: dict[str, Any] | None = None,
    config: DecisionConfig | None = None,
    thresholds: dict[str, float] | None = None,
    custom_rules: Sequence[CustomRuleSpec] | None = None,
) -> dict[str, Any]:
    """Produce a 4-tier decision for a single event window."""
    cfg = config or DecisionConfig()
    ml_tier = _ml_tier_from_score(score, percentile, val_mean, val_std, cfg, thresholds=thresholds)

    triggered_rules: list[str] = []
    final_tier = ml_tier
    if cfg.enable_rule_escalation:
        rule_tier, triggered_rules = _evaluate_rules(features, custom_rules=custom_rules)
        final_tier = AlertTier(max(int(ml_tier), int(rule_tier)))

    return {
        "tier": final_tier.name,
        "tier_level": int(final_tier),
        "tier_label": TIER_LABELS_EN[final_tier.name],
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
    custom_rules: Sequence[CustomRuleSpec] | None = None,
) -> list[dict[str, Any]]:
    """Produce 4-tier decisions for all test windows."""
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
                custom_rules=custom_rules,
            )
        )
    return decisions


def build_feature_rows_from_scaled(
    test_last_inputs: np.ndarray,
    num_cols: list[str],
    scaler: Any | None = None,
) -> list[dict[str, float]] | None:
    """Reconstruct per-window last-step feature dicts from scaled inputs for rule evaluation."""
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
