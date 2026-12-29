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
from core.schema import AnnotationSpec, CustomRuleSpec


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

RULE_LABELS_EN: dict[str, str] = {
    "fast_switch_new_asn": "Rule: Fast country switch + new ASN network",
    "fast_switch_new_country": "Rule: Impossible travel + new country",
    "high_fail_rate": "Rule: High failure rate / brute-force burst",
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
    ) -> DecisionConfig:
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

    if "fast_country_switch" in features and "is_new_asn" in features and float(features["fast_country_switch"] or 0.0) >= 0.5 and float(features["is_new_asn"] or 0.0) >= 0.5:
        rule_tier = AlertTier(max(int(rule_tier), int(AlertTier.ALERT)))
        triggered.append("fast_switch_new_asn")

    if "fast_country_switch" in features and "is_new_country" in features and float(features["fast_country_switch"] or 0.0) >= 0.5 and float(features["is_new_country"] or 0.0) >= 0.5:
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


def _lookup_rule_value(
    feature: str,
    features: dict[str, Any] | None,
    raw_fields: dict[str, Any] | None,
) -> tuple[bool, Any]:
    if features is not None and feature in features:
        return True, features[feature]
    if raw_fields is not None and feature in raw_fields:
        return True, raw_fields[feature]
    return False, None


def _rule_matches(
    rule: CustomRuleSpec,
    features: dict[str, Any] | None,
    raw_fields: dict[str, Any] | None,
) -> bool:
    results: list[bool] = []
    for cond in rule.conditions:
        found, val = _lookup_rule_value(cond.feature, features, raw_fields)
        if not found:
            if rule.combinator == "all":
                return False
            results.append(False)
            continue
        results.append(cond.evaluate(val))
    return all(results) if rule.combinator == "all" else any(results)


def _evaluate_custom_rules(
    features: dict[str, Any] | None,
    custom_rules: Sequence[CustomRuleSpec] | None,
    raw_fields: dict[str, Any] | None = None,
) -> tuple[AlertTier, list[str], list[str], AlertTier | None, bool]:
    """Evaluate declarative CustomRuleSpec rules (escalations, suppressions, caps, skip_model_update)."""
    if not custom_rules:
        return AlertTier.ALLOW, [], [], None, False

    rule_tier = AlertTier.ALLOW
    triggered: list[str] = []
    suppressed_by: list[str] = []
    cap_tier: AlertTier | None = None
    skip_model_update = False

    for rule in custom_rules:
        if not _rule_matches(rule, features, raw_fields):
            continue
        triggered.append(rule.rule_id)
        if rule.action == "escalate":
            target = AlertTier[rule.tier]
            rule_tier = AlertTier(max(int(rule_tier), int(target)))
        elif rule.action == "suppress":
            suppressed_by.append(rule.rule_id)
        elif rule.action == "cap_tier" and rule.max_tier is not None:
            cap_val = AlertTier[rule.max_tier]
            cap_tier = cap_val if cap_tier is None else AlertTier(min(int(cap_tier), int(cap_val)))
        elif rule.action == "skip_model_update":
            skip_model_update = True

    return rule_tier, triggered, suppressed_by, cap_tier, skip_model_update


def _evaluate_rules(
    features: dict[str, Any] | None,
    custom_rules: Sequence[CustomRuleSpec] | None = None,
    raw_fields: dict[str, Any] | None = None,
) -> tuple[AlertTier, list[str], list[str], AlertTier | None, bool]:
    b_tier, b_trig = _evaluate_builtin_rules(features) if features else (AlertTier.ALLOW, [])
    c_tier, c_trig, suppressed_by, cap_tier, skip_update = _evaluate_custom_rules(
        features, custom_rules, raw_fields=raw_fields
    )
    return AlertTier(max(int(b_tier), int(c_tier))), b_trig + c_trig, suppressed_by, cap_tier, skip_update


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
    raw_fields: dict[str, Any] | None = None,
    annotations: Sequence[AnnotationSpec] | None = None,
    timestamp: Any = None,
    entity_id: str | None = None,
) -> dict[str, Any]:
    """Produce a 4-tier decision for a single event window."""
    cfg = config or DecisionConfig()
    ml_tier = _ml_tier_from_score(score, percentile, val_mean, val_std, cfg, thresholds=thresholds)

    triggered_rules: list[str] = []
    suppressed_by: list[str] = []
    matched_annotations: list[dict[str, Any]] = []
    suppressed = False
    skip_model_update = False
    final_tier = ml_tier

    if cfg.enable_rule_escalation:
        rule_tier, triggered_rules, rule_suppressed_by, cap_tier, rule_skip = _evaluate_rules(
            features, custom_rules=custom_rules, raw_fields=raw_fields
        )
        final_tier = AlertTier(max(int(ml_tier), int(rule_tier)))
    else:
        _, c_trig, rule_suppressed_by, cap_tier, rule_skip = _evaluate_custom_rules(
            features, custom_rules, raw_fields=raw_fields
        )
        control_ids = {
            r.rule_id
            for r in (custom_rules or ())
            if r.action in ("suppress", "cap_tier", "skip_model_update")
        }
        triggered_rules = [rid for rid in c_trig if rid in control_ids]

    if cap_tier is not None:
        final_tier = AlertTier(min(int(final_tier), int(cap_tier)))
    if rule_suppressed_by:
        suppressed = True
        suppressed_by.extend(rule_suppressed_by)
        final_tier = AlertTier.ALLOW
    if rule_skip:
        skip_model_update = True

    if annotations and timestamp is not None:
        for ann in annotations:
            if ann.matches(timestamp, entity_id=entity_id):
                matched_annotations.append(
                    {
                        "name": ann.name,
                        "reason": ann.reason,
                        "start": ann.start,
                        "end": ann.end,
                        "action": ann.action,
                    }
                )
                if ann.action == "suppress":
                    suppressed = True
                    suppressed_by.append(ann.name)
                    final_tier = AlertTier.ALLOW
                elif ann.action == "skip_model_update":
                    skip_model_update = True

    return {
        "tier": final_tier.name,
        "tier_level": int(final_tier),
        "tier_label": TIER_LABELS_EN[final_tier.name],
        "ml_tier": ml_tier.name,
        "escalated": int(final_tier) > int(ml_tier),
        "triggered_rules": triggered_rules,
        "suppressed": suppressed,
        "suppressed_by": suppressed_by,
        "annotations": matched_annotations,
        "skip_model_update": skip_model_update,
        "score": float(score),
        "percentile": float(percentile),
    }


def decide_batch(
    test_errors: np.ndarray,
    val_errors: np.ndarray,
    *,
    feature_rows: list[dict[str, Any]] | None = None,
    config: DecisionConfig | None = None,
    thresholds: dict[str, float] | None = None,
    custom_rules: Sequence[CustomRuleSpec] | None = None,
    raw_field_rows: list[dict[str, Any]] | None = None,
    annotations: Sequence[AnnotationSpec] | None = None,
    timestamps: Sequence[Any] | None = None,
    entity_ids: Sequence[str | None] | None = None,
) -> list[dict[str, Any]]:
    """Produce 4-tier decisions for all test windows."""
    cfg = config or DecisionConfig()
    scores = np.asarray(test_errors, dtype=np.float64)
    val_arr = np.asarray(val_errors, dtype=np.float64)
    if len(val_arr) == 0:
        raise ValueError("val_errors must be non-empty.")
    val_mean = float(np.mean(val_arr))
    val_std = float(np.std(val_arr))
    percentiles = compute_empirical_percentiles(scores, val_arr)

    decisions: list[dict[str, Any]] = []
    for i in range(len(scores)):
        feat = feature_rows[i] if (feature_rows is not None and i < len(feature_rows)) else None
        raw_f = raw_field_rows[i] if (raw_field_rows is not None and i < len(raw_field_rows)) else None
        ts = timestamps[i] if (timestamps is not None and i < len(timestamps)) else None
        eid = entity_ids[i] if (entity_ids is not None and i < len(entity_ids)) else None
        decisions.append(
            decide_window(
                float(scores[i]),
                float(percentiles[i]),
                val_mean,
                val_std,
                features=feat,
                config=cfg,
                thresholds=thresholds,
                custom_rules=custom_rules,
                raw_fields=raw_f,
                annotations=annotations,
                timestamp=ts,
                entity_id=eid,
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
