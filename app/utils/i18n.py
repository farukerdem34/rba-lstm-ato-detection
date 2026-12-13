"""Lightweight TOML-based internationalization (i18n) loader for the Streamlit UI.

Supports English (``en``) and Turkish (``tr``) via ``app/locales/<lang>.toml``
using Python's standard-library ``tomllib``.
"""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

LOCALES_DIR = Path(__file__).resolve().parent.parent / "locales"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "tr")
DEFAULT_LANG = "en"

_CORE_RULE_KEY_MAP: dict[str, str] = {
    "Kural: Kısa sürede ülke değişimi + yeni ASN ağı": "rules.fast_switch_new_asn",
    "Kural: İmkansız seyahat + yeni ülke": "rules.fast_switch_new_country",
    "Kural: Yüksek başarısız giriş oranı / brute-force sinyali": "rules.high_fail_rate",
    "Kural: Eski işletim sistemi veya otomasyon UA + yeni ağ": "rules.legacy_ua_new_net",
}


def normalize_lang(lang: str | None) -> str:
    """Normalize a language code to a supported locale or fall back to DEFAULT_LANG."""
    if not lang:
        return DEFAULT_LANG
    code = lang.strip().lower()
    return code if code in SUPPORTED_LANGUAGES else DEFAULT_LANG


@lru_cache(maxsize=len(SUPPORTED_LANGUAGES))
def load_translations(lang: str) -> dict[str, Any]:
    """Load and cache the TOML translation table for a supported language."""
    code = normalize_lang(lang)
    path = LOCALES_DIR / f"{code}.toml"
    with path.open("rb") as f:
        return tomllib.load(f)


def get_lang() -> str:
    """Return the active UI language from Streamlit session_state (or DEFAULT_LANG)."""
    try:
        import streamlit as st

        return normalize_lang(st.session_state.get("lang", DEFAULT_LANG))
    except Exception:
        return DEFAULT_LANG


def language_display_name(lang: str) -> str:
    """Return the localized display name (e.g., 'English', 'Türkçe') from [meta].name."""
    data = load_translations(lang)
    meta = data.get("meta", {})
    return str(meta.get("name", normalize_lang(lang).upper()))


def _lookup(data: dict[str, Any], key: str) -> str | None:
    node: Any = data
    for part in key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node if isinstance(node, str) else None


def t(key: str, *, lang: str | None = None, **kwargs: Any) -> str:
    """Resolve a dotted translation key for the active (or given) language."""
    active = normalize_lang(lang) if lang is not None else get_lang()
    text = _lookup(load_translations(active), key)
    if text is None and active != DEFAULT_LANG:
        text = _lookup(load_translations(DEFAULT_LANG), key)
    if text is None:
        return key
    return text.format(**kwargs) if kwargs else text


def translate_feature_reason(feature_name: str, *, lang: str | None = None) -> str:
    """Return a localized plain-language explanation for a numeric feature name."""
    active = normalize_lang(lang) if lang is not None else get_lang()
    features_table = load_translations(active).get("features", {})
    if isinstance(features_table, dict) and feature_name in features_table:
        return str(features_table[feature_name])
    if feature_name.startswith("is_new_"):
        entity = feature_name.removeprefix("is_new_").replace("_", " ")
        return t("features.is_new_fallback", lang=active, entity=entity)
    if feature_name.startswith("hist_freq_"):
        entity = feature_name.removeprefix("hist_freq_").replace("_", " ")
        return t("features.hist_freq_fallback", lang=active, entity=entity)
    return t("features.generic_fallback", lang=active, feature=feature_name)


def translate_rule_text(rule_text: str, *, lang: str | None = None) -> str:
    """Map core RBA rule IDs (or legacy Turkish strings) to the active UI language."""
    active = normalize_lang(lang) if lang is not None else get_lang()
    rules_table = load_translations(active).get("rules", {})
    if isinstance(rules_table, dict) and rule_text in rules_table:
        return str(rules_table[rule_text])
    key = _CORE_RULE_KEY_MAP.get(rule_text)
    if key is None:
        return rule_text
    return t(key, lang=active)


def translate_tier_label(tier_name: str, *, lang: str | None = None) -> str:
    """Return the localized label for an RBA AlertTier name (ALLOW/MFA/ALERT/BLOCK)."""
    return t(f"tiers.{tier_name}", lang=lang)


def format_pct(value: float, *, decimals: int = 1, lang: str | None = None) -> str:
    """Format a percentage according to locale conventions (e.g., '95.0%' vs '%95.0')."""
    key = "common.pct_format_2" if decimals == 2 else "common.pct_format"
    return t(key, lang=lang, value=value)


def format_explanation_summary_localized(
    reasons: list[dict[str, Any]],
    *,
    max_items: int = 3,
    lang: str | None = None,
) -> str:
    """Format top-k explanation dicts into a concise localized summary string."""
    parts = [
        f"{translate_feature_reason(str(r['feature']), lang=lang)} "
        f"({format_pct(float(r['share_pct']), decimals=1, lang=lang)})"
        for r in reasons[:max_items]
    ]
    return " · ".join(parts)
