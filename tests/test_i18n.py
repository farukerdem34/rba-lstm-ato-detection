"""Unit tests for the TOML-based multi-lingual UI loader (en / tr)."""

from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Any

from app.utils.i18n import (
    DEFAULT_LANG,
    LOCALES_DIR,
    SUPPORTED_LANGUAGES,
    format_explanation_summary_localized,
    format_pct,
    language_display_name,
    load_translations,
    normalize_lang,
    t,
    translate_feature_reason,
    translate_rule_text,
    translate_tier_label,
)


def _flatten_keys(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for k, v in data.items():
        full_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten_keys(v, full_key))
        else:
            flat[full_key] = str(v)
    return flat


def _extract_placeholders(template: str) -> set[str]:
    formatter = string.Formatter()
    return {
        field_name
        for _, field_name, _, _ in formatter.parse(template)
        if field_name is not None
    }


def test_only_english_and_turkish_locales_exist() -> None:
    toml_files = sorted(p.stem for p in LOCALES_DIR.glob("*.toml"))
    assert toml_files == ["en", "tr"]
    assert set(SUPPORTED_LANGUAGES) == {"en", "tr"}


def test_en_and_tr_have_identical_keys_and_placeholders() -> None:
    en_flat = _flatten_keys(load_translations("en"))
    tr_flat = _flatten_keys(load_translations("tr"))

    assert set(en_flat.keys()) == set(tr_flat.keys())
    assert len(en_flat) > 100

    for key in sorted(en_flat.keys()):
        assert en_flat[key].strip(), f"Empty English translation for {key}"
        assert tr_flat[key].strip(), f"Empty Turkish translation for {key}"
        en_ph = _extract_placeholders(en_flat[key])
        tr_ph = _extract_placeholders(tr_flat[key])
        assert en_ph == tr_ph, f"Placeholder mismatch for {key}: en={en_ph} vs tr={tr_ph}"


def test_t_resolution_formatting_and_fallback() -> None:
    assert language_display_name("en") == "English"
    assert language_display_name("tr") == "Türkçe"
    assert normalize_lang("TR") == "tr"
    assert normalize_lang("de") == DEFAULT_LANG
    assert normalize_lang(None) == DEFAULT_LANG

    assert t("nav.model_studio_title", lang="en") == "Model & Analysis"
    assert t("nav.model_studio_title", lang="tr") == "Model ve analiz"
    assert t("sidebar.active_data", lang="en", name="u1.parquet") == "**Active dataset:** `u1.parquet`"
    assert t("sidebar.active_data", lang="tr", name="u1.parquet") == "**Aktif veri:** `u1.parquet`"
    assert t("nonexistent.dotted.key", lang="tr") == "nonexistent.dotted.key"


def test_feature_rule_tier_and_pct_localization() -> None:
    assert "impossible travel" in translate_feature_reason("fast_country_switch", lang="en").lower()
    assert "imkansız seyahat" in translate_feature_reason("fast_country_switch", lang="tr").lower()

    assert "geo zone" in translate_feature_reason("is_new_geo_zone", lang="en")
    assert "geo zone" in translate_feature_reason("hist_freq_geo_zone", lang="tr")
    assert "custom_signal" in translate_feature_reason("custom_signal", lang="en")

    core_rule = "Kural: Kısa sürede ülke değişimi + yeni ASN ağı"
    assert translate_rule_text(core_rule, lang="en").startswith("Rule:")
    assert translate_rule_text(core_rule, lang="tr") == core_rule
    assert translate_rule_text("Custom rule", lang="en") == "Custom rule"

    assert translate_tier_label("ALLOW", lang="en") == "ALLOW (Permit)"
    assert translate_tier_label("BLOCK", lang="tr") == "BLOCK (Engelle)"

    assert format_pct(95.2, decimals=1, lang="en") == "95.2%"
    assert format_pct(95.2, decimals=1, lang="tr") == "%95.2"
    assert format_pct(1.25, decimals=2, lang="en") == "1.25%"
    assert format_pct(1.25, decimals=2, lang="tr") == "%1.25"

    summary_en = format_explanation_summary_localized(
        [{"feature": "is_new_asn", "share_pct": 42.3}],
        lang="en",
    )
    assert "ASN" in summary_en and "42.3%" in summary_en


def test_all_referenced_ui_keys_exist_in_locales() -> None:
    app_dir = Path(__file__).resolve().parent.parent / "app"
    en_flat = _flatten_keys(load_translations("en"))
    tr_flat = _flatten_keys(load_translations("tr"))

    t_call_re = re.compile(r"""\bt\(\s*["']([a-zA-Z0-9_.-]+)["']""")
    terms_re = re.compile(r"""\bTERMS\[\s*["']([a-zA-Z0-9_.-]+)["']\s*\]""")

    missing: list[str] = []
    for py_file in sorted(app_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for key in t_call_re.findall(src):
            if key not in en_flat or key not in tr_flat:
                missing.append(f"{py_file.name}: {key}")
        for term in terms_re.findall(src):
            full_key = f"glossary.{term}"
            if full_key not in en_flat or full_key not in tr_flat:
                missing.append(f"{py_file.name}: {full_key}")

    assert not missing, f"Missing translation keys referenced in app/: {missing}"

