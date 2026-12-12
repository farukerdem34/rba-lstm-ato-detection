"""Localized plain-language glossary for hover tooltips across the app."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from app.utils.i18n import DEFAULT_LANG, load_translations, t


def get_term(key: str, *, lang: str | None = None) -> str:
    """Return the localized tooltip text for a glossary term key."""
    return t(f"glossary.{key}", lang=lang)


class _LocalizedTerms(Mapping[str, str]):
    """Read-only mapping that resolves glossary tooltips in the active UI language."""

    def __getitem__(self, key: str) -> str:
        return get_term(key)

    def __iter__(self) -> Iterator[str]:
        glossary_table = load_translations(DEFAULT_LANG).get("glossary", {})
        return iter(glossary_table.keys()) if isinstance(glossary_table, dict) else iter(())

    def __len__(self) -> int:
        glossary_table = load_translations(DEFAULT_LANG).get("glossary", {})
        return len(glossary_table) if isinstance(glossary_table, dict) else 0


TERMS: Mapping[str, str] = _LocalizedTerms()
