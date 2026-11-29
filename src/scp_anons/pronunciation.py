"""Phonetic pronunciation lexicon for Turkish/multilingual SCP PA announcements."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

LOGGER = logging.getLogger(__name__)

DEFAULT_LEXICON: dict[str, str] = {
    "C.A.S.S.I.E.": "Kesi",
    "CASSIE": "Kesi",
    "Nine-Tailed Fox": "Nayn Teyıld Foks",
    "Chaos Insurgency": "Keos İnsörcınsi",
    "Mobile Task Force": "Mobayl Task Fors",
    "Class-D": "Klas Di",
    "D-Class": "Di Klas",
    "Gate A": "Geyt Ey",
    "Gate B": "Geyt Bi",
    "SCP": "Es Si Pi",
    "MTF": "Em Ti Ef",
    "Euclid": "Yüklid",
    "Thaumiel": "Taumiyel",
    "Alpha": "Alfa",
    "O5": "O Beş",
    "Site": "Sayt",
}


def _write_lexicon(lexicon_path: Path, entries: dict[str, str]) -> None:
    """Persist pronunciation lexicon dictionary as UTF-8 JSON."""
    lexicon_path.parent.mkdir(parents=True, exist_ok=True)
    lexicon_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_lexicon(lexicon_path: Path) -> dict[str, str]:
    """Load pronunciation lexicon from disk, seeding defaults if absent."""
    if not lexicon_path.is_file():
        seeded = dict(DEFAULT_LEXICON)
        _write_lexicon(lexicon_path, seeded)
        return seeded

    raw = json.loads(lexicon_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Pronunciation lexicon JSON must be an object")
    return {str(k): str(v) for k, v in raw.items()}


def save_lexicon_entry(
    lexicon_path: Path,
    term: str,
    phonetic: str,
) -> dict[str, str]:
    """Add or update a single term -> phonetic replacement."""
    cleaned_term = term.strip()
    cleaned_phonetic = phonetic.strip()
    if not cleaned_term:
        raise ValueError("Term must not be empty")
    if not cleaned_phonetic:
        raise ValueError("Phonetic spelling must not be empty")

    entries = load_lexicon(lexicon_path)
    entries[cleaned_term] = cleaned_phonetic
    _write_lexicon(lexicon_path, entries)
    LOGGER.info("Saved lexicon entry: '%s' -> '%s'", cleaned_term, cleaned_phonetic)
    return entries


def delete_lexicon_entry(lexicon_path: Path, term: str) -> dict[str, str]:
    """Remove a term from the pronunciation lexicon."""
    entries = load_lexicon(lexicon_path)
    if term not in entries:
        raise FileNotFoundError(f"Lexicon term not found: {term}")
    del entries[term]
    _write_lexicon(lexicon_path, entries)
    LOGGER.info("Deleted lexicon entry: '%s'", term)
    return entries


def apply_pronunciation_lexicon(text: str, entries: dict[str, str]) -> str:
    """Replace known acronyms/terms with phonetic spellings (case-insensitive)."""
    if not text or not entries:
        return text

    # Sort longest terms first so multi-word phrases match before single words.
    result = text
    for term in sorted(entries, key=len, reverse=True):
        replacement = entries[term]
        escaped = re.escape(term)
        pattern = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        result = pattern.sub(replacement, result)
    return result
