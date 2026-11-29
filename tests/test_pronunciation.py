"""Unit tests for scp_anons.pronunciation."""

from __future__ import annotations

from pathlib import Path

import pytest

from scp_anons.pronunciation import (
    DEFAULT_LEXICON,
    apply_pronunciation_lexicon,
    delete_lexicon_entry,
    load_lexicon,
    save_lexicon_entry,
)


def test_apply_pronunciation_lexicon_replaces_acronyms() -> None:
    """Acronyms like SCP and MTF should become Turkish phonetic spellings."""
    text = "Dikkat. SCP-173 kaçtı. MTF Alpha-1 Euclid bölgesine girdi."
    out = apply_pronunciation_lexicon(text, DEFAULT_LEXICON)
    assert "Es Si Pi-173" in out
    assert "Em Ti Ef Alfa-1 Yüklid" in out
    assert apply_pronunciation_lexicon("", DEFAULT_LEXICON) == ""


def test_load_save_and_delete_lexicon(tmp_path: Path) -> None:
    """Lexicon should seed defaults, persist custom entries, and delete cleanly."""
    lex_path = tmp_path / "lexicon.json"
    seeded = load_lexicon(lex_path)
    assert seeded["SCP"] == "Es Si Pi"
    assert lex_path.is_file()

    updated = save_lexicon_entry(lex_path, "Warhead", "Vorhed")
    assert updated["Warhead"] == "Vorhed"

    remaining = delete_lexicon_entry(lex_path, "Warhead")
    assert "Warhead" not in remaining

    with pytest.raises(FileNotFoundError):
        delete_lexicon_entry(lex_path, "MissingTerm")
    with pytest.raises(ValueError, match="Term"):
        save_lexicon_entry(lex_path, "  ", "test")
    with pytest.raises(ValueError, match="Phonetic"):
        save_lexicon_entry(lex_path, "SCP", "   ")

    bad_path = tmp_path / "bad.json"
    bad_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        load_lexicon(bad_path)
