"""Unit tests for scp_anons.templates."""

from __future__ import annotations

from pathlib import Path

import pytest

from scp_anons.templates import (
    DEFAULT_TEMPLATES,
    delete_template,
    extract_placeholders,
    load_templates,
    render_template,
    save_template,
    slugify_template_id,
)


def test_extract_and_render_placeholders() -> None:
    """Placeholders should be extracted in order and rendered cleanly."""
    pattern = "Dikkat. {birim} personeli {bolge} girdi. Tekrar: {birim}."
    assert extract_placeholders(pattern) == ["birim", "bolge"]

    rendered = render_template(pattern, {"birim": "Omega-1", "bolge": "Sektör 4"})
    assert rendered == "Dikkat. Omega-1 personeli Sektör 4 girdi. Tekrar: Omega-1."

    with pytest.raises(ValueError, match="bolge"):
        render_template(pattern, {"birim": "Omega-1"})


def test_slugify_template_id() -> None:
    """Human-readable names should become safe ASCII slug IDs."""
    assert slugify_template_id("MTF Giriş Anonsu!") == "mtf_giri_anonsu"
    assert slugify_template_id("!!!") == "custom_template"


def test_load_save_and_delete_templates(tmp_path: Path) -> None:
    """Templates should seed defaults, save custom patterns, and delete safely."""
    tpl_file = tmp_path / "templates.json"
    seeded = load_templates(tpl_file)
    assert len(seeded) == len(DEFAULT_TEMPLATES)
    assert tpl_file.is_file()
    assert seeded[0].to_public_dict()["placeholders"] == ["birim", "bolge"]
    by_id = {item.id: item for item in seeded}
    assert by_id["mtf_briefing_tr"].to_public_dict()["placeholders"] == [
        "mtf_numarasi",
        "kod_adi",
        "gorev_alani",
        "durum",
    ]
    assert by_id["mtf_briefing_en"].to_public_dict()["placeholders"] == [
        "mtf_number",
        "codename",
        "works",
        "situation",
    ]

    created = save_template(
        templates_path=tpl_file,
        template_id=None,
        name="Alpha Entry",
        language="tr",
        pattern="Dikkat {birim} {bolge} giriş yaptı.",
        defaults={"birim": "Alpha-1", "bolge": "Sektör 3"},
    )
    assert created.id == "alpha_entry"

    delete_template(tpl_file, "alpha_entry")
    with pytest.raises(FileNotFoundError):
        delete_template(tpl_file, "nonexistent")

    with pytest.raises(ValueError, match="name"):
        save_template(tpl_file, None, "  ", "tr", "hello", {})
    with pytest.raises(ValueError, match="pattern"):
        save_template(tpl_file, None, "x", "tr", "  ", {})
    with pytest.raises(ValueError, match="Invalid template ID"):
        save_template(tpl_file, "bad id!", "x", "tr", "hello", {})

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="list"):
        load_templates(bad_file)
