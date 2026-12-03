"""Reusable announcement pattern templates with dynamic placeholder slots."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

PLACEHOLDER_PATTERN = re.compile(r"\{([A-Za-z0-9_]+)\}")
SAFE_ID_PATTERN = re.compile(r"^[a-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class AnnouncementTemplate:
    """A reusable PA announcement pattern with editable placeholder defaults."""

    id: str
    name: str
    language: str
    pattern: str
    defaults: dict[str, str]

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize template along with its ordered placeholder list."""
        data = asdict(self)
        data["placeholders"] = extract_placeholders(self.pattern)
        return data


DEFAULT_TEMPLATES: tuple[AnnouncementTemplate, ...] = (
    AnnouncementTemplate(
        id="mtf_entry_tr",
        name="MTF / Birim Giriş Anonsu (TR)",
        language="tr",
        pattern=(
            "Dikkat, dikkat. {birim} personeli {bolge} bölgesine giriş sağlamıştır. "
            "Tüm personel protokol gereği konumunu korusun."
        ),
        defaults={"birim": "Alpha-1", "bolge": "Sektör 3"},
    ),
    AnnouncementTemplate(
        id="mtf_briefing_tr",
        name="MTF Görev & Durum Anonsu (TR)",
        language="tr",
        pattern=(
            "Dikkat, dikkat. Mobil Görev Gücü {mtf_numarasi}, kod adı {kod_adi}, "
            "{gorev_alani} operasyonuna atanmıştır. Mevcut durum: {durum}. "
            "Tüm personel standart protokol gereği hareket etsin."
        ),
        defaults={
            "mtf_numarasi": "Epsilon-11",
            "kod_adi": "Nine-Tailed Fox",
            "gorev_alani": "Sektör 3 muhafaza ihlali",
            "durum": "Tesis içi güvenlik ve yeniden muhafaza operasyonu sürüyor",
        },
    ),
    AnnouncementTemplate(
        id="breach_tr",
        name="Muhafaza İhlali (TR)",
        language="tr",
        pattern=(
            "Dikkat. {scp} muhafaza alanından kaçtı. {sektor} karantinaya alındı. "
            "Tüm personel güvenli bölgelere ilerlesin."
        ),
        defaults={"scp": "SCP yüz yetmiş üç", "sektor": "Sektör üç"},
    ),
    AnnouncementTemplate(
        id="shift_tr",
        name="Vardiya Anonsu (TR)",
        language="tr",
        pattern=(
            "Tüm personelin dikkatine. {vardiya} başlamıştır. "
            "{departman} görev yerlerine dönsün."
        ),
        defaults={
            "vardiya": "İkinci vardiya",
            "departman": "Araştırma personeli",
        },
    ),
    AnnouncementTemplate(
        id="power_tr",
        name="Elektrik Kesintisi (TR)",
        language="tr",
        pattern=(
            "Ana güç sistemi devre dışı. {sektor} acil durum jeneratörleri "
            "çalıştırılıyor. {birim} konumunu korusun."
        ),
        defaults={"sektor": "Sektör üç", "birim": "Güvenlik personeli"},
    ),
    AnnouncementTemplate(
        id="mtf_entry_en",
        name="MTF / Unit Entry (EN)",
        language="en",
        pattern=(
            "Attention. Mobile Task Force unit {unit} has entered {zone}. "
            "All personnel maintain standard containment protocol."
        ),
        defaults={"unit": "Alpha-1", "zone": "Sector 3"},
    ),
    AnnouncementTemplate(
        id="mtf_briefing_en",
        name="MTF Briefing & Status (EN)",
        language="en",
        pattern=(
            "Attention. Mobile Task Force {mtf_number}, designated {codename}, "
            "is deployed for {works}. Current situation: {situation}. "
            "All personnel maintain standard containment protocol."
        ),
        defaults={
            "mtf_number": "Epsilon-11",
            "codename": "Nine-Tailed Fox",
            "works": "Site-19 containment breach response",
            "situation": "Re-containment and internal security operations underway",
        },
    ),
    AnnouncementTemplate(
        id="breach_en",
        name="Containment Breach (EN)",
        language="en",
        pattern=(
            "Attention. {scp} has breached containment. {sector} is now under "
            "quarantine. All personnel proceed to the nearest secure area."
        ),
        defaults={"scp": "SCP one seven three", "sector": "Sector three"},
    ),
)


def extract_placeholders(pattern: str) -> list[str]:
    """Return ordered unique {placeholder} names present in a pattern."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in PLACEHOLDER_PATTERN.finditer(pattern):
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def render_template(pattern: str, values: dict[str, str]) -> str:
    """Substitute {placeholder} tokens in pattern using values."""
    placeholders = extract_placeholders(pattern)
    rendered = pattern
    for key in placeholders:
        value = str(values.get(key, "")).strip()
        if not value:
            raise ValueError(f"Missing value for placeholder '{{{key}}}'")
        rendered = rendered.replace(f"{{{key}}}", value)
    return rendered.strip()


def slugify_template_id(name: str) -> str:
    """Create a safe lowercase template ID from a human-readable name."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return cleaned[:64] or "custom_template"


def _write_templates(
    templates_path: Path,
    templates: list[AnnouncementTemplate],
) -> None:
    """Persist templates list to JSON on disk."""
    templates_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(item) for item in templates]
    templates_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_templates(templates_path: Path) -> list[AnnouncementTemplate]:
    """Load saved templates from disk, seeding defaults if the file is absent."""
    if not templates_path.is_file():
        defaults = list(DEFAULT_TEMPLATES)
        _write_templates(templates_path, defaults)
        return defaults

    raw = json.loads(templates_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Templates file must contain a JSON list")

    loaded: list[AnnouncementTemplate] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        loaded.append(
            AnnouncementTemplate(
                id=str(entry["id"]),
                name=str(entry["name"]),
                language=str(entry.get("language", "tr")),
                pattern=str(entry["pattern"]),
                defaults={
                    str(k): str(v) for k, v in dict(entry.get("defaults", {})).items()
                },
            )
        )
    return loaded


def save_template(
    templates_path: Path,
    template_id: str | None,
    name: str,
    language: str,
    pattern: str,
    defaults: dict[str, str],
) -> AnnouncementTemplate:
    """Create or update a template and persist it to disk."""
    cleaned_name = name.strip()
    cleaned_pattern = pattern.strip()
    if not cleaned_name:
        raise ValueError("Template name must not be empty")
    if not cleaned_pattern:
        raise ValueError("Template pattern must not be empty")

    resolved_id = (
        template_id.strip().lower()
        if template_id and template_id.strip()
        else slugify_template_id(cleaned_name)
    )
    if not SAFE_ID_PATTERN.match(resolved_id):
        raise ValueError(f"Invalid template ID: {resolved_id}")

    placeholders = extract_placeholders(cleaned_pattern)
    clean_defaults = {key: str(defaults.get(key, "")).strip() for key in placeholders}

    item = AnnouncementTemplate(
        id=resolved_id,
        name=cleaned_name,
        language=language.strip() or "tr",
        pattern=cleaned_pattern,
        defaults=clean_defaults,
    )

    templates = load_templates(templates_path)
    updated = [existing for existing in templates if existing.id != resolved_id]
    updated.append(item)
    _write_templates(templates_path, updated)
    LOGGER.info("Saved announcement template '%s'", resolved_id)
    return item


def delete_template(templates_path: Path, template_id: str) -> None:
    """Remove a template by ID from disk."""
    templates = load_templates(templates_path)
    remaining = [item for item in templates if item.id != template_id]
    if len(remaining) == len(templates):
        raise FileNotFoundError(f"Template not found: {template_id}")
    _write_templates(templates_path, remaining)
    LOGGER.info("Deleted announcement template '%s'", template_id)
