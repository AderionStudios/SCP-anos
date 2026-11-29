"""Automated integrity and structure tests for SCP Anons PA System V6."""

import unittest
import wave
from html.parser import HTMLParser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = PROJECT_ROOT / "index.html"
STYLES_CSS = PROJECT_ROOT / "src" / "css" / "styles.css"
DATA_JS = PROJECT_ROOT / "src" / "js" / "data.js"
APP_JS = PROJECT_ROOT / "src" / "js" / "app.js"
CHIME_WAV = PROJECT_ROOT / "assets" / "audio" / "intro_chime.wav"
US_EAS_WAV = PROJECT_ROOT / "assets" / "audio" / "alarm_us_eas.wav"
ALARM_WAVS = (CHIME_WAV, US_EAS_WAV)
GITATTRIBUTES = PROJECT_ROOT / ".gitattributes"

REQUIRED_ELEMENT_IDS = (
    "studio-hint",
    "template-select",
    "template-delete-btn",
    "slot-fields",
    "studio-text",
    "studio-engine",
    "studio-model",
    "studio-profile",
    "studio-alarm",
    "studio-audio",
    "studio-generate",
    "studio-save",
    "upload-form",
    "kokoro-upload-form",
    "library-upload-form",
    "library-list",
)


class IndexHtmlParser(HTMLParser):
    """Collect element IDs and linked local assets."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.asset_refs: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        attr_map = dict(attrs)
        element_id = attr_map.get("id")
        if element_id:
            self.ids.add(element_id)

        if tag == "link" and attr_map.get("rel") == "stylesheet":
            href = attr_map.get("href")
            if href:
                self.asset_refs.append(href)
        elif tag == "script":
            src = attr_map.get("src")
            if src:
                self.asset_refs.append(src)


def check_balanced_delimiters(text: str, opening: str, closing: str) -> bool:
    """Return True if opening and closing delimiters are balanced."""
    depth = 0
    for char in text:
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


class TestProjectStructure(unittest.TestCase):
    """Verify project layout, HTML markup, CSS/JS syntax, and Git LFS rules."""

    def test_required_files_exist(self) -> None:
        """All core project files must exist."""
        for path in (
            INDEX_HTML,
            STYLES_CSS,
            DATA_JS,
            APP_JS,
            GITATTRIBUTES,
            *ALARM_WAVS,
        ):
            self.assertTrue(path.is_file(), f"Missing required file: {path}")

    def test_git_lfs_tracks_wav(self) -> None:
        """Git LFS must be configured for WAV audio files."""
        content = GITATTRIBUTES.read_text(encoding="utf-8")
        self.assertIn("*.wav filter=lfs", content)

    def test_html_elements_and_asset_links(self) -> None:
        """index.html must expose all required studio IDs and valid asset links."""
        parser = IndexHtmlParser()
        parser.feed(INDEX_HTML.read_text(encoding="utf-8"))

        for element_id in REQUIRED_ELEMENT_IDS:
            self.assertIn(element_id, parser.ids, f"Missing element #{element_id}")

        self.assertTrue(parser.asset_refs, "No stylesheet or script links found")
        for ref in parser.asset_refs:
            resolved = PROJECT_ROOT / ref.split("?", maxsplit=1)[0]
            self.assertTrue(resolved.is_file(), f"Broken local asset link: {ref}")

    def test_css_balanced_braces(self) -> None:
        """Stylesheet must have balanced curly braces."""
        css_text = STYLES_CSS.read_text(encoding="utf-8")
        self.assertTrue(css_text.strip())
        self.assertTrue(check_balanced_delimiters(css_text, "{", "}"))

    def test_js_files_strict_and_balanced(self) -> None:
        """JavaScript modules must use strict mode and balanced delimiters."""
        for js_file in (DATA_JS, APP_JS):
            content = js_file.read_text(encoding="utf-8")
            self.assertIn('"use strict";', content, f"Missing strict mode: {js_file}")
            self.assertTrue(
                check_balanced_delimiters(content, "{", "}"),
                f"Unbalanced braces in {js_file}",
            )
            self.assertTrue(
                check_balanced_delimiters(content, "(", ")"),
                f"Unbalanced parentheses in {js_file}",
            )

    def test_alarm_wavs_are_valid_stereo_pcm(self) -> None:
        """All chime and alarm WAVs must be 2ch 16-bit 22050 Hz PCM."""
        for wav_path in ALARM_WAVS:
            with wave.open(str(wav_path), "rb") as wav_file:
                self.assertEqual(wav_file.getnchannels(), 2, wav_path.name)
                self.assertEqual(wav_file.getsampwidth(), 2, wav_path.name)
                self.assertEqual(wav_file.getframerate(), 22050, wav_path.name)
                self.assertGreater(wav_file.getnframes(), 0, wav_path.name)


if __name__ == "__main__":
    unittest.main()
