"""Automated integrity and structure tests for SCP Anons PA System V6."""

import re
import unittest
import wave
from html.parser import HTMLParser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = PROJECT_ROOT / "index.html"
STYLES_CSS = PROJECT_ROOT / "src" / "css" / "styles.css"
DATA_JS = PROJECT_ROOT / "src" / "js" / "data.js"
APP_JS = PROJECT_ROOT / "src" / "js" / "app.js"
AUDIO_DIR = PROJECT_ROOT / "assets" / "audio"
GITATTRIBUTES = PROJECT_ROOT / ".gitattributes"

LANGUAGES = ("tr", "en")
EVENTS = ("breach", "routine", "power")
PROFILES = ("dry", "pa", "cassie", "emergency")
REQUIRED_ELEMENT_IDS = (
    "lang",
    "event",
    "profile",
    "msg",
    "status",
    "audio",
    "compare",
    "save",
)


class IndexHtmlParser(HTMLParser):
    """Collect element IDs, option values, and linked local assets."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.select_options: dict[str, list[str]] = {}
        self.asset_refs: list[str] = []
        self._active_select: str | None = None

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        attr_map = dict(attrs)
        element_id = attr_map.get("id")
        if element_id:
            self.ids.add(element_id)

        if tag == "select" and element_id:
            self._active_select = element_id
            self.select_options.setdefault(element_id, [])
        elif tag == "option" and self._active_select:
            value = attr_map.get("value")
            if value is not None:
                self.select_options[self._active_select].append(value)
        elif tag == "link" and attr_map.get("rel") == "stylesheet":
            href = attr_map.get("href")
            if href:
                self.asset_refs.append(href)
        elif tag == "script":
            src = attr_map.get("src")
            if src:
                self.asset_refs.append(src)

    def handle_endtag(self, tag: str) -> None:
        if tag == "select":
            self._active_select = None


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
        for path in (INDEX_HTML, STYLES_CSS, DATA_JS, APP_JS, GITATTRIBUTES):
            self.assertTrue(path.is_file(), f"Missing required file: {path}")

    def test_git_lfs_tracks_wav(self) -> None:
        """Git LFS must be configured for WAV audio files."""
        content = GITATTRIBUTES.read_text(encoding="utf-8")
        self.assertIn("*.wav filter=lfs", content)

    def test_html_elements_and_asset_links(self) -> None:
        """index.html must expose all required IDs, options, and valid asset links."""
        parser = IndexHtmlParser()
        parser.feed(INDEX_HTML.read_text(encoding="utf-8"))

        for element_id in REQUIRED_ELEMENT_IDS:
            self.assertIn(element_id, parser.ids, f"Missing element #{element_id}")

        self.assertEqual(parser.select_options.get("lang"), list(LANGUAGES))
        self.assertEqual(parser.select_options.get("event"), list(EVENTS))
        self.assertEqual(parser.select_options.get("profile"), list(PROFILES))

        self.assertTrue(parser.asset_refs, "No stylesheet or script links found")
        for ref in parser.asset_refs:
            resolved = PROJECT_ROOT / ref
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

    def test_data_js_contains_all_languages_and_events(self) -> None:
        """data.js must define transcripts for every language and event."""
        data_text = DATA_JS.read_text(encoding="utf-8")
        for lang in LANGUAGES:
            self.assertRegex(data_text, rf"\b{re.escape(lang)}\s*:")
        for event_name in EVENTS:
            self.assertRegex(data_text, rf"\b{re.escape(event_name)}\s*:")


class TestAudioAssets(unittest.TestCase):
    """Verify that all 24 WAV audio files exist and have valid WAV headers."""

    def test_expected_wav_inventory(self) -> None:
        """assets/audio/ must contain the 24 preset WAVs plus intro_chime.wav."""
        expected = {
            f"{lang}_{event}_{profile}.wav"
            for lang in LANGUAGES
            for event in EVENTS
            for profile in PROFILES
        }
        expected.add("intro_chime.wav")
        actual = {p.name for p in AUDIO_DIR.glob("*.wav")}
        self.assertEqual(actual, expected)

    def test_wav_files_are_valid_stereo_pcm(self) -> None:
        """Each WAV file must be readable stereo 16-bit 22050 Hz PCM audio."""
        for wav_path in sorted(AUDIO_DIR.glob("*.wav")):
            with wave.open(str(wav_path), "rb") as wav_file:
                self.assertEqual(wav_file.getnchannels(), 2, wav_path.name)
                self.assertEqual(wav_file.getsampwidth(), 2, wav_path.name)
                self.assertEqual(wav_file.getframerate(), 22050, wav_path.name)
                self.assertGreater(wav_file.getnframes(), 0, wav_path.name)


if __name__ == "__main__":
    unittest.main()
