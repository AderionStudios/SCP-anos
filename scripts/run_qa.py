#!/usr/bin/env python3
"""Run automated QA checks and unit tests for SCP Anons."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_LINE_LENGTH = 100
SOURCE_PATTERNS = (
    "index.html",
    "src/css/*.css",
    "src/js/*.js",
    "scripts/*.py",
    "tests/*.py",
)

LOGGER = logging.getLogger("scp_anons_qa")


def configure_logging(debug: bool) -> None:
    """Configure console logging level."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def collect_source_files(root: Path) -> list[Path]:
    """Return sorted list of text source files subject to QA hygiene checks."""
    files: list[Path] = []
    for pattern in SOURCE_PATTERNS:
        files.extend(sorted(root.glob(pattern)))
    return files


def check_file_hygiene(file_path: Path) -> list[str]:
    """Validate UTF-8 encoding, LF line endings, trailing spaces, and line length."""
    errors: list[str] = []
    raw_bytes = file_path.read_bytes()
    rel_path = file_path.relative_to(PROJECT_ROOT)

    if b"\r\n" in raw_bytes:
        errors.append(f"{rel_path}: uses CRLF line endings instead of LF")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"{rel_path}: invalid UTF-8 ({exc})"]

    if text and not text.endswith("\n"):
        errors.append(f"{rel_path}: missing final newline")

    for line_no, line in enumerate(text.splitlines(), start=1):
        if line.endswith((" ", "\t")):
            errors.append(f"{rel_path}:{line_no}: trailing whitespace")
        if len(line) > MAX_LINE_LENGTH:
            errors.append(
                f"{rel_path}:{line_no}: line exceeds {MAX_LINE_LENGTH} chars "
                f"({len(line)})"
            )

    LOGGER.debug("Checked %s (%d issues)", rel_path, len(errors))
    return errors


def run_hygiene_checks(root: Path) -> bool:
    """Run formatting and hygiene checks across all source files."""
    all_errors: list[str] = []
    for file_path in collect_source_files(root):
        all_errors.extend(check_file_hygiene(file_path))

    if all_errors:
        for err in all_errors:
            LOGGER.error(err)
        return False

    LOGGER.info("Source hygiene checks passed.")
    return True


def run_unit_tests(root: Path) -> bool:
    """Discover and execute the unittest suite."""
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run SCP Anons QA and test suite.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the QA runner."""
    args = parse_args(argv if argv is not None else sys.argv[1:])
    configure_logging(args.debug)

    hygiene_ok = run_hygiene_checks(PROJECT_ROOT)
    tests_ok = run_unit_tests(PROJECT_ROOT)

    if hygiene_ok and tests_ok:
        LOGGER.info("All QA checks and tests passed.")
        return 0

    LOGGER.error("QA gate failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
