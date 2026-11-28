#!/usr/bin/env python3
"""Run static analysis, formatting, security, type checking, and frontend hygiene."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_PATTERNS = ("index.html", "src/css/*.css", "src/js/*.js")
MAX_FRONTEND_LINE_LENGTH = 100

LOGGER = logging.getLogger("scp_anons_qa")


def configure_logging(debug: bool) -> None:
    """Configure console logging verbosity."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def run_step(name: str, command: list[str]) -> bool:
    """Execute a single QA subprocess command without shell=True."""
    LOGGER.info("Running %s...", name)
    LOGGER.debug("Command: %s", " ".join(command))
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode != 0:
        LOGGER.error("%s failed with exit code %d.", name, completed.returncode)
        return False
    LOGGER.info("%s passed.", name)
    return True


def check_frontend_file(file_path: Path) -> list[str]:
    """Validate UTF-8, LF endings, trailing whitespace, and line length."""
    errors: list[str] = []
    raw_bytes = file_path.read_bytes()
    rel_path = file_path.relative_to(PROJECT_ROOT)

    if b"\r\n" in raw_bytes:
        errors.append(f"{rel_path}: uses CRLF line endings")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"{rel_path}: invalid UTF-8 ({exc})"]

    if text and not text.endswith("\n"):
        errors.append(f"{rel_path}: missing final newline")

    for line_no, line in enumerate(text.splitlines(), start=1):
        if line.endswith((" ", "\t")):
            errors.append(f"{rel_path}:{line_no}: trailing whitespace")
        if len(line) > MAX_FRONTEND_LINE_LENGTH:
            errors.append(
                f"{rel_path}:{line_no}: exceeds {MAX_FRONTEND_LINE_LENGTH} chars"
            )
    return errors


def run_frontend_hygiene(root: Path) -> bool:
    """Check hygiene rules across HTML, CSS, and JS files."""
    errors: list[str] = []
    for pattern in FRONTEND_PATTERNS:
        for file_path in sorted(root.glob(pattern)):
            errors.extend(check_frontend_file(file_path))

    if errors:
        for error in errors:
            LOGGER.error(error)
        return False
    LOGGER.info("Frontend hygiene passed.")
    return True


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run SCP Anons QA checks.")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run all Python and frontend QA checks."""
    args = parse_args(argv if argv is not None else sys.argv[1:])
    configure_logging(args.debug)

    py = sys.executable
    steps: list[tuple[str, list[str]]] = [
        ("Ruff lint", [py, "-m", "ruff", "check", "."]),
        ("Ruff format", [py, "-m", "ruff", "format", "--check", "."]),
        (
            "Flake8",
            [
                py,
                "-m",
                "flake8",
                ".",
                "--max-line-length=88",
                "--extend-ignore=E203",
                "--exclude=.venv,venv,__pycache__",
            ],
        ),
        (
            "Bandit security",
            [py, "-m", "bandit", "-r", "src", "scripts", "-ll"],
        ),
        ("Mypy type check", [py, "-m", "mypy", "src", "tests", "scripts"]),
    ]

    all_ok = run_frontend_hygiene(PROJECT_ROOT)
    for name, command in steps:
        if not run_step(name, command):
            all_ok = False

    if all_ok:
        LOGGER.info("All QA checks passed.")
        return 0
    LOGGER.error("One or more QA checks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
