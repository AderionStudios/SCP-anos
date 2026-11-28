"""Command-line interface for running the local SCP Anons studio server."""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn

from scp_anons.config import DEFAULT_HOST, DEFAULT_PORT, configure_logging
from scp_anons.server import create_app

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="scp-anons",
        description="Run the SCP Anons PA System V6 & Piper ONNX Studio server.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Bind address (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Bind port (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose DEBUG logging.",
    )
    return parser


def run_server(host: str, port: int, debug: bool) -> None:
    """Start the uvicorn ASGI server."""
    configure_logging(debug)
    LOGGER.info("Starting SCP Anons server at http://%s:%d", host, port)
    app = create_app()
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="debug" if debug else "info",
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    run_server(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
