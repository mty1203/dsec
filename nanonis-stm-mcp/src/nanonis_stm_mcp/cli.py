"""CLI entrypoint for the Nanonis STM MCP server."""

from __future__ import annotations

import argparse
import sys

from .logging_utils import setup_stderr_logging


def main(argv: list[str] | None = None) -> None:
    logger = setup_stderr_logging()

    parser = argparse.ArgumentParser(
        prog="nanonis-stm-mcp",
        description="Nanonis STM MCP Server - Safe AI-assisted STM control",
    )
    parser.add_argument(
        "--version", action="store_true", help="Show version and exit"
    )
    parser.add_argument(
        "--transport",
        choices=["stdio"],
        default="stdio",
        help="MCP transport (default: stdio)",
    )
    parser.add_argument(
        "--adapter",
        choices=["mock", "simulator", "tcp"],
        default="mock",
        help="Nanonis adapter to use (default: mock)",
    )
    args = parser.parse_args(argv)

    if args.version:
        from . import __version__
        print(__version__, file=sys.stderr)
        return

    logger.info("Starting Nanonis STM MCP server (adapter=%s, transport=%s)", args.adapter, args.transport)

    from .mcp.server import create_broker, create_mcp_app

    broker = create_broker()
    broker.connect()
    mcp = create_mcp_app(broker)
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
