"""CLI entry point for `erallm-eval`."""

from __future__ import annotations

import argparse
import sys

from erallm_eval import __version__ as PACKAGE_VERSION
from erallm_format import CHECKPOINT_FORMAT_ID


def main(argv: list[str] | None = None) -> int:
    """Run `erallm-eval` CLI subcommands."""
    ap = argparse.ArgumentParser(prog="erallm-eval")
    ap.add_argument("--version", action="store_true", help="print package and format info")
    args = ap.parse_args(argv)
    if args.version:
        print(f"erallm-eval {PACKAGE_VERSION} (format={CHECKPOINT_FORMAT_ID})")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
