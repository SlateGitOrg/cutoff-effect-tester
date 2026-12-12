"""Command line entry point: ``cutoff-effect-tester report --year 2023|2024``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .report import build_report, render_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cutoff-effect-tester",
        description="Fuzzy regression discontinuity for the merit-scholarship cutoff.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="print the full analysis for one cohort")
    rep.add_argument("--year", type=int, choices=(2023, 2024), required=True)
    rep.add_argument("--seed", type=int, default=None, help="generator seed (default: the year)")
    rep.add_argument("--n", type=int, default=20_000, help="students in the cohort")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        print(render_report(build_report(args.year, args.seed, args.n)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
