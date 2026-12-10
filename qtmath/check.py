"""CLI entry point for `python -m qtmath.check returns.csv`."""
from __future__ import annotations

from ._check import check_backtest, format_report, load_returns_csv, main

__all__ = ["check_backtest", "format_report", "load_returns_csv", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
