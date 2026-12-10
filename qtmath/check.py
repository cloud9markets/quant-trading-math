"""Is my backtest real? Backtest reality checker and tiny CLI.

Combines formulas from Levels 2, 8 and 10 (Sharpe ratio, t-stat, Deflated
Sharpe Ratio for multiple trials, max drawdown, 95% parametric VaR/ES and
half-Kelly sizing) into one check with a plain-English verdict.

Usage as a library:
    import qtmath as qm
    report = qm.check_backtest(daily_returns, n_trials=20, periods_per_year=252)
    print(report["verdict"])

Usage as a CLI:
    python -m qtmath.check examples/sample_returns.csv --n-trials 20
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Sequence, Union

import numpy as np
from scipy import stats

from .level02_statistics import sharpe_p_value, sharpe_t_stat
from .level08_portfolio_risk import (
    annualize_sharpe,
    kelly_continuous,
    max_drawdown,
    parametric_es,
    parametric_var,
    sharpe_ratio,
)
from .level10_research_ml import deflated_sharpe_ratio, expected_max_sharpe

ArrayLike = Union[Sequence[float], np.ndarray]

__all__ = ["check_backtest", "format_report", "load_returns_csv"]

_COMMON_RETURN_COLS = ("return", "returns", "ret", "daily_return", "r", "pnl_pct")


def check_backtest(
    returns: ArrayLike,
    n_trials: int = 1,
    periods_per_year: float = 252,
    rf: float = 0.0,
    sr_std: float | None = None,
) -> dict[str, object]:
    """Run a reality check on a series of per-period strategy returns.

    Args:
        returns: 1-D sequence of simple per-period returns (e.g. 0.01 = +1%).
        n_trials: number of strategies or parameter sets tried to find this one (>= 1).
        periods_per_year: periods per year used to annualize Sharpe (252 daily, 12 monthly).
        rf: per-period risk-free rate (default 0.0).
        sr_std: standard deviation of per-period Sharpe across trials. Defaults to
            ``1 / sqrt(n_obs - 1)``, the null dispersion of independent zero-skill trials.

    Returns:
        Dictionary containing Sharpe, t-stat, Deflated Sharpe Ratio, max drawdown,
        95% VaR, 95% ES, full/half Kelly sizing, and a plain verdict:
        ``"likely real"``, ``"maybe"``, or ``"likely luck"``.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 2:
        raise ValueError("returns must be a 1-D series with at least 2 observations")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns must be finite")
    if np.any(r <= -1.0):
        raise ValueError("simple returns must be > -1.0")
    if int(n_trials) != n_trials or n_trials < 1:
        raise ValueError("n_trials must be an integer >= 1")
    if periods_per_year <= 0 or not math.isfinite(periods_per_year):
        raise ValueError("periods_per_year must be positive and finite")
    if not math.isfinite(rf):
        raise ValueError("rf must be finite")

    n_obs = int(r.size)
    n_trials = int(n_trials)
    mean_r = float(np.mean(r))
    vol_r = float(np.std(r, ddof=1))
    if vol_r == 0.0:
        raise ValueError("returns have zero volatility")

    sr_period = sharpe_ratio(r, rf=rf)
    sr_annual = annualize_sharpe(sr_period, periods_per_year=periods_per_year)
    t_stat = float(sharpe_t_stat(sr_period, n_obs))
    p_val = float(sharpe_p_value(sr_period, n_obs, two_sided=True))

    skew = float(stats.skew(r, bias=False)) if n_obs >= 3 else 0.0
    kurt = float(stats.kurtosis(r, fisher=False, bias=False)) if n_obs >= 4 else 3.0

    if sr_std is None:
        sr_std_period = 1.0 / math.sqrt(n_obs - 1)
    else:
        sr_std_period = float(sr_std)
        if sr_std_period < 0 or not math.isfinite(sr_std_period):
            raise ValueError("sr_std must be finite and non-negative")

    sr0_period = expected_max_sharpe(n_trials, sr_std_period)
    sr0_annual = annualize_sharpe(sr0_period, periods_per_year=periods_per_year)
    dsr = deflated_sharpe_ratio(
        sr_period,
        n_trials=n_trials,
        sr_std=sr_std_period,
        n_obs=n_obs,
        skew=skew,
        kurtosis=kurt,
    )

    equity = np.concatenate(([1.0], np.cumprod(1.0 + r)))
    mdd = max_drawdown(equity)
    var_95 = parametric_var(vol_r, 1.0, confidence=0.95)
    es_95 = parametric_es(vol_r, 1.0, confidence=0.95)
    kelly_full = kelly_continuous(mean_r, rf, vol_r)
    half_kelly = max(0.0, 0.5 * kelly_full)

    if sr_annual > 0 and t_stat >= 2.0 and dsr >= 0.95:
        verdict = "likely real"
        reason = (
            f"Passes t >= 2.0 ({t_stat:.2f}) and stays above the {n_trials}-trial "
            f"luck hurdle (DSR {dsr:.1%}). Still verify costs and out-of-sample."
        )
    elif sr_annual > 0 and t_stat >= 1.5 and dsr >= 0.70:
        verdict = "maybe"
        reason = (
            f"Borderline evidence (t = {t_stat:.2f}, DSR = {dsr:.1%} across "
            f"{n_trials} trial(s)). Collect more out-of-sample data before sizing up."
        )
    else:
        verdict = "likely luck"
        reason = (
            f"Does not clear the {n_trials}-trial luck bar "
            f"(SR {sr_annual:.2f} vs luck hurdle {sr0_annual:.2f}, t = {t_stat:.2f}, DSR = {dsr:.1%})."
        )

    return {
        "n_obs": n_obs,
        "periods_per_year": float(periods_per_year),
        "n_trials": n_trials,
        "mean_return": mean_r,
        "volatility": vol_r,
        "sharpe_period": sr_period,
        "sharpe": sr_annual,
        "t_stat": t_stat,
        "p_value": p_val,
        "expected_max_sharpe": sr0_annual,
        "deflated_sharpe": dsr,
        "max_drawdown": mdd,
        "var_95": var_95,
        "es_95": es_95,
        "kelly_full": kelly_full,
        "half_kelly": half_kelly,
        "skewness": skew,
        "kurtosis": kurt,
        "verdict": verdict,
        "reason": reason,
    }


def load_returns_csv(path: str | Path, column: str | None = None) -> np.ndarray:
    """Load a 1-D array of returns from a CSV file.

    Supports headerless single-column CSVs and multi-column CSVs with headers
    (e.g. ``date,return``).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV file not found: {p}")

    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.reader(f) if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("CSV file is empty")

    # Detect whether row 0 is a header or numeric data
    first_row = [c.strip() for c in rows[0]]
    has_header = False
    for cell in first_row:
        try:
            float(cell)
        except ValueError:
            has_header = True
            break

    if has_header:
        headers = first_row
        data_rows = rows[1:]
        if column is not None:
            if column not in headers:
                raise ValueError(f"column {column!r} not found in headers {headers}")
            col_idx = headers.index(column)
        else:
            lower = [h.lower() for h in headers]
            col_idx = None
            for cand in _COMMON_RETURN_COLS:
                if cand in lower:
                    col_idx = lower.index(cand)
                    break
            if col_idx is None:
                if len(headers) == 1:
                    col_idx = 0
                else:
                    # Fallback: last column that parses as float in row 0
                    for idx in range(len(headers) - 1, -1, -1):
                        try:
                            float(data_rows[0][idx].strip())
                            col_idx = idx
                            break
                        except (ValueError, IndexError):
                            continue
            if col_idx is None:
                raise ValueError(f"could not infer a numeric return column from {headers}")
    else:
        data_rows = rows
        if column is not None:
            raise ValueError("cannot specify --column for a headerless CSV")
        col_idx = 0 if len(first_row) == 1 else len(first_row) - 1

    values: list[float] = []
    for line_no, row in enumerate(data_rows, start=2 if has_header else 1):
        if col_idx >= len(row):
            raise ValueError(f"row {line_no} is missing column index {col_idx}")
        raw = row[col_idx].strip()
        if not raw:
            continue
        try:
            values.append(float(raw))
        except ValueError as exc:
            raise ValueError(f"non-numeric return {raw!r} on row {line_no}") from exc

    if len(values) < 2:
        raise ValueError("CSV must contain at least 2 numeric return rows")
    return np.asarray(values, dtype=float)


def format_report(report: dict[str, object]) -> str:
    """Format a :func:`check_backtest` dictionary as a clean terminal summary."""
    lines = [
        "=== Backtest Reality Check (qtmath) ===",
        f"Observations         : {report['n_obs']} periods ({report['periods_per_year']:g}/yr)",
        f"Trials tested        : {report['n_trials']}",
        f"Annualized Sharpe    : {report['sharpe']:.2f}  (per-period: {report['sharpe_period']:.4f})",
        f"Sharpe t-stat        : {report['t_stat']:.2f}  (two-sided p = {report['p_value']:.4f})",
        f"Luck hurdle (SR0)    : {report['expected_max_sharpe']:.2f}  (for {report['n_trials']} trial(s))",
        f"Deflated Sharpe (DSR): {report['deflated_sharpe']:.1%}",
        f"Max Drawdown         : {report['max_drawdown']:.2%}",
        f"95% 1-period VaR     : {report['var_95']:.2%}",
        f"95% 1-period ES      : {report['es_95']:.2%}",
        f"Half-Kelly sizing    : {report['half_kelly']:.2f}x  (full Kelly: {report['kelly_full']:.2f}x)",
        f"Verdict              : {str(report['verdict']).upper()}",
        f"Note                 : {report['reason']}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qtmath.check",
        description="Is my backtest real? Reality-check a CSV of strategy returns.",
    )
    parser.add_argument("csv_path", help="Path to a CSV file containing per-period returns")
    parser.add_argument("--n-trials", type=int, default=1, help="Number of strategies/variants tried (default: 1)")
    parser.add_argument(
        "--periods-per-year",
        type=float,
        default=252.0,
        help="Periods per year for annualization (default: 252)",
    )
    parser.add_argument("--rf", type=float, default=0.0, help="Per-period risk-free rate (default: 0.0)")
    parser.add_argument("--column", default=None, help="CSV column name containing returns")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted text")
    args = parser.parse_args(argv)

    returns = load_returns_csv(args.csv_path, column=args.column)
    report = check_backtest(
        returns,
        n_trials=args.n_trials,
        periods_per_year=args.periods_per_year,
        rf=args.rf,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
