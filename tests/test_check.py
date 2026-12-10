"""Tests for qtmath.check (qm.check_backtest and python -m qtmath.check CLI)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import qtmath as qm
from qtmath.check import format_report, load_returns_csv, main

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "examples" / "sample_returns.csv"


def test_check_backtest_sample_csv_verdicts():
    returns = load_returns_csv(SAMPLE_CSV)
    assert returns.size == 504

    r1 = qm.check_backtest(returns, n_trials=1, periods_per_year=252)
    r10 = qm.check_backtest(returns, n_trials=10, periods_per_year=252)
    r50 = qm.check_backtest(returns, n_trials=50, periods_per_year=252)

    assert r1["verdict"] == "likely real"
    assert r10["verdict"] == "maybe"
    assert r50["verdict"] == "likely luck"

    # Deflated Sharpe strictly decreases as n_trials rises
    assert r1["deflated_sharpe"] > r10["deflated_sharpe"] > r50["deflated_sharpe"]
    assert r1["expected_max_sharpe"] == 0.0
    assert r50["expected_max_sharpe"] > r10["expected_max_sharpe"] > 0.0

    # Consistency with underlying qtmath functions
    sr_p = qm.risk.sharpe_ratio(returns)
    assert math.isclose(r1["sharpe_period"], sr_p, rel_tol=1e-12)
    assert math.isclose(r1["sharpe"], qm.risk.annualize_sharpe(sr_p, 252), rel_tol=1e-12)
    assert math.isclose(r1["t_stat"], qm.statistics.sharpe_t_stat(sr_p, len(returns)), rel_tol=1e-12)
    vol = float(np.std(returns, ddof=1))
    assert math.isclose(r1["var_95"], qm.risk.parametric_var(vol, 1.0, 0.95), rel_tol=1e-12)
    assert math.isclose(r1["es_95"], qm.risk.parametric_es(vol, 1.0, 0.95), rel_tol=1e-12)
    assert r1["es_95"] > r1["var_95"] > 0.0
    assert 0.0 < r1["max_drawdown"] < 1.0
    assert math.isclose(r1["half_kelly"], 0.5 * r1["kelly_full"], rel_tol=1e-12)


def test_check_backtest_negative_edge_gives_zero_half_kelly_and_likely_luck():
    rng = np.random.default_rng(99)
    bad = rng.normal(-0.002, 0.01, 250)
    rep = qm.check_backtest(bad, n_trials=1, periods_per_year=252)
    assert rep["sharpe"] < 0
    assert rep["kelly_full"] < 0
    assert rep["half_kelly"] == 0.0
    assert rep["verdict"] == "likely luck"


def test_check_backtest_validation_errors():
    with pytest.raises(ValueError):
        qm.check_backtest([])
    with pytest.raises(ValueError):
        qm.check_backtest([0.01])
    with pytest.raises(ValueError):
        qm.check_backtest([0.01, 0.01, 0.01])  # zero volatility
    with pytest.raises(ValueError):
        qm.check_backtest([0.01, float("nan"), 0.02])
    with pytest.raises(ValueError):
        qm.check_backtest([0.01, -1.0, 0.02])
    with pytest.raises(ValueError):
        qm.check_backtest([0.01, -0.02, 0.03], n_trials=0)
    with pytest.raises(ValueError):
        qm.check_backtest([0.01, -0.02, 0.03], periods_per_year=0)


def test_load_returns_csv_variants(tmp_path: Path):
    # Headerless single column
    f1 = tmp_path / "plain.csv"
    f1.write_text("0.01\n-0.005\n0.02\n", encoding="utf-8")
    arr1 = load_returns_csv(f1)
    assert np.allclose(arr1, [0.01, -0.005, 0.02])

    # Custom column name
    f2 = tmp_path / "custom.csv"
    f2.write_text("day,strat_ret,bench\n1,0.02,0.01\n2,-0.01,0.00\n3,0.03,0.01\n", encoding="utf-8")
    arr2 = load_returns_csv(f2, column="strat_ret")
    assert np.allclose(arr2, [0.02, -0.01, 0.03])

    with pytest.raises(ValueError):
        load_returns_csv(f2, column="missing_col")


def test_cli_text_and_json_output(capsys):
    rc = main([str(SAMPLE_CSV), "--n-trials", "50"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "LIKELY LUCK" in out
    assert "Deflated Sharpe (DSR)" in out
    assert "Half-Kelly sizing" in out

    rc_json = main([str(SAMPLE_CSV), "--n-trials", "1", "--json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["verdict"] == "likely real"
    assert parsed["n_obs"] == 504


def test_cli_module_invocation():
    proc = subprocess.run(
        [sys.executable, "-m", "qtmath.check", str(SAMPLE_CSV), "--n-trials", "10"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Verdict" in proc.stdout
    assert "MAYBE" in proc.stdout
    assert len(format_report(qm.check_backtest(load_returns_csv(SAMPLE_CSV)))) > 100
