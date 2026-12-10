"""Generate one illustrative PNG chart per level in levels/<folder>/chart.png.

Every number plotted is computed directly from qtmath (no invented numbers).
Usage:
    python scripts/make_charts.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

import qtmath as qm

REPO = Path(__file__).resolve().parents[1]
LEVELS = REPO / "levels"

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "-",
    }
)


def _save(fig: plt.Figure, folder: str) -> Path:
    out = LEVELS / folder / "chart.png"
    fig.tight_layout(pad=1.6)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def make_level01() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    priors = np.linspace(0.001, 0.50, 200)
    posts = [qm.bayes_posterior(p, 0.99, 0.01) * 100 for p in priors]
    axes[0].plot(priors * 100, posts, color="#2563eb", lw=2.5)
    axes[0].scatter([1.0], [qm.bayes_posterior(0.01, 0.99, 0.01) * 100], color="#dc2626", zorder=5, s=55)
    axes[0].annotate(
        "1% prior -> 50% posterior",
        xy=(1.0, 50.0),
        xytext=(12, 34),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
    )
    axes[0].set_title("Bayes' Rule (99% Accurate Signal)")
    axes[0].set_xlabel("Base rate / prior (%)")
    axes[0].set_ylabel("Posterior P(A | positive) (%)")
    axes[0].grid(True, alpha=0.6)

    ks = np.arange(0, 12)
    axes[1].bar(ks, qm.poisson_pmf(ks, 3.0), color="#0f766e", alpha=0.88)
    axes[1].set_title("Poisson Order Arrivals (lambda = 3 / sec)")
    axes[1].set_xlabel("Orders arriving in 1 second (k)")
    axes[1].set_ylabel("Probability P(K = k)")
    axes[1].grid(axis="y", alpha=0.6)
    return _save(fig, "01-probability")


def make_level02() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ns = np.arange(1, 101)
    p05 = qm.prob_at_least_one_false_win(ns, alpha=0.05) * 100
    p01 = qm.prob_at_least_one_false_win(ns, alpha=0.01) * 100
    axes[0].plot(ns, p05, color="#dc2626", lw=2.5, label="alpha = 5%")
    axes[0].plot(ns, p01, color="#2563eb", lw=2.5, label="alpha = 1%")
    p20 = qm.prob_at_least_one_false_win(20, 0.05) * 100
    axes[0].scatter([20], [p20], color="#dc2626", zorder=5, s=55)
    axes[0].annotate(
        f"20 tests -> {p20:.1f}% fake winner",
        xy=(20, p20),
        xytext=(36, 60),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
    )
    axes[0].set_title("Multiple-Testing False-Win Curve")
    axes[0].set_xlabel("Number of backtests tried (N)")
    axes[0].set_ylabel("P(>=1 false win) (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.6)

    srs = np.linspace(0.4, 2.5, 100)
    yrs = [qm.statistics.periods_for_t_stat(sr, 2.0) for sr in srs]
    axes[1].plot(srs, yrs, color="#0f766e", lw=2.5)
    axes[1].scatter([1.0], [4.0], color="#dc2626", zorder=5, s=55)
    axes[1].annotate(
        "SR = 1.0 needs 4 yrs for t = 2",
        xy=(1.0, 4.0),
        xytext=(1.15, 12.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
    )
    axes[1].set_title("Years Needed for Significance (t = 2)")
    axes[1].set_xlabel("Annualized Sharpe Ratio")
    axes[1].set_ylabel("Years of data required")
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "02-statistics")


def make_level03() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    rhos = np.linspace(-1.0, 1.0, 200)
    vols = [qm.linear_algebra.two_asset_volatility(0.5, 0.20, 0.20, r) * 100 for r in rhos]
    v05 = qm.linear_algebra.two_asset_volatility(0.5, 0.20, 0.20, 0.5) * 100
    axes[0].plot(rhos, vols, color="#2563eb", lw=2.5)
    axes[0].axhline(20.0, color="#94a3b8", ls="--", label="Single asset (20%)")
    axes[0].scatter([0.5], [v05], color="#dc2626", zorder=5, s=55)
    axes[0].annotate(
        f"rho=0.5 -> {v05:.1f}%",
        xy=(0.5, v05),
        xytext=(-0.25, 11.5),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
    )
    axes[0].set_title("50/50 Portfolio Vol vs Correlation")
    axes[0].set_xlabel("Pairwise correlation (rho)")
    axes[0].set_ylabel("Portfolio volatility (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.6)

    rng = np.random.default_rng(3)
    ts = [25, 30, 40, 60, 100, 200]
    k_raw, k_lw = [], []
    for T in ts:
        R = rng.normal(0, 0.02, (T, 20))
        S = qm.linear_algebra.covariance_matrix(R, ddof=0)
        S_lw, _ = qm.linear_algebra.ledoit_wolf_covariance(R)
        k_raw.append(qm.linear_algebra.condition_number(S))
        k_lw.append(qm.linear_algebra.condition_number(S_lw))
    axes[1].plot(ts, k_raw, "o-", color="#dc2626", lw=2.2, label="Sample covariance S")
    axes[1].plot(ts, k_lw, "s-", color="#0f766e", lw=2.2, label="Ledoit-Wolf shrunk")
    axes[1].set_yscale("log")
    axes[1].set_title("Ledoit-Wolf Shrinkage Condition Number (N=20)")
    axes[1].set_xlabel("Sample observations (T)")
    axes[1].set_ylabel("Condition number kappa (log)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "03-linear-algebra")


def make_level04() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    sigmas = np.linspace(0.0, 0.60, 200)
    growth = qm.volatility_drag_growth(0.10, sigmas) * 100
    axes[0].plot(sigmas * 100, growth, color="#2563eb", lw=2.5, label="Compounded growth (mu - sigma^2/2)")
    axes[0].axhline(10.0, color="#94a3b8", ls="--", label="Arithmetic mean (10%)")
    axes[0].axhline(0.0, color="#dc2626", ls=":", lw=1.2)
    axes[0].scatter([20.0], [8.0], color="#dc2626", zorder=5, s=55)
    axes[0].annotate(
        "20% vol -> 8.0% growth",
        xy=(20, 8),
        xytext=(30, 5.8),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
    )
    axes[0].set_title("Volatility Drag Curve (Jensen's Inequality)")
    axes[0].set_xlabel("Annual volatility sigma (%)")
    axes[0].set_ylabel("Compounded growth (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.6)

    steps = np.arange(0, 16)
    t_ok = [5.0 * (1 - 0.3 * 2.0) ** s for s in steps]
    t_bad = [5.0 * (1 - 1.08 * 2.0) ** s for s in steps]
    axes[1].plot(steps, t_ok, "o-", color="#0f766e", lw=2.0, label="lr = 0.30 (converges)")
    axes[1].plot(steps, t_bad, "s--", color="#dc2626", lw=2.0, label="lr = 1.08 (diverges)")
    axes[1].set_title("Gradient Descent Stability (max lr = 1.0)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("theta")
    axes[1].legend()
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "04-calculus-optimization")


def make_level05() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    days = np.arange(0, 61)
    hl = qm.half_life(-0.05)
    axes[0].plot(days, np.exp(-0.05 * days) * 100, color="#2563eb", lw=2.5)
    axes[0].axvline(hl, color="#dc2626", ls="--", lw=1.8, label=f"Half-life = {hl:.1f} days")
    axes[0].axhline(50.0, color="#94a3b8", ls=":")
    axes[0].set_title("Spread Half-Life Decay (lambda = -0.05)")
    axes[0].set_xlabel("Trading days")
    axes[0].set_ylabel("Remaining spread (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.6)

    omega, alpha, beta = 1e-5, 0.08, 0.90
    v_lr = qm.time_series.garch_long_run_variance(omega, alpha, beta)
    h = np.arange(1, 91)
    fc_hi = qm.annualize_vol(np.sqrt(qm.garch_forecast(omega, alpha, beta, 4 * v_lr, 90))) * 100
    fc_lo = qm.annualize_vol(np.sqrt(qm.garch_forecast(omega, alpha, beta, 0.4 * v_lr, 90))) * 100
    v_lr_ann = qm.annualize_vol(np.sqrt(v_lr)) * 100
    axes[1].plot(h, fc_hi, color="#dc2626", lw=2.5, label="After vol shock")
    axes[1].plot(h, fc_lo, color="#0f766e", lw=2.5, label="From calm regime")
    axes[1].axhline(v_lr_ann, color="#64748b", ls="--", label=f"Long-run vol ({v_lr_ann:.1f}%)")
    axes[1].set_title("GARCH(1,1) Volatility Mean Reversion")
    axes[1].set_xlabel("Forecast horizon (days)")
    axes[1].set_ylabel("Annualized volatility (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "05-time-series")


def make_level06() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    paths = qm.simulate_gbm(100, 0.10, 0.25, 1.0, 252, n_paths=30, seed=42)
    t_grid = np.linspace(0, 1, 253)
    for p in paths:
        axes[0].plot(t_grid, p, alpha=0.35, lw=1.0, color="#2563eb")
    axes[0].plot(
        t_grid,
        [qm.stochastic.gbm_expected_price(100, 0.10, t) for t in t_grid],
        color="#dc2626",
        lw=2.5,
        label="Analytical E[S_t]",
    )
    axes[0].set_title("30 GBM Paths (mu=10%, sigma=25%)")
    axes[0].set_xlabel("Time (years)")
    axes[0].set_ylabel("Price ($)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.6)

    starts = np.arange(0, 101)
    for p_win, col, lbl in [
        (0.48, "#dc2626", "p = 0.48 (house edge)"),
        (0.50, "#64748b", "p = 0.50 (fair coin)"),
        (0.52, "#0f766e", "p = 0.52 (slight edge)"),
    ]:
        probs = [qm.stochastic.gamblers_ruin_unfair(int(s), 100, p_win) * 100 for s in starts]
        axes[1].plot(starts, probs, lw=2.5, color=col, label=lbl)
    axes[1].set_title("Gambler's Ruin: P(Reach $100 Before $0)")
    axes[1].set_xlabel("Starting capital ($)")
    axes[1].set_ylabel("Win probability (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "06-stochastic-calculus")


def make_level07() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    spots = np.linspace(60, 140, 200)
    axes[0].plot(spots, qm.black_scholes_call(spots, 100, 0.05, 0.20, 1.0), color="#2563eb", lw=2.5, label="Call (T=1y)")
    axes[0].plot(spots, qm.black_scholes_put(spots, 100, 0.05, 0.20, 1.0), color="#dc2626", lw=2.5, label="Put (T=1y)")
    axes[0].plot(spots, np.maximum(spots - 100, 0), color="#94a3b8", ls="--", label="Call expiry payoff")
    axes[0].set_title("Black-Scholes Prices (K=100, r=5%, sigma=20%)")
    axes[0].set_xlabel("Spot price S ($)")
    axes[0].set_ylabel("Option value ($)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.6)

    for T_val, col, lbl in [(1.0, "#64748b", "1 year"), (0.25, "#2563eb", "3 months"), (1 / 52, "#dc2626", "1 week")]:
        axes[1].plot(spots, qm.gamma(spots, 100, 0.05, 0.20, T_val), lw=2.3, color=col, label=lbl)
    axes[1].set_title("ATM Gamma Spike Near Expiry")
    axes[1].set_xlabel("Spot price S ($)")
    axes[1].set_ylabel("Gamma")
    axes[1].legend()
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "07-derivatives")


def make_level08() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    p, b = 0.55, 1.0
    f_star = qm.kelly_fraction(p, b)
    fs = np.linspace(0.0, 0.25, 250)
    g = p * np.log(1 + fs * b) + (1 - p) * np.log(1 - fs)
    axes[0].plot(fs * 100, g * 100, color="#2563eb", lw=2.5)
    axes[0].axvline(f_star * 100, color="#dc2626", ls="--", lw=1.8, label=f"Full Kelly ({f_star:.0%})")
    axes[0].axvline(f_star * 50, color="#0f766e", ls="--", lw=1.8, label=f"Half Kelly ({f_star/2:.0%})")
    axes[0].axhline(0, color="#94a3b8", ls=":")
    axes[0].set_title("Kelly Growth Curve (p = 55%, Even Odds)")
    axes[0].set_xlabel("Bet fraction f (% of bankroll)")
    axes[0].set_ylabel("Expected log growth per bet (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.6)

    xs = np.linspace(-0.07, 0.07, 400)
    pdf = norm.pdf(xs, 0, 0.02)
    var_pct = qm.parametric_var(0.02, 1.0, 0.95)
    es_pct = qm.parametric_es(0.02, 1.0, 0.95)
    axes[1].plot(xs * 100, pdf, color="#1e293b", lw=2)
    mask = xs <= -var_pct
    axes[1].fill_between(xs[mask] * 100, pdf[mask], color="#dc2626", alpha=0.35, label="Worst 5% tail")
    axes[1].axvline(-var_pct * 100, color="#dc2626", ls="--", lw=2, label=f"95% VaR (-{var_pct:.2%})")
    axes[1].axvline(-es_pct * 100, color="#7f1d1d", ls="-", lw=2, label=f"95% ES (-{es_pct:.2%})")
    axes[1].set_title("95% VaR vs Expected Shortfall (2% Vol)")
    axes[1].set_xlabel("Daily return (%)")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "08-portfolio-risk")


def make_level09() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    pct_adv = np.linspace(0.0, 10.0, 200)
    imp_bps = qm.sqrt_impact(0.02, pct_adv, 100.0, y=1.0) * 1e4
    axes[0].plot(pct_adv, imp_bps, color="#2563eb", lw=2.5)
    imp_1 = float(qm.sqrt_impact(0.02, 1, 100)) * 1e4
    axes[0].scatter([1.0], [imp_1], color="#dc2626", zorder=5, s=55)
    axes[0].annotate(
        f"1% ADV -> {imp_1:.0f} bps",
        xy=(1.0, imp_1),
        xytext=(2.6, 13.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
    )
    axes[0].set_title("Square-Root Market Impact (sigma = 2%/day)")
    axes[0].set_xlabel("Order size (% of Daily Volume)")
    axes[0].set_ylabel("Estimated price impact (bps)")
    axes[0].grid(True, alpha=0.6)

    invs = np.linspace(-10, 10, 100)
    bids, asks = qm.microstructure.as_quotes(100.0, invs, gamma=0.1, sigma=2.0, time_left=1.0, k=1.5)
    res = qm.microstructure.reservation_price(100.0, invs, gamma=0.1, sigma=2.0, time_left=1.0)
    axes[1].plot(invs, asks, color="#dc2626", lw=2.2, label="Ask quote")
    axes[1].plot(invs, res, color="#64748b", ls="--", lw=1.8, label="Reservation price")
    axes[1].plot(invs, bids, color="#0f766e", lw=2.2, label="Bid quote")
    axes[1].axhline(100.0, color="#94a3b8", ls=":", label="Market mid ($100)")
    axes[1].set_title("Avellaneda-Stoikov Quotes vs Inventory")
    axes[1].set_xlabel("Inventory q (+ long, - short)")
    axes[1].set_ylabel("Quoted price ($)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "09-microstructure-and-execution")


def make_level10() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    trials = np.arange(1, 201)
    sr0 = [qm.research.expected_max_sharpe(int(n), 0.5) for n in trials]
    sr50 = qm.research.expected_max_sharpe(50, 0.5)
    axes[0].plot(trials, sr0, color="#dc2626", lw=2.5)
    axes[0].scatter([50], [sr50], color="#1e293b", zorder=5, s=55)
    axes[0].annotate(
        f"N=50 -> hurdle SR0 = {sr50:.2f}",
        xy=(50, sr50),
        xytext=(75, 0.82),
        arrowprops=dict(arrowstyle="->", color="#1e293b", lw=1.4),
        fontsize=9,
        fontweight="bold",
    )
    axes[0].set_title("Deflated Sharpe Hurdle SR0 (sigma(SR) = 0.5)")
    axes[0].set_xlabel("Number of backtest trials (N)")
    axes[0].set_ylabel("Expected best lucky Sharpe (SR0)")
    axes[0].grid(True, alpha=0.6)

    rng = np.random.default_rng(10)
    sim = np.concatenate(
        [rng.normal(0.0005, 0.008, 120), rng.normal(-0.002, 0.032, 80), rng.normal(0.0005, 0.008, 100)]
    )
    P_t = [[0.97, 0.03], [0.04, 0.96]]
    filt = qm.research.hmm_filter(sim, P_t, means=[0.0005, -0.002], stds=[0.008, 0.032])
    axes[1].plot(filt[:, 1] * 100, color="#2563eb", lw=2.0, label="Filtered P(storm | r_1..r_t)")
    axes[1].axvspan(120, 200, color="#dc2626", alpha=0.15, label="True storm window")
    axes[1].set_title("Online HMM Regime Filter (No Look-Ahead)")
    axes[1].set_xlabel("Trading day")
    axes[1].set_ylabel("P(high-vol regime) (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.6)
    return _save(fig, "10-research-ml")


def main() -> None:
    makers = [
        make_level01,
        make_level02,
        make_level03,
        make_level04,
        make_level05,
        make_level06,
        make_level07,
        make_level08,
        make_level09,
        make_level10,
    ]
    for fn in makers:
        p = fn()
        print(f"Wrote {p.relative_to(REPO)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
