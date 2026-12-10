"""Cross-checks for all 50 formulas against independent references plus edge-case tests."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

import qtmath as qm


# ====================================================================
# Cross-checks: 50 formulas (1.1 .. 10.5) vs independent implementations
# ====================================================================


def test_level01_crosschecks():
    # 1.1 Bayes' rule vs manual joint/marginal table
    p_a, tp, fp = 0.08, 0.85, 0.12
    p_b = tp * p_a + fp * (1 - p_a)
    assert math.isclose(qm.probability.bayes_rule(tp, p_a, p_b), (tp * p_a) / p_b, rel_tol=1e-12)
    assert math.isclose(qm.probability.bayes_posterior(p_a, tp, fp), (tp * p_a) / p_b, rel_tol=1e-12)

    # 1.2 Linearity of expectation vs Monte Carlo of correlated normals
    rng = np.random.default_rng(1)
    cov = np.array([[1.0, 0.8], [0.8, 4.0]])
    samples = rng.multivariate_normal([2.5, -1.0], cov, size=50_000)
    assert abs(samples.sum(axis=1).mean() - qm.probability.expected_sum([2.5, -1.0])) < 0.05
    assert math.isclose(qm.probability.expected_portfolio_pnl([3.0, -2.0], [10.0, 5.0]), 20.0)
    assert math.isclose(qm.probability.expected_fixed_points(20), 1.0)

    # 1.3 Variance vs numpy & weighted formula
    vals = np.array([2.0, 5.0, 9.0, 14.0])
    assert math.isclose(qm.probability.variance(vals), float(np.var(vals, ddof=0)), rel_tol=1e-12)
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    mu = float(np.sum(probs * vals))
    expected_var = float(np.sum(probs * (vals - mu) ** 2))
    assert math.isclose(qm.probability.variance(vals, probs), expected_var, rel_tol=1e-12)
    assert math.isclose(qm.probability.variance_of_sum(0.09, 0.16, 0.06), 0.09 + 0.16 + 2 * 0.06)

    # 1.4 Total expectation & geometric waiting time vs scipy.stats.geom
    assert math.isclose(qm.probability.total_expectation([0.6, 0.4], [12.0, -8.0]), 4.0)
    assert math.isclose(qm.probability.expected_trials_until_success(0.25), stats.geom.mean(0.25))

    # 1.5 Key distributions vs scipy.stats
    for k in (1, 3, 7):
        assert math.isclose(qm.probability.geometric_pmf(k, 0.3), stats.geom.pmf(k, 0.3), rel_tol=1e-12)
    for k in (0, 2, 5):
        assert math.isclose(qm.probability.poisson_pmf(k, 2.7), stats.poisson.pmf(k, 2.7), rel_tol=1e-12)
        assert math.isclose(qm.probability.poisson_cdf(k, 2.7), stats.poisson.cdf(k, 2.7), rel_tol=1e-12)
    for k in (1.0, 2.0, 3.0):
        assert math.isclose(qm.probability.normal_coverage(k), 2 * stats.norm.cdf(k) - 1, rel_tol=1e-12)
    harmonic_10 = sum(1.0 / i for i in range(1, 11))
    assert math.isclose(qm.probability.coupon_collector_expectation(10), 10 * harmonic_10, rel_tol=1e-12)


def test_level02_crosschecks():
    rng = np.random.default_rng(2)
    x = rng.normal(0.01, 0.03, 150)
    y = 0.002 + 1.35 * x + rng.normal(0, 0.015, 150)

    # 2.1 Standard error vs scipy.stats.sem
    assert math.isclose(qm.statistics.sample_standard_error(x), float(stats.sem(x)), rel_tol=1e-12)
    assert math.isclose(qm.statistics.standard_error(0.04, 64), 0.005, rel_tol=1e-12)
    assert math.isclose(qm.statistics.required_sample_size(0.04, 0.005), 64.0, rel_tol=1e-12)

    # 2.2 t-stat of a Sharpe & p-value vs scipy.stats.norm
    t = qm.statistics.sharpe_t_stat(0.25, 49)
    assert math.isclose(t, 0.25 * 7.0, rel_tol=1e-12)
    assert math.isclose(qm.statistics.sharpe_p_value(0.25, 49, two_sided=True), 2 * stats.norm.sf(abs(t)), rel_tol=1e-12)
    assert math.isclose(qm.statistics.periods_for_t_stat(0.5, 2.0), 16.0, rel_tol=1e-12)

    # 2.3 & 2.4 OLS, correlation, R^2 vs scipy.stats.linregress
    reg = stats.linregress(x, y)
    a, b, r2 = qm.statistics.ols_fit(x, y)
    assert math.isclose(a, reg.intercept, rel_tol=1e-11)
    assert math.isclose(b, reg.slope, rel_tol=1e-11)
    assert math.isclose(r2, reg.rvalue**2, rel_tol=1e-11)
    assert math.isclose(qm.statistics.correlation(x, y), reg.rvalue, rel_tol=1e-11)
    beta_vec = qm.statistics.ols_beta(x, y, add_intercept=True)
    assert np.allclose(beta_vec, [reg.intercept, reg.slope], rtol=1e-11)

    # 2.5 Multiple testing vs binomial survival at k=0
    assert math.isclose(
        qm.statistics.prob_at_least_one_false_win(25, 0.05),
        1.0 - stats.binom.pmf(0, 25, 0.05),
        rel_tol=1e-12,
    )
    assert math.isclose(qm.statistics.bonferroni_alpha(0.05, 25), 0.002, rel_tol=1e-12)
    n_req = qm.statistics.tests_for_false_win_prob(0.5, 0.05)
    assert math.isclose(qm.statistics.prob_at_least_one_false_win(n_req, 0.05), 0.5, rel_tol=1e-12)


def test_level03_crosschecks():
    rng = np.random.default_rng(3)
    R = rng.normal(0, 0.02, (120, 4))

    # 3.1 Covariance matrix vs numpy.cov
    S = qm.linear_algebra.covariance_matrix(R)
    assert np.allclose(S, np.cov(R, rowvar=False, ddof=1), rtol=1e-12)
    assert qm.linear_algebra.is_positive_semidefinite(S)

    # 3.2 Portfolio variance/vol vs direct matrix product
    w = np.array([0.4, 0.3, 0.2, 0.1])
    assert math.isclose(qm.linear_algebra.portfolio_variance(w, S), float(w @ S @ w), rel_tol=1e-12)
    assert math.isclose(qm.linear_algebra.portfolio_volatility(w, S), math.sqrt(float(w @ S @ w)), rel_tol=1e-12)
    cov2 = qm.linear_algebra.covariance_from_vols_corr([0.2, 0.3], [[1.0, 0.4], [0.4, 1.0]])
    assert math.isclose(
        qm.linear_algebra.two_asset_volatility(0.6, 0.2, 0.3, 0.4),
        qm.linear_algebra.portfolio_volatility([0.6, 0.4], cov2),
        rel_tol=1e-12,
    )

    # 3.3 Eigenvalues & PCA reconstruction
    lam, Q = qm.linear_algebra.eigen_decomposition(S)
    assert np.allclose(Q @ np.diag(lam) @ Q.T, S, atol=1e-12)
    shares = qm.linear_algebra.pca_explained_variance(S)
    assert math.isclose(float(shares.sum()), 1.0, rel_tol=1e-12)

    # 3.4 Condition number & min-variance weights vs KKT system
    assert math.isclose(qm.linear_algebra.condition_number(S), float(np.linalg.cond(S)), rel_tol=1e-10)
    w_mv = qm.linear_algebra.min_variance_weights(S)
    w_kkt, _ = qm.optimization.equality_constrained_quadratic(S, np.zeros(4), np.ones((1, 4)), [1.0])
    assert np.allclose(w_mv, w_kkt, rtol=1e-10)

    # 3.5 Ledoit-Wolf shrinkage vs direct Lemma 3.4 sum
    X = R - R.mean(axis=0)
    T, N = X.shape
    S0 = X.T @ X / T
    F = (np.trace(S0) / N) * np.eye(N)
    d2 = np.sum((S0 - F) ** 2) / N
    b2 = sum(np.sum((np.outer(X[t], X[t]) - S0) ** 2) for t in range(T)) / (N * T * T)
    delta_ref = min(b2, d2) / d2
    S_lw, delta_qm = qm.linear_algebra.ledoit_wolf_covariance(R)
    assert math.isclose(delta_qm, delta_ref, rel_tol=1e-12)
    assert np.allclose(S_lw, delta_ref * F + (1 - delta_ref) * S0, rtol=1e-12)


def test_level04_crosschecks():
    # 4.1 Taylor expansion of sqrt(101) vs exact
    assert abs(qm.optimization.sqrt_taylor(101, 10) - math.sqrt(101)) < 1e-5
    assert math.isclose(qm.optimization.option_pnl_taylor(0.6, 0.02, -0.05, 3.0, 1.0), 0.6 * 3 + 0.5 * 0.02 * 9 - 0.05)

    # 4.2 Gradient descent converges to closed-form minimum
    theta = qm.optimization.gradient_descent(lambda x: np.array([4.0 * (x[0] - 3.0)]), [0.0], lr=0.2, n_steps=100)
    assert abs(theta[0] - 3.0) < 1e-10
    assert math.isclose(qm.optimization.max_stable_learning_rate(4.0), 0.5)
    assert qm.optimization.gd_converges(0.49, 4.0) and not qm.optimization.gd_converges(0.51, 4.0)

    # 4.3 Lagrange multipliers & 4.4 Mean-variance weights cross-check
    x, y, prod = qm.optimization.lagrange_max_product(12.0)
    assert (x, y, prod) == (6.0, 6.0, 36.0)
    mu = np.array([0.08, 0.14, 0.10])
    cov = np.array([[0.04, 0.01, 0.005], [0.01, 0.09, 0.02], [0.005, 0.02, 0.06]])
    w_mvb = qm.optimization.mean_variance_weights_budget(mu, cov, gamma=3.0)
    w_kkt, _ = qm.optimization.equality_constrained_quadratic(3.0 * cov, mu, np.ones((1, 3)), [1.0])
    assert np.allclose(w_mvb, w_kkt, rtol=1e-11)
    assert math.isclose(float(w_mvb.sum()), 1.0, rel_tol=1e-12)

    # 4.5 Convexity / Jensen & volatility drag
    assert math.isclose(qm.optimization.volatility_drag_growth(0.10, 0.20), 0.08, rel_tol=1e-12)
    assert qm.optimization.jensen_gap(np.exp, [-1.0, 0.0, 1.0]) > 0
    assert math.isclose(qm.optimization.round_trip_return(0.5, -0.5), -0.25, rel_tol=1e-12)


def test_level05_crosschecks():
    rng = np.random.default_rng(5)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, 250)))

    # 5.1 Log returns telescope to ln(P_T / P_0)
    lr = qm.time_series.log_returns(prices)
    assert math.isclose(float(lr.sum()), math.log(prices[-1] / prices[0]), rel_tol=1e-12)
    assert math.isclose(qm.time_series.deannualize_vol(qm.time_series.annualize_vol(0.015)), 0.015, rel_tol=1e-12)

    # 5.2 Autocorrelation of AR(1)
    ar = np.zeros(400)
    for t in range(1, 400):
        ar[t] = 0.7 * ar[t - 1] + rng.normal(0, 1)
    assert 0.55 < qm.time_series.autocorrelation(ar, 1) < 0.85

    # 5.3 ADF rejects unit root on stationary series, fails to reject on random walk
    assert qm.time_series.adf_test(ar)["stationary_5pct"] is True
    rw = np.cumsum(rng.normal(0, 1, 400))
    assert qm.time_series.adf_test(rw)["stationary_5pct"] is False

    # 5.4 Cointegration & half-life
    phi = 0.92
    decay = phi ** np.arange(80)
    lam = qm.time_series.mean_reversion_speed(decay)
    assert math.isclose(lam, phi - 1.0, rel_tol=1e-10)
    assert math.isclose(qm.time_series.half_life(lam), -math.log(2.0) / (phi - 1.0), rel_tol=1e-10)

    # 5.5 GARCH(1,1) multi-step forecast vs explicit recursion
    omega, alpha_g, beta_g = 2e-6, 0.07, 0.90
    v_now = 0.0005
    fc = qm.time_series.garch_forecast(omega, alpha_g, beta_g, v_now, 12)
    v_rec = [v_now]
    for _ in range(11):
        v_rec.append(omega + (alpha_g + beta_g) * v_rec[-1])
    assert np.allclose(fc, v_rec, rtol=1e-12)
    assert math.isclose(qm.time_series.garch_long_run_variance(omega, alpha_g, beta_g), omega / (1 - alpha_g - beta_g))


def test_level06_crosschecks():
    # 6.1 Random walk variance & typical distance
    assert math.isclose(float(qm.stochastic.random_walk_typical_distance(256, 0.5)), 8.0)

    # 6.2 Brownian quadratic variation converges to T
    bm = qm.stochastic.simulate_brownian_motion(5000, t=2.0, n_paths=1, seed=6)[0]
    assert abs(qm.stochastic.quadratic_variation(bm) - 2.0) < 0.15

    # 6.3 & 6.4 GBM expected price & Ito log drift vs Monte Carlo
    paths = qm.stochastic.simulate_gbm(100.0, 0.08, 0.25, 1.0, n_steps=100, n_paths=20_000, seed=6)
    assert abs(paths[:, -1].mean() - qm.stochastic.gbm_expected_price(100.0, 0.08, 1.0)) < 0.8
    assert abs(np.log(paths[:, -1] / 100.0).mean() - qm.stochastic.ito_log_drift(0.08, 0.25)) < 0.01

    # 6.5 Gambler's ruin matches Monte Carlo and stays overflow-free for extreme targets
    assert math.isclose(qm.stochastic.gamblers_ruin_win_probability(30, 100), 0.3)
    mc = qm.stochastic.simulate_gamblers_ruin(30, 100, p=0.5, n_paths=5000, seed=6)
    assert abs(mc - 0.3) < 0.03
    # Overflow regression test (p < 0.5 with large target)
    p_small = qm.stochastic.gamblers_ruin_unfair(50, 500, 0.1)
    assert 0.0 <= p_small < 1e-100
    p_mod = qm.stochastic.gamblers_ruin_unfair(500, 2000, 0.4)
    assert 0.0 <= p_mod < 1e-100
    # Verify exact algebraic identity for moderate values
    r = (1.0 - 0.45) / 0.45
    assert math.isclose(
        qm.stochastic.gamblers_ruin_unfair(10, 30, 0.45),
        (1.0 - r**10) / (1.0 - r**30),
        rel_tol=1e-12,
    )


def test_level07_crosschecks():
    S, K, r, sig, T = 100.0, 105.0, 0.04, 0.25, 0.8
    c = qm.derivatives.black_scholes_call(S, K, r, sig, T)
    p = qm.derivatives.black_scholes_put(S, K, r, sig, T)

    # 7.1 & 7.2 Put-call parity
    assert abs(qm.derivatives.parity_gap(c, p, S, K, r, T)) < 1e-12
    assert math.isclose(qm.derivatives.put_from_call(c, S, K, r, T), p, rel_tol=1e-12)
    assert math.isclose(qm.derivatives.call_from_put(p, S, K, r, T), c, rel_tol=1e-12)

    # 7.3 Greeks match central finite differences AND satisfy the Black-Scholes PDE
    h_s, h_v, h_t, h_r = 1e-2, 1e-5, 1e-5, 1e-5
    d_fd = (qm.derivatives.black_scholes_call(S + h_s, K, r, sig, T) - qm.derivatives.black_scholes_call(S - h_s, K, r, sig, T)) / (2 * h_s)
    g_fd = (qm.derivatives.black_scholes_call(S + h_s, K, r, sig, T) - 2 * c + qm.derivatives.black_scholes_call(S - h_s, K, r, sig, T)) / (h_s**2)
    v_fd = (qm.derivatives.black_scholes_call(S, K, r, sig + h_v, T) - qm.derivatives.black_scholes_call(S, K, r, sig - h_v, T)) / (2 * h_v)
    th_fd = -(qm.derivatives.black_scholes_call(S, K, r, sig, T + h_t) - qm.derivatives.black_scholes_call(S, K, r, sig, T - h_t)) / (2 * h_t)
    rho_fd = (qm.derivatives.black_scholes_call(S, K, r + h_r, sig, T) - qm.derivatives.black_scholes_call(S, K, r - h_r, sig, T)) / (2 * h_r)

    assert math.isclose(qm.derivatives.delta(S, K, r, sig, T, "call"), d_fd, rel_tol=1e-6)
    assert math.isclose(qm.derivatives.gamma(S, K, r, sig, T), g_fd, rel_tol=1e-6)
    assert math.isclose(qm.derivatives.vega(S, K, r, sig, T), v_fd, rel_tol=1e-6)
    assert math.isclose(qm.derivatives.theta(S, K, r, sig, T, "call"), th_fd, rel_tol=1e-6)
    assert math.isclose(qm.derivatives.rho(S, K, r, sig, T, "call"), rho_fd, rel_tol=1e-6)

    for kind, V in (("call", c), ("put", p)):
        pde = (
            qm.derivatives.theta(S, K, r, sig, T, kind)
            + r * S * qm.derivatives.delta(S, K, r, sig, T, kind)
            + 0.5 * sig**2 * S**2 * qm.derivatives.gamma(S, K, r, sig, T)
            - r * V
        )
        assert abs(pde) < 1e-10

    # 7.4 Implied volatility round-trips for both call and put
    assert math.isclose(qm.derivatives.implied_vol(c, S, K, r, T, "call"), sig, rel_tol=1e-9)
    assert math.isclose(qm.derivatives.implied_vol(p, S, K, r, T, "put"), sig, rel_tol=1e-9)

    # 7.5 Gamma P&L & breakeven move
    g_val = qm.derivatives.gamma(S, K, r, sig, T)
    assert math.isclose(qm.derivatives.gamma_pnl(g_val, S, sig, sig, 1 / 252), 0.0, abs_tol=1e-15)
    assert math.isclose(qm.derivatives.breakeven_move(0.20, 100.0, 1 / 252), 100.0 * 0.20 / math.sqrt(252))


def test_level08_crosschecks():
    rng = np.random.default_rng(8)
    mkt = rng.normal(0.0005, 0.01, 250)
    asset = 0.0002 + 1.4 * mkt + rng.normal(0, 0.005, 250)

    # 8.1 CAPM beta matches scipy.stats.linregress slope
    reg = stats.linregress(mkt, asset)
    assert math.isclose(qm.risk.beta(asset, mkt), reg.slope, rel_tol=1e-12)
    assert math.isclose(qm.risk.alpha(0.12, 1.5, 0.03, 0.08), 0.015, rel_tol=1e-12)

    # 8.2 Fama-French OLS loadings recover exact synthetic parameters
    factors = rng.normal(0, 0.01, (200, 3))
    y = 0.001 + factors @ np.array([1.1, 0.4, -0.3])
    coefs = qm.risk.ols_factor_loadings(y, factors)
    assert np.allclose(coefs, [0.001, 1.1, 0.4, -0.3], atol=1e-12)

    # 8.3 Sharpe & 8.4 Kelly
    sr_d = qm.risk.sharpe_ratio(asset)
    assert math.isclose(sr_d, float(asset.mean() / asset.std(ddof=1)), rel_tol=1e-12)
    assert math.isclose(qm.risk.annualize_sharpe(sr_d, 252), sr_d * math.sqrt(252), rel_tol=1e-12)
    # Discrete Kelly maximizes E[ln(1 + f*b) * p + ln(1 - f) * q]
    p, b = 0.6, 1.5
    f_star = qm.risk.kelly_bet_fraction(p, b)
    growth = lambda f: p * math.log(1 + f * b) + (1 - p) * math.log(1 - f)
    assert growth(f_star) > growth(f_star - 0.02) and growth(f_star) > growth(f_star + 0.02)

    # 8.5 Parametric ES matches numerical integral of tail expectation
    conf = 0.95
    z_c = stats.norm.ppf(conf)
    es_int, _ = integrate.quad(lambda z: z * stats.norm.pdf(z), z_c, np.inf)
    es_ref = (es_int / (1 - conf)) * 0.02 * 1_000_000
    assert math.isclose(qm.risk.parametric_es(0.02, 1_000_000, conf), es_ref, rel_tol=1e-9)
    assert math.isclose(qm.risk.max_drawdown([100, 125, 100, 140, 105]), 0.25, rel_tol=1e-12)


def test_level09_crosschecks():
    # 9.1 Spread & mid
    assert math.isclose(float(qm.microstructure.mid_price(99.95, 100.05)), 100.0)
    assert math.isclose(float(qm.microstructure.spread_bps(99.95, 100.05)), 10.0)
    assert math.isclose(float(qm.microstructure.half_spread_cost_bps(99.95, 100.05)), 5.0)

    # 9.2 Order-book imbalance & weighted mid
    assert math.isclose(float(qm.microstructure.book_imbalance(30, 10)), 0.75)
    assert math.isclose(float(qm.microstructure.weighted_mid(99.98, 100.02, 30, 10)), 100.01)

    # 9.3 Square-root impact scales with sqrt(Q)
    imp1 = float(qm.microstructure.sqrt_impact(0.02, 100, 10_000))
    imp4 = float(qm.microstructure.sqrt_impact(0.02, 400, 10_000))
    assert math.isclose(imp4 / imp1, 2.0, rel_tol=1e-12)

    # 9.4 VWAP, TWAP, implementation shortfall
    assert math.isclose(qm.microstructure.vwap([100, 102], [1, 3]), 101.5)
    assert math.isclose(qm.microstructure.twap([100, 102]), 101.0)
    assert math.isclose(qm.microstructure.implementation_shortfall("buy", 100, [100.5], [100]), 50.0)
    assert math.isclose(qm.microstructure.implementation_shortfall("sell", 100, [99.5], [100]), 50.0)

    # 9.5 Avellaneda-Stoikov quotes centered on reservation price
    b_q, a_q = qm.microstructure.as_quotes(100.0, 4.0, 0.1, 1.5, 1.0, 1.5)
    r_p = float(qm.microstructure.reservation_price(100.0, 4.0, 0.1, 1.5, 1.0))
    sp = float(qm.microstructure.optimal_spread(0.1, 1.5, 1.0, 1.5))
    assert math.isclose(float((b_q + a_q) / 2), r_p, rel_tol=1e-12)
    assert math.isclose(float(a_q - b_q), sp, rel_tol=1e-12)


def test_level10_crosschecks():
    # 10.1 Backtest biases & 10.2 Walk-forward splits
    ret = qm.research.strategy_returns([1, 1, -1, -1], [0.01, 0.02, -0.01, -0.02], cost=0.001, lag=1)
    assert np.allclose(ret, [0.0, 0.019, -0.01, 0.018], atol=1e-12)
    splits = list(qm.research.walk_forward_splits(20, 10, 5, purge=2))
    assert all(tr.max() + 2 < te.min() for tr, te in splits)

    # 10.3 Deflated Sharpe / expected max Sharpe vs Monte Carlo
    rng = np.random.default_rng(10)
    mc_max = rng.normal(0, 0.5, (20_000, 50)).max(axis=1).mean()
    assert abs(qm.research.expected_max_sharpe(50, 0.5) - mc_max) < 0.05
    psr_norm = qm.research.probabilistic_sharpe_ratio(0.1, 0.0, 100, skew=0.0, kurtosis=3.0)
    z_ref = 0.1 * math.sqrt(99) / math.sqrt(1.0 + 0.5 * 0.1**2)
    assert math.isclose(psr_norm, float(stats.norm.cdf(z_ref)), rel_tol=1e-12)

    # 10.4 Precision, recall, F1
    m = qm.research.classification_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert math.isclose(m["precision"], 2 / 3)
    assert math.isclose(m["recall"], 2 / 3)
    assert math.isclose(m["f1"], 2 / 3)

    # 10.5 HMM stationary distribution satisfies pi @ P = pi
    P = np.array([[0.92, 0.08], [0.15, 0.85]])
    pi = qm.research.stationary_distribution(P)
    assert np.allclose(pi @ P, pi, atol=1e-12)
    assert np.allclose(qm.research.expected_duration(P), [1 / 0.08, 1 / 0.15], rtol=1e-12)


# ====================================================================
# Edge-case tests & regression tests for bugs found in correctness pass
# ====================================================================


def test_bugfix_regressions():
    # Bug 1: catastrophic cancellation in level01.variance
    big = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]
    assert math.isclose(qm.probability.variance(big), 2.0 / 3.0, rel_tol=1e-9)

    # Bug 2: degenerate ADF regression raises ValueError (not LinAlgError)
    with pytest.raises(ValueError):
        qm.time_series.adf_statistic([1.0] * 30)
    with pytest.raises(ValueError):
        qm.time_series.adf_statistic(np.arange(30, dtype=float), lags=1)

    # Bug 3: garch_forecast rejects negative initial variance
    with pytest.raises(ValueError):
        qm.time_series.garch_forecast(0.1, 0.1, 0.8, -1.0, 3)

    # Bug 4: gamblers_ruin_unfair handles large target with p < 0.5 without OverflowError
    assert 0.0 <= qm.stochastic.gamblers_ruin_unfair(50, 500, 0.1) < 1e-100
    assert 0.0 <= qm.stochastic.gamblers_ruin_unfair(500, 2000, 0.4) < 1e-100

    # Bug 5: breakeven_move rejects non-positive spot price S
    with pytest.raises(ValueError):
        qm.derivatives.breakeven_move(0.2, -100.0, 1 / 252)
    with pytest.raises(ValueError):
        qm.derivatives.breakeven_move(0.2, 0.0, 1 / 252)

    # Bug 6: HMM rejects constant or non-finite series
    with pytest.raises(ValueError):
        qm.research.fit_gaussian_hmm(np.ones(30), 2)
    with pytest.raises(ValueError):
        qm.research.fit_gaussian_hmm([0.01, -0.01] * 10 + [float("nan")], 2)
    with pytest.raises(ValueError):
        qm.research.hmm_filter([0.01, float("nan")], [[0.9, 0.1], [0.1, 0.9]], [0.01, -0.01], [0.01, 0.02])


@pytest.mark.parametrize("bad_p", [-0.1, 1.1, float("nan")])
def test_edge_p_outside_unit_interval(bad_p):
    with pytest.raises(ValueError):
        qm.probability.bayes_posterior(bad_p, 0.9, 0.1)
    with pytest.raises(ValueError):
        qm.probability.geometric_pmf(1, bad_p)
    with pytest.raises(ValueError):
        qm.risk.kelly_bet_fraction(bad_p, 1.0)
    with pytest.raises(ValueError):
        qm.stochastic.gamblers_ruin_unfair(10, 20, bad_p)
    with pytest.raises(ValueError):
        qm.statistics.prob_at_least_one_false_win(10, bad_p)


@pytest.mark.parametrize("bad_vol", [0.0, -0.2])
def test_edge_zero_or_negative_volatility(bad_vol):
    with pytest.raises(ValueError):
        qm.derivatives.black_scholes_call(100, 100, 0.05, bad_vol, 1.0)
    with pytest.raises(ValueError):
        qm.derivatives.black_scholes_put(100, 100, 0.05, bad_vol, 1.0)
    with pytest.raises(ValueError):
        qm.risk.kelly_continuous(0.10, 0.02, bad_vol)
    if bad_vol < 0:
        with pytest.raises(ValueError):
            qm.time_series.annualize_vol(bad_vol)
        with pytest.raises(ValueError):
            qm.risk.parametric_var(bad_vol, 1_000_000)
        with pytest.raises(ValueError):
            qm.risk.parametric_es(bad_vol, 1_000_000)
        with pytest.raises(ValueError):
            qm.optimization.volatility_drag_growth(0.10, bad_vol)
        with pytest.raises(ValueError):
            qm.microstructure.sqrt_impact(bad_vol, 10, 1000)


def test_edge_empty_inputs():
    with pytest.raises(ValueError):
        qm.probability.expected_sum([])
    with pytest.raises(ValueError):
        qm.probability.variance([])
    with pytest.raises(ValueError):
        qm.statistics.sample_standard_error([])
    with pytest.raises(ValueError):
        qm.linear_algebra.covariance_matrix(np.empty((0, 2)))
    with pytest.raises(ValueError):
        qm.optimization.jensen_gap(lambda x: x**2, [])
    with pytest.raises(ValueError):
        qm.time_series.log_returns([])
    with pytest.raises(ValueError):
        qm.risk.sharpe_ratio([])
    with pytest.raises(ValueError):
        qm.risk.max_drawdown([])
    with pytest.raises(ValueError):
        qm.microstructure.vwap([], [])
    with pytest.raises(ValueError):
        qm.research.classification_metrics([], [])
