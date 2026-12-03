"""Tests for the PIN estimator: likelihood, parameter recovery and posteriors."""

from __future__ import annotations

import numpy as np
import pytest

from pin import PINFit, fit_pin, news_posterior, pin_loglik


def _simulate(alpha, delta, mu, eb, es, n, seed=0):
    rng = np.random.default_rng(seed)
    event = rng.random(n) < alpha
    bad = rng.random(n) < delta
    buys = rng.poisson(eb + mu * (event & ~bad))
    sells = rng.poisson(es + mu * (event & bad))
    return buys.astype(float), sells.astype(float), event, bad


def test_pin_formula() -> None:
    fit = PINFit(alpha=0.4, delta=0.5, mu=50, eps_b=20, eps_s=20, loglik=0.0, n_periods=1, converged=True)
    assert fit.pin == pytest.approx(0.4 * 50 / (0.4 * 50 + 40))


def test_loglik_handles_large_counts() -> None:
    ll = pin_loglik((0.3, 0.5, 5000.0, 20000.0, 20000.0), np.array([45000.0]), np.array([20000.0]))
    assert np.isfinite(ll)


def test_fit_recovers_parameters() -> None:
    true = dict(alpha=0.4, delta=0.3, mu=60.0, eb=30.0, es=25.0)
    b, s, _, _ = _simulate(true["alpha"], true["delta"], true["mu"], true["eb"], true["es"], n=600, seed=1)
    fit = fit_pin(b, s)
    assert fit.alpha == pytest.approx(true["alpha"], abs=0.06)
    assert fit.delta == pytest.approx(true["delta"], abs=0.08)
    assert fit.mu == pytest.approx(true["mu"], rel=0.1)
    true_pin = true["alpha"] * true["mu"] / (true["alpha"] * true["mu"] + true["eb"] + true["es"])
    assert fit.pin == pytest.approx(true_pin, abs=0.03)


def test_posterior_identifies_news_direction() -> None:
    b, s, event, bad = _simulate(0.5, 0.5, 80.0, 20.0, 20.0, n=400, seed=2)
    fit = fit_pin(b, s)
    post = news_posterior(fit, b, s)
    assert np.allclose(post.sum(axis=1), 1.0)
    good_call = post[:, 2] > 0.5
    bad_call = post[:, 1] > 0.5
    assert np.mean(good_call[event & ~bad]) > 0.95
    assert np.mean(bad_call[event & bad]) > 0.95
    assert np.mean((good_call | bad_call)[~event]) < 0.05
