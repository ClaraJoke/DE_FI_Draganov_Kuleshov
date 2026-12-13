"""OU calibration and Variant 2. Time is measured in hours."""

from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import binom
from scipy.special import ndtr

HOLD = 168  # Economic horizon for incremental funding and convergence.
DT = 0.25
PATHS = 200_000
SEED = 4107


def calibrate(train):
    b = (train.perp / train.spot - 1).to_numpy()
    returns = np.diff(np.log(train.spot))
    phi, intercept = np.polyfit(b[:-1], b[1:], 1)
    raw_phi = float(phi)
    # Constrained least squares for admissible continuous-time OU.
    phi = float(np.clip(phi, 0.001, 0.999))
    intercept = np.mean(b[1:] - phi * b[:-1])
    speed = -np.log(phi)
    residual = b[1:] - intercept - phi * b[:-1]
    eta = residual.std(ddof=1) * np.sqrt(2 * speed / (1 - phi**2))
    # Hourly correlation of innovations -> instantaneous Brownian correlation.
    corr = np.corrcoef(returns, residual)[0, 1]
    rho = corr * np.sqrt((1 - phi**2) / (2 * speed)) * speed / (1 - phi)
    slope, offset = np.polyfit(b, train.premium, 1)
    return dict(
        phi=phi, raw_phi=raw_phi, phi_constrained=bool(phi != raw_phi),
        mean=intercept / (1 - phi),
        speed=speed,
        eta=eta,
        sigma=returns.std(ddof=1),
        drift=returns.mean(),
        rho=float(np.clip(rho, -1, 1)),
        slope=slope,
        offset=offset,
        premium_sd=float(np.std(train.premium.to_numpy()-offset-slope*b, ddof=1)),
    )


def risk_table(train, m, max_leverage=25, paths=PATHS):
    """Simulate shared paths. An upper order statistic cushions Monte Carlo error."""
    theta = 1 / (2 * max_leverage)
    rng = np.random.default_rng(SEED)
    sample = train.perp / train.spot - 1
    grid = np.unique(
        np.r_[
            sample.min(), np.quantile(sample, [0.1, 0.5, 0.9]), m["mean"], sample.max()
        ]
    )
    spot = np.ones(paths)
    shock = np.zeros(paths)
    peak = np.zeros((len(grid), paths))
    fixed_peak = np.zeros(paths)
    decay = np.exp(-m["speed"] * DT)
    ou_sd = np.sqrt((1 - decay**2) / (2 * m["speed"]))
    corr = np.clip(m["rho"] * (1 - decay) / (m["speed"] * np.sqrt(DT) * ou_sd), -1, 1)
    rows = []
    for step in range(1, int(24 / DT) + 1):
        z, v = rng.standard_normal((2, paths))
        spot *= np.exp(m["drift"] * DT + m["sigma"] * np.sqrt(DT) * z)
        shock = decay * shock + m["eta"] * ou_sd * (corr * z + np.sqrt(1 - corr**2) * v)
        for i, b0 in enumerate(grid):
            basis = m["mean"] + (b0 - m["mean"]) * decay**step + shock
            need = (1 + theta) * spot * (1 + basis) - (1 + b0)
            peak[i] = np.maximum(peak[i], need)
        fixed_peak = np.maximum(fixed_peak, (1 + theta) * spot - 1)
        if step in [12, 96]:
            eps = 0.0001 if step == 12 else 0.01
            rank = min(paths - 1, int(binom.ppf(0.95, paths, 1 - eps)))
            for i, b0 in enumerate(grid):
                w = max(np.partition(peak[i], rank)[rank], (1 + b0) / max_leverage)
                rows.append((step * DT, b0, w / (1 + w)))
            if step == 96:
                w = max(np.partition(fixed_peak, rank)[rank], 1 / max_leverage)
                static = w / (1 + w)
    return pd.DataFrame(rows, columns=["hours", "basis", "alpha"]), static


def forecast(b, m, hold=HOLD, correct_cap=False):
    return _forecast(float(b), tuple(m.items()), hold, correct_cap)


@lru_cache(maxsize=100_000)
def _forecast(b, params, hold, correct_cap):
    """Price-weighted expectation; cache identical states across policies."""
    m = dict(params)
    h = np.arange(1, hold + 1, dtype=float)
    decay = np.exp(-m['speed']*h)
    mu = m['drift'] + .5*m['sigma']**2
    cov = m['rho']*m['sigma']*m['eta']*(1-decay)/m['speed']
    tilted = m['mean']+(b-m['mean'])*decay+cov
    mean = m['offset']+m['slope']*tilted
    sd = np.sqrt(m['slope']**2*m['eta']**2*(1-decay**2)/(2*m['speed'])+m['premium_sd']**2)
    def call(k):
        d = mean-k; z = d/np.maximum(sd,1e-15)
        return d*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    cap = .32 if correct_cap else .04
    rate = (-cap+call(-cap-.0005)-call(-.0004)+call(.0006)-call(cap+.0005))/8
    return float(np.sum(np.exp(mu*h)*rate)), float(b-np.exp(mu*h[-1])*tilted[-1])
