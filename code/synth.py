"""Synthetic data generating processes used in the experiments."""
import math
import numpy as np

P_DEFAULT = 24


def _smooth_trend(t, rng, level_range=(8.0, 15.0)):
    mu = rng.uniform(*level_range) + rng.uniform(-0.008, 0.008) * t
    for _ in range(2):
        per = rng.uniform(280.0, 760.0)
        mu = mu + rng.uniform(0.4, 1.4) * np.sin(2 * math.pi * t / per + rng.uniform(0, 2 * math.pi))
    return mu


def gen_benchmark(seed, kind="drift", P=P_DEFAULT, T=1200, noise=0.5):
    """Main synthetic benchmarks.

    kinds:
      stationary : fixed amplitude / phase, 2 harmonics
      drift      : slowly varying amplitude and phase
      abrupt     : regime changes (at t=450 in train, t=1000 in test)
      chirp      : period drifts from 26 to 20 samples
      robust     : drift + missing blocks + outliers in the test portion
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    w1 = 2.0 * math.pi / P
    mu = _smooth_trend(t, rng)

    if kind == "stationary":
        A = np.full(T, rng.uniform(0.8, 1.2))
        ph = np.full(T, rng.uniform(0, 2 * math.pi))
        s = A * (np.cos(w1 * t + ph) + 0.35 * np.cos(2 * w1 * t + 1.6 * ph + 0.7))
    elif kind in ("drift", "robust"):
        A = 1.0 + 0.35 * np.sin(2 * math.pi * t / 650.0 + rng.uniform(0, 2 * math.pi))
        ph = rng.uniform(0, 2 * math.pi) + 0.7 * np.sin(2 * math.pi * t / 900.0 + rng.uniform(0, 2 * math.pi))
        s = A * (np.cos(w1 * t + ph) + 0.35 * np.cos(2 * w1 * t + 2 * ph + 0.7))
    elif kind == "abrupt":
        A = np.ones(T)
        ph = np.zeros(T)
        A[t >= 450] = 1.4
        A[t >= 1000] = 0.75
        ph[t < 450] = 0.2
        ph[(t >= 450) & (t < 1000)] = 1.3
        ph[t >= 1000] = 0.5
        s = A * (np.cos(w1 * t + ph) + 0.35 * np.cos(2 * w1 * t + 2 * ph + 0.7))
    elif kind == "chirp":
        w_s = 2 * math.pi / 26.0
        w_e = 2 * math.pi / 20.0
        phase = w_s * t + 0.5 * (w_e - w_s) * t * t / T + rng.uniform(0, 2 * math.pi)
        ph = phase
        A = np.ones(T)
        s = A * (np.cos(phase) + 0.35 * np.cos(2 * phase + 0.7))
    else:
        raise ValueError(kind)

    eps = rng.normal(0.0, noise, T)
    y = mu + s + eps
    y_obs = y.copy()
    if kind == "robust":
        # anomalies are injected only into the test portion (t >= 720)
        test_start = int(0.6 * T)
        rng2 = np.random.default_rng(seed + 10000)
        n_test = T - test_start
        # missing blocks of length 12, covering ~8% of test observations
        n_blocks = max(1, int(round(0.08 * n_test / 12)))
        starts = rng2.choice(np.arange(test_start, T - 12), size=n_blocks, replace=False)
        for st in starts:
            y_obs[st:st + 12] = np.nan
        # outliers on 2% of the remaining test points
        obs_idx = np.where(~np.isnan(y_obs))[0]
        obs_idx = obs_idx[obs_idx >= test_start]
        n_out = max(1, int(round(0.02 * len(obs_idx))))
        out_idx = rng2.choice(obs_idx, size=n_out, replace=False)
        signs = rng2.choice([-1.0, 1.0], size=n_out)
        y_obs[out_idx] = y_obs[out_idx] + signs * 8.0 * noise
    return dict(y=y_obs, y_true=y, mu=mu, s=s, A=A, ph=ph, P=P, T=T,
                test_start=int(0.6 * T))


def bandlimited_process(t, band_rad, rng, ncomp=8):
    """Gaussian-like bandlimited random process with angular bandwidth band_rad."""
    if band_rad <= 0:
        return np.zeros_like(t)
    fmax = band_rad / (2.0 * math.pi)  # cycles per sample
    freqs = rng.uniform(0.0, fmax, size=ncomp)
    phases = rng.uniform(0.0, 2 * math.pi, size=ncomp)
    amps = rng.normal(size=ncomp)
    x = np.zeros_like(t)
    for f, p, a in zip(freqs, phases, amps):
        x += a * np.cos(2 * math.pi * f * t + p)
    x = x / (np.std(x) + 1e-12)
    return x


def gen_identifiability(seed, P=24, T=1800, Omega=0.03, B=0.1, noise=0.6):
    """Bandlimited trend (bandwidth Omega) + modulated seasonal (bandwidth B).

    All frequencies are angular (radians per sample).  The theoretical sufficient
    condition for separation is Omega + B < 2*pi/P.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    w1 = 2.0 * math.pi / P
    mu = 1.5 * bandlimited_process(t, Omega, rng)
    g_a = bandlimited_process(t, B, rng)
    g_b = bandlimited_process(t, B, rng)
    a = 1.0 + 0.2 * g_a
    a = np.maximum(a, 0.25)
    b = 0.35 * g_b
    s = a * np.cos(w1 * t) + b * np.sin(w1 * t)
    y = mu + s + noise * rng.normal(size=T)
    return dict(y=y, mu=mu, s=s, a=a, b=b, P=P, T=T, Omega=Omega, B=B,
                separation=(Omega + B) / w1)
