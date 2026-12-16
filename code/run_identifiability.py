"""Experiment: recovery error vs. frequency-separation ratio (Omega + B) / omega_1."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, fit_hyperparams, components_from_state, rmse)
from synth import gen_identifiability

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)

P = 24
T = 1800
TRAIN = 1000
EVAL_START = 1000
EVAL_END = 1600
OMEGA = 0.03
W1 = 2 * np.pi / P
R_GRID = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1, 1.3]
SEEDS = [0, 1, 2, 3, 4]


def spectral_bandwidth_90(seq, detrend=False):
    """Estimate a 90%-energy spectral bandwidth (angular frequency, rad/sample)."""
    x = np.asarray(seq, dtype=float)
    n = len(x)
    t = np.arange(n, dtype=float)
    x = x - np.mean(x)
    if detrend:
        coef = np.polyfit(t, x, 1)
        x = x - np.polyval(coef, t)
    w = np.hanning(n)
    X = np.fft.rfft(x * w)
    power = np.abs(X) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)
    if power.sum() <= 0:
        return 0.0
    if freqs[0] <= 0:
        power = power.copy()
        power[0] = 0.0
    p = power / power.sum()
    cum = np.cumsum(p)
    idx = int(np.searchsorted(cum, 0.90))
    idx = min(idx, len(freqs) - 1)
    return float(2 * np.pi * freqs[idx])


def bandwidth_complex(z):
    """90% energy bandwidth of a complex envelope process."""
    z = np.asarray(z, dtype=complex)
    n = len(z)
    z = z - np.mean(z)
    w = np.hanning(n)
    Z = np.fft.fft(z * w)
    power = np.abs(Z) ** 2
    freqs = np.fft.fftfreq(n, d=1.0)
    mask = freqs > 0
    power = power[mask]
    freqs = freqs[mask]
    if power.sum() <= 0:
        return 0.0
    order = np.argsort(freqs)
    power = power[order]
    freqs = freqs[order]
    p = power / power.sum()
    cum = np.cumsum(p)
    idx = int(np.searchsorted(cum, 0.95))
    idx = min(idx, len(freqs) - 1)
    return float(2 * np.pi * freqs[idx])


if __name__ == "__main__":
    records = []
    t0 = time.time()
    for r in R_GRID:
        B = r * W1 - OMEGA
        for seed in SEEDS:
            d = gen_identifiability(seed, P=P, T=T, Omega=OMEGA, B=B, noise=0.6)
            y = d["y"]
            mu_true, s_true = d["mu"], d["s"]
            params = fit_hyperparams(y[:TRAIN], P, 1, fixed_seasonal=False, max_iter=55)
            model = TVSModel(P, 1, fixed_seasonal=False)
            res = run_filter(y, model, params)
            mu_hat, s_hat, _ = components_from_state(res["x_filt"], res["H"])
            sl = slice(EVAL_START, EVAL_END)
            err_mu = rmse(mu_true[sl], mu_hat[sl]) / np.std(mu_true[sl])
            err_s = rmse(s_true[sl], s_hat[sl]) / np.std(s_true[sl])
            # diagnostics from fitted components (use training+eval up to T)
            omega_hat = spectral_bandwidth_90(mu_hat[200:], detrend=True)
            a_hat = res["x_filt"][200:, 2]
            b_hat = res["x_filt"][200:, 3]
            B_hat = bandwidth_complex(a_hat + 1j * b_hat)
            r_hat = (omega_hat + B_hat) / W1
            rec = dict(r=float(r), B=float(B), seed=int(seed),
                       err_mu=float(err_mu), err_s=float(err_s),
                       omega_hat=float(omega_hat), B_hat=float(B_hat), r_hat=float(r_hat),
                       q_seas=float(params["q_seas"]), r_obs=float(params["r"]),
                       q_mu=float(params["q_mu"]), q_delta=float(params["q_delta"]))
            records.append(rec)
            print(f"r={r:.2f} seed={seed} err_mu={err_mu:.3f} err_s={err_s:.3f} "
                  f"r_hat={r_hat:.2f} (Omega_hat={omega_hat:.3f}, B_hat={B_hat:.3f})")
    with open(os.path.join(OUT, "identifiability.json"), "w") as f:
        json.dump(records, f, indent=1)
    print("done in %.1fs" % (time.time() - t0))
