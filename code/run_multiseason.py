"""Multi-seasonality extension experiment: daily + weekly seasonality with drift."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (harmonic_design, run_filter, fit_hyperparams,
                      multistep_kf_forecasts, mse, mae)
from baselines_extra import dlinear_forecasts, holtwinters_forecasts

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def multi_design(T, periods, harmonics, t0=0):
    blocks = [harmonic_design(T, p, k, t0=t0) for p, k in zip(periods, harmonics)]
    return np.column_stack(blocks) if blocks else np.zeros((T, 0))


class MultiTVSModel:
    def __init__(self, periods, harmonics, fixed_seasonal=False):
        self.periods = list(periods)
        self.harmonics = list(harmonics)
        self.fixed_seasonal = bool(fixed_seasonal)
        self.seas_dim = multi_design(1, self.periods, self.harmonics).shape[1]
        self.d = 2 + self.seas_dim
        self.K = int(sum(self.harmonics))
        self.F = np.eye(self.d)
        self.F[0, 0] = 1.0
        self.F[0, 1] = 1.0
        self.F[1, 1] = 1.0

    def Q(self, q_mu, q_delta, q_seas):
        Q = np.zeros((self.d, self.d))
        Q[0, 0] = q_mu
        Q[1, 1] = q_delta
        if not self.fixed_seasonal:
            for i in range(2, self.d):
                Q[i, i] = q_seas
        return Q

    def H(self, T, t0=0):
        H = np.zeros((T, self.d))
        H[:, 0] = 1.0
        H[:, 2:] = multi_design(T, self.periods, self.harmonics, t0=t0)
        return H


def gen_multi(seed, T=1600, noise=0.5):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    mu = 10.0 + rng.uniform(-0.004, 0.004) * t
    for _ in range(2):
        mu += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * t / rng.uniform(350, 900) + rng.uniform(0, 2 * np.pi))
    w1 = 2 * np.pi / 24.0
    w2 = 2 * np.pi / 168.0
    A1 = 1.0 + 0.25 * np.sin(2 * np.pi * t / 700.0 + rng.uniform(0, 2 * np.pi))
    ph1 = rng.uniform(0, 2 * np.pi) + 0.5 * np.sin(2 * np.pi * t / 1100.0 + rng.uniform(0, 2 * np.pi))
    s_daily = A1 * (np.cos(w1 * t + ph1) + 0.35 * np.cos(2 * w1 * t + 2 * ph1 + 0.7))
    A2 = 0.8 + 0.25 * np.sin(2 * np.pi * t / 900.0 + rng.uniform(0, 2 * np.pi))
    ph2 = rng.uniform(0, 2 * np.pi)
    s_weekly = A2 * (np.cos(w2 * t + ph2) + 0.4 * np.cos(2 * w2 * t + 2 * ph2 + 0.5)
                     + 0.2 * np.cos(3 * w2 * t + 3 * ph2 + 1.1))
    s = s_daily + s_weekly
    y = mu + s + rng.normal(0, noise, T)
    return dict(y=y, mu=mu, s=s, T=T, P1=24, P2=168)


def dhr_multi_forecasts(y, periods, harmonics, test_start, H, origins, window):
    y = np.asarray(y, dtype=float)
    T = len(y)
    S = multi_design(T, periods, harmonics)
    tt = np.arange(T, dtype=float)
    pred = np.full(T, np.nan)
    for t in range(test_start, T):
        s = max(0, t - window)
        if t - s < S.shape[1] + 3:
            pred[t] = y[t - 1] if t > 0 else np.nan
            continue
        X = np.column_stack([np.ones(t - s), tt[s:t], S[s:t]])
        coef, *_ = np.linalg.lstsq(X, y[s:t], rcond=None)
        xt = np.concatenate([[1.0, float(t)], S[t]])
        pred[t] = float(xt @ coef)
    origins = list(origins)
    means = np.full((len(origins), H), np.nan)
    for i, t0 in enumerate(origins):
        s = max(0, t0 + 1 - window)
        t = t0 + 1
        if t - s < S.shape[1] + 3:
            means[i, :] = y[t0]
            continue
        X = np.column_stack([np.ones(t - s), tt[s:t], S[s:t]])
        coef, *_ = np.linalg.lstsq(X, y[s:t], rcond=None)
        for h in range(1, H + 1):
            idx = t0 + h
            if idx >= T:
                break
            xt = np.concatenate([[1.0, float(idx)], S[idx]])
            means[i, h - 1] = float(xt @ coef)
    return pred, means


if __name__ == "__main__":
    periods = [24, 168]
    harmonics = [2, 3]
    H = 24
    records = []
    t_all = time.time()
    for seed in [0, 1, 2]:
        d = gen_multi(seed)
        y = d["y"]
        T = d["T"]
        ts = 960
        origins = list(range(ts, T - H))
        Y = np.array([[y[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
        # TVS-Multi
        p_t = fit_hyperparams(y[:ts], 168, 1, fixed_seasonal=False, model=MultiTVSModel(periods, harmonics, False),
                              max_iter=55)
        m_t = MultiTVSModel(periods, harmonics, False)
        res_t = run_filter(y, m_t, p_t)
        means_t, _ = multistep_kf_forecasts(y, m_t, p_t, origins, H)
        # FS-Multi
        p_f = fit_hyperparams(y[:ts], 168, 1, fixed_seasonal=True, model=MultiTVSModel(periods, harmonics, True),
                              max_iter=55)
        m_f = MultiTVSModel(periods, harmonics, True)
        res_f = run_filter(y, m_f, p_f)
        means_f, _ = multistep_kf_forecasts(y, m_f, p_f, origins, H)
        # DHR-Multi
        pred_dhr, means_dhr = dhr_multi_forecasts(y, periods, harmonics, ts, H, origins, window=336)
        # DLinear
        pred_dl, means_dl, _ = dlinear_forecasts(y, 168, ts, H, origins)
        rows = [
            ("TVS-Multi", res_t["pred_mean"], means_t),
            ("FS-Multi", res_f["pred_mean"], means_f),
            ("DHR-Multi", pred_dhr, means_dhr),
            ("DLinear", pred_dl, means_dl),
        ]
        for method, pred, means in rows:
            rec = dict(kind="multiseason", seed=seed, method=method,
                       mse=float(mse(y[ts:], pred[ts:])), mae=float(mae(y[ts:], pred[ts:])),
                       ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)),
                       params={k: float(v) for k, v in (p_t if method == "TVS-Multi" else p_f).items()
                               if not k.startswith("_")} if method.endswith("Multi") and method != "DHR-Multi" else None)
            records.append(rec)
            print(f"multi seed{seed} {method:10s} 1step {rec['mse']:.4f} ms {rec['ms_mse']:.4f}")
    with open(os.path.join(OUT, "multiseason.json"), "w") as f:
        json.dump(records, f, indent=1)
    print("done in %.1fs" % (time.time() - t_all))
