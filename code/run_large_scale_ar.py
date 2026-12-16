"""Multi-seasonal TVS with an AR(1) residual state, evaluated on ElecDemand hourly."""
import os
import sys
import json
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import run_filter, multistep_kf_forecasts, mse, mae, nelder_mead
from run_multiseason import multi_design

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


class MultiTVSAR:
    def __init__(self, periods, harmonics, fixed_seasonal=False, phi=0.9, q_u=1e-3):
        self.periods = list(periods)
        self.harmonics = list(harmonics)
        self.fixed_seasonal = bool(fixed_seasonal)
        self.seas_dim = multi_design(1, self.periods, self.harmonics).shape[1]
        self.phi = float(phi)
        self.q_u = float(q_u)
        self.d = 2 + self.seas_dim + 1
        self.K = int(sum(self.harmonics))
        self.F = np.eye(self.d)
        self.F[0, 0] = 1.0
        self.F[0, 1] = 1.0
        self.F[1, 1] = 1.0
        self.F[self.d - 1, self.d - 1] = self.phi

    def Q(self, q_mu, q_delta, q_seas):
        Q = np.zeros((self.d, self.d))
        Q[0, 0] = q_mu
        Q[1, 1] = q_delta
        if not self.fixed_seasonal:
            for i in range(2, self.d - 1):
                Q[i, i] = q_seas
        Q[self.d - 1, self.d - 1] = self.q_u
        return Q

    def H(self, T, t0=0):
        H = np.zeros((T, self.d))
        H[:, 0] = 1.0
        H[:, 2:self.d - 1] = multi_design(T, self.periods, self.harmonics, t0=t0)
        H[:, self.d - 1] = 1.0
        return H


def fit_ar(y_train, periods, harmonics, fixed=False, max_iter=35):
    y = np.asarray(y_train, dtype=float)
    v = float(np.var(y)) if np.var(y) > 0 else 1.0
    m0 = float(np.mean(y)); sd = np.sqrt(v)
    z = (y - m0) / sd
    model = MultiTVSAR(periods, harmonics, fixed)
    burn = 168
    npar = 5 if fixed else 6

    def obj(p):
        if np.any(p[:-1] < -11.0) or np.any(p[:-1] > 2.0):
            return 1e18
        q_mu = 10.0 ** p[0]
        q_delta = 10.0 ** p[1]
        r = 10.0 ** p[2]
        if fixed:
            q_seas = 0.0
            q_u = 10.0 ** p[3]
            phi = 1.0 / (1.0 + np.exp(-p[4]))
        else:
            q_seas = 10.0 ** p[3]
            q_u = 10.0 ** p[4]
            phi = 1.0 / (1.0 + np.exp(-p[5]))
        phi = float(min(max(phi, 0.01), 0.999))
        model.phi = phi
        model.F[model.d - 1, model.d - 1] = phi
        model.q_u = q_u
        params = dict(q_mu=q_mu, q_delta=q_delta, q_seas=q_seas, r=r)
        try:
            res = run_filter(z, model, params, burn=burn, return_all=False)
            ll = res["total_loglik"]
            return -ll if np.isfinite(ll) else 1e12
        except Exception:
            return 1e12

    if fixed:
        starts = [np.array([-4.0, -6.0, -1.0, -4.0, 2.0]), np.array([-2.0, -4.0, -1.5, -2.0, 1.0])]
    else:
        starts = [np.array([-4.0, -6.0, -1.0, -5.0, -4.0, 2.0]),
                  np.array([-2.0, -4.0, -1.5, -3.0, -2.0, 1.0])]
    best_p, best_f = None, None
    for s in starts:
        p, f = nelder_mead(obj, s, step=0.8, max_iter=max_iter, tol=1e-3)
        if best_f is None or f < best_f:
            best_f, best_p = f, p
    p = best_p
    if fixed:
        q_mu, q_delta, r, q_u, phi = 10 ** p[0], 10 ** p[1], 10 ** p[2], 10 ** p[3], 1 / (1 + np.exp(-p[4]))
        q_seas = 0.0
    else:
        q_mu, q_delta, r, q_seas, q_u, phi = (10 ** p[0], 10 ** p[1], 10 ** p[2],
                                              10 ** p[3], 10 ** p[4], 1 / (1 + np.exp(-p[5])))
    phi = float(min(max(phi, 0.01), 0.999))
    model = MultiTVSAR(periods, harmonics, fixed, phi=phi, q_u=q_u * v)
    params = dict(q_mu=q_mu * v, q_delta=q_delta * v, q_seas=q_seas * v, r=r * v)
    return model, params, dict(phi=phi, q_u=q_u * v)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "elecdemand.csv"))
    v = df["Demand"].to_numpy(float)
    n = len(v) // 2
    v = v[:2 * n].reshape(n, 2).mean(axis=1)
    T = len(v)
    train = int(0.6 * T)
    mu = float(np.mean(v[:train]))
    sd = float(np.std(v[:train]))
    z = (v - mu) / sd
    H = 24
    periods = [24, 168]
    harmonics = [3, 2]
    origins = list(range(train, T - H, 24))
    Y = np.array([[z[t + h] for h in range(1, H + 1)] for t in origins])
    t0 = time.time()
    model, params, extra = fit_ar(z[:train], periods, harmonics, fixed=False, max_iter=30)
    res = run_filter(z, model, params)
    means, _ = multistep_kf_forecasts(z, model, params, origins, H)
    rec = dict(dataset="elecdemand_hourly", method="TVS-Multi-AR1", T=T, train=train, H=H, P="24+168",
               mse=float(mse(z[train:], res["pred_mean"][train:])),
               mae=float(mae(z[train:], res["pred_mean"][train:])),
               ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)),
               params={k: float(val) for k, val in params.items()}, ar=extra,
               seconds=float(time.time() - t0))
    json.dump([rec], open(os.path.join(OUT, "large_scale_ar.json"), "w"), indent=1)
    print("TVS-Multi-AR1", rec, flush=True)
