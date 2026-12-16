"""Non-harmonic seasonal shape experiment (model misspecification check)."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, fit_hyperparams, multistep_kf_forecasts, mse, mae)
from baselines_extra import holtwinters_forecasts, dlinear_forecasts

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def gen_nonharmonic(seed, T=1200, P=24, noise=0.5):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    mu = rng.uniform(8, 12) + rng.uniform(-0.008, 0.008) * t
    for _ in range(2):
        mu += rng.uniform(0.4, 1.4) * np.sin(2 * np.pi * t / rng.uniform(280, 760) + rng.uniform(0, 2 * np.pi))
    w = 2 * np.pi / P
    A = 1.0 + 0.3 * np.sin(2 * np.pi * t / 650.0 + rng.uniform(0, 2 * np.pi))
    phase = rng.uniform(0, 2 * np.pi) + 0.5 * np.sin(2 * np.pi * t / 900.0 + rng.uniform(0, 2 * np.pi))
    z = w * t + phase
    shape = (np.cos(z) + 0.5 * np.cos(2 * z + 0.3) + 0.35 * np.sin(3 * z + 0.7)
             + 0.2 * np.cos(4 * z + 0.4) + 0.15 * np.sin(5 * z + 1.0))
    s = A * shape
    y = mu + s + rng.normal(0, noise, T)
    return dict(y=y, mu=mu, s=s, T=T)


if __name__ == "__main__":
    P, Kbase, H = 24, 2, 24
    records = []
    t0 = time.time()
    for seed in [0, 1, 2]:
        d = gen_nonharmonic(seed)
        y = d["y"]
        T = d["T"]
        ts = 720
        origins = list(range(ts, T - H))
        Y = np.array([[y[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
        results = {}
        for K in [2, 4]:
            for name, fixed in [("TVS-KF", False), ("FS-KF", True)]:
                params = fit_hyperparams(y[:ts], P, K, fixed_seasonal=fixed, max_iter=55)
                model = TVSModel(P, K, fixed_seasonal=fixed)
                res = run_filter(y, model, params)
                means, _ = multistep_kf_forecasts(y, model, params, origins, H)
                key = f"{name}-K{K}"
                results[key] = dict(mse=float(mse(y[ts:], res["pred_mean"][ts:])),
                                    mae=float(mae(y[ts:], res["pred_mean"][ts:])),
                                    ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)))
                records.append(dict(kind="nonharmonic", seed=seed, method=key, **results[key]))
        pred_hw, means_hw, _ = holtwinters_forecasts(y, P, ts, H, origins)
        results["ETS-HW"] = dict(mse=float(mse(y[ts:], pred_hw[ts:])), mae=float(mae(y[ts:], pred_hw[ts:])),
                                 ms_mse=float(mse(Y, means_hw)), ms_mae=float(mae(Y, means_hw)))
        records.append(dict(kind="nonharmonic", seed=seed, method="ETS-HW", **results["ETS-HW"]))
        pred_dl, means_dl, _ = dlinear_forecasts(y, P, ts, H, origins)
        results["DLinear"] = dict(mse=float(mse(y[ts:], pred_dl[ts:])), mae=float(mae(y[ts:], pred_dl[ts:])),
                                  ms_mse=float(mse(Y, means_dl)), ms_mae=float(mae(Y, means_dl)))
        records.append(dict(kind="nonharmonic", seed=seed, method="DLinear", **results["DLinear"]))
        print("nonharmonic seed", seed, {k: round(v["mse"], 4) for k, v in results.items()})
    with open(os.path.join(OUT, "nonharmonic.json"), "w") as f:
        json.dump(records, f, indent=1)
    print("done in %.1fs" % (time.time() - t0))
