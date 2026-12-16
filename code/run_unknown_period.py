"""Experiment: estimate the period causally from training data and compare with known P."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, fit_hyperparams, multistep_kf_forecasts, mse, mae)
from baselines_extra import estimate_period
from synth import gen_benchmark

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


if __name__ == "__main__":
    records = []
    t0 = time.time()
    for kind in ["drift", "abrupt", "chirp", "stationary"]:
        for seed in [0, 1, 2]:
            d = gen_benchmark(seed, kind=kind, P=24, T=1200)
            y = d["y"]
            ts = d["test_start"]
            origins = list(range(ts, len(y) - 24))
            Y = np.array([[y[t + h] if t + h < len(y) else np.nan for h in range(1, 25)] for t in origins])
            p_hat = estimate_period(y[:ts], pmin=4, pmax=100)
            for P_used, setting in [(24, "trueP"), (p_hat, "estP")]:
                params = fit_hyperparams(y[:ts], P_used, 2, fixed_seasonal=False, max_iter=55)
                model = TVSModel(P_used, 2, False)
                res = run_filter(y, model, params)
                means, _ = multistep_kf_forecasts(y, model, params, origins, 24)
                records.append(dict(kind=kind, seed=seed, setting=setting,
                                    P_true=24, P_used=int(P_used),
                                    mse=float(mse(y[ts:], res["pred_mean"][ts:])),
                                    mae=float(mae(y[ts:], res["pred_mean"][ts:])),
                                    ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means))))
            print(kind, seed, "P_hat", p_hat, "trueP mse", records[-2]["mse"], "estP mse", records[-1]["mse"])
    with open(os.path.join(OUT, "unknown_period.json"), "w") as f:
        json.dump(records, f, indent=1)
    print("done in %.1fs" % (time.time() - t0))
