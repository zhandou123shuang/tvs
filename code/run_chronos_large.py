"""Chronos zero-shot multi-step evaluation on ElecDemand hourly (daily origins, h=24)."""
import os
import sys
import json
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import mse, mae
from chronos_baseline import chronos_forecast, build_contexts

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def load_hourly():
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "elecdemand.csv"))
    v = df["Demand"].to_numpy(float)
    n = len(v) // 2
    return v[:2 * n].reshape(n, 2).mean(axis=1)


if __name__ == "__main__":
    y = load_hourly()
    T = len(y)
    train = int(0.6 * T)
    mu = float(np.mean(y[:train]))
    sd = float(np.std(y[:train]))
    z = (y - mu) / sd
    H = 24
    origins = list(range(train, T - H, 24))
    Y = np.array([[z[t + h] for h in range(1, H + 1)] for t in origins])
    context_len = min(512, train)
    ctxs = build_contexts(z, origins, context_len)
    t0 = time.time()
    means = chronos_forecast(ctxs, prediction_length=H, num_samples=10, batch_size=32)
    rec = dict(dataset="elecdemand_hourly", method="Chronos-T5-Tiny (zero-shot)", T=T, train=train, H=H,
               P="24+168", ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)),
               n_origins=len(origins), n_contexts=len(origins))
    json.dump([rec], open(os.path.join(OUT, "chronos_large.json"), "w"), indent=1)
    print("Chronos large", rec, "time", round(time.time() - t0, 1), flush=True)
