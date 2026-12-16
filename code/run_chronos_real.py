"""Zero-shot Chronos-T5-Tiny evaluation on the 11 real datasets."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import mse, mae
from run_real import DATASETS, load_dataset
from chronos_baseline import chronos_forecast, build_contexts

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def se_list(y_true, y_pred):
    return [float((a - b) ** 2) if (np.isfinite(a) and np.isfinite(b)) else None
            for a, b in zip(y_true, y_pred)]


MODEL = "Chronos-T5-Tiny (zero-shot)"


def add_record(records, name, y, pred, means, train, T, H, P, K, info):
    rec = dict(dataset=name, method=MODEL, train=int(train), T=int(T), P=int(P), K=int(K),
               mse=float(mse(y[train:], pred[train:])), mae=float(mae(y[train:], pred[train:])), crps=None,
               ms_mse=float(mse(np.array([[y[t + h] if t + h < T else np.nan] for t in []]) if False else
                                np.array([[y[t + h] if t + h < T else np.nan for h in range(1, H + 1)]
                                          for t in info["origins"]]), means)) if False else float("nan"),
               se=se_list(y[train:], pred[train:]))
    return rec


if __name__ == "__main__":
    records = []
    t_all = time.time()
    for cfg in DATASETS:
        name = cfg["name"]
        y_raw, y, z, train = load_dataset(cfg)
        T = len(z)
        P, K, H = cfg["P"], cfg["K"], cfg["H"]
        context_len = min(512, train)
        # one-step at every test point: context ends at target-1
        origins_one = list(range(train, T))
        ctxs = build_contexts(z, [t - 1 for t in origins_one], context_len)
        t0 = time.time()
        pred1 = chronos_forecast(ctxs, prediction_length=1, num_samples=10, batch_size=32)[:, 0]
        pred = np.full(T, np.nan)
        pred[origins_one] = pred1
        # multi-step at every origin in [train, T-H)
        origins = list(range(train, T - H))
        Y = np.array([[z[t + h] for h in range(1, H + 1)] for t in origins])
        ctxs_m = build_contexts(z, origins, context_len)
        means = chronos_forecast(ctxs_m, prediction_length=H, num_samples=10, batch_size=32)
        rec = dict(dataset=name, method=MODEL, train=int(train), T=int(T), P=int(P), K=int(K),
                   mse=float(mse(z[train:], pred[train:])), mae=float(mae(z[train:], pred[train:])), crps=None,
                   ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None,
                   se=se_list(z[train:], pred[train:]))
        records.append(rec)
        print(f"{name:16s} Chronos 1step {rec['mse']:.4f} ms {rec['ms_mse']:.4f} "
              f"(1step {time.time()-t0:.1f}s)", flush=True)
        json.dump(records, open(os.path.join(OUT, "chronos_real.json"), "w"), indent=1)
    print("done in %.1fs" % (time.time() - t_all), flush=True)
