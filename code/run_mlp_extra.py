"""Compute MLP baseline records for the existing synthetic and real benchmarks."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import mse, mae
from baselines_extra import mlp_forecasts
from synth import gen_benchmark
from run_real import DATASETS, load_dataset

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def ffill(y):
    y = np.asarray(y, dtype=float)
    out = y.copy()
    last = np.nan
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last = out[i]
        elif np.isfinite(last):
            out[i] = last
        else:
            out[i] = 0.0
    return out


def se_list(y_true, y_pred):
    return [float((a - b) ** 2) if (np.isfinite(a) and np.isfinite(b)) else None
            for a, b in zip(y_true, y_pred)]


def add_synthetic():
    path = os.path.join(OUT, "main_synthetic_v2.json")
    recs = json.load(open(path))
    existing = {(r["kind"], r["seed"]) for r in recs if r["method"] == "MLP"}
    kinds = sorted(set(r["kind"] for r in recs))
    seeds = sorted(set(r["seed"] for r in recs))
    new = []
    for kind in kinds:
        for seed in seeds:
            if (kind, seed) in existing:
                continue
            d = gen_benchmark(seed, kind=kind, P=24, T=1200)
            y = d["y"]
            y_fill = ffill(y)
            ts = d["test_start"]
            T = d["T"]
            H = 24
            origins = list(range(ts, T - H))
            Y = np.array([[y[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
            pred, means, _ = mlp_forecasts(y_fill, 24, ts, H, origins)
            rec = dict(kind=kind, seed=seed, method="MLP", se=se_list(y[ts:], pred[ts:]),
                       comp_mu_rmse=None, comp_s_rmse=None,
                       mse=float(mse(y[ts:], pred[ts:])), mae=float(mae(y[ts:], pred[ts:])), crps=None,
                       ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None)
            new.append(rec)
            print("synth MLP", kind, seed, "1step", round(rec["mse"], 4), "ms", round(rec["ms_mse"], 4))
    recs.extend(new)
    json.dump(recs, open(path, "w"), indent=1)
    print("synthetic MLP records added:", len(new))


def add_real():
    path = os.path.join(OUT, "real_results_v2.json")
    recs = json.load(open(path))
    existing = {r["dataset"] for r in recs if r["method"] == "MLP"}
    new = []
    for cfg in DATASETS:
        name = cfg["name"]
        if name in existing:
            continue
        y_raw, y, z, train = load_dataset(cfg)
        T = len(z)
        P, K, H = cfg["P"], cfg["K"], cfg["H"]
        origins = list(range(train, T - H))
        Y = np.array([[z[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
        pred, means, _ = mlp_forecasts(z, P, train, H, origins)
        rec = dict(dataset=name, method="MLP", train=int(train), T=int(T), P=P, K=K,
                   mse=float(mse(z[train:], pred[train:])), mae=float(mae(z[train:], pred[train:])), crps=None,
                   ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None,
                   se=se_list(z[train:], pred[train:]))
        new.append(rec)
        print("real MLP", name, "1step", round(rec["mse"], 4), "ms", round(rec["ms_mse"], 4))
    recs.extend(new)
    json.dump(recs, open(path, "w"), indent=1)
    print("real MLP records added:", len(new))


if __name__ == "__main__":
    add_synthetic()
    add_real()
