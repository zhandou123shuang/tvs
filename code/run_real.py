"""Real-data benchmark across 11 public seasonal time series.

Each series is transformed (log when positive/multiplicative, otherwise raw) and
standardized using training stats only.  All methods are strictly causal:
hyper-parameters are fitted on y[:train], filter states update sequentially,
and DHR/ETS/DLinear are fitted using only past data at each origin.
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, fit_hyperparams, components_from_state,
                      seasonal_naive_forecasts, dhr_sliding_forecasts, dhr_multistep_forecasts,
                      multistep_kf_forecasts, mse, mae, crps_gaussian)
from baselines_extra import holtwinters_forecasts, dlinear_forecasts

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
ROOT = os.path.join(os.path.dirname(__file__), "..")

DATASETS = [
    dict(name="airline", file="airline.csv", col="passengers", P=12, K=6, log=True, H=12, window=72),
    dict(name="car_sales", file="car_sales.csv", col="sales", P=12, K=6, log=True, H=12, window=72),
    dict(name="a10", file="a10.csv", col="value", P=12, K=6, log=True, H=12, window=72),
    dict(name="usmelec", file="usmelec.csv", col="value", P=12, K=6, log=True, H=12, window=120),
    dict(name="ausbeer", file="ausbeer.csv", col="value", P=4, K=2, log=True, H=4, window=40),
    dict(name="qcement", file="qcement.csv", col="value", P=4, K=2, log=True, H=4, window=40),
    dict(name="nottem", file="nottem.csv", col="value", P=12, K=6, log=False, H=12, window=72),
    dict(name="bike_sharing", file="bike_sharing_day.csv", col="cnt", P=7, K=3, log=True, H=7, window=84),
    dict(name="elecdemand_daily", file="elecdemand.csv", col="Demand", P=7, K=3, log=True, H=7, window=56,
         daily_step=48),
    dict(name="UKgas", file="UKgas.csv", col="value", P=4, K=2, log=True, H=4, window=40),
    dict(name="USAccDeaths", file="USAccDeaths.csv", col="value", P=12, K=6, log=True, H=12, window=48),
]


def load_dataset(cfg):
    path = os.path.join(ROOT, "data", cfg["file"])
    df = pd.read_csv(path)
    vals = df[cfg["col"]].to_numpy(dtype=float)
    if cfg.get("daily_step"):
        step = int(cfg["daily_step"])
        n = len(vals) // step
        vals = vals[:n * step].reshape(n, step).mean(axis=1)
    y_raw = np.asarray(vals, dtype=float)
    y = np.log(y_raw) if cfg.get("log", False) else y_raw.copy()
    T = len(y)
    train = int(round(0.6 * T))
    mu0 = float(np.mean(y[:train]))
    sd0 = float(np.std(y[:train]))
    if sd0 <= 0:
        sd0 = 1.0
    z = (y - mu0) / sd0
    return y_raw, y, z, train


def se_list(y_true, y_pred):
    out = []
    for a, b in zip(y_true, y_pred):
        out.append(float((a - b) ** 2) if (np.isfinite(a) and np.isfinite(b)) else None)
    return out


def rec_base(dataset, method, train, T, cfg, extra):
    rec = dict(dataset=dataset, method=method, train=int(train), T=int(T),
               P=int(cfg["P"]), K=int(cfg["K"]))
    rec.update(extra)
    return rec


def run_dataset(cfg):
    name = cfg["name"]
    y_raw, y, z, train = load_dataset(cfg)
    T = len(z)
    P, K, H = cfg["P"], cfg["K"], cfg["H"]
    test_start = train
    origins = list(range(test_start, T - H))
    Y = np.array([[z[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
    records = []
    preds_store = {}

    model_tvs = TVSModel(P, K, fixed_seasonal=False)
    model_fs = TVSModel(P, K, fixed_seasonal=True)
    model_llt = TVSModel(P, 0, fixed_seasonal=True)
    p_tvs = fit_hyperparams(z[:train], P, K, fixed_seasonal=False, max_iter=60)
    p_fs = fit_hyperparams(z[:train], P, K, fixed_seasonal=True, max_iter=60)
    p_llt = fit_hyperparams(z[:train], P, 0, fixed_seasonal=True, max_iter=60)

    for method, model, params in [("TVS-KF", model_tvs, p_tvs),
                                  ("FS-KF", model_fs, p_fs),
                                  ("LLT-KF", model_llt, p_llt)]:
        res = run_filter(z, model, params)
        pred = res["pred_mean"]
        means, vars_ = multistep_kf_forecasts(z, model, params, origins, H)
        rec = dict(
            mse=float(mse(z[test_start:], pred[test_start:])),
            mae=float(mae(z[test_start:], pred[test_start:])),
            crps=float(crps_gaussian(z[test_start:], pred[test_start:], res["pred_var"][test_start:])),
            ms_mse=float(mse(Y, means)),
            ms_mae=float(mae(Y, means)),
            ms_crps=float(crps_gaussian(Y, means, vars_)),
            se=se_list(z[test_start:], pred[test_start:]),
        )
        rec["params"] = {k: float(v) for k, v in params.items() if not k.startswith("_")}
        records.append(rec_base(name, method, train, T, cfg, rec))
        preds_store[method] = pred

    # seasonal naive
    pred_sn = seasonal_naive_forecasts(z, P, test_start)
    means = np.array([[z[t + h - P] if t + h - P >= 0 else z[t] for h in range(1, H + 1)] for t in origins])
    records.append(rec_base(name, "SeasonalNaive", train, T, cfg, dict(
        mse=float(mse(z[test_start:], pred_sn[test_start:])),
        mae=float(mae(z[test_start:], pred_sn[test_start:])), crps=None,
        ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None,
        se=se_list(z[test_start:], pred_sn[test_start:]))))
    preds_store["SeasonalNaive"] = pred_sn

    # DHR sliding window
    pred_dhr = dhr_sliding_forecasts(z, P, K, test_start, cfg["window"])
    means = dhr_multistep_forecasts(z, P, K, origins, H, cfg["window"])
    records.append(rec_base(name, "DHR-W", train, T, cfg, dict(
        mse=float(mse(z[test_start:], pred_dhr[test_start:])),
        mae=float(mae(z[test_start:], pred_dhr[test_start:])), crps=None,
        ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None,
        se=se_list(z[test_start:], pred_dhr[test_start:]))))
    preds_store["DHR-W"] = pred_dhr

    # ETS / Holt-Winters
    pred_hw, means_hw, params_hw = holtwinters_forecasts(z, P, test_start, H, origins, train_end=train)
    records.append(rec_base(name, "ETS-HW", train, T, cfg, dict(
        mse=float(mse(z[test_start:], pred_hw[test_start:])),
        mae=float(mae(z[test_start:], pred_hw[test_start:])), crps=None,
        ms_mse=float(mse(Y, means_hw)), ms_mae=float(mae(Y, means_hw)), ms_crps=None,
        se=se_list(z[test_start:], pred_hw[test_start:]))))
    preds_store["ETS-HW"] = pred_hw

    # DLinear (ridge-trained)
    pred_dl, means_dl, W_dl = dlinear_forecasts(z, P, test_start, H, origins)
    records.append(rec_base(name, "DLinear", train, T, cfg, dict(
        mse=float(mse(z[test_start:], pred_dl[test_start:])),
        mae=float(mae(z[test_start:], pred_dl[test_start:])), crps=None,
        ms_mse=float(mse(Y, means_dl)), ms_mae=float(mae(Y, means_dl)), ms_crps=None,
        se=se_list(z[test_start:], pred_dl[test_start:]))))
    preds_store["DLinear"] = pred_dl

    np.savez(os.path.join(OUT, f"real2_{name}.npz"),
             z=z, y_raw=y_raw, train=train, **{f"pred_{k}": v for k, v in preds_store.items()})
    for r in records:
        print(f"{name:16s} {r['method']:13s} 1step {r['mse']:.4f}  ms {r['ms_mse']:.4f}")
    return records


if __name__ == "__main__":
    all_recs = []
    t0 = time.time()
    for cfg in DATASETS:
        all_recs.extend(run_dataset(cfg))
    with open(os.path.join(OUT, "real_results_v2.json"), "w") as f:
        json.dump(all_recs, f, indent=1)
    print("done in %.1fs; %d records" % (time.time() - t0, len(all_recs)))
