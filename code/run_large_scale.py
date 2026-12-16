"""Large-scale multi-seasonal real benchmark: ElecDemand hourly (8760 hours)."""
import os
import sys
import json
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import run_filter, fit_hyperparams, multistep_kf_forecasts, mse, mae
from run_multiseason import MultiTVSModel, dhr_multi_forecasts
from baselines_extra import dlinear_forecasts
from deep_baselines import deep_forecasts

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def load_hourly():
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "elecdemand.csv"))
    v = df["Demand"].to_numpy(float)
    n = len(v) // 2
    v = v[:2 * n].reshape(n, 2).mean(axis=1)
    return v


def predict_metrics(y, pred, ts, Y, means):
    return dict(mse=float(mse(y[ts:], pred[ts:])), mae=float(mae(y[ts:], pred[ts:])),
                ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)))


if __name__ == "__main__":
    y = load_hourly()
    T = len(y)
    train = int(0.6 * T)
    mu = float(np.mean(y[:train]))
    sd = float(np.std(y[:train]))
    z = (y - mu) / sd
    H = 24
    periods = [24, 168]
    harmonics = [3, 2]
    origins = list(range(train, T - H, 24))
    Y = np.array([[z[t + h] for h in range(1, H + 1)] for t in origins])
    print("T", T, "train", train, "test", T - train, "origins", len(origins), flush=True)
    records = []
    t_all = time.time()

    # TVS-Multi
    t0 = time.time()
    p_t = fit_hyperparams(z[:train], 168, 1, fixed_seasonal=False,
                          model=MultiTVSModel(periods, harmonics, False), burn=168, max_iter=40)
    m_t = MultiTVSModel(periods, harmonics, False)
    res_t = run_filter(z, m_t, p_t)
    means_t, _ = multistep_kf_forecasts(z, m_t, p_t, origins, H)
    rec = dict(dataset="elecdemand_hourly", method="TVS-Multi", T=T, train=train, H=H, P="24+168",
               **predict_metrics(z, res_t["pred_mean"], train, Y, means_t))
    records.append(rec)
    print("TVS-Multi", rec, "time", round(time.time() - t0, 1), flush=True)

    # FS-Multi
    t0 = time.time()
    p_f = fit_hyperparams(z[:train], 168, 1, fixed_seasonal=True,
                          model=MultiTVSModel(periods, harmonics, True), burn=168, max_iter=40)
    m_f = MultiTVSModel(periods, harmonics, True)
    res_f = run_filter(z, m_f, p_f)
    means_f, _ = multistep_kf_forecasts(z, m_f, p_f, origins, H)
    rec = dict(dataset="elecdemand_hourly", method="FS-Multi", T=T, train=train, H=H, P="24+168",
               **predict_metrics(z, res_f["pred_mean"], train, Y, means_f))
    records.append(rec)
    print("FS-Multi", rec, "time", round(time.time() - t0, 1), flush=True)

    # DHR-Multi
    t0 = time.time()
    pred_dhr, means_dhr = dhr_multi_forecasts(z, periods, harmonics, train, H, origins, window=672)
    rec = dict(dataset="elecdemand_hourly", method="DHR-Multi", T=T, train=train, H=H, P="24+168",
               **predict_metrics(z, pred_dhr, train, Y, means_dhr))
    records.append(rec)
    print("DHR-Multi", rec, "time", round(time.time() - t0, 1), flush=True)

    # DLinear
    t0 = time.time()
    pred_dl, means_dl, _ = dlinear_forecasts(z, 168, train, H, origins)
    rec = dict(dataset="elecdemand_hourly", method="DLinear", T=T, train=train, H=H, P="168",
               **predict_metrics(z, pred_dl, train, Y, means_dl))
    records.append(rec)
    print("DLinear", rec, "time", round(time.time() - t0, 1), flush=True)

    # weekly seasonal naive
    pred_sn = np.full(T, np.nan)
    for t in range(train, T):
        pred_sn[t] = z[t - 168]
    means_sn = np.array([[z[t + h - 168] for h in range(1, H + 1)] for t in origins])
    rec = dict(dataset="elecdemand_hourly", method="SeasonalNaive-Weekly", T=T, train=train, H=H, P="168",
               **predict_metrics(z, pred_sn, train, Y, means_sn))
    records.append(rec)

    # deep models
    for mi, model_name in enumerate(["PatchTST", "N-BEATS"]):
        t0 = time.time()
        pred, means, info = deep_forecasts(z, train, H, 168, origins, model_name=model_name, L=168,
                                           seed=2026 + mi, max_epochs=30, stride=8)
        rec = dict(dataset="elecdemand_hourly", method=model_name, T=T, train=train, H=H, P="168",
                   **predict_metrics(z, pred, train, Y, means), info=info)
        records.append(rec)
        print(model_name, rec, "time", round(time.time() - t0, 1), flush=True)

    json.dump(records, open(os.path.join(OUT, "large_scale.json"), "w"), indent=1)
    print("ALL DONE", round(time.time() - t_all, 1), flush=True)
