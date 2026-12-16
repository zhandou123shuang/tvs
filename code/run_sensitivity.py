"""Sensitivity and robustness experiments: missing values, outliers, K, SNR."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, fit_hyperparams, multistep_kf_forecasts,
                      seasonal_naive_forecasts, dhr_sliding_forecasts, mse, mae, rmse)
from baselines_extra import holtwinters_forecasts, dlinear_forecasts
from synth import gen_benchmark

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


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


def eval_pred(y_obs, pred, ts):
    return dict(mse=float(mse(y_obs[ts:], pred[ts:])), mae=float(mae(y_obs[ts:], pred[ts:])))


def missing_data(y, test_start, rate, block=12, seed=0):
    if rate <= 0:
        return y.copy()
    rng = np.random.default_rng(seed + 9000)
    y2 = y.copy()
    T = len(y)
    n_test = T - test_start
    n_blocks = int(round(rate * n_test / block))
    if n_blocks <= 0:
        return y2
    starts = rng.choice(np.arange(test_start, max(test_start + 1, T - block)), size=n_blocks, replace=False)
    for st in starts:
        y2[st:st + block] = np.nan
    return y2


def outlier_data(y, test_start, rate, sigma=0.5, seed=0):
    if rate <= 0:
        return y.copy()
    rng = np.random.default_rng(seed + 7000)
    y2 = y.copy()
    T = len(y)
    idx = np.arange(test_start, T)
    n_out = int(round(rate * len(idx)))
    if n_out <= 0:
        return y2
    out_idx = rng.choice(idx, size=n_out, replace=False)
    signs = rng.choice([-1.0, 1.0], size=n_out)
    y2[out_idx] = y2[out_idx] + signs * 8.0 * sigma
    return y2


# ----------------------------- missing / outlier robustness -----------------------------

def run_robustness(seeds=(0, 1, 2, 3, 4)):
    records = []
    cache = {}
    for seed in seeds:
        d = gen_benchmark(seed, kind="drift", P=24, T=1200)
        y = d["y"]
        ts = d["test_start"]
        p_tvs = fit_hyperparams(y[:ts], 24, 2, fixed_seasonal=False, max_iter=55)
        p_fs = fit_hyperparams(y[:ts], 24, 2, fixed_seasonal=True, max_iter=55)
        p_hw = fit_hyperparams(y[:ts], 4, fixed_seasonal=True, max_iter=10) if False else None
        cache[seed] = (d, p_tvs, p_fs)

    missing_rates = [0.0, 0.05, 0.10, 0.20]
    outlier_rates = [0.0, 0.01, 0.02, 0.05, 0.10]

    for seed in seeds:
        d, p_tvs, p_fs = cache[seed]
        y = d["y"]
        ts = d["test_start"]
        origins = list(range(ts, len(y) - 24))
        for rate in missing_rates:
            y_obs = missing_data(y, ts, rate, block=12, seed=seed)
            y_fill = ffill(y_obs)
            preds = {}
            preds["TVS-KF"] = run_filter(y_obs, TVSModel(24, 2, False), p_tvs)["pred_mean"]
            preds["FS-KF"] = run_filter(y_obs, TVSModel(24, 2, True), p_fs)["pred_mean"]
            preds["DHR-W"] = dhr_sliding_forecasts(y_fill, 24, 2, ts, 240)
            preds["SeasonalNaive"] = seasonal_naive_forecasts(y_fill, 24, ts)
            pred_hw, _, _ = holtwinters_forecasts(y_fill, 24, ts, 24, origins)
            preds["ETS-HW"] = pred_hw
            pred_dl, _, _ = dlinear_forecasts(y_fill, 24, ts, 24, origins)
            preds["DLinear"] = pred_dl
            for method, pred in preds.items():
                rec = dict(experiment="missing", seed=seed, rate=rate, method=method,
                           kind="drift", **eval_pred(y_obs, pred, ts))
                records.append(rec)
            print(f"missing seed{seed} rate {rate:.2f} TVS {mse(y_obs[ts:], preds['TVS-KF'][ts:]):.3f} "
                  f"FS {mse(y_obs[ts:], preds['FS-KF'][ts:]):.3f} DL {mse(y_obs[ts:], preds['DLinear'][ts:]):.3f}")

        for rate in outlier_rates:
            y_obs = outlier_data(y, ts, rate, sigma=0.5, seed=seed)
            y_fill = ffill(y_obs)
            preds = {}
            preds["TVS-KF"] = run_filter(y_obs, TVSModel(24, 2, False), p_tvs)["pred_mean"]
            preds["TVS-KF-R"] = run_filter(y_obs, TVSModel(24, 2, False), p_tvs, robust_c=2.5)["pred_mean"]
            preds["FS-KF"] = run_filter(y_obs, TVSModel(24, 2, True), p_fs)["pred_mean"]
            preds["DHR-W"] = dhr_sliding_forecasts(y_fill, 24, 2, ts, 240)
            preds["SeasonalNaive"] = seasonal_naive_forecasts(y_fill, 24, ts)
            pred_hw, _, _ = holtwinters_forecasts(y_fill, 24, ts, 24, origins)
            preds["ETS-HW"] = pred_hw
            pred_dl, _, _ = dlinear_forecasts(y_fill, 24, ts, 24, origins)
            preds["DLinear"] = pred_dl
            for method, pred in preds.items():
                rec = dict(experiment="outlier", seed=seed, rate=rate, method=method,
                           kind="drift", **eval_pred(y_obs, pred, ts))
                records.append(rec)
            print(f"outlier seed{seed} rate {rate:.2f} TVS {mse(y_obs[ts:], preds['TVS-KF'][ts:]):.3f} "
                  f"TVS-R {mse(y_obs[ts:], preds['TVS-KF-R'][ts:]):.3f} FS {mse(y_obs[ts:], preds['FS-KF'][ts:]):.3f}")
    return records


# ----------------------------- K ablation -----------------------------

def run_k_ablation(seeds=(0, 1, 2), kinds=("drift", "chirp")):
    records = []
    for kind in kinds:
        for seed in seeds:
            d = gen_benchmark(seed, kind=kind, P=24, T=1200)
            y = d["y"]
            ts = d["test_start"]
            origins = list(range(ts, len(y) - 24))
            Y = np.array([[y[t + h] if t + h < len(y) else np.nan for h in range(1, 25)] for t in origins])
            for K in [1, 2, 3, 4]:
                p_t = fit_hyperparams(y[:ts], 24, K, fixed_seasonal=False, max_iter=50)
                p_f = fit_hyperparams(y[:ts], 24, K, fixed_seasonal=True, max_iter=50)
                for method, model, params in [("TVS-KF", TVSModel(24, K, False), p_t),
                                              ("FS-KF", TVSModel(24, K, True), p_f)]:
                    res = run_filter(y, model, params)
                    means, _ = multistep_kf_forecasts(y, model, params, origins, 24)
                    rec = dict(experiment="k_ablation", kind=kind, seed=seed, K=K, method=method,
                               mse=float(mse(y[ts:], res["pred_mean"][ts:])),
                               mae=float(mae(y[ts:], res["pred_mean"][ts:])),
                               ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)))
                    records.append(rec)
                print(f"K ablation {kind} seed{seed} K{K} TVS {mse(y[ts:], run_filter(y, TVSModel(24, K, False), p_t)['pred_mean'][ts:]):.3f}")
    return records


# ----------------------------- SNR sensitivity -----------------------------

def run_snr(seeds=(0, 1, 2), noises=(0.25, 0.5, 1.0)):
    records = []
    for noise in noises:
        for seed in seeds:
            d = gen_benchmark(seed, kind="drift", P=24, T=1200, noise=noise)
            y = d["y"]
            ts = d["test_start"]
            origins = list(range(ts, len(y) - 24))
            Y = np.array([[y[t + h] if t + h < len(y) else np.nan for h in range(1, 25)] for t in origins])
            p_t = fit_hyperparams(y[:ts], 24, 2, fixed_seasonal=False, max_iter=55)
            p_f = fit_hyperparams(y[:ts], 24, 2, fixed_seasonal=True, max_iter=55)
            for method, model, params in [("TVS-KF", TVSModel(24, 2, False), p_t),
                                          ("FS-KF", TVSModel(24, 2, True), p_f)]:
                res = run_filter(y, model, params)
                means, _ = multistep_kf_forecasts(y, model, params, origins, 24)
                rec = dict(experiment="snr", kind="drift", seed=seed, noise=noise, method=method,
                           mse=float(mse(y[ts:], res["pred_mean"][ts:])),
                           mae=float(mae(y[ts:], res["pred_mean"][ts:])),
                           ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)))
                records.append(rec)
            pred_dl, means_dl, _ = dlinear_forecasts(y, 24, ts, 24, origins)
            records.append(dict(experiment="snr", kind="drift", seed=seed, noise=noise, method="DLinear",
                                mse=float(mse(y[ts:], pred_dl[ts:])), mae=float(mae(y[ts:], pred_dl[ts:])),
                                ms_mse=float(mse(Y, means_dl)), ms_mae=float(mae(Y, means_dl))))
            pred_hw, means_hw, _ = holtwinters_forecasts(y, 24, ts, 24, origins)
            records.append(dict(experiment="snr", kind="drift", seed=seed, noise=noise, method="ETS-HW",
                                mse=float(mse(y[ts:], pred_hw[ts:])), mae=float(mae(y[ts:], pred_hw[ts:])),
                                ms_mse=float(mse(Y, means_hw)), ms_mae=float(mae(Y, means_hw))))
            print(f"SNR noise {noise} seed{seed} TVS {mse(y[ts:], run_filter(y, TVSModel(24, 2, False), p_t)['pred_mean'][ts:]):.3f} "
                  f"FS {mse(y[ts:], run_filter(y, TVSModel(24, 2, True), p_f)['pred_mean'][ts:]):.3f} DL {mse(y[ts:], pred_dl[ts:]):.3f}")
    return records


if __name__ == "__main__":
    all_recs = []
    t0 = time.time()
    all_recs += run_robustness()
    with open(os.path.join(OUT, "sensitivity_partial.json"), "w") as f:
        json.dump(all_recs, f, indent=1)
    all_recs += run_k_ablation()
    with open(os.path.join(OUT, "sensitivity_partial.json"), "w") as f:
        json.dump(all_recs, f, indent=1)
    all_recs += run_snr()
    with open(os.path.join(OUT, "sensitivity.json"), "w") as f:
        json.dump(all_recs, f, indent=1)
    print("done in %.1fs; %d records" % (time.time() - t0, len(all_recs)))
