"""Extended main synthetic benchmark (10 seeds, extra strong baselines).

Methods: Seasonal naive, LLT-KF, FS-KF, DHR-W, ETS-HW, DLinear, TVS-KF,
and TVS-KF-R on the robust scenario.  One-step squared errors are stored for
Diebold-Mariano tests.
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, fit_hyperparams, components_from_state,
                      seasonal_naive_forecasts, dhr_sliding_forecasts, dhr_multistep_forecasts,
                      multistep_kf_forecasts, mse, mae, rmse, crps_gaussian)
from baselines_extra import (holtwinters_forecasts, dlinear_forecasts)
from synth import gen_benchmark

KINDS = ["stationary", "drift", "abrupt", "chirp", "robust"]
SEEDS = list(range(10))
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def causal_ffill(y):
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
    out = []
    for a, b in zip(y_true, y_pred):
        if np.isfinite(a) and np.isfinite(b):
            out.append(float((a - b) ** 2))
        else:
            out.append(None)
    return out


def base_record(kind, seed, method, metric_dict, se, comp_mu=None, comp_s=None, params=None):
    rec = dict(kind=kind, seed=seed, method=method, se=se,
               comp_mu_rmse=comp_mu, comp_s_rmse=comp_s)
    rec.update(metric_dict)
    if params is not None:
        rec["params"] = {k: float(v) for k, v in params.items() if not k.startswith("_")}
    return rec


def run_one(kind, seed, P=24, K=2, H=24, window=240, verbose=True):
    d = gen_benchmark(seed, kind=kind, P=P, T=1200)
    y = d["y"]
    mu_true, s_true = d["mu"], d["s"]
    T = d["T"]
    test_start = d["test_start"]
    y_fill = causal_ffill(y)
    origins = list(range(test_start, T - H))
    Y = np.array([[y[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
    records = []
    t0 = time.time()

    # KF model fits (training only)
    p_tvs = fit_hyperparams(y[:test_start], P, K, fixed_seasonal=False, max_iter=60)
    p_fs = fit_hyperparams(y[:test_start], P, K, fixed_seasonal=True, max_iter=60)
    p_llt = fit_hyperparams(y[:test_start], P, 0, fixed_seasonal=True, max_iter=60)
    if verbose:
        print(f"[{kind} seed {seed}] fits {time.time()-t0:.1f}s | TVS q_s={p_tvs['q_seas']:.2e} r={p_tvs['r']:.3f}")

    # helper for KF-style methods
    def add_kf(method, model, params, robust_c=None):
        res = run_filter(y, model, params, robust_c=robust_c)
        pred = res["pred_mean"]
        mu_hat, s_hat, _ = components_from_state(res["x_filt"], res["H"]) if model.K > 0 else (None, None, None)
        means, vars_ = multistep_kf_forecasts(y, model, params, origins, H, robust_c=robust_c)
        rec = dict(
            mse=float(mse(y[test_start:], pred[test_start:])),
            mae=float(mae(y[test_start:], pred[test_start:])),
            crps=float(crps_gaussian(y[test_start:], pred[test_start:], res["pred_var"][test_start:])),
            ms_mse=float(mse(Y, means)),
            ms_mae=float(mae(Y, means)),
            ms_crps=float(crps_gaussian(Y, means, vars_)),
        )
        cm = float(rmse(mu_true[test_start:], mu_hat[test_start:])) if mu_hat is not None else None
        cs = float(rmse(s_true[test_start:], s_hat[test_start:])) if s_hat is not None else None
        records.append(base_record(kind, seed, method, rec, se_list(y[test_start:], pred[test_start:]),
                                   cm, cs, params))

    add_kf("TVS-KF", TVSModel(P, K, False), p_tvs)
    if kind == "robust":
        add_kf("TVS-KF-R", TVSModel(P, K, False), p_tvs, robust_c=2.5)
    add_kf("FS-KF", TVSModel(P, K, True), p_fs)
    add_kf("LLT-KF", TVSModel(P, 0, True), p_llt)

    # --- non-KF baselines use causally forward-filled series for missing values ---
    # Seasonal naive
    pred = seasonal_naive_forecasts(y_fill, P, test_start)
    means = np.array([[y_fill[t + h - P] if t + h - P >= 0 else y_fill[t] for h in range(1, H + 1)] for t in origins])
    rec = dict(mse=float(mse(y[test_start:], pred[test_start:])),
               mae=float(mae(y[test_start:], pred[test_start:])), crps=None,
               ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None)
    records.append(base_record(kind, seed, "SeasonalNaive", rec, se_list(y[test_start:], pred[test_start:])))

    # DHR sliding window
    pred = dhr_sliding_forecasts(y_fill, P, K, test_start, window)
    means = dhr_multistep_forecasts(y_fill, P, K, origins, H, window)
    rec = dict(mse=float(mse(y[test_start:], pred[test_start:])),
               mae=float(mae(y[test_start:], pred[test_start:])), crps=None,
               ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None)
    records.append(base_record(kind, seed, "DHR-W", rec, se_list(y[test_start:], pred[test_start:])))

    # ETS / Holt-Winters additive with damped trend
    pred_hw, means_hw, params_hw = holtwinters_forecasts(y_fill, P, test_start, H, origins,
                                                         train_end=test_start)
    rec = dict(mse=float(mse(y[test_start:], pred_hw[test_start:])),
               mae=float(mae(y[test_start:], pred_hw[test_start:])), crps=None,
               ms_mse=float(mse(Y, means_hw)), ms_mae=float(mae(Y, means_hw)), ms_crps=None)
    records.append(base_record(kind, seed, "ETS-HW", rec, se_list(y[test_start:], pred_hw[test_start:]),
                               params=None))

    # DLinear (ridge-trained)
    pred_dl, means_dl, W_dl = dlinear_forecasts(y_fill, P, test_start, H, origins)
    rec = dict(mse=float(mse(y[test_start:], pred_dl[test_start:])),
               mae=float(mae(y[test_start:], pred_dl[test_start:])), crps=None,
               ms_mse=float(mse(Y, means_dl)), ms_mae=float(mae(Y, means_dl)), ms_crps=None)
    records.append(base_record(kind, seed, "DLinear", rec, se_list(y[test_start:], pred_dl[test_start:])))

    if verbose:
        for r in records:
            print(f"  {r['method']:13s} 1step {r['mse']:.4f}  ms {r['ms_mse']:.4f}")
    return records


if __name__ == "__main__":
    recs = []
    t_all = time.time()
    for kind in KINDS:
        for seed in SEEDS:
            recs.extend(run_one(kind, seed))
            with open(os.path.join(OUT, "main_synthetic_v2.json"), "w") as f:
                json.dump(recs, f, indent=1)
    with open(os.path.join(OUT, "main_synthetic_v2.json"), "w") as f:
        json.dump(recs, f, indent=1)
    print("done in %.1fs; %d records" % (time.time() - t_all, len(recs)))
