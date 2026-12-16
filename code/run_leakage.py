"""Leakage diagnostics: future-invariance tests and ex-post vs causal error gap."""
import os
import sys
import json
import math
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, smoother, fit_hyperparams,
                      components_from_state, harmonic_design, mse, mae, rmse)
from synth import gen_benchmark

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)

P = 24
K = 2
ORIGIN = 800            # forecast target is ORIGIN + 1
TARGET = ORIGIN + 1


def forecast_from_past(y_input, origin, P, K, fit_kwargs=None):
    """Causal pipeline: fit hyperparameters on y[:origin+1], then forecast origin+1."""
    yt = np.asarray(y_input[:origin + 1], dtype=float)
    params = fit_hyperparams(yt, P, K, fixed_seasonal=False,
                             max_iter=(fit_kwargs or {}).get("max_iter", 40))
    model = TVSModel(P, K, fixed_seasonal=False)
    res = run_filter(yt, model, params, return_all=True)
    x = model.F @ res["x_filt"][-1]
    H_next = model.H(origin + 2)[origin + 1]
    return float(H_next @ x), params


def global_leaky_dhr_forecast(y_input, target, P, K):
    """Leaky pipeline: fit DHR on ALL observations (including the target and future)."""
    T = len(y_input)
    t = np.arange(T, dtype=float)
    S = harmonic_design(T, P, K, t0=0)
    X = np.column_stack([np.ones(T), t, S])
    coef, *_ = np.linalg.lstsq(X, y_input, rcond=None)
    xt = np.concatenate([[1.0, float(target)], S[target]])
    return float(xt @ coef)


def causal_dhr_forecast(y_input, target, P, K, window=240):
    """Causal sliding DHR forecast for a single target (uses observations < target)."""
    T = len(y_input)
    s = max(0, target - window)
    t = np.arange(T, dtype=float)
    S = harmonic_design(T, P, K, t0=0)
    X = np.column_stack([np.ones(target - s), t[s:target], S[s:target]])
    coef, *_ = np.linalg.lstsq(X, y_input[s:target], rcond=None)
    xt = np.concatenate([[1.0, float(target)], S[target]])
    return float(xt @ coef)


if __name__ == "__main__":
    d = gen_benchmark(0, kind="drift", P=P, T=1200)
    y = d["y"]
    test_start = d["test_start"]
    mu_true, s_true = d["mu"], d["s"]
    params = fit_hyperparams(y[:test_start], P, K, fixed_seasonal=False, max_iter=60)
    model = TVSModel(P, K, fixed_seasonal=False)

    res_f = run_filter(y, model, params)
    res_s = smoother(y, model, params)
    mu_f, s_f, _ = components_from_state(res_f["x_filt"], res_f["H"])
    mu_s, s_s, _ = components_from_state(res_s["x_smooth"], res_s["H"])
    sl = slice(test_start, len(y))
    filter_mu_rmse = rmse(mu_true[sl], mu_f[sl])
    filter_s_rmse = rmse(s_true[sl], s_f[sl])
    smooth_mu_rmse = rmse(mu_true[sl], mu_s[sl])
    smooth_s_rmse = rmse(s_true[sl], s_s[sl])

    # Future-perturbation test
    rng = np.random.default_rng(123)
    y_pert = y.copy()
    y_pert[TARGET + 1:] = y_pert[TARGET + 1:] + rng.normal(0.0, 5.0, size=len(y) - TARGET - 1)

    f1, p1 = forecast_from_past(y, ORIGIN, P, K, dict(max_iter=40))
    f2, p2 = forecast_from_past(y_pert, ORIGIN, P, K, dict(max_iter=40))

    # ex-post smoother change at ORIGIN when future is perturbed
    res_s_pert = smoother(y_pert, model, params)
    mu_s_pert, s_s_pert, _ = components_from_state(res_s_pert["x_smooth"], res_s_pert["H"])
    smoother_change_origin = abs(mu_s_pert[ORIGIN] - mu_s[ORIGIN])

    # global leaky DHR vs causal DHR
    g1 = global_leaky_dhr_forecast(y, TARGET, P, K)
    g2 = global_leaky_dhr_forecast(y_pert, TARGET, P, K)
    c1 = causal_dhr_forecast(y, TARGET, P, K)
    c2 = causal_dhr_forecast(y_pert, TARGET, P, K)

    # in-sample optimism of global DHR over the test region (all targets >= test_start)
    t = np.arange(len(y), dtype=float)
    S = harmonic_design(len(y), P, K, t0=0)
    X = np.column_stack([np.ones(len(y)), t, S])
    coef_all, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred_global = X @ coef_all
    global_mse_test = mse(y[test_start:], pred_global[test_start:])
    global_mae_test = mae(y[test_start:], pred_global[test_start:])
    tv_mse_test = mse(y[test_start:], res_f["pred_mean"][test_start:])
    tv_mae_test = mae(y[test_start:], res_f["pred_mean"][test_start:])

    # also verify a causal rolling DHR's one-step test MSE for comparison
    from tvs_core import dhr_sliding_forecasts
    pred_dhr = dhr_sliding_forecasts(y, P, K, test_start, window=240)
    dhr_mse_test = mse(y[test_start:], pred_dhr[test_start:])
    dhr_mae_test = mae(y[test_start:], pred_dhr[test_start:])

    out = dict(
        filter_component_mu_rmse=float(filter_mu_rmse),
        filter_component_s_rmse=float(filter_s_rmse),
        smoother_component_mu_rmse=float(smooth_mu_rmse),
        smoother_component_s_rmse=float(smooth_s_rmse),
        filter_forecast_at_target=f1,
        causal_pipeline_change_after_future_perturbation=float(abs(f2 - f1)),
        smoother_change_at_origin_after_future_perturbation=float(smoother_change_origin),
        global_leaky_dhr_forecast_target=g1,
        global_leaky_dhr_change_after_future_perturbation=float(abs(g2 - g1)),
        causal_dhr_forecast_target=c1,
        causal_dhr_change_after_future_perturbation=float(abs(c2 - c1)),
        global_dhr_test_mse=float(global_mse_test),
        global_dhr_test_mae=float(global_mae_test),
        tvs_test_mse=float(tv_mse_test),
        tvs_test_mae=float(tv_mae_test),
        causal_dhr_test_mse=float(dhr_mse_test),
        causal_dhr_test_mae=float(dhr_mae_test),
        origin=int(ORIGIN), target=int(TARGET),
    )
    with open(os.path.join(OUT, "leakage.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(k, v)
