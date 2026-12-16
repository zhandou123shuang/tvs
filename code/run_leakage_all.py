"""Apply the future-perturbation invariance test to all 11 forecasting methods."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import (TVSModel, run_filter, smoother, fit_hyperparams,
                      components_from_state, harmonic_design, dhr_sliding_forecasts)
from baselines_extra import holtwinters_forecasts, fit_hw_params, dlinear_forecasts, mlp_forecasts
from deep_baselines import deep_forecasts
from synth import gen_benchmark

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
P, K = 24, 2
ORIGIN = 800
TARGET = ORIGIN + 1

TOL = 1e-6


def kf_pred(y, target, P, K, mode):
    yt = np.asarray(y[:target], dtype=float)   # observations through target-1 (causal)
    if mode == "LLT":
        model = TVSModel(P, 0, True)
        params = fit_hyperparams(yt, P, 0, fixed_seasonal=True, model=model, max_iter=40)
    elif mode == "FS":
        model = TVSModel(P, K, True)
        params = fit_hyperparams(yt, P, K, fixed_seasonal=True, model=model, max_iter=40)
    else:
        model = TVSModel(P, K, False)
        params = fit_hyperparams(yt, P, K, fixed_seasonal=False, model=model, max_iter=40)
    res = run_filter(np.asarray(y, dtype=float), model, params)
    return float(res["pred_mean"][target])


def run():
    d = gen_benchmark(0, kind="drift", P=P, T=1200)
    y = d["y"].copy()
    rng = np.random.default_rng(123)
    y_pert = y.copy()
    y_pert[TARGET + 1:] = y_pert[TARGET + 1:] + rng.normal(0.0, 5.0, size=len(y) - TARGET - 1)
    recs = []

    def add(method, f1, f2, category="causal", note=""):
        change = float(abs(f2 - f1))
        recs.append(dict(method=method, category=category, forecast_original=float(f1),
                         forecast_perturbed=float(f2), change=change,
                         pass_invariance=bool(change <= TOL), note=note))
        print(f"{method:18s} change={change:.3e} {'PASS' if change <= TOL else 'FAIL'}", flush=True)

    # 1 seasonal naive
    add("Seasonal naive", y[TARGET - P], y_pert[TARGET - P])
    # 2-4 state-space KF methods
    for mode, name in [("LLT", "LLT-KF"), ("FS", "FS-KF"), ("TVS", "TVS-KF")]:
        t0 = time.time()
        add(name, kf_pred(y, TARGET, P, K, mode), kf_pred(y_pert, TARGET, P, K, mode),
            note=f"fit on y[:{TARGET}]")
    # 5 DHR-W
    p1 = dhr_sliding_forecasts(y, P, K, TARGET, window=240)
    p2 = dhr_sliding_forecasts(y_pert, P, K, TARGET, window=240)
    add("DHR-W (causal)", p1[TARGET], p2[TARGET])
    # 6 ETS-HW
    params = fit_hw_params(y[:TARGET], P)
    p1, _, _ = holtwinters_forecasts(y, P, TARGET, 24, [ORIGIN], train_end=TARGET, params=params)
    p2, _, _ = holtwinters_forecasts(y_pert, P, TARGET, 24, [ORIGIN], train_end=TARGET, params=params)
    add("ETS-HW", p1[TARGET], p2[TARGET])
    # 7 DLinear
    p1, _, _ = dlinear_forecasts(y, P, TARGET, 24, [ORIGIN])
    p2, _, _ = dlinear_forecasts(y_pert, P, TARGET, 24, [ORIGIN])
    add("DLinear", p1[TARGET], p2[TARGET])
    # 8 MLP
    p1, _, _ = mlp_forecasts(y, P, TARGET, 24, [ORIGIN], seed=0)
    p2, _, _ = mlp_forecasts(y_pert, P, TARGET, 24, [ORIGIN], seed=0)
    add("MLP", p1[TARGET], p2[TARGET])
    # 9-10 deep models
    for mn in ["PatchTST", "N-BEATS"]:
        _, m1, _ = deep_forecasts(y, TARGET, 24, P, [ORIGIN], model_name=mn, L=168,
                                  seed=0, max_epochs=15, stride=2)
        _, m2, _ = deep_forecasts(y_pert, TARGET, 24, P, [ORIGIN], model_name=mn, L=168,
                                  seed=0, max_epochs=15, stride=2)
        add(mn, m1[0, 0], m2[0, 0], note="train_end=TARGET, L=168")
    # 11 Chronos zero-shot
    try:
        import torch
        from chronos_baseline import chronos_forecast, build_contexts
        contexts = build_contexts(y, [ORIGIN], min(512, TARGET))
        torch.manual_seed(1234)
        c1 = chronos_forecast(contexts, 1, num_samples=5, batch_size=1)[0, 0]
        contexts2 = build_contexts(y_pert, [ORIGIN], min(512, TARGET))
        torch.manual_seed(1234)
        c2 = chronos_forecast(contexts2, 1, num_samples=5, batch_size=1)[0, 0]
        add("Chronos-Tiny", c1, c2, note="zero-shot, fixed RNG seed")
    except Exception as e:
        print("Chronos test skipped:", type(e).__name__, e, flush=True)

    # leaky controls (expected to fail)
    # global DHR uses all observations
    t = np.arange(len(y), dtype=float)
    S = harmonic_design(len(y), P, K, t0=0)
    X = np.column_stack([np.ones(len(y)), t, S])
    def global_dhr(x):
        coef, *_ = np.linalg.lstsq(X, x, rcond=None)
        xt = np.concatenate([[1.0, float(TARGET)], S[TARGET]])
        return float(xt @ coef)
    add("Global DHR (leaky control)", global_dhr(y), global_dhr(y_pert), category="leaky",
        note="uses all observations incl. future")
    # RTS smoother at ORIGIN
    params = fit_hyperparams(y[:TARGET], P, K, fixed_seasonal=False, max_iter=40)
    model = TVSModel(P, K, False)
    rs1 = smoother(y, model, params)
    mu1, _, _ = components_from_state(rs1["x_smooth"], rs1["H"])
    rs2 = smoother(y_pert, model, params)
    mu2, _, _ = components_from_state(rs2["x_smooth"], rs2["H"])
    add("RTS smoother (leaky control)", mu1[ORIGIN], mu2[ORIGIN], category="leaky",
        note="smoothed state at origin changes with future")

    json.dump(recs, open(os.path.join(OUT, "leakage_all.json"), "w"), indent=1)
    n_pass = sum(1 for r in recs if r["category"] == "causal" and r["pass_invariance"])
    n_causal = sum(1 for r in recs if r["category"] == "causal")
    print(f"causal methods passing: {n_pass}/{n_causal}", flush=True)


if __name__ == "__main__":
    run()
