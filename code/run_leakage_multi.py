"""Multi-origin future-perturbation invariance test: 10 origins x 3 series x all methods."""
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
from run_real import DATASETS, load_dataset

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-6


def causal_methods_for_series(y, train, P, K, H, origins, noise=5.0, seed=2026):
    """Return list of (origin, y_pert) for the given series."""
    rng = np.random.default_rng(seed)
    out = []
    for o in origins:
        target = o + 1
        yp = y.copy()
        yp[target + 1:] = yp[target + 1:] + rng.normal(0.0, noise, size=len(y) - target - 1)
        out.append((o, yp))
    return out


def main():
    t_all = time.time()
    # synthetic series
    series = []
    for kind in ["drift", "abrupt"]:
        d = gen_benchmark(0, kind=kind, P=24, T=1200)
        series.append(dict(name=kind, y=d["y"], train=d["test_start"], P=24, K=2, H=24,
                           origins=sorted(np.random.default_rng(100 + len(series)).choice(
                               np.arange(d["test_start"], len(d["y"]) - 24), size=10, replace=False))))
    # one real series: ElecDemand daily
    cfg = next(c for c in DATASETS if c["name"] == "elecdemand_daily")
    _, _, z, train = load_dataset(cfg)
    series.append(dict(name="elecdemand_daily", y=z, train=train, P=cfg["P"], K=cfg["K"], H=cfg["H"],
                       origins=sorted(np.random.default_rng(102).choice(
                           np.arange(train, len(z) - cfg["H"]), size=10, replace=False))))

    records = []
    for S in series:
        y = np.asarray(S["y"], dtype=float)
        train, P, K, H = S["train"], S["P"], S["K"], S["H"]
        T = len(y)
        origins = list(S["origins"])
        perts = causal_methods_for_series(y, train, P, K, H, origins)
        print(f"== {S['name']} T={T} train={train} origins={origins}", flush=True)

        # fit KF params once on the training segment
        kf_models = {}
        for mode in ["LLT", "FS", "TVS"]:
            if mode == "LLT":
                m = TVSModel(P, 0, True)
                p = fit_hyperparams(y[:train], P, 0, fixed_seasonal=True, model=m, max_iter=40)
            elif mode == "FS":
                m = TVSModel(P, K, True)
                p = fit_hyperparams(y[:train], P, K, fixed_seasonal=True, model=m, max_iter=40)
            else:
                m = TVSModel(P, K, False)
                p = fit_hyperparams(y[:train], P, K, fixed_seasonal=False, model=m, max_iter=40)
            kf_models[mode] = (m, p)
        # ETS once
        hw_params = fit_hw_params(y[:train], P)

        def record(method, origin, target, f1, f2, category="causal"):
            change = float(abs(f2 - f1))
            rec = dict(series=S["name"], method=method, category=category, origin=int(origin),
                       target=int(target), forecast_original=float(f1), forecast_perturbed=float(f2),
                       change=change, pass_invariance=bool(change <= TOL))
            records.append(rec)

        for (o, yp) in perts:
            target = o + 1
            # seasonal naive
            record("Seasonal naive", o, target, y[target - P], yp[target - P])
            # KF methods
            for mode, name in [("LLT", "LLT-KF"), ("FS", "FS-KF"), ("TVS", "TVS-KF")]:
                m, p = kf_models[mode]
                f1 = float(run_filter(y, m, p)["pred_mean"][target])
                f2 = float(run_filter(yp, m, p)["pred_mean"][target])
                record(name, o, target, f1, f2)
            # DHR
            f1 = float(dhr_sliding_forecasts(y, P, K, target, window=min(240, max(2 * P, 40)))[target])
            f2 = float(dhr_sliding_forecasts(yp, P, K, target, window=min(240, max(2 * P, 40)))[target])
            record("DHR-W (causal)", o, target, f1, f2)
            # ETS
            f1 = float(holtwinters_forecasts(y, P, train, H, [o], train_end=train, params=hw_params)[0][target])
            f2 = float(holtwinters_forecasts(yp, P, train, H, [o], train_end=train, params=hw_params)[0][target])
            record("ETS-HW", o, target, f1, f2)
            # DLinear / MLP
            f1 = float(dlinear_forecasts(y, P, train, H, [o])[0][target])
            f2 = float(dlinear_forecasts(yp, P, train, H, [o])[0][target])
            record("DLinear", o, target, f1, f2)
            f1 = float(mlp_forecasts(y, P, train, H, [o], epochs=100, seed=0)[0][target])
            f2 = float(mlp_forecasts(yp, P, train, H, [o], epochs=100, seed=0)[0][target])
            record("MLP", o, target, f1, f2)
            # deep models (reduced epochs for the repeated test)
            L = min(168, max(48, train - H - 20))
            for mn in ["PatchTST", "N-BEATS"]:
                _, m1, _ = deep_forecasts(y, train, H, P, [o], model_name=mn, L=L, seed=0,
                                          max_epochs=10, stride=2)
                _, m2, _ = deep_forecasts(yp, train, H, P, [o], model_name=mn, L=L, seed=0,
                                          max_epochs=10, stride=2)
                record(mn, o, target, float(m1[0, 0]), float(m2[0, 0]))
            # Chronos
            try:
                import torch
                from chronos_baseline import chronos_forecast, build_contexts
                ctx_len = min(512, train)
                torch.manual_seed(1234)
                c1 = float(chronos_forecast(build_contexts(y, [o], ctx_len), 1, num_samples=5, batch_size=1)[0, 0])
                torch.manual_seed(1234)
                c2 = float(chronos_forecast(build_contexts(yp, [o], ctx_len), 1, num_samples=5, batch_size=1)[0, 0])
                record("Chronos-Tiny", o, target, c1, c2)
            except Exception as e:
                print("chronos skipped", e, flush=True)
            # leaky controls
            t_all_idx = np.arange(T, dtype=float)
            Sd = harmonic_design(T, P, K, t0=0)
            X = np.column_stack([np.ones(T), t_all_idx, Sd])
            def gd(x):
                coef, *_ = np.linalg.lstsq(X, x, rcond=None)
                xt = np.concatenate([[1.0, float(target)], Sd[target]])
                return float(xt @ coef)
            record("Global DHR (leaky control)", o, target, gd(y), gd(yp), category="leaky")
            m, p = kf_models["TVS"]
            mu1, _, _ = components_from_state(smoother(y, m, p)["x_smooth"], m.H(T))
            mu2, _, _ = components_from_state(smoother(yp, m, p)["x_smooth"], m.H(T))
            record("RTS smoother (leaky control)", o, target, float(mu1[o]), float(mu2[o]), category="leaky")
        print(f"  done {S['name']} elapsed {time.time()-t_all:.1f}s", flush=True)

    # summary
    methods = sorted(set(r["method"] for r in records))
    summary = []
    for m in methods:
        sub = [r for r in records if r["method"] == m]
        summary.append(dict(method=m, pass_rate=float(np.mean([r["pass_invariance"] for r in sub])),
                            passes=int(sum(r["pass_invariance"] for r in sub)), n=len(sub),
                            category=sub[0]["category"]))
    out = dict(records=records, summary=summary)
    json.dump(out, open(os.path.join(OUT, "leakage_multi.json"), "w"), indent=1)
    for s in summary:
        print(f"{s['method']:28s} {s['passes']}/{s['n']} {s['category']}", flush=True)
    print("all done", time.time() - t_all, flush=True)


if __name__ == "__main__":
    main()
