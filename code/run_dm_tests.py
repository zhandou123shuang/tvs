"""Diebold-Mariano tests from saved one-step squared-error series."""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from baselines_extra import dm_test, combine_pvalues

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
BASELINES = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP"]


def to_array(se):
    return np.array([np.nan if v is None else float(v) for v in se], dtype=float)


if __name__ == "__main__":
    out = []
    # synthetic
    recs = json.load(open(os.path.join(OUT, "main_synthetic_v2.json")))
    kinds = sorted(set(r["kind"] for r in recs))
    seeds = sorted(set(r["seed"] for r in recs))
    for kind in kinds:
        for base in BASELINES:
            stats, pvals, signs, wins = [], [], [], 0
            mse_tvs, mse_base = [], []
            for seed in seeds:
                a_rec = next((r for r in recs if r["kind"] == kind and r["seed"] == seed and r["method"] == "TVS-KF"), None)
                b_rec = next((r for r in recs if r["kind"] == kind and r["seed"] == seed and r["method"] == base), None)
                if a_rec is None or b_rec is None:
                    continue
                a = to_array(a_rec["se"])
                b = to_array(b_rec["se"])
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() < 20:
                    continue
                dm, p = dm_test(a[m], b[m], lag=24)
                stats.append(dm)
                pvals.append(p)
                signs.append(np.sign(dm))
                if np.mean(a[m]) < np.mean(b[m]):
                    wins += 1
                mse_tvs.append(float(np.mean(a[m])))
                mse_base.append(float(np.mean(b[m])))
            if pvals:
                Z, pcomb = combine_pvalues(pvals, signs)
                out.append(dict(scope="synthetic", kind=kind, baseline=base,
                                mean_dm=float(np.mean(stats)), combined_z=float(Z),
                                combined_p=float(pcomb), n_seeds=len(pvals), wins=int(wins),
                                mse_tvs=float(np.mean(mse_tvs)), mse_base=float(np.mean(mse_base))))
                print(f"{kind:10s} TVS vs {base:13s} DM={np.mean(stats):7.3f} Z={Z:6.2f} p={pcomb:.2e} wins={wins}/{len(pvals)}")
    # real
    rrecs = json.load(open(os.path.join(OUT, "real_results_v2.json")))
    datasets = sorted(set(r["dataset"] for r in rrecs))
    for ds in datasets:
        a_rec = next((r for r in rrecs if r["dataset"] == ds and r["method"] == "TVS-KF"), None)
        if a_rec is None:
            continue
        P = int(a_rec["P"])
        for base in BASELINES:
            b_rec = next((r for r in rrecs if r["dataset"] == ds and r["method"] == base), None)
            if b_rec is None:
                continue
            a = to_array(a_rec["se"])
            b = to_array(b_rec["se"])
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() < 10:
                continue
            lag = min(max(1, P), max(1, m.sum() // 5))
            dm, p = dm_test(a[m], b[m], lag=lag)
            out.append(dict(scope="real", dataset=ds, baseline=base,
                            dm=float(dm), p=float(p),
                            mse_tvs=float(np.mean(a[m])), mse_base=float(np.mean(b[m])),
                            n=int(m.sum())))
            print(f"{ds:16s} TVS vs {base:13s} DM={dm:7.3f} p={p:.3f} "
                  f"MSE {np.mean(a[m]):.4f} vs {np.mean(b[m]):.4f}")
    with open(os.path.join(OUT, "dm_tests.json"), "w") as f:
        json.dump(out, f, indent=1)
