"""Recompute real-data DM tests incl. deep/foundation baselines and apply Holm correction."""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from baselines_extra import dm_test, combine_pvalues

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")


def arr(se):
    return np.array([np.nan if v is None else float(v) for v in se], dtype=float)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (preserves order)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (n - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


main = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
deep_s = json.load(open(os.path.join(RES, "deep_synthetic.json")))
dm_old = json.load(open(os.path.join(RES, "dm_tests.json")))
real = json.load(open(os.path.join(RES, "real_results_v2.json")))
deep_r = json.load(open(os.path.join(RES, "deep_real.json")))
chron = json.load(open(os.path.join(RES, "chronos_real.json")))

# ---------- real tests ----------
real_tests = []
# existing main baselines
for x in dm_old:
    if x["scope"] == "real":
        real_tests.append(dict(dataset=x["dataset"], baseline=x["baseline"], dm=x["dm"], p=x["p"],
                               mse_tvs=x["mse_tvs"], mse_base=x["mse_base"]))
# deep/foundation vs TVS
ds_list = sorted(set(r["dataset"] for r in real))
for name in ds_list:
    a = next(r for r in real if r["dataset"] == name and r["method"] == "TVS-KF")
    A = arr(a["se"]); P = int(a["P"])
    for base in ["PatchTST", "N-BEATS", "Chronos-T5-Tiny (zero-shot)"]:
        if base.startswith("Chronos"):
            b = next(r for r in chron if r["dataset"] == name)
        else:
            b = next(r for r in deep_r if r["dataset"] == name and r["method"] == base)
        B = arr(b["se"]); m = np.isfinite(A) & np.isfinite(B)
        lag = min(max(1, P), max(1, m.sum() // 5))
        dm_s, p = dm_test(A[m], B[m], lag=lag)
        real_tests.append(dict(dataset=name, baseline=base, dm=float(dm_s), p=float(p),
                               mse_tvs=float(np.mean(A[m])), mse_base=float(np.mean(B[m]))))
p_list = [max(t["p"], 1e-300) for t in real_tests]
adj_list = holm(p_list)
for t, pa in zip(real_tests, adj_list):
    t["p_holm"] = float(pa)
    t["sig"] = bool(pa < 0.05)

# ---------- synthetic tests: baseline x DGP combined across 10 seeds ----------
syn_tests = []
kinds = ["stationary", "drift", "abrupt", "chirp", "robust"]
for kind in kinds:
    for base in ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP"]:
        stats, ps, signs = [], [], []
        wins = 0
        for seed in range(10):
            a = next(r for r in main if r["kind"] == kind and r["seed"] == seed and r["method"] == "TVS-KF")
            b = next(r for r in main if r["kind"] == kind and r["seed"] == seed and r["method"] == base)
            A = arr(a["se"]); B = arr(b["se"]); m = np.isfinite(A) & np.isfinite(B)
            dm_s, p = dm_test(A[m], B[m], lag=24)
            stats.append(dm_s); ps.append(p); signs.append(np.sign(dm_s))
            wins += int(np.mean(A[m]) < np.mean(B[m]))
        Z, pc = combine_pvalues(ps, signs)
        syn_tests.append(dict(kind=kind, baseline=base, mean_dm=float(np.mean(stats)),
                              combined_z=float(Z), p=float(pc), wins=wins))
    for base in ["PatchTST", "N-BEATS"]:
        stats, ps, signs = [], [], []
        wins = 0
        for seed in range(10):
            a = next(r for r in main if r["kind"] == kind and r["seed"] == seed and r["method"] == "TVS-KF")
            b = next(r for r in deep_s if r["kind"] == kind and r["seed"] == seed and r["method"] == base)
            A = arr(a["se"]); B = arr(b["se"]); m = np.isfinite(A) & np.isfinite(B)
            dm_s, p = dm_test(A[m], B[m], lag=24)
            stats.append(dm_s); ps.append(p); signs.append(np.sign(dm_s))
            wins += int(np.mean(A[m]) < np.mean(B[m]))
        Z, pc = combine_pvalues(ps, signs)
        syn_tests.append(dict(kind=kind, baseline=base, mean_dm=float(np.mean(stats)),
                              combined_z=float(Z), p=float(pc), wins=wins))
ps_list = [max(t["p"], 1e-300) for t in syn_tests]
adj_s = holm(ps_list)
for t, pa in zip(syn_tests, adj_s):
    t["p_holm"] = float(pa)
    t["sig"] = bool(pa < 0.05)

json.dump(dict(real=real_tests, synthetic=syn_tests), open(os.path.join(RES, "dm_holm.json"), "w"), indent=1)

print("REAL Holm counts (baseline: better/worse/ns):")
for base in sorted(set(t["baseline"] for t in real_tests)):
    sub = [t for t in real_tests if t["baseline"] == base]
    better = sum(1 for t in sub if t["sig"] and t["dm"] < 0)
    worse = sum(1 for t in sub if t["sig"] and t["dm"] > 0)
    print(f"  {base:28s} {better}/{worse}/{len(sub)-better-worse}")
print("SYN Holm significant p<0.05:")
for t in syn_tests:
    if t["sig"]:
        print(f"  {t['kind']:10s} {t['baseline']:8s} dm {t['mean_dm']:.2f} p_holm {t['p_holm']:.2e} wins {t['wins']}/10")
