"""Decision-oriented evaluation on saved real-data predictions: asymmetric absolute loss."""
import os
import sys
import json
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
METHODS = ["TVS-KF", "FS-KF", "LLT-KF", "SeasonalNaive", "DHR-W", "ETS-HW", "DLinear"]


def asymmetric_loss(y, pred, under_weight=3.0):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    m = np.isfinite(y) & np.isfinite(pred)
    y = y[m]
    pred = pred[m]
    under = np.maximum(y - pred, 0.0)
    over = np.maximum(pred - y, 0.0)
    return float(np.mean(under_weight * under + over))


if __name__ == "__main__":
    rrecs = json.load(open(os.path.join(RES, "real_results_v2.json")))
    datasets = sorted(set(r["dataset"] for r in rrecs))
    rows = []
    for name in datasets:
        npz = np.load(os.path.join(RES, f"real2_{name}.npz"), allow_pickle=True)
        z = npz["z"]
        train = int(npz["train"])
        y = z[train:]
        row = dict(dataset=name)
        for m in METHODS:
            key = f"pred_{m}"
            if key in npz:
                row[m] = asymmetric_loss(y, npz[key][train:])
        rows.append(row)
    # average rank (lower loss -> better); smaller rank is better
    valid = {m: [] for m in METHODS}
    for row in rows:
        vals = {m: row[m] for m in METHODS if m in row and np.isfinite(row[m])}
        order = sorted(vals.items(), key=lambda kv: kv[1])
        for rank, (m, _) in enumerate(order, start=1):
            valid[m].append(rank)
    summary = {m: dict(mean_rank=float(np.mean(valid[m])), n=len(valid[m])) for m in METHODS if valid[m]}
    out = dict(rows=rows, summary=summary, under_weight=3.0)
    json.dump(out, open(os.path.join(RES, "decision_eval.json"), "w"), indent=1)
    print("average asymmetric-loss rank (lower is better):")
    for m, s in summary.items():
        print(f"  {m:14s} mean rank {s['mean_rank']:.2f} over {s['n']} datasets")
    for row in rows:
        print(row["dataset"], {k: round(v, 4) for k, v in row.items() if k != "dataset"})
