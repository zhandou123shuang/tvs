"""Train PatchTST and N-BEATS from scratch on all synthetic benchmark series."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import mse, mae
from deep_baselines import deep_forecasts
from synth import gen_benchmark

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def se_list(y_true, y_pred):
    return [float((a - b) ** 2) if (np.isfinite(a) and np.isfinite(b)) else None
            for a, b in zip(y_true, y_pred)]


if __name__ == "__main__":
    KINDS = ["stationary", "drift", "abrupt", "chirp", "robust"]
    SEEDS = list(range(10))
    P, H = 24, 24
    records = []
    t_all = time.time()
    for kind in KINDS:
        for seed in SEEDS:
            d = gen_benchmark(seed, kind=kind, P=P, T=1200)
            y = d["y"]
            ts = d["test_start"]
            T = d["T"]
            origins = list(range(ts, T - H))
            Y = np.array([[y[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
            for mi, model_name in enumerate(["PatchTST", "N-BEATS"]):
                pred, means, info = deep_forecasts(y, ts, H, P, origins, model_name=model_name, seed=seed * 10 + mi,
                                                   max_epochs=50)
                rec = dict(kind=kind, seed=seed, method=model_name,
                           mse=float(mse(y[ts:], pred[ts:])), mae=float(mae(y[ts:], pred[ts:])), crps=None,
                           ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None,
                           se=se_list(y[ts:], pred[ts:]), info=info)
                records.append(rec)
                print(f"{kind:10s} seed{seed} {model_name:8s} 1step {rec['mse']:.4f} ms {rec['ms_mse']:.4f} "
                      f"({info.get('epochs')} ep, {info.get('seconds', 0):.1f}s)", flush=True)
                json.dump(records, open(os.path.join(OUT, "deep_synthetic.json"), "w"), indent=1)
    print("done in %.1fs" % (time.time() - t_all))
