"""Train PatchTST and N-BEATS from scratch on the 11 real datasets."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tvs_core import mse, mae
from deep_baselines import deep_forecasts, choose_lookback
from run_real import DATASETS, load_dataset

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def se_list(y_true, y_pred):
    return [float((a - b) ** 2) if (np.isfinite(a) and np.isfinite(b)) else None
            for a, b in zip(y_true, y_pred)]


if __name__ == "__main__":
    records = []
    t_all = time.time()
    for cfg in DATASETS:
        name = cfg["name"]
        y_raw, y, z, train = load_dataset(cfg)
        T = len(z)
        P, K, H = cfg["P"], cfg["K"], cfg["H"]
        origins = list(range(train, T - H))
        Y = np.array([[z[t + h] if t + h < T else np.nan for h in range(1, H + 1)] for t in origins])
        L = choose_lookback(P, train, H)
        for mi, model_name in enumerate(["PatchTST", "N-BEATS"]):
            pred, means, info = deep_forecasts(z, train, H, P, origins, model_name=model_name, L=L,
                                               seed=123 + mi, max_epochs=50)
            rec = dict(dataset=name, method=model_name, train=int(train), T=int(T), P=P, K=K,
                       mse=float(mse(z[train:], pred[train:])), mae=float(mae(z[train:], pred[train:])), crps=None,
                       ms_mse=float(mse(Y, means)), ms_mae=float(mae(Y, means)), ms_crps=None,
                       se=se_list(z[train:], pred[train:]), info=info)
            records.append(rec)
            print(f"{name:16s} {model_name:8s} 1step {rec['mse']:.4f} ms {rec['ms_mse']:.4f} "
                  f"({info.get('L')} L, {info.get('epochs')} ep, {info.get('seconds', 0):.1f}s)", flush=True)
            json.dump(records, open(os.path.join(OUT, "deep_real.json"), "w"), indent=1)
    print("done in %.1fs" % (time.time() - t_all))
