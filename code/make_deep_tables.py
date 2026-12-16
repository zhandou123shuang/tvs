"""Generate Tables 12-14: deep/foundation baselines and large-scale benchmark."""
import os
import json
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
main = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
deep_s = json.load(open(os.path.join(RES, "deep_synthetic.json")))
real = json.load(open(os.path.join(RES, "real_results_v2.json")))
deep_r = json.load(open(os.path.join(RES, "deep_real.json")))
chron = json.load(open(os.path.join(RES, "chronos_real.json")))
large = json.load(open(os.path.join(RES, "large_scale.json")))
chron_l = json.load(open(os.path.join(RES, "chronos_large.json")))
ar = json.load(open(os.path.join(RES, "large_scale_ar.json")))

kinds = ["stationary", "drift", "abrupt", "chirp", "robust"]
kname = {"stationary": "Stationary", "drift": "Drift", "abrupt": "Abrupt", "chirp": "Chirp", "robust": "Robust"}
out = []

# Table 12
out.append("**表 12  合成数据深度基线对比（每格：一步 MSE / 多步 MSE，10 个种子均值；PatchTST/N-BEATS 为紧凑实现）**")
out.append("")
out.append("| 方法 | " + " | ".join(kname[k] for k in kinds) + " |")
out.append("|---|" + "|".join(["---"] * len(kinds)) + "|")


def get_synth(recs, kind, method, key):
    return float(np.mean([r[key] for r in recs if r.get("kind") == kind and r.get("method") == method]))


for method in ["DLinear", "PatchTST", "N-BEATS", "TVS-KF"]:
    row = []
    for k in kinds:
        recs = deep_s if method in ("PatchTST", "N-BEATS") else main
        row.append(f"{get_synth(recs, k, method, 'mse'):.3f} / {get_synth(recs, k, method, 'ms_mse'):.3f}")
    out.append("| " + method + " | " + " | ".join(row) + " |")
out.append("")

# Table 13
out.append("**表 13  真实数据深度/基础模型子集对比（每格：一步 MSE / 多步 MSE；仅含 5 种方法，不能与表 9/10 的全方法排名并列解读）**")
out.append("")
methods_real = ["DLinear", "PatchTST", "N-BEATS", "Chronos-T5-Tiny (zero-shot)", "TVS-KF"]
mlabel = {"DLinear": "DLinear", "PatchTST": "PatchTST", "N-BEATS": "N-BEATS",
          "Chronos-T5-Tiny (zero-shot)": "Chronos-Tiny", "TVS-KF": "TVS-KF"}
ds_order = ["airline", "car_sales", "a10", "usmelec", "ausbeer", "qcement", "nottem",
            "bike_sharing", "elecdemand_daily", "UKgas", "USAccDeaths"]
ds_name = {"airline": "Airline", "car_sales": "Car sales", "a10": "A10", "usmelec": "US elec.",
           "ausbeer": "Beer", "qcement": "Cement", "nottem": "Nottem", "bike_sharing": "Bike",
           "elecdemand_daily": "ElecDem", "UKgas": "UKgas", "USAccDeaths": "AccDeaths"}
out.append("| 数据集 | " + " | ".join(mlabel[m] for m in methods_real) + " |")
out.append("|---|" + "|".join(["---"] * len(methods_real)) + "|")
for ds in ds_order:
    row = []
    for m in methods_real:
        if m in ("PatchTST", "N-BEATS"):
            r = next(x for x in deep_r if x["dataset"] == ds and x["method"] == m)
        elif m.startswith("Chronos"):
            r = next(x for x in chron if x["dataset"] == ds)
        else:
            r = next(x for x in real if x["dataset"] == ds and x["method"] == m)
        row.append(f"{r['mse']:.4f} / {r['ms_mse']:.4f}")
    out.append(f"| {ds_name[ds]} | " + " | ".join(row) + " |")
out.append("")

# Table 14
out.append("**表 14  大尺度小时级多季节真实数据 ElecDemand（T=8760）**")
out.append("")
out.append("| 方法 | 一步 MSE | 多步 MSE（h=1..24，145 个日原点） |")
out.append("|---|---|---|")
large_order = ["TVS-Multi", "FS-Multi", "DHR-Multi", "DLinear", "PatchTST", "N-BEATS",
               "Chronos-T5-Tiny (zero-shot)", "SeasonalNaive-Weekly"]
large_order = ["TVS-Multi", "TVS-Multi-AR1"] + [m for m in large_order if m != "TVS-Multi"]
for m in large_order:
    if m == "Chronos-T5-Tiny (zero-shot)":
        r = chron_l[0]
        out.append(f"| Chronos-Tiny | — | {r['ms_mse']:.4f} |")
    elif m == "TVS-Multi-AR1":
        r = ar[0]
        out.append(f"| TVS-Multi-AR1 | {r['mse']:.4f} | {r['ms_mse']:.4f} |")
    else:
        r = next(x for x in large if x["method"] == m)
        out.append(f"| {m} | {r['mse']:.4f} | {r['ms_mse']:.4f} |")
out.append("")

text = "\n".join(out)
open(os.path.join(RES, "tables_deep.md"), "w", encoding="utf-8").write(text)
print(text)
