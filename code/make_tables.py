"""Generate final Markdown tables in order of appearance in the paper."""
import os
import json
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
recs = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
rrecs = json.load(open(os.path.join(RES, "real_results_v2.json")))
dm = json.load(open(os.path.join(RES, "dm_tests.json")))
sens = json.load(open(os.path.join(RES, "sensitivity.json")))
lk = json.load(open(os.path.join(RES, "leakage.json")))
dmh = json.load(open(os.path.join(RES, "dm_holm.json")))

kinds = ["stationary", "drift", "abrupt", "chirp", "robust"]
kname = {"stationary": "Stationary", "drift": "Drift", "abrupt": "Abrupt", "chirp": "Chirp", "robust": "Robust"}
methods = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP", "TVS-KF", "TVS-KF-R"]
mlabel = {"SeasonalNaive": "Seasonal naive", "LLT-KF": "LLT-KF", "FS-KF": "FS-KF",
          "DHR-W": "DHR-W", "ETS-HW": "ETS-HW", "DLinear": "DLinear", "MLP": "MLP",
          "TVS-KF": "TVS-KF", "TVS-KF-R": "TVS-KF-R",
          "PatchTST": "PatchTST", "N-BEATS": "N-BEATS",
          "Chronos-T5-Tiny (zero-shot)": "Chronos-Tiny"}
out = []


def cell(vals, fmt="{:.3f}"):
    return "—" if not vals else fmt.format(np.mean(vals)) + " ± " + fmt.format(np.std(vals))


# 1-3 synthetic
for key, title in [("mse", "表 1  合成数据一步预测 MSE（均值 ± 标准差，10 个随机种子）"),
                   ("ms_mse", "表 2  合成数据多步预测 MSE（h = 1..24，均值 ± 标准差，10 个随机种子）")]:
    out.append("**" + title + "**")
    out.append("")
    out.append("| 方法 | " + " | ".join(kname[k] for k in kinds) + " |")
    out.append("|---|" + "|".join(["---"] * len(kinds)) + "|")
    for m in methods:
        row = [cell([r[key] for r in recs if r["kind"] == k and r["method"] == m]) for k in kinds]
        out.append("| " + mlabel[m] + " | " + " | ".join(row) + " |")
    out.append("")

out.append("**表 3  分量恢复误差（RMSE）与 CRPS（均值，10 个种子）**")
out.append("")
out.append("| DGP | 方法 | 趋势 μ RMSE | 季节 s RMSE | CRPS（一步） | CRPS（多步） |")
out.append("|---|---|---|---|---|---|")
for k in kinds:
    for m in ["FS-KF", "TVS-KF", "TVS-KF-R"]:
        if m == "TVS-KF-R" and k != "robust":
            continue
        sub = [r for r in recs if r["kind"] == k and r["method"] == m]
        if not sub:
            continue
        def mean_of(key):
            vals = [r[key] for r in sub if r[key] is not None]
            return np.mean(vals) if vals else float("nan")
        out.append(f"| {kname[k]} | {mlabel[m]} | {mean_of('comp_mu_rmse'):.3f} | "
                   f"{mean_of('comp_s_rmse'):.3f} | {mean_of('crps'):.3f} | {mean_of('ms_crps'):.3f} |")
out.append("")

# 4 synthetic DM
out.append("**表 4  合成数据 Diebold–Mariano 检验：TVS-KF 相对各基线（10 种子平均 DM 与合并显著性）**")
out.append("")
dm_bases = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP"]
out.append("| DGP | " + " | ".join(mlabel[m] for m in dm_bases) + " |")
out.append("|---|" + "|".join(["---"] * len(dm_bases)) + "|")
for k in kinds:
    cells = []
    for b in dm_bases:
        r = next((x for x in dmh["synthetic"] if x.get("kind") == k and x["baseline"] == b), None)
        if r is None:
            cells.append("—")
            continue
        p = r["p_holm"]
        stars = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 5e-2 else ""))
        cells.append(f"{r['mean_dm']:.2f}{stars}")
    out.append(f"| {kname[k]} | " + " | ".join(cells) + " |")
out.append("")
out.append("注：负值表示 TVS-KF 损失更小；星号基于 Holm 校正后的 p 值（家族：5 DGP × 9 基线 = 45 个合并检验；本表展示 7 个主基线）。*** p<0.001，** p<0.01，* p<0.05。")
out.append("")

# 5 identifiability
ids = json.load(open(os.path.join(RES, "identifiability.json")))
out.append("**表 5  可识别性扫描结果（按分离比 $r$ 汇总，5 个种子）**")
out.append("")
out.append("| r | 趋势相对 RMSE | 季节相对 RMSE | 中位 $\\log_{10}(\\hat q_\\mu/\\hat q_s)$ |")
out.append("|---|---|---|---|")
for r in sorted(set(x["r"] for x in ids)):
    sub = [x for x in ids if x["r"] == r]
    for x in sub:
        x["lr"] = np.log10((x["q_mu"] + 1e-15) / (x["q_seas"] + 1e-15))
    out.append(f"| {r:.2f} | {np.mean([x['err_mu'] for x in sub]):.3f} ± {np.std([x['err_mu'] for x in sub]):.3f} | "
               f"{np.mean([x['err_s'] for x in sub]):.3f} ± {np.std([x['err_s'] for x in sub]):.3f} | "
               f"{np.median([x['lr'] for x in sub]):.2f} |")
out.append("")

# 6 K ablation
out.append("**表 6  谐波数量 $K$ 消融（3 个种子，一步 MSE 均值）**")
out.append("")
out.append("| K | Drift TVS-KF | Drift FS-KF | Chirp TVS-KF | Chirp FS-KF |")
out.append("|---|---|---|---|---|")
for K in [1, 2, 3, 4]:
    row = []
    for kind in ["drift", "chirp"]:
        for m in ["TVS-KF", "FS-KF"]:
            vals = [r["mse"] for r in sens if r["experiment"] == "k_ablation" and r["kind"] == kind
                    and r["K"] == K and r["method"] == m]
            row.append(f"{np.mean(vals):.3f}")
    out.append(f"| {K} | " + " | ".join(row) + " |")
out.append("")

# 7 SNR
out.append("**表 7  噪声水平（信噪比）敏感性（3 个种子，一步 MSE 均值）**")
out.append("")
out.append("| 噪声 σ | TVS-KF | FS-KF | DLinear | ETS-HW |")
out.append("|---|---|---|---|---|")
for noise in [0.25, 0.5, 1.0]:
    row = []
    for m in ["TVS-KF", "FS-KF", "DLinear", "ETS-HW"]:
        vals = [r["mse"] for r in sens if r["experiment"] == "snr" and r["noise"] == noise and r["method"] == m]
        row.append(f"{np.mean(vals):.3f}")
    out.append(f"| {noise:.2f} | " + " | ".join(row) + " |")
out.append("")

# 8 leakage
out.append("**表 8  泄漏诊断结果**")
out.append("")
out.append("| 诊断项 | 数值 |")
out.append("|---|---|")
items = [
    ("因果滤波分量 RMSE（趋势 μ）", lk["filter_component_mu_rmse"]),
    ("事后平滑器分量 RMSE（趋势 μ）", lk["smoother_component_mu_rmse"]),
    ("因果滤波分量 RMSE（季节 s）", lk["filter_component_s_rmse"]),
    ("事后平滑器分量 RMSE（季节 s）", lk["smoother_component_s_rmse"]),
    ("因果 TVS 流程的未来扰动变化（应为 0）", lk["causal_pipeline_change_after_future_perturbation"]),
    ("因果 DHR 的未来扰动变化（应为 0）", lk["causal_dhr_change_after_future_perturbation"]),
    ("事后平滑器在原点处的未来扰动变化", lk["smoother_change_at_origin_after_future_perturbation"]),
    ("全样本 DHR 的未来扰动变化", lk["global_leaky_dhr_change_after_future_perturbation"]),
]
for a, b in items:
    out.append(f"| {a} | {b:.4f} |")
out.append("")

# 9-10 real tables
real_methods = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP", "TVS-KF"]
ds_order = ["airline", "car_sales", "a10", "usmelec", "ausbeer", "qcement", "nottem",
            "bike_sharing", "elecdemand_daily", "UKgas", "USAccDeaths"]
ds_name = {"airline": "Airline", "car_sales": "Car sales", "a10": "A10", "usmelec": "US elec.",
           "ausbeer": "Beer", "qcement": "Cement", "nottem": "Nottem",
           "bike_sharing": "Bike", "elecdemand_daily": "ElecDem", "UKgas": "UKgas",
           "USAccDeaths": "AccDeaths"}


def real_table(metric, title):
    lines = ["**" + title + "**", ""]
    lines.append("| 数据集 (T) | " + " | ".join(mlabel[m] for m in real_methods) + " |")
    lines.append("|---|" + "|".join(["---"] * len(real_methods)) + "|")
    ranks = {m: [] for m in real_methods}
    for ds in ds_order:
        row_recs = {m: next((r for r in rrecs if r["dataset"] == ds and r["method"] == m), None)
                    for m in real_methods}
        T = row_recs["TVS-KF"]["T"]
        vals = {m: row_recs[m][metric] for m in real_methods}
        best = min(vals.values())
        cells = []
        for m in real_methods:
            v = vals[m]
            cells.append(f"**{v:.4f}**" if abs(v - best) < 1e-12 else f"{v:.4f}")
        lines.append(f"| {ds_name[ds]} ({T}) | " + " | ".join(cells) + " |")
        for rank, (m, v) in enumerate(sorted(vals.items(), key=lambda kv: kv[1]), start=1):
            ranks[m].append(rank)
    lines.append("| 平均排名↓ | " + " | ".join(f"{np.mean(ranks[m]):.2f}" for m in real_methods) + " |")
    lines.append("")
    return lines


out.extend(real_table("mse", "表 9  真实数据一步预测 MSE（标准化对数/原始尺度；每行最优加粗）"))
out.extend(real_table("ms_mse", "表 10  真实数据多步预测 MSE（h = 1 个完整周期；每行最优加粗）"))

# 11 real DM summary
out.append("**表 11  真实数据一步 DM 检验汇总（TVS-KF 相对各基线，11 个数据集；Holm 校正）**")
out.append("")
out.append("| 基线 | TVS 显著更好 | TVS 显著更差 | 不显著 | 平均 MSE 变化（%） |")
out.append("|---|---|---|---|---|")
real_bases = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP",
              "PatchTST", "N-BEATS", "Chronos-T5-Tiny (zero-shot)"]
for b in real_bases:
    sub = [x for x in dmh["real"] if x["baseline"] == b]
    better = sum(1 for x in sub if x["sig"] and x["dm"] < 0)
    worse = sum(1 for x in sub if x["sig"] and x["dm"] > 0)
    ns = len(sub) - better - worse
    rel = np.mean([(x["mse_tvs"] - x["mse_base"]) / x["mse_base"] * 100.0 for x in sub]) if sub else float("nan")
    bl = "Chronos-Tiny" if b.startswith("Chronos") else mlabel[b]
    out.append(f"| {bl} | {better} | {worse} | {ns} | {rel:+.1f} |")
out.append("")
out.append("注：Holm 校正作用于 11 个数据集 × 10 个基线 = 110 个一步 DM 检验；该表仅给出一阶预测检验结果，不覆盖多步预测。")
out.append("")

text = "\n".join(out)
with open(os.path.join(RES, "tables.md"), "w", encoding="utf-8") as f:
    f.write(text)
print("written tables.md", len(text))
