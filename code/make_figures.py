"""Generate all figures for the revised paper."""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from plot_utils import Figure, COLORS
from tvs_core import TVSModel, run_filter, components_from_state
from synth import gen_benchmark

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
C = COLORS


def find_record(recs, **kw):
    for r in recs:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    raise KeyError(kw)


def fig1_example():
    recs = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
    d = gen_benchmark(0, kind="drift")
    y = d["y"]
    t = np.arange(len(y))
    test_start = d["test_start"]
    P = d["P"]
    K = 2
    p_tvs = find_record(recs, kind="drift", seed=0, method="TVS-KF")["params"]
    p_fs = find_record(recs, kind="drift", seed=0, method="FS-KF")["params"]
    res_t = run_filter(y, TVSModel(P, K, False), p_tvs)
    res_f = run_filter(y, TVSModel(P, K, True), p_fs)
    mu_t, s_t, _ = components_from_state(res_t["x_filt"], res_t["H"])
    mu_f, s_f, _ = components_from_state(res_f["x_filt"], res_f["H"])
    amp_t = np.sqrt(res_t["x_filt"][:, 2] ** 2 + res_t["x_filt"][:, 3] ** 2)
    amp_f = np.sqrt(res_f["x_filt"][:, 2] ** 2 + res_f["x_filt"][:, 3] ** 2)

    fig = Figure(1900, 1300)
    cells = [(0, 0, 950, 650), (950, 0, 1900, 650), (0, 650, 950, 1300), (950, 650, 1900, 1300)]
    fig.panel(cells[0],
              series=[dict(x=t, y=y, color=C["black"], label="y", width=2)],
              title="(a) Series (drift DGP, seed 0)", xlabel="time index", ylabel="value",
              shade=[(test_start, len(y), (240, 245, 255))],
              vlines=[(test_start, C["gray"])], legend=False, margins=(120, 30, 70, 90))
    sl = slice(test_start, len(y))
    fig.panel(cells[1],
              series=[dict(x=t[sl], y=d["s"][sl], color=C["black"], label="true seasonal", width=3),
                      dict(x=t[sl], y=s_t[sl], color=C["blue"], label="TVS-KF (filter)", width=3),
                      dict(x=t[sl], y=s_f[sl], color=C["orange"], label="FS-KF", width=3)],
              title="(b) Seasonal component (test region)", xlabel="time index", ylabel="seasonal",
              margins=(120, 30, 70, 90), legend_loc="upper left")
    fig.panel(cells[2],
              series=[dict(x=t[sl], y=d["mu"][sl], color=C["black"], label="true trend", width=3),
                      dict(x=t[sl], y=mu_t[sl], color=C["blue"], label="TVS-KF (filter)", width=3),
                      dict(x=t[sl], y=mu_f[sl], color=C["orange"], label="FS-KF", width=3)],
              title="(c) Trend component (test region)", xlabel="time index", ylabel="trend",
              margins=(120, 30, 70, 90), legend_loc="upper left")
    fig.panel(cells[3],
              series=[dict(x=t[20:], y=d["A"][20:], color=C["black"], label="true amplitude", width=3),
                      dict(x=t[20:], y=amp_t[20:], color=C["blue"], label="TVS-KF envelope", width=3),
                      dict(x=t[20:], y=amp_f[20:], color=C["orange"], label="FS-KF envelope", width=3)],
              title="(d) First-harmonic amplitude", xlabel="time index", ylabel="amplitude",
              margins=(120, 30, 70, 90), legend_loc="upper left", ylim=(-0.1, 2.1))
    fig.save(os.path.join(FIG, "fig1_example.png"))


def fig2_identifiability():
    recs = json.load(open(os.path.join(RES, "identifiability.json")))
    rs = sorted(set(r["r"] for r in recs))
    for r in recs:
        r["logratio"] = np.log10((r["q_mu"] + 1e-15) / (r["q_seas"] + 1e-15))
    emu = [np.mean([x["err_mu"] for x in recs if x["r"] == r]) for r in rs]
    es = [np.mean([x["err_s"] for x in recs if x["r"] == r]) for r in rs]
    smu = [np.std([x["err_mu"] for x in recs if x["r"] == r]) for r in rs]
    ss = [np.std([x["err_s"] for x in recs if x["r"] == r]) for r in rs]
    medlr = [np.median([x["logratio"] for x in recs if x["r"] == r]) for r in rs]
    sdlr = [np.std([x["logratio"] for x in recs if x["r"] == r]) for r in rs]
    fig = Figure(1900, 780)
    fig.panel((0, 0, 950, 780),
              series=[dict(x=rs, y=emu, yerr=smu, color=C["blue"], label="trend (mu)", width=3),
                      dict(x=rs, y=es, yerr=ss, color=C["orange"], label="seasonal (s)", width=3)],
              title="(a) Recovery error vs. separation ratio",
              xlabel="true r = (Omega + B) / omega_1", ylabel="relative component RMSE",
              xlim=(0.1, 1.4), ylim=(0.1, 0.45), vlines=[(1.0, C["gray"])],
              margins=(120, 35, 75, 95), legend_loc="upper left")
    allx = [x["r"] for x in recs]
    ally = [x["logratio"] for x in recs]
    fig.panel((950, 0, 1900, 780),
              series=[dict(x=allx, y=ally, color=C["lightgray"], style="dots", width=4),
                      dict(x=rs, y=medlr, yerr=sdlr, color=C["purple"], label="median +/- sd", width=3)],
              title="(b) Fitted innovation allocation",
              xlabel="true r = (Omega + B) / omega_1",
              ylabel="log10(q_mu / q_seas)",
              xlim=(0.1, 1.4), ylim=(-4, 3.5),
              vlines=[(1.0, C["gray"])], hlines=[(0.0, C["gray"])],
              margins=(130, 35, 75, 95), legend_loc="lower right")
    fig.save(os.path.join(FIG, "fig5_identifiability.png"))


def fig3_benchmark():
    recs = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
    kinds = ["stationary", "drift", "abrupt", "chirp", "robust"]
    cats = ["Stat.", "Drift", "Abrupt", "Chirp", "Robust"]
    methods = [("FS-KF", "FS-KF", C["orange"]),
               ("DHR-W", "DHR-W", C["green"]),
               ("ETS-HW", "ETS-HW", C["brown"]),
               ("DLinear", "DLinear", C["purple"]),
               ("MLP", "MLP", C["cyan"]),
               ("TVS-KF", "TVS-KF", C["blue"])]
    groups1, groups2 = [], []
    for m, lab, col in methods:
        vals1 = [np.mean([r["mse"] for r in recs if r["kind"] == k and r["method"] == m]) for k in kinds]
        err1 = [np.std([r["mse"] for r in recs if r["kind"] == k and r["method"] == m]) for k in kinds]
        vals2 = [np.mean([r["ms_mse"] for r in recs if r["kind"] == k and r["method"] == m]) for k in kinds]
        err2 = [np.std([r["ms_mse"] for r in recs if r["kind"] == k and r["method"] == m]) for k in kinds]
        groups1.append(dict(label=lab, values=vals1, yerr=err1, color=col))
        groups2.append(dict(label=lab, values=vals2, yerr=err2, color=col))
    fig = Figure(1900, 820)
    fig.bar_panel((0, 0, 950, 820), cats, groups1,
                  title="(a) One-step forecasting MSE", ylabel="MSE",
                  ylim=(0.0, 2.05), margins=(110, 25, 110, 90))
    fig.bar_panel((950, 0, 1900, 820), cats, groups2,
                  title="(b) Multi-step forecasting MSE (h = 1..24)", ylabel="MSE",
                  ylim=(0.0, 2.45), margins=(110, 25, 110, 90))
    fig.save(os.path.join(FIG, "fig2_benchmark.png"))


def fig4_leakage():
    lk = json.load(open(os.path.join(RES, "leakage.json")))
    fig = Figure(1900, 780)
    fig.bar_panel((0, 0, 950, 780), ["Trend (mu)", "Seasonal (s)"],
                  [dict(label="Causal filter", values=[lk["filter_component_mu_rmse"], lk["filter_component_s_rmse"]],
                        color=C["blue"]),
                   dict(label="Ex-post smoother", values=[lk["smoother_component_mu_rmse"], lk["smoother_component_s_rmse"]],
                        color=C["orange"])],
                  title="(a) Ex-post smoother vs. causal filter", ylabel="component RMSE",
                  ylim=(0.0, 0.30), margins=(120, 30, 110, 95))
    fig.bar_panel((950, 0, 1900, 780),
                  ["TVS pipeline", "Causal DHR", "Smoother", "Global DHR"],
                  [dict(label="max |change|",
                        values=[lk["causal_pipeline_change_after_future_perturbation"],
                                lk["causal_dhr_change_after_future_perturbation"],
                                lk["smoother_change_at_origin_after_future_perturbation"],
                                lk["global_leaky_dhr_change_after_future_perturbation"]],
                        color=C["red"])],
                  title="(b) Future-perturbation invariance test", ylabel="max |Delta|",
                  ylim=(0.0, 0.42), legend=False, show_values=True, value_fmt="%.3f",
                  margins=(120, 30, 110, 95))
    fig.save(os.path.join(FIG, "fig8_leakage.png"))


def fig5_real():
    datasets = [("airline", "(a) Airline (monthly)"),
                ("a10", "(b) A10 (monthly)"),
                ("bike_sharing", "(c) Bike sharing (daily)"),
                ("elecdemand_daily", "(d) ElecDemand (daily)")]
    fig = Figure(1900, 1300)
    cells = [(0, 0, 950, 650), (950, 0, 1900, 650), (0, 650, 950, 1300), (950, 650, 1900, 1300)]
    for idx, (name, title) in enumerate(datasets):
        z = np.load(os.path.join(RES, f"real2_{name}.npz"), allow_pickle=True)
        y = z["z"]
        train = int(z["train"])
        T = len(y)
        start = max(train, T - 120)
        t = np.arange(T)
        sl = slice(start, T)
        series = [dict(x=t[sl], y=y[sl], color=C["black"], label="actual", width=3),
                  dict(x=t[train:], y=z["pred_TVS-KF"][train:], color=C["blue"], label="TVS-KF", width=3),
                  dict(x=t[train:], y=z["pred_FS-KF"][train:], color=C["orange"], label="FS-KF", width=3),
                  dict(x=t[train:], y=z["pred_DLinear"][train:], color=C["gray"], label="DLinear", width=3)]
        vlines = [(train, C["gray"])] if start <= train <= T else []
        fig.panel(cells[idx], series=series, title=title,
                  xlabel="time index", ylabel="standardized log value",
                  vlines=vlines, margins=(120, 30, 75, 95), legend_loc="upper left")
    fig.save(os.path.join(FIG, "fig9_real.png"))


def fig6_sensitivity():
    recs = json.load(open(os.path.join(RES, "sensitivity.json")))
    fig = Figure(1900, 780)
    # missing
    methods_m = [("TVS-KF", "TVS-KF", C["blue"]), ("FS-KF", "FS-KF", C["orange"]),
                 ("ETS-HW", "ETS-HW", C["brown"]), ("DLinear", "DLinear", C["purple"]),
                 ("DHR-W", "DHR-W", C["green"]), ("SeasonalNaive", "Seasonal naive", C["gray"])]
    rates = [0.0, 0.05, 0.10, 0.20]
    series_a = []
    for m, lab, col in methods_m:
        vals = [np.mean([r["mse"] for r in recs if r["experiment"] == "missing" and r["rate"] == rate
                         and r["method"] == m]) for rate in rates]
        series_a.append(dict(x=rates, y=vals, color=col, label=lab, width=3))
        series_a.append(dict(x=rates, y=vals, color=col, style="dots", width=4))
    fig.panel((0, 0, 950, 780), series=series_a,
              title="(a) Missing values (test blocks)", xlabel="missing fraction",
              ylabel="one-step MSE", margins=(120, 35, 75, 95), legend_loc="upper left")
    # outliers
    methods_o = [("TVS-KF", "TVS-KF", C["blue"]), ("TVS-KF-R", "TVS-KF-R", C["red"]),
                 ("FS-KF", "FS-KF", C["orange"]), ("ETS-HW", "ETS-HW", C["brown"]),
                 ("DLinear", "DLinear", C["purple"]), ("SeasonalNaive", "Seasonal naive", C["gray"])]
    orates = [0.0, 0.01, 0.02, 0.05, 0.10]
    series_b = []
    for m, lab, col in methods_o:
        vals = [np.mean([r["mse"] for r in recs if r["experiment"] == "outlier" and r["rate"] == rate
                         and r["method"] == m]) for rate in orates]
        series_b.append(dict(x=orates, y=vals, color=col, label=lab, width=3))
        series_b.append(dict(x=orates, y=vals, color=col, style="dots", width=4))
    fig.panel((950, 0, 1900, 780), series=series_b,
              title="(b) Outliers in the test region", xlabel="outlier fraction",
              ylabel="one-step MSE", margins=(120, 35, 75, 95), legend_loc="upper left")
    fig.save(os.path.join(FIG, "fig6_sensitivity.png"))


def fig3_component():
    recs = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
    kinds = ["stationary", "drift", "abrupt", "chirp", "robust"]
    cats = ["Stat.", "Drift", "Abrupt", "Chirp", "Robust"]
    groups_mu, groups_s = [], []
    for m, lab, col in [("FS-KF", "FS-KF", C["orange"]), ("TVS-KF", "TVS-KF", C["blue"])]:
        sub = [r for r in recs if r["method"] == m]
        vals_mu = [np.mean([r["comp_mu_rmse"] for r in sub if r["kind"] == k]) for k in kinds]
        err_mu = [np.std([r["comp_mu_rmse"] for r in sub if r["kind"] == k]) for k in kinds]
        vals_s = [np.mean([r["comp_s_rmse"] for r in sub if r["kind"] == k]) for k in kinds]
        err_s = [np.std([r["comp_s_rmse"] for r in sub if r["kind"] == k]) for k in kinds]
        groups_mu.append(dict(label=lab, values=vals_mu, yerr=err_mu, color=col))
        groups_s.append(dict(label=lab, values=vals_s, yerr=err_s, color=col))
    fig = Figure(1900, 800)
    fig.bar_panel((0, 0, 950, 800), cats, groups_mu,
                  title="(a) Trend component RMSE", ylabel="RMSE",
                  ylim=(0.0, 0.95), margins=(110, 25, 110, 90))
    fig.bar_panel((950, 0, 1900, 800), cats, groups_s,
                  title="(b) Seasonal component RMSE", ylabel="RMSE",
                  ylim=(0.0, 1.0), margins=(110, 25, 110, 90))
    fig.save(os.path.join(FIG, "fig3_component.png"))


def fig4_intervals():
    recs = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
    fig = Figure(1900, 800)
    light = (120, 170, 220)
    for idx, (kind, title) in enumerate([("drift", "(a) Drift DGP (seed 0)"),
                                          ("chirp", "(b) Chirp DGP (seed 0)")]):
        d = gen_benchmark(0, kind=kind, P=24, T=1200)
        y = d["y"]
        ts = d["test_start"]
        P, K = 24, 2
        pt = find_record(recs, kind=kind, seed=0, method="TVS-KF")["params"]
        pf = find_record(recs, kind=kind, seed=0, method="FS-KF")["params"]
        rt = run_filter(y, TVSModel(P, K, False), pt)
        rf = run_filter(y, TVSModel(P, K, True), pf)
        sl = slice(ts, ts + 120)
        t = np.arange(len(y))[sl]
        mu = rt["pred_mean"][sl]
        sd = np.sqrt(rt["pred_var"][sl])
        series = [dict(x=t, y=y[sl], color=C["black"], label="actual", width=3),
                  dict(x=t, y=mu, color=C["blue"], label="TVS-KF mean", width=3),
                  dict(x=t, y=rf["pred_mean"][sl], color=C["orange"], label="FS-KF mean", width=3),
                  dict(x=t, y=mu - 1.645 * sd, color=light, label="TVS 90% interval", width=2),
                  dict(x=t, y=mu + 1.645 * sd, color=light, width=2)]
        fig.panel((idx * 950, 0, (idx + 1) * 950, 800), series=series, title=title,
                  xlabel="time index", ylabel="value", margins=(120, 30, 75, 95),
                  legend_loc="upper left")
    fig.save(os.path.join(FIG, "fig4_intervals.png"))


def fig7_ksnr():
    sens = json.load(open(os.path.join(RES, "sensitivity.json")))
    fig = Figure(1900, 780)
    ks = [1, 2, 3, 4]
    series_a = []
    specs = [("drift", "TVS-KF", "Drift TVS-KF", C["blue"]),
             ("drift", "FS-KF", "Drift FS-KF", C["orange"]),
             ("chirp", "TVS-KF", "Chirp TVS-KF", C["purple"]),
             ("chirp", "FS-KF", "Chirp FS-KF", C["green"])]
    for kind, m, lab, col in specs:
        vals = [np.mean([r["mse"] for r in sens if r["experiment"] == "k_ablation" and r["kind"] == kind
                         and r["K"] == K and r["method"] == m]) for K in ks]
        series_a.append(dict(x=ks, y=vals, color=col, label=lab, width=3))
        series_a.append(dict(x=ks, y=vals, color=col, style="dots", width=4))
    fig.panel((0, 0, 950, 780), series=series_a,
              title="(a) Harmonic order K (one-step MSE)", xlabel="number of harmonics K",
              ylabel="MSE", margins=(120, 35, 75, 95), legend_loc="upper left")
    noises = [0.25, 0.5, 1.0]
    series_b = []
    for m, lab, col in [("TVS-KF", "TVS-KF", C["blue"]), ("FS-KF", "FS-KF", C["orange"]),
                        ("DLinear", "DLinear", C["purple"]), ("ETS-HW", "ETS-HW", C["brown"])]:
        vals = [np.mean([r["mse"] for r in sens if r["experiment"] == "snr" and r["noise"] == noise
                         and r["method"] == m]) for noise in noises]
        series_b.append(dict(x=noises, y=vals, color=col, label=lab, width=3))
        series_b.append(dict(x=noises, y=vals, color=col, style="dots", width=4))
    fig.panel((950, 0, 1900, 780), series=series_b,
              title="(b) Noise level (one-step MSE)", xlabel="noise sigma",
              ylabel="MSE", margins=(120, 35, 75, 95), legend_loc="upper left")
    fig.save(os.path.join(FIG, "fig7_ksnr.png"))


def fig10_real_ranks():
    rr = json.load(open(os.path.join(RES, "real_results_v2.json")))
    dec = json.load(open(os.path.join(RES, "decision_eval.json")))
    ds_order = ["airline", "car_sales", "a10", "usmelec", "ausbeer", "qcement", "nottem",
                "bike_sharing", "elecdemand_daily", "UKgas", "USAccDeaths"]
    methods = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP", "TVS-KF"]
    labels = ["SN", "LLT", "FS", "DHR", "ETS", "DLin", "MLP", "TVS"]

    def avg_ranks(metric, ms):
        ranks = {m: [] for m in ms}
        for ds in ds_order:
            vals = {m: next(r[metric] for r in rr if r["dataset"] == ds and r["method"] == m) for m in ms}
            for rank, (m, v) in enumerate(sorted(vals.items(), key=lambda kv: kv[1]), 1):
                ranks[m].append(rank)
        return [np.mean(ranks[m]) for m in ms]

    r1 = avg_ranks("mse", methods)
    r2 = avg_ranks("ms_mse", methods)
    dec_methods = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "TVS-KF"]
    dec_labels = ["SN", "LLT", "FS", "DHR", "ETS", "DLin", "TVS"]
    r3 = [dec["summary"][m]["mean_rank"] for m in dec_methods]
    fig = Figure(2100, 720)
    fig.bar_panel((0, 0, 700, 720), labels,
                  [dict(label="avg rank", values=r1, color=C["blue"])],
                  title="(a) One-step MSE rank", ylabel="average rank (lower better)",
                  ylim=(0.0, max(r1) * 1.2), legend=False, show_values=True, value_fmt="%.2f",
                  margins=(100, 15, 95, 85))
    fig.bar_panel((700, 0, 1400, 720), labels,
                  [dict(label="avg rank", values=r2, color=C["orange"])],
                  title="(b) Multi-step MSE rank", ylabel="average rank (lower better)",
                  ylim=(0.0, max(r2) * 1.2), legend=False, show_values=True, value_fmt="%.2f",
                  margins=(100, 15, 95, 85))
    fig.bar_panel((1400, 0, 2100, 720), dec_labels,
                  [dict(label="avg rank", values=r3, color=C["green"])],
                  title="(c) Asymmetric-loss rank", ylabel="average rank (lower better)",
                  ylim=(0.0, max(r3) * 1.2), legend=False, show_values=True, value_fmt="%.2f",
                  margins=(100, 15, 95, 85))
    fig.save(os.path.join(FIG, "fig10_real_ranks.png"))


def fig11_deep():
    main = json.load(open(os.path.join(RES, "main_synthetic_v2.json")))
    deep_s = json.load(open(os.path.join(RES, "deep_synthetic.json")))
    real = json.load(open(os.path.join(RES, "real_results_v2.json")))
    deep_r = json.load(open(os.path.join(RES, "deep_real.json")))
    chron = json.load(open(os.path.join(RES, "chronos_real.json")))
    kinds = ["stationary", "drift", "abrupt", "chirp", "robust"]
    cats = ["Stat.", "Drift", "Abrupt", "Chirp", "Robust"]
    syn_methods = [("DLinear", "DLinear", C["purple"]), ("PatchTST", "PatchTST", C["cyan"]),
                   ("N-BEATS", "N-BEATS", C["brown"]), ("TVS-KF", "TVS-KF", C["blue"])]
    groups_syn = []
    for m, lab, col in syn_methods:
        vals = []
        for k in kinds:
            recs = deep_s if m in ("PatchTST", "N-BEATS") else main
            vals.append(np.mean([r["mse"] for r in recs if r.get("kind") == k and r.get("method") == m]))
        groups_syn.append(dict(label=lab, values=vals, color=col))
    ds_order = ["airline", "car_sales", "a10", "usmelec", "ausbeer", "qcement", "nottem",
                "bike_sharing", "elecdemand_daily", "UKgas", "USAccDeaths"]
    methods_all = ["SeasonalNaive", "LLT-KF", "FS-KF", "DHR-W", "ETS-HW", "DLinear", "MLP",
                   "PatchTST", "N-BEATS", "Chronos-T5-Tiny (zero-shot)", "TVS-KF"]
    labels_all = ["SN", "LLT", "FS", "DHR", "ETS", "DLin", "MLP", "Patch", "N-BEATS", "Chronos", "TVS"]
    ranks1 = {m: [] for m in methods_all}
    ranksm = {m: [] for m in methods_all}
    for ds in ds_order:
        v1, vm = {}, {}
        for m in methods_all:
            if m == "Chronos-T5-Tiny (zero-shot)":
                r = next(x for x in chron if x["dataset"] == ds)
            elif m in ("PatchTST", "N-BEATS"):
                r = next(x for x in deep_r if x["dataset"] == ds and x["method"] == m)
            else:
                r = next(x for x in real if x["dataset"] == ds and x["method"] == m)
            v1[m], vm[m] = r["mse"], r["ms_mse"]
        for rank, (m, v) in enumerate(sorted(v1.items(), key=lambda kv: kv[1]), 1):
            ranks1[m].append(rank)
        for rank, (m, v) in enumerate(sorted(vm.items(), key=lambda kv: kv[1]), 1):
            ranksm[m].append(rank)
    fig = Figure(2300, 800)
    fig.bar_panel((0, 0, 900, 800), cats, groups_syn,
                  title="(a) Synthetic: one-step MSE", ylabel="MSE", ylim=(0.0, 1.05),
                  margins=(110, 25, 110, 90))
    fig.bar_panel((900, 0, 2300, 800), labels_all,
                  [dict(label="one-step", values=[np.mean(ranks1[m]) for m in methods_all], color=C["blue"]),
                   dict(label="multi-step", values=[np.mean(ranksm[m]) for m in methods_all], color=C["orange"])],
                  title="(b) Real data: unified average rank (11 methods)",
                  ylabel="average rank (lower better)", ylim=(0.0, 12.2),
                  margins=(110, 25, 110, 90))
    fig.save(os.path.join(FIG, "fig11_deep.png"))

def fig12_large():
    large = json.load(open(os.path.join(RES, "large_scale.json")))
    chron_l = json.load(open(os.path.join(RES, "chronos_large.json")))
    ar = json.load(open(os.path.join(RES, "large_scale_ar.json")))
    one_order = [("TVS-Multi", "TVS-M"), ("TVS-Multi-AR1", "TVS-AR"), ("FS-Multi", "FS-M"),
                 ("DHR-Multi", "DHR-M"), ("DLinear", "DLin"), ("PatchTST", "Patch"),
                 ("N-BEATS", "N-BEATS"), ("SeasonalNaive-Weekly", "SN-W")]
    def get_large(m, key):
        if m == "TVS-Multi-AR1":
            return ar[0][key]
        return next(r[key] for r in large if r["method"] == m)
    v1 = [get_large(m, "mse") for m, _ in one_order]
    cats1 = [lab for _, lab in one_order]
    ms_order = [("TVS-Multi", "TVS-M"), ("TVS-Multi-AR1", "TVS-AR"), ("FS-Multi", "FS-M"),
                ("DHR-Multi", "DHR-M"), ("DLinear", "DLin"), ("PatchTST", "Patch"),
                ("N-BEATS", "N-BEATS"), ("Chronos", "Chronos"), ("SeasonalNaive-Weekly", "SN-W")]
    v2 = [chron_l[0]["ms_mse"] if m == "Chronos" else get_large(m, "ms_mse") for m, _ in ms_order]
    cats2 = [lab for _, lab in ms_order]
    fig = Figure(2100, 780)
    fig.bar_panel((0, 0, 1050, 780), cats1,
                  [dict(label="MSE", values=v1, color=C["blue"])],
                  title="(a) ElecDemand hourly: one-step MSE", ylabel="MSE",
                  legend=False, show_values=True, value_fmt="%.4f",
                  ylim=(0.0, max(v1) * 1.18), margins=(110, 25, 110, 90))
    fig.bar_panel((1050, 0, 2100, 780), cats2,
                  [dict(label="MSE", values=v2, color=C["orange"])],
                  title="(b) Multi-step MSE (h=1..24, 145 daily origins)", ylabel="MSE",
                  legend=False, show_values=True, value_fmt="%.4f",
                  ylim=(0.0, max(v2) * 1.18), margins=(110, 25, 110, 90))
    fig.save(os.path.join(FIG, "fig12_large.png"))

if __name__ == "__main__":
    fig1_example()
    fig2_identifiability()
    fig3_benchmark()
    fig3_component()
    fig4_intervals()
    fig4_leakage()
    fig5_real()
    fig6_sensitivity()
    fig7_ksnr()
    fig10_real_ranks()
    fig11_deep()
    fig12_large()
    print("figures done")
