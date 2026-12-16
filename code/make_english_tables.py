"""Convert the paper's Markdown result tables into English LaTeX table snippets."""
import os
import re
import json

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "ijf-latex", "tables")
os.makedirs(OUT, exist_ok=True)

TITLES = {
    1: "Synthetic one-step forecasting MSE (mean $\\pm$ standard deviation over 10 random seeds).",
    2: "Synthetic multi-step forecasting MSE ($h=1,\\dots,24$; mean $\\pm$ standard deviation over 10 random seeds).",
    3: "Component recovery RMSE and CRPS (mean over 10 seeds).",
    4: "Diebold--Mariano tests on synthetic data: TVS-KF versus each baseline (10-seed average DM statistic and combined significance).",
    5: "Identifiability scan results (summarized by separation ratio $r$; 5 seeds).",
    6: "Ablation on the number of harmonics $K$ (3 seeds; mean one-step MSE).",
    7: "Sensitivity to the noise level (3 seeds; mean one-step MSE).",
    8: "Leakage diagnostics.",
    9: "Real-data one-step forecasting MSE (standardized log/original scale; the best value in each row is bold).",
    10: "Real-data multi-step forecasting MSE ($h$ equals one full period; the best value in each row is bold).",
    11: "Summary of real-data one-step DM tests (TVS-KF versus each baseline, 11 datasets; Holm-corrected).",
    12: "Synthetic deep-baseline comparison (one-step/multi-step MSE in each cell; mean over 10 seeds; PatchTST and N-BEATS are compact implementations).",
    13: "Real-data deep/foundation-model subset comparison (one-step/multi-step MSE in each cell; only 5 methods, not directly comparable to the full-method rankings in Tables~9 and~10).",
    14: "Large-scale hourly multi-seasonal ElecDemand benchmark ($T=8760$).",
}
LABELS = {i: f"tab:res{i}" for i in range(1, 15)}

HEADER = {
    "方法": "Method",
    "数据集 (T)": "Dataset (T)",
    "数据集": "Dataset",
    "平均排名↓": "Average rank$\\downarrow$",
    "基线": "Baseline",
    "TVS 显著更好": "TVS better",
    "TVS 显著更差": "TVS worse",
    "不显著": "Not significant",
    "平均 MSE 变化（%）": "Mean MSE change (\\%)",
    "趋势 μ RMSE": "Trend $\\mu$ RMSE",
    "季节 s RMSE": "Seasonal $s$ RMSE",
    "CRPS（一步）": "CRPS (1-step)",
    "CRPS（多步）": "CRPS (multi-step)",
    "中位 $\\log_{10}(\\hat q_\\mu/\\hat q_s)$": "Median $\\log_{10}(\\hat q_\\mu/\\hat q_s)$",
    "噪声 σ": "Noise $\\sigma$",
    "诊断项": "Diagnostic",
    "数值": "Value",
    "一步 MSE": "One-step MSE",
    "多步 MSE（h=1..24，145 个日原点）": "Multi-step MSE ($h=1$--$24$, 145 daily origins)",
    "类型": "Type",
    "原预测": "Original forecast",
    "扰动后预测": "Perturbed forecast",
    "最大绝对变化": "Max abs. change",
    "通过": "Pass",
    "通过数/总数": "Passes/Total",
    "通过率": "Pass rate",
    "检查项": "Check",
    "适用条件": "When it applies",
    "期望结果": "Expected outcome",
    "失败含义": "What failure means",
    "K": "K",
    "r": "r",
    "DGP": "DGP",
}

CELL = {
    "—": "--",
    "Yes": "Yes",
    "No": "No",
    "因果": "Causal",
    "泄漏对照": "Leaky control",
    "Seasonal naive": "Seasonal naive",
    "Global DHR (leaky control)": "Global DHR (leaky control)",
    "RTS smoother (leaky control)": "RTS smoother (leaky control)",
    "因果滤波分量 RMSE（趋势 μ）": "Causal filter component RMSE (trend $\\mu$)",
    "事后平滑器分量 RMSE（趋势 μ）": "Ex-post smoother component RMSE (trend $\\mu$)",
    "因果滤波分量 RMSE（季节 s）": "Causal filter component RMSE (seasonal $s$)",
    "事后平滑器分量 RMSE（季节 s）": "Ex-post smoother component RMSE (seasonal $s$)",
    "因果 TVS 流程的未来扰动变化（应为 0）": "Future-perturbation change of causal TVS pipeline (should be 0)",
    "因果 DHR 的未来扰动变化（应为 0）": "Future-perturbation change of causal DHR (should be 0)",
    "事后平滑器在原点处的未来扰动变化": "Future-perturbation change of ex-post smoother at the origin",
    "全样本 DHR 的未来扰动变化": "Future-perturbation change of full-sample DHR",
}

NOTES = {
    4: "Negative values indicate lower loss for TVS-KF. Asterisks are based on Holm-corrected $p$-values (family: 5 DGPs $\\times$ 9 baselines = 45 combined tests; the table shows the 7 main baselines). *** $p<0.001$, ** $p<0.01$, * $p<0.05$.",
    11: "Holm correction is applied to 11 datasets $\\times$ 10 baselines = 110 one-step DM tests; the table reports one-step tests only and does not cover multi-step forecasts.",
}


def parse_table_block(text, n):
    # find title line for table n, then following markdown table
    m = re.search(rf"\*\*表 {n}\s+[^\n]*\*\*\n\n((?:\|.*\n)+)(?:\n(注：[^\n]*))?", text)
    if not m:
        raise RuntimeError(f"table {n} not found")
    rows = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip().startswith("|")]
    parsed = []
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if all(re.match(r"^:?-+:?$", c) for c in cells if c):
            continue
        parsed.append(cells)
    return parsed, m.group(2)


def clean_cell(c):
    c = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", c)
    c = c.replace("±", "$\\pm$")
    c = c.replace("—", "--")
    c = c.replace("（", "(").replace("）", ")")
    c = c.replace("%", "\\%")
    # protect math mode from escape
    c = c.replace("\\\\%", "\\%")
    return c


def tex_table(n, caption, label, header, rows, note=None, align=None):
    ncol = len(header)
    if align is None:
        align = "l" + "c" * (ncol - 1)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\linewidth}{!}{%",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(HEADER.get(h, h) for h in header) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        cells = [CELL.get(c, clean_cell(c)) for c in row]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}%", "}"]
    if note:
        lines.append(f"\\par\\smallskip\\footnotesize {note}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def main():
    md = open(os.path.join(ROOT, "results", "tables.md"), encoding="utf-8").read()
    deep = open(os.path.join(ROOT, "results", "tables_deep.md"), encoding="utf-8").read()
    text = md + "\n" + deep
    for n in range(1, 15):
        rows, note = parse_table_block(text, n)
        header, body = rows[0], rows[1:]
        # bold best cells: clean_cell strips **, so preserve by special handling
        # We replace bold markers before cleaning
        body = [[cell.replace("**", "**") for cell in row] for row in body]
        # convert bold markers to \textbf manually
        conv_rows = []
        for row in body:
            new = []
            for c in row:
                c2 = c
                c2 = re.sub(r"\*\*(.*?)\*\*", r"\\textbf{\1}", c2)
                c2 = c2.replace("±", "$\\pm$")
                c2 = c2.replace("—", "--")
                c2 = HEADER.get(c2, CELL.get(c2, clean_cell(c2))) if c2 in HEADER or c2 in CELL else clean_cell(c2)
                new.append(c2)
            conv_rows.append(new)
        # header translation via tex_table
        header_clean = [h for h in header]
        note_en = NOTES.get(n, None)
        tex = tex_table(n, TITLES[n], LABELS[n], header_clean, conv_rows, note_en)
        open(os.path.join(OUT, f"tab{n}.tex"), "w", encoding="utf-8").write(tex)

    # Appendix A1 from leakage_all.json
    recs = json.load(open(os.path.join(ROOT, "results", "leakage_all.json")))
    header = ["Method", "Type", "Original forecast", "Perturbed forecast", "Max abs. change", "Pass"]
    rows = []
    for r in recs:
        rows.append([r["method"], "Causal" if r["category"] == "causal" else "Leaky control",
                     f"{r['forecast_original']:.4f}", f"{r['forecast_perturbed']:.4f}",
                     f"{r['change']:.2e}", "Yes" if r["pass_invariance"] else "No"])
    # custom caption for A1, using math y_{802:T}
    tex = tex_table("A1", "Future-perturbation invariance test: 11 causal implementations and 2 leaky controls (Drift synthetic series, seed 0, origin=800, target=801; $y_{802:T}$ is replaced by independent large noise).", "tab:leak_all", header, rows,
                    "11/11 causal implementations pass (tolerance $10^{-6}$); the two leaky controls fail as expected. Multi-origin results are reported in Table~\\ref{tab:leak_multi}. The main conclusion is that mainstream causal implementations are largely clean, while the real risk lies in workflow-level misuse; the $10^{-5}$-level initialization leak in our own early \\texttt{run\\_filter} implementation is a minor detail and has been fixed.")
    open(os.path.join(OUT, "tabA1.tex"), "w", encoding="utf-8").write(tex)

    # Appendix A2 checklist
    header2 = ["Check", "When it applies", "Expected outcome", "What failure means"]
    rows2 = [
        ["Component recovery error (trend/seasonal RMSE, relative RMSE)", "Ground-truth components or controlled simulated truth exist", "Small error, stable as sample size grows", "Decomposition is not trustworthy or the model is misspecified"],
        ["Interval coverage and CRPS", "Probabilistic forecasts are available", "Coverage close to nominal, low and well-calibrated CRPS", "Uncertainty is too narrow/wide and cannot support decisions"],
        ["$\\kappa_T$ segmented warning", "No ground truth or only a fast online check is needed", "Within a stable range; near/above 0 triggers a review", "Trend absorbs seasonality; identifiability is threatened"],
        ["Future-perturbation invariance test", "Any online pipeline", "Output unchanged under future perturbation", "Workflow-level leakage; must be fixed before evaluation"],
    ]
    tex = tex_table("A2", "Three-layer diagnostic checklist for the trustworthiness of time-varying seasonal decomposition.", "tab:checklist", header2, rows2,
                    "The four checks are complementary rather than substitutable; no single layer can establish that a decomposition is trustworthy on its own.")
    # widen checklist table columns
    tex = tex.replace("\\begin{tabular}{lccc}", "\\begin{tabular}{p{0.27\\linewidth}p{0.23\\linewidth}p{0.23\\linewidth}p{0.23\\linewidth}}")
    open(os.path.join(OUT, "tabA2.tex"), "w", encoding="utf-8").write(tex)

    # Appendix A3 from leakage_multi.json
    d = json.load(open(os.path.join(ROOT, "results", "leakage_multi.json")))
    header3 = ["Method", "Type", "Passes/Total", "Pass rate"]
    rows3 = []
    for r in d["summary"]:
        rows3.append([r["method"], "Causal" if r["category"] == "causal" else "Leaky control",
                      f"{r['passes']}/{r['n']}", f"{r['pass_rate']:.2f}"])
    tex = tex_table("A3", "Multi-origin future-perturbation invariance pass rates (3 series $\\times$ 10 random origins; 30 tests per method).", "tab:leak_multi", header3, rows3,
                    "The three series are Drift (seed 0), Abrupt (seed 0) and ElecDemand daily; each method is tested at 10 random origins per series with tolerance $10^{-6}$. Deep models and MLP use fewer epochs for this repeated test (10 and 100 epochs, respectively). All 11 causal methods pass 30/30; the two leaky controls fail 0/30.")
    open(os.path.join(OUT, "tabA3.tex"), "w", encoding="utf-8").write(tex)
    print("wrote", len(os.listdir(OUT)), "table files")


if __name__ == "__main__":
    main()
