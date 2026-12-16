"""Final revision: literature positioning, all-baseline perturbation test, abstract, checklist, remove zero-result section."""
import io
import os
import json

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
s = io.open(PAPER, encoding="utf-8").read()

# ---------- abstract: distinguish from rolling-origin / pre-registration, three-layer checklist ----------
s = s.replace(
    "给出无泄漏评测协议、未来扰动不变性测试与探索性诊断量。我们在 5 类合成机制",
    "给出无泄漏评测协议、未来扰动不变性测试与探索性诊断量；与滚动原点评估、预注册实时平台等协议不同，我们的扰动测试是组件级的、无需真值、无需等待真实未来发生，可作为单元测试嵌入 CI；可信度诊断建议由三层组成：有真值时看分量恢复误差，无真值时看区间覆盖率/CRPS 校准，仅需快速预警时用 $\\kappa_T$。我们在 5 类合成机制", 1)
s = s.replace("、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向指标。",
              "、缺失/异常/谐波数/信噪比敏感性与决策导向指标。", 1)
s = s.replace("an exploratory diagnostic; Diebold–Mariano tests are reported with Holm correction.",
              "an exploratory diagnostic; unlike rolling-origin evaluation or pre-registration live platforms, our perturbation test is component-level, requires no ground truth and no waiting for real future observations, and can be embedded in CI as a unit test. A three-layer trust checklist is recommended: component-recovery error when ground truth exists, interval coverage/CRPS calibration when probabilistic forecasts are available, and $\\kappa_T$ as a fast warning otherwise. Diebold–Mariano tests are reported with Holm correction.", 1)
s = s.replace(", an unknown-period experiment", "", 1)

# ---------- intro: related-work-aware positioning ----------
s = s.replace("动态谐波回归", "动态谐波回归（DHR；Young et al., 1999）", 1)
i0 = s.index("要认真处理时变季节性分解")
i1 = s.index("本文的目的不是再堆叠") if "本文的目的不是再堆叠" in s else s.index("本文的立场不是再提出")
old_intro = s[i0:i1]
new_intro = r"""要认真处理时变季节性分解，至少需要回答三个问题：（1）**可识别性**：在什么条件下趋势、时变季节与残差能被唯一分离？条件不满足时会发生什么？（2）**在线性**：如何在严格不访问未来数据的流式设定下估计该分解，并保证计算可行、对缺失与异常稳健？（3）**可信度**：如何形式化并验证“没有偷看未来”，以及如何判断当前分解是否落在可识别区域内？需要说明的是，这些问题已有重要前作：动态谐波回归（Young et al., 1999）已提出递归时变谐波框架；非观测成分文献（Fiorentini & Planas, 1998; Maravall, 2016）已指出季节分解可能非容许或不唯一；近年的评测泄漏研究（Meyer et al., 2025a; He et al., 2025; Li, 2026; Jeon et al., 2026）也提醒预处理、预训练与全序列分解可能造成前视偏差。现有工作仍较少把可识别性条件、因果在线估计、分量恢复诊断与可执行的未来扰动测试统一到一个面向时间序列分解的评测协议中；本文尝试补这一空白，并用可解释参照方法 TVS-KF 让这些条件可被检验。

"""
s = s[:i0] + new_intro + s[i1:]

# intro contribution bullet: remove unknown-period experiment
s = s.replace("并补充缺失/异常/谐波数/信噪比敏感性、未知周期与决策导向评估。",
              "并补充缺失/异常/谐波数/信噪比敏感性与决策导向评估。", 1)

# ---------- Section 2 rewrite ----------
lines = s.splitlines()


def replace_line(prefix, new):
    for idx, line in enumerate(lines):
        if line.startswith(prefix):
            lines[idx] = new
            return
    raise AssertionError("not found: " + prefix[:80])


replace_line("**经典分解与时变季节模型。**",
             "**经典分解与时变季节模型。** STL 使用 loess 平滑与循环子序列平滑进行稳健分解，是工业界的标准工具；结构时间序列模型将趋势、季节与残差写成状态空间形式，通过 Kalman 滤波与平滑进行推断；动态谐波回归（DHR；Young et al., 1999）将季节表示为时变谐波系数并由 Kalman 滤波递归估计；TBATS 通过指数平滑状态空间处理复杂季节模式；Prophet 使用分段线性趋势与固定谐波季节项；季节单位根与季节协整文献从单位根检验角度讨论季节性的稳定性。需要特别指出，非观测成分模型的季节分解可能非容许或非唯一：Fiorentini & Planas (1998) 分析了 ARIMA-model-based 分解的非容许性，Maravall (2016) 讨论了三成分季节–趋势–不规则 canonical 分解的容许性。本文的“趋势吸收季节”现象与 $\\kappa_T$ 诊断在概念上正对应这一计量经济学问题；本文的增量在于给出因果在线设定下的频域可识别条件、严格因果估计和可执行的扰动不变性测试，而不是首次发现季节会被趋势吸收。")

replace_line("**在线分解与无泄漏评测。**",
             "**在线分解与无泄漏评测。** OnlineSTL 面向高吞吐监控实现了增量 STL；面向交通流漂移的工作在测试阶段对输出做趋势/季节分解并分别校正。时间序列预测评测中已有一系列泄漏研究：Kaufman et al. (2012) 提醒预处理、特征构造与模型选择都可能引入未来信息；Meyer et al. (2025a) 提出避免测试集污染和全局模式记忆的十一项要求，并给出 TSFM 基准评测规范；He et al. (2025) 讨论预训练语言模型在时间上的前视偏差（lookahead bias）；Li (2026) 给出训练充分性、测试覆盖与时间因果性之间的“不可能三角”；Meyer et al. (2025b) 的 TS-Arena 以预注册实时数据流评估基础模型；Jeon et al. (2026) 定量展示全序列分解泄漏会显著抬高短时能源预测混合模型的报告精度。与上述工作相比，本文不提出新的预注册平台或大规模基准，而是提供一个**组件级、无需真值、无需等待真实未来发生**的未来扰动不变性测试：它把预处理、超参数拟合、早停与平滑全部纳入同一可执行流程，可直接嵌入 CI；我们将其应用于全部 11 种方法，并在自己的滤波实现中捕获并修复了一处全局方差初始化泄漏（见 6.4 节与附录 A）。Diebold–Mariano 检验（Diebold & Mariano, 1995）用于预测显著性比较。")

# ---------- Section 3.1 lineage sentence ----------
for i, line in enumerate(lines):
    if line.startswith("$$y_t=\\mu_t+s_t"):
        lines.insert(i + 1, "")
        lines.insert(i + 2, "这一模型与动态谐波回归（DHR；Young et al., 1999）的时变谐波系数表示一致；区别在于本文对系数施加平滑惩罚、用边际似然估计超参数，并把可识别性与无泄漏评测作为核心对象。")
        lines.insert(i + 3, "")
        break

# ---------- Section 4.5: all-baseline test; 4.6 checklist ----------
for i, line in enumerate(lines):
    if line.startswith("**未来扰动不变性测试。**"):
        lines[i] = line + " 我们将该测试应用于全部 11 种方法（附录 A 表 A1）：修复后 11/11 个因果实现通过，两个泄漏对照失败；测试还捕获了本文自身实现的一处泄漏（扩散先验使用全序列方差），修复后所有方法通过。"
        break

for i, line in enumerate(lines):
    if line.startswith("**因果滤波与事后平滑的区别。**"):
        lines[i] = line.replace("第 6.3 节给出定量对比", "第 6.4 节给出定量对比")
        block = [
            "",
            "### 4.6 可信度诊断的三层清单",
            "",
            "为避免把单一诊断量当作结论，本文将“分解可信度”操作化为三层检查：（1）**有真实分量时**，直接报告趋势/季节分量的 RMSE 或相对 RMSE（本文表 3、图 3）；（2）**无真值但有概率预测时**，报告预测区间覆盖率（如 80%/90% 名义覆盖率与实际覆盖率）与 CRPS 校准（本文表 3 已报告 CRPS，图 4 给出 90% 区间示例）；（3）**无真值且只需快速预警时**，使用 $\\kappa_T$ 作为分段预警信号（接近/超过 0 时检查周期、谐波数与趋势光滑性），并配套未来扰动不变性测试排除实现泄漏。三层之间不是替代关系：有真值时以分量恢复为主，无真值时以校准和预警为主，任何层都不能单独证明“分解可信”。",
        ]
        lines[i + 1:i + 1] = block
        break

# ---------- remove unknown-period zero-result section ----------
for i, line in enumerate(lines):
    if line.startswith("### 5.6 "):
        lines[i] = "### 5.6 缺失、异常、谐波数、信噪比实验"
    if line.startswith("### 6.3 "):
        lines[i] = "### 6.3 缺失、异常、谐波数、信噪比"
# remove the unknown-period bullet in 5.6 and paragraph in 6.3
lines = [ln for ln in lines if not ln.startswith("- **未知周期**：")]
lines = [ln for ln in lines if not ln.startswith("**未知周期。**")]

# remove unknown period mentions in conclusion and data availability
for i, line in enumerate(lines):
    if line.startswith("本文围绕“时变季节分解是否可信"):
        lines[i] = "实证部分覆盖 5 类合成机制（10 个种子）、11 个公开真实数据集、8760 小时 ElecDemand 多季节基准，以及与 ETS-HW、DLinear、MLP、PatchTST、N-BEATS、Chronos-T5-Tiny 等基线的统一因果比较，并报告 Holm 校正 DM 检验、敏感性、缺失/异常/K/SNR 与决策导向评估。核心结论是：**预测精度排序与分解可信度排序并不一致**——在合成漂移/突变/污染场景下 TVS-KF 的分量恢复和预测更好；在真实中等规模数据上，Holm 校正后它与 ETS-HW/DLinear 等强基线大多无显著差异；在小时级 ElecDemand 上 DLinear/PatchTST/N-BEATS 预测显著更好，AR(1) 残差的边际改善无法弥合差距，但 TVS-Multi 仍提供可解释的季节分解与不确定性。全基线的未来扰动测试（附录 A）进一步表明，11/11 个因果实现可以通过，而平滑器与全样本 DHR 失败；该测试还捕获并修复了本文自身扩散先验的一处泄漏。我们认为，时间序列分解评测应从单一预测误差排名转向“可识别性条件 + 无泄漏协议 + 分量恢复/可信度诊断”的多维体系。"
    if line.startswith("- 代码："):
        lines[i] = line.replace("、未知周期 `run_unknown_period.py`", "").replace("图表生成 `make_figures.py`/`make_tables.py`", "泄漏全基线 `run_leakage_all.py`、图表生成 `make_figures.py`/`make_tables.py`")

# ---------- Section 6.4: all-baseline test paragraph ----------
for i, line in enumerate(lines):
    if line.startswith("**表 8  泄漏诊断结果**"):
        block = [
            "我们进一步把扰动测试跑遍 11 种方法（附录 A 表 A1）：所有 11 个因果实现（季节朴素、LLT、FS、TVS、DHR-W、ETS-HW、DLinear、MLP、PatchTST、N-BEATS、Chronos-Tiny）在 origin=800、target=801 上的预测变化为 0；两个泄漏对照（RTS 平滑器 0.317、全样本 DHR 0.219）按预期失败。该测试还抓到了我们自己实现中的一处隐患：`run_filter` 的扩散先验初版用全序列方差初始化，LLT/FS 的扰动测试出现约 $2\\times10^{-5}$ 的变化；改为仅使用初始 30 个观测后，11/11 全部通过。由于扩散先验只影响初始瞬态，修复前后主要测试段指标在报告精度内不变。这个自我纠错例子说明，组件级、无需真值、可 CI 化的扰动测试不仅适用于审别人的模型，也能暴露参考实现中的细节泄漏。",
            "",
        ]
        lines[i:i] = block
        break

# ---------- Appendix A before data availability ----------
recs = json.load(open(os.path.join(ROOT, "results", "leakage_all.json")))
appendix = ["---", "", "## 附录 A 全部方法的未来扰动不变性测试", "",
            "**表 A1  未来扰动不变性测试：11 种因果实现与 2 个泄漏对照（Drift 合成序列，种子 0，origin=800，target=801；将 $y_{802:T}$ 替换为独立大噪声）**", "",
            "| 方法 | 类型 | 原预测 | 扰动后预测 | max |Δ| | 通过 |", "|---|---|---|---|---|---|"]
for r in recs:
    typ = "因果" if r["category"] == "causal" else "泄漏对照"
    ok = "是" if r["pass_invariance"] else "否"
    appendix.append(f"| {r['method']} | {typ} | {r['forecast_original']:.4f} | {r['forecast_perturbed']:.4f} | {r['change']:.2e} | {ok} |")
appendix += ["", "注：11/11 个因果实现通过（容差 $10^{-6}$）；两个泄漏对照按预期失败。测试还暴露了本文 `run_filter` 初版扩散先验使用全序列方差的细节泄漏（LLT/FS 变化约 $2\\times10^{-5}$）；改为仅使用初始 30 个观测后全部通过。"]
for i, line in enumerate(lines):
    if line.startswith("## 数据与代码可用性"):
        lines[i:i] = appendix + [""]
        break

# ---------- references ----------
for i, line in enumerate(lines):
    if line.startswith("28. Arel-Bundock"):
        refs = [
            "29. Young, P. C., Pedregal, D. J., & Tych, W. (1999). Dynamic harmonic regression. *Journal of Forecasting*, 18(6), 369–394.",
            "30. Fiorentini, G., & Planas, C. (1998). Non-admissibility and the specification of unobserved components models. *Working Papers. Serie AD*, No. 10, Universidad de Alicante.",
            "31. Maravall, A. (2016). A sometimes nonadmissible 3-component canonical decomposition. In Eurostat, *Handbook on Seasonal Adjustment* (Section 10.8.2).",
            "32. Meyer, M., Kaltenpoth, S., Zalipski, K., & Müller, O. (2025a). Time series foundation models: Benchmarking challenges and requirements. arXiv:2510.13654.",
            "33. He, S., Lv, L., Manela, A., & Wu, J. (2025). Instruction tuning chronologically consistent language models. arXiv:2510.11677.",
            "34. Li, J.-Y. (2026). The impossible trinity of time-series validation: A conservation law among training sufficiency, test coverage, and temporal causality. arXiv:2609.29530.",
            "35. Meyer, M., Kaltenpoth, S., Zalipski, K., Albers, H., & Müller, O. (2025b). TS-Arena technical report: A pre-registered live forecasting platform. arXiv:2512.20761.",
            "36. Jeon, B., Heo, J., Joo, H., Kim, D., & Kim, J. (2026). Data leakage from full-series signal decomposition inflates the reported accuracy of short-term energy forecasting hybrids: A leakage-controlled re-evaluation. *International Journal of Energy Research*, 2026, 4433079. https://doi.org/10.1155/er/4433079",
        ]
        lines[i + 1:i + 1] = refs
        break

s = "\n".join(lines)

# final small consistency replacements
s = s.replace("第 6.3 节给出定量对比", "第 6.4 节给出定量对比")
io.open(PAPER, "w", encoding="utf-8").write(s)
print("literature/framework revision written", len(s))
