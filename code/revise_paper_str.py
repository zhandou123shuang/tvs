"""Final small revision: STR citation, correct Chen et al. citation, reframe self-caught leak, checklist table."""
import io
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
s = io.open(PAPER, encoding="utf-8").read()

# ---------- replace wrong He citation with Chen et al. 2026 ----------
s = s.replace("He et al., 2025", "Chen et al., 2026")
s = s.replace("He et al. (2025)", "Chen et al. (2026)")
s = s.replace("33. He, S., Lv, L., Manela, A., & Wu, J. (2025). Instruction tuning chronologically consistent language models. arXiv:2510.11677.",
              "33. Chen, H., Chen, L., Chen, Y., Huang, D., & Zhang, B. (2026). Does training on future data pay? Look-ahead bias in forecasting with pretrained models. arXiv:2609.20554.")

# ---------- abstract: reframe the self-caught leak ----------
s = s.replace("在全部 11 种方法的测试中，我们捕获并修复了参考实现中一处扩散先验使用全序列方差的细节泄漏；",
              "在全部 11 种方法的测试中，主流因果实现基本通过，真正的泄漏风险主要来自流程级误用（平滑器、全样本分解/标准化、测试段调参），另有一处 $10^{-5}$ 级初始化细节泄漏被捕获并修复；", 1)
s = s.replace("Applied to 11 methods, the test also exposed and helped us fix a subtle look-ahead leak in our own diffuse-prior initialization.",
              "Across 11 methods, mainstream causal implementations essentially pass; the real leakage risk lies in workflow-level misuse (smoothers, full-series decomposition/standardization, test-period tuning), while a $10^{-5}$-level initialization leak in our own implementation was found and fixed.", 1)

# ---------- Section 2: add STR and update Chen citation wording ----------
s = s.replace("He et al. (2025) 讨论预训练语言模型在时间上的前视偏差（lookahead bias）",
              "Chen et al. (2026) 讨论预训练模型在时间上的前视偏差（lookahead bias）")
old = "**经典分解与时变季节模型。** STL 使用 loess 平滑与循环子序列平滑进行稳健分解，是工业界的标准工具；结构时间序列模型将趋势、季节与残差写成状态空间形式，通过 Kalman 滤波与平滑进行推断；动态谐波回归（DHR；Young et al., 1999）将季节表示为时变谐波系数并由 Kalman 滤波递归估计；TBATS 通过指数平滑状态空间处理复杂季节模式；Prophet 使用分段线性趋势与固定谐波季节项；季节单位根与季节协整文献从单位根检验角度讨论季节性的稳定性。"
new = "**经典分解与时变季节模型。** STL 使用 loess 平滑与循环子序列平滑进行稳健分解，是工业界的标准工具；结构时间序列模型将趋势、季节与残差写成状态空间形式，通过 Kalman 滤波与平滑进行推断；动态谐波回归（DHR；Young et al., 1999）将季节表示为时变谐波系数并由 Kalman 滤波递归估计；STR（Dokumentov & Hyndman, 2021）把趋势的二阶差分惩罚与季节的差分惩罚写成一个正则化最小二乘分解，与本文 3.2 节的变分定义高度同构；TBATS 通过指数平滑状态空间处理复杂季节模式；Prophet 使用分段线性趋势与固定谐波季节项；季节单位根与季节协整文献从单位根检验角度讨论季节性的稳定性。需要明确的是，STR 是批处理正则化分解，而本文研究的是严格因果在线估计、可识别边界与无泄漏评测；本文的增量不在于正则化分解本身。"
if old not in s:
    # fallback: insert STR sentence before 需要特别指出
    marker = "需要特别指出，非观测成分模型的季节分解可能非容许或非唯一"
    assert marker in s
    s = s.replace(marker, "STR（Dokumentov & Hyndman, 2021）把趋势的二阶差分惩罚与季节的差分惩罚写成一个正则化最小二乘分解，与本文 3.2 节的变分定义高度同构；本文的增量是严格因果在线估计、可识别边界与无泄漏评测，而不是正则化分解本身。" + marker, 1)
else:
    s = s.replace(old, new, 1)

# ---------- Section 3.2: add STR link ----------
for i, line in enumerate(s.splitlines()):
    if line.startswith("$$(\\hat\\mu,\\hat a,\\hat b)="):
        lines = s.splitlines()
        lines.insert(i + 1, "")
        lines.insert(i + 2, "该变分形式与 STR（Dokumentov & Hyndman, 2021）的正则化分解高度同构；区别在于本文将其解释为因果状态空间滤波的贝叶斯版本，并进一步分析可识别边界与在线无泄漏评测。")
        lines.insert(i + 3, "")
        s = "\n".join(lines)
        break

# ---------- Section 4.5: reframe self-caught leak ----------
s = s.replace(" 我们将该测试应用于全部 11 种方法（附录 A 表 A1）：修复后 11/11 个因果实现通过，两个泄漏对照失败；测试还捕获了本文自身实现的一处泄漏（扩散先验使用全序列方差），修复后所有方法通过。",
              " 我们将该测试应用于全部 11 种方法（附录 A 表 A1、表 A3）：修复后 11/11 个因果实现通过，两个泄漏对照失败。数据支持的结论不是“模型内部普遍泄漏”，而是：主流因果实现基本是干净的，真正的风险主要在流程级误用（RTS 平滑、全样本分解、全样本标准化、测试段调参）；另有一处 $10^{-5}$ 级的初始化细节泄漏被捕获并修复。", 1)

# ---------- Section 4.6: point to checklist table ----------
old46 = None
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith("为避免把单一诊断量当作结论"):
        old46 = i
        break
assert old46 is not None
lines[old46] = "为避免把单一诊断量当作结论，本文将“分解可信度”操作化为表 A2 的检查表：有真实分量时看趋势/季节分量恢复误差；无真值但有概率预测时看区间覆盖率与 CRPS 校准；无真值且只需快速预警时用 $\\kappa_T$ 作分段预警；同时，任何在线流程都应运行未来扰动不变性测试。任何一层都不能单独证明“分解可信”，四类检查是互补而非替代关系。"
s = "\n".join(lines)

# ---------- conclusion: reframe self-caught leak ----------
s = s.replace("该测试还捕获并修复了本文自身扩散先验的一处泄漏。",
              "该测试显示 11/11 个主流因果实现基本干净，真正的风险在流程级误用；本文自身一处 $10^{-5}$ 级初始化细节泄漏也已捕获并修复。", 1)

# ---------- references: add STR ----------
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith("36. Jeon"):
        lines.insert(i + 1, "37. Dokumentov, A., & Hyndman, R. J. (2021). STR: Seasonal-trend decomposition using regression. *INFORMS Journal on Data Science*, 1(1), 50–62. https://doi.org/10.1287/ijds.2021.0004")
        break
s = "\n".join(lines)

# ---------- appendix heading and checklist table ----------
s = s.replace("## 附录 A 全部方法的未来扰动不变性测试",
              "## 附录 A 评测协议补充：扰动测试与可信度诊断清单", 1)
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith("注：11/11 个因果实现通过"):
        checklist = [
            "",
            "**表 A2  时变季节分解可信度的三层诊断清单**",
            "",
            "| 检查项 | 适用条件 | 期望结果 | 失败含义 |",
            "|---|---|---|---|",
            "| 分量恢复误差（趋势/季节 RMSE、相对 RMSE） | 有真实分量或可控模拟真值 | 误差小、随样本增加稳定 | 分解不可信或模型误设 |",
            "| 区间覆盖率与 CRPS | 有概率预测 | 覆盖率接近名义值、CRPS 低且校准良好 | 不确定性过窄/过宽，不能用于决策 |",
            "| κ_T 分段预警 | 无真值或需在线快速检查 | 处于平稳区间；接近/超过 0 时触发复核 | 趋势吸收季节、可识别性受威胁 |",
            "| 未来扰动不变性测试 | 任何在线流程 | 未来扰动下输出不变 | 流程级泄漏，必须修复后再评估 |",
        ]
        lines[i + 1:i + 1] = checklist
        break
s = "\n".join(lines)

io.open(PAPER, "w", encoding="utf-8").write(s)
print("STR/Chen/reframing/checklist revision written", len(s))
