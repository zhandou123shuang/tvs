"""Remove over-claimed uniqueness contribution; reorder contributions; sync Chinese and English sources."""
import io
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")

# ---------------- Chinese Markdown ----------------
p = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
s = io.open(p, encoding="utf-8").read()

s = s.replace("将时变季节分解定义为带惩罚最小二乘并证明唯一性",
              "将时变季节分解定义为带惩罚最小二乘并说明其适定性", 1)
s = s.replace("We define the decomposition as a penalised least-squares problem, prove uniqueness, and derive",
              "We define the decomposition as a penalised least-squares problem, state its well-posedness, and derive", 1)

lines = s.splitlines()

def replace_prefix(prefix, new):
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            lines[i] = new
            return
    raise AssertionError("not found: " + prefix[:80])

idx = next(i for i, line in enumerate(lines) if line.startswith("- **形式化与可识别性**"))
new_bullets = [
    "- **无泄漏评测框架**：形式化信息流约束，提出组件级、无需真值、可嵌入 CI 的未来扰动不变性测试，给出四项可信度检查清单与 Holm 校正的 DM 流程；在 11 种方法 × 30 组（序列, 原点）设定上完成审计，主流因果实现全部通过，风险集中于流程级误用。",
    "- **核心实证发现**：在统一因果协议下，点预测精度排序与分解可信度排序可以明显背离——趋势分量 RMSE 差 3.7–5.3 倍，而一步 MSE 在多数真实数据集中与强基线统计上无法区分（Holm 校正后相对 ETS-HW 与 DLinear 均为 10/11 个数据集不显著）。",
    "- **可识别判据**：给出频域充分条件 $\\Omega+B<\\omega_1$、时间尺度判据 $1/T_{\\text{趋势}}+1/T_{\\text{调制}}<1/P$，并用显式构造证明边界外分解必然不唯一（定理 2、3）。",
    "- **可解释参照方法**：实现严格因果的 TVS-KF（DHR 的边际似然版本），支持缺失、鲁棒、多季节块与 AR(1) 扩展，定位为参照系而非通用预测 SOTA。",
]
lines[idx:idx + 4] = new_bullets
replace_prefix("需要指出，唯一性并不意味着小样本",
    "该命题只是问题适定性的声明，不构成本文的理论贡献；本文的理论内容在第 3.3–3.4 节。需要指出，唯一性并不意味着小样本或强噪声下估计误差一定小；它回答的是“在给定模型类与惩罚下分解是否 well-defined”。第 3.3—3.5 节讨论模型类之间的频率分离条件与统计可识别性，第 6 节给出有限样本下的实证表现。")
replace_prefix("本文围绕“时变季节性分解何时可信",
    "本文要回答的是时变季节分解何时可信、如何在线计算以及如何验证无泄漏。为此，我们给出带惩罚最小二乘的变分定义，在频域给出趋势与慢变季节可分离的充分条件 $\\Omega+B<\\omega_1$，将其解释为趋势变化率与季节调制速率之和小于季节基频，并通过显式反例说明条件失效时分解必然不唯一。基于这一理解，我们构建了严格因果的状态空间滤波算法 TVS-KF，利用边际似然仅用历史数据估计超参数、逐点更新状态，并支持缺失与异常值处理。我们还形式化了无泄漏信息流约束、未来扰动不变性测试与基于创新分配比的诊断量。")

s = "\n".join(lines)
io.open(p, "w", encoding="utf-8").write(s)

# ---------------- English LaTeX ----------------
p = os.path.join(ROOT, "ijf-latex", "main.tex")
s = io.open(p, encoding="utf-8").read()

# short abstract
import re
m = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", s, re.S)
assert m
short = r"""Time-varying seasonal decomposition raises three issues: identifiability, leak-free online estimation and trustworthiness. We define it via penalised least squares, state its well-posedness, and derive a frequency-domain sufficient condition and a boundary counterexample. We propose TVS-KF, a strictly causal state-space reference estimator with marginal-likelihood hyper-parameters and missing/robust updates. We also introduce a leak-free protocol, a component-level future-perturbation invariance test and a three-layer diagnostic checklist; an audit of 11 methods $\times$ 30 (series, origin) combinations finds causal implementations clean and locates leakage risk in workflow misuse. Experiments on five synthetic regimes, eleven real datasets and an hourly ElecDemand benchmark show a dissociation: TVS-KF improves component recovery under drift and contamination, but after Holm correction it is mostly indistinguishable from strong baselines on medium-scale data, and on hourly ElecDemand linear and neural models forecast better while TVS-KF still provides interpretable seasonal components and uncertainty."""
s = s[:m.start()] + "\\begin{abstract}\n" + short + "\n\\end{abstract}" + s[m.end():]

# contribution list
start = s.index("\\begin{itemize}", s.index("\\section{Introduction}"))
end = s.index("\\end{itemize}", start) + len("\\end{itemize}")
items = r"""\begin{itemize}
\item \textbf{A leak-free evaluation framework.} We formalise the information-flow constraint, propose a component-level future-perturbation invariance test that requires no ground truth and can be embedded in CI, and provide a four-item trust-diagnostic checklist plus a Diebold--Mariano procedure with Holm correction; an audit of 11 methods $\times$ 30 (series, origin) combinations finds mainstream causal implementations clean and locates leakage risk in workflow-level misuse.
\item \textbf{Central empirical finding.} Under a unified causal protocol, point-forecast accuracy and decomposition trustworthiness can diverge sharply: trend-component RMSE differs by a factor of 3.7--5.3, while one-step MSE is statistically indistinguishable from strong baselines on most real datasets (10/11 for both ETS-HW and DLinear after Holm correction).
\item \textbf{Identifiability criteria.} We derive the frequency-domain sufficient condition $\Omega+B<\omega_1$ and the time-scale criterion $1/T_{\mu}+1/T_{\mathrm{mod}}<1/P$, and use an explicit construction to prove that the decomposition is necessarily non-unique beyond the boundary (Theorems~\ref{thm:sep} and~\ref{thm:counter}).
\item \textbf{An interpretable reference method.} We implement the strictly causal TVS-KF (a marginal-likelihood version of DHR) with missing-value, robust, multi-seasonal and AR(1) extensions, positioned as a reference rather than a universal forecasting state of the art.
\end{itemize}"""
s = s[:start] + items + s[end:]

# 3.2 disclaimer
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith("Uniqueness does not imply"):
        lines[i] = "This proposition is only a statement of well-posedness and is not a theoretical contribution of this paper; the theoretical content is in Sections~\\ref{sec:freq}--\\ref{sec:boundary}. " + line
        break
s = "\n".join(lines)

# conclusion
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith("This paper addresses three questions"):
        lines[i] = "This paper addresses when time-varying seasonal decomposition is trustworthy, how to compute it online, and how to verify the absence of leakage. To this end, we give a penalised least-squares variational definition, derive the frequency-domain sufficient condition $\\Omega+B<\\omega_1$ for separating the trend from slowly varying seasonality, interpret it as the sum of the trend variation rate and the seasonal modulation rate being smaller than the seasonal fundamental frequency, and use an explicit counterexample to show that decomposition is necessarily non-unique when the condition fails. Building on this understanding, we construct the strictly causal state-space filter TVS-KF, which estimates hyper-parameters from historical data by marginal likelihood, updates states online and supports missing values and outliers. We also formalise the leak-free information-flow constraint, the future-perturbation invariance test and an innovation-allocation diagnostic."
        break
s = "\n".join(lines)
io.open(p, "w", encoding="utf-8").write(s)

# full abstract file
p = os.path.join(ROOT, "ijf-latex", "abstract_full.tex")
s = io.open(p, encoding="utf-8").read()
s = s.replace("prove uniqueness", "state its well-posedness")
io.open(p, "w", encoding="utf-8").write(s)
print("updated Chinese and English novelty/contribution claims")
