"""Address reviewer-style critique: reposition as evaluation framework, Holm, AR, unified ranks, etc."""
import io
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
s = io.open(PAPER, encoding="utf-8").read()

# ---------- title ----------
s = s.replace("# 时变季节性的可识别分解与无泄漏在线预测：条件、算法与实证",
              "# 时变季节分解的可信度：一个无泄漏评测框架与可解释参照系", 1)
s = s.replace("**Identifiable Decomposition of Time-Varying Seasonality: Conditions, Leak-Free Online Estimation, and Empirical Assessment**",
              "**Trustworthy Time-Varying Seasonal Decomposition: A Leak-Free Evaluation Framework and an Interpretable Reference**", 1)

# ---------- abstract ----------
i0 = s.index("## 摘要")
i1 = s.index("## 1 引言")
abstract = r"""## 摘要

时间序列分解是预测、异常检测、变点分析与决策支持的共同基础。真实数据中的季节性往往并非固定不变：振幅会漂移、相位会慢变、结构会突变；更快的局部周期变化则超出本文慢变包络的建模范围，作为失效边界的压力测试处理。现有深度分解模型多将分解视为网络内部模块，缺少对“何时能够唯一辨识分解”的理论刻画；同时，批处理预处理与评估流程中普遍存在使用未来信息的隐性泄漏，使结果难以在真实在线场景中复现。本文不以追求通用点预测 SOTA 为目标，而是构建一套“时变季节分解可信度”的评测与研究框架：将时变季节分解定义为带惩罚最小二乘并证明唯一性，给出频域可分离的充分条件 $\Omega+B<\omega_1$、时间尺度判据 $1/T_{\text{趋势}}+1/T_{\text{调制}}<1/P$ 与边界反例；提出严格因果的状态空间参考估计器 TVS-KF（超参数仅由历史边际似然估计，支持缺失/鲁棒更新）作为可解释参照系；给出无泄漏评测协议、未来扰动不变性测试与探索性诊断量。我们在 5 类合成机制（10 个随机种子）、11 个公开真实数据集、8760 小时 ElecDemand 多季节基准上，与 ETS-HW、DLinear、MLP、PatchTST、N-BEATS、Chronos-T5-Tiny 等做统一因果比较，并采用 Holm 多重比较校正、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向指标。关键发现是分解可信度与点预测精度并不一致：在合成漂移/突变/污染场景下 TVS-KF 分量恢复显著更优并带来预测收益；在真实中等规模数据上，Holm 校正后 TVS-KF 与 ETS-HW、DLinear 等强基线在多数数据集无显著差异；在小时级 ElecDemand 上 DLinear、PatchTST、N-BEATS 的纯预测误差明显更低，加入 AR(1) 残差状态仅带来边际改善，而 TVS-Multi 仍提供可解释的季节分解与不确定性。我们还量化了事后平滑/全样本拟合的“未来信息收益”，表明其无法通过未来扰动不变性检验。结论是：时间序列分解评测应从单一预测误差排序转向“可识别性条件 + 无泄漏协议 + 分量恢复/可信度诊断”的多维框架。

**关键词**：时间序列分解；时变季节性；无泄漏评测；可解释参照系；状态空间模型

**Abstract (English).** Seasonal decomposition underpins forecasting, anomaly detection, change-point analysis and decision support, yet real-world seasonality is rarely stationary: amplitude and phase drift slowly, regimes change abruptly, and faster local-period changes are treated as out-of-scope boundary stress tests. Existing deep decomposition models usually treat decomposition as an internal architectural module and provide little theory on when a time-varying decomposition is identifiable; in addition, batch preprocessing and evaluation pipelines often leak future information, making reported gains hard to reproduce in genuinely online settings. Rather than claiming a new state-of-the-art point forecaster, we build an evaluation and modeling framework for the trustworthiness of time-varying seasonal decomposition. We define the decomposition as a penalised least-squares problem, prove uniqueness, and derive a frequency-domain sufficient condition $\Omega+B<\omega_1$, a time-scale criterion $1/T_{\text{trend}}+1/T_{\text{modulation}}<1/P$, and an explicit boundary counterexample. We propose a strictly causal state-space reference estimator (TVS-KF) with marginal-likelihood hyper-parameter estimation, missing-value and robust updates, and multi-seasonal/AR(1) extensions, explicitly positioned as an interpretable reference rather than a universal forecaster. We formalise a leak-free evaluation protocol, a future-perturbation invariance test, and an exploratory diagnostic; Diebold–Mariano tests are reported with Holm correction. Experiments cover five synthetic regimes (ten seeds), eleven public real datasets, and a large-scale hourly ElecDemand multi-seasonal benchmark, against seasonal naive, local linear trend, fixed-seasonality state space, sliding dynamic harmonic regression, ETS-HW, DLinear, MLP, PatchTST, N-BEATS and zero-shot Chronos-T5-Tiny under a unified causal protocol, together with missing/outlier/harmonic-order/SNR sensitivity, an unknown-period experiment and decision-oriented metrics. The central finding is a decoupling between point-forecast accuracy and decomposition trustworthiness: TVS-KF improves component recovery and forecasting under controlled drift, abrupt changes and contamination; on real medium-scale series, after Holm correction it is mostly statistically indistinguishable from ETS-HW and DLinear; on hourly ElecDemand, DLinear, PatchTST and N-BEATS clearly outperform TVS-Multi in MSE, and an AR(1) residual yields only marginal gains, while TVS-Multi still provides interpretable seasonal components and uncertainty. We also quantify the future-information gain of ex-post smoothing and show that it fails the invariance test. We conclude that decomposition evaluation should move from single forecast-error rankings to a multi-dimensional framework combining identifiability conditions, leak-free protocols, component recovery and trust diagnostics.

**Keywords**: time-series decomposition; time-varying seasonality; leak-free evaluation; interpretable reference; state-space models

---

"""
s = s[:i0] + abstract + s[i1:]

# ---------- introduction ----------
s = s.replace("某些场景下局部周期本身也会变化。",
              "更快的局部周期变化（Chirp）则超出慢变包络的建模范围，作为失效边界的压力测试处理。")
i0 = s.index("本文的目标不是再堆叠")
i1 = s.index("## 2 相关工作")
intro_end = r"""本文的立场不是再提出一个追求通用点预测 SOTA 的骨干网络，而是回到“分解是否可信、是否偷看未来、何时可识别”这些基础问题。本文贡献如下：

- **形式化与可识别性**：将时变季节分解定义为带平滑惩罚的最小二乘问题并证明唯一性（定理 1）；给出频域充分条件 $\Omega+B<\omega_1$、时间尺度判据 $1/T_{\mu}+1/T_{\mathrm{mod}}<1/P$ 与边界反例（定理 2、3）；
- **可解释参照方法与扩展**：实现严格因果的 TVS-KF：超参数仅由历史数据的边际似然估计，支持缺失与 Huber 型鲁棒更新、满傅里叶季节基（含偶数周期 Nyquist 余弦）、多季节块与 AR(1) 残差扩展；明确其作为可解释参照系而非通用预测 SOTA 的定位；
- **无泄漏评测框架**：形式化信息流约束、未来扰动不变性测试、探索性诊断量 $\kappa_T$（明确其非单调/分段预警性质），并给出 Holm 校正的 DM 检验流程；
- **系统实证与核心发现**：在 5 类合成机制（10 个随机种子）、11 个公开真实数据集、8760 小时 ElecDemand 多季节基准上，与 ETS-HW、DLinear、MLP、PatchTST、N-BEATS、零样本 Chronos-T5-Tiny 做统一因果比较，并补充缺失/异常/谐波数/信噪比敏感性、未知周期与决策导向评估。核心发现是“预测精度排序与分解可信度排序并不一致”：合成数据上 TVS-KF 的分量恢复与漂移场景预测更优；真实中等规模数据上经 Holm 校正后与 ETS-HW/DLinear 大多无显著差异；小时级 ElecDemand 上 DLinear/PatchTST/N-BEATS 预测显著更好，而 TVS-Multi 的增量价值在于可解释季节分解与可信度诊断。

本文范围限定为单变量、已知固定周期、线性可加模型。慢变相位漂移可由旋转复数包络覆盖；更快的局部周期变化（Chirp）用于暴露模型边界；多变量、更多季节块与更大基础模型比较留作后续工作。对于乘性季节或强异方差数据，建议先做对数等方差稳定变换。

---

"""
s = s[:i0] + intro_end + s[i1:]

# ---------- line replacements ----------
lines = s.splitlines()


def replace_line(prefix, new):
    for idx, line in enumerate(lines):
        if line.startswith(prefix):
            lines[idx] = new
            return
    raise AssertionError("not found: " + prefix[:60])


replace_line("- **统计检验**：",
             "- **统计检验**：对一步预测损失序列做 Diebold–Mariano 检验（Newey–West HAC 协方差），并做 Holm–Bonferroni 多重比较校正：合成实验对 10 个种子分别检验并以带符号 Stouffer 合并，家族为 5 DGP × 9 基线 = 45 个合并检验；真实数据按单个数据集检验，家族为 11 数据集 × 10 基线 = 110 个一步 DM 检验。DM 检验仅针对一步预测，多步预测未做显著性检验，相关表述严格限定为一步。")

replace_line("图 5(b) 显示创新分配诊断量",
             "图 5(b) 显示创新分配诊断量 $\\kappa_T$ 的行为：在 $r\\le0.5$ 时中位 $\\kappa_T$ 约在 $-2.1$ 到 $-1.7$；当 $r\\ge0.65$ 时升至 0 以上，但**并非严格单调**（中位数序列为 0.53→0.16→1.44→0.98），因此只能作为分段预警（接近或超过 0 时提示检查）而非连续可信度指标。汇总所有种子后，$\\kappa_T$ 与季节分量 RMSE 的相关系数为 0.69，与趋势分量 RMSE 的相关系数为 0.53。直接从滤波分量做 90% 能量谱带宽估计的尝试噪声较大，未作为主诊断量。")

replace_line("表 9、表 10 与图 9 给出了",
             "表 9、表 10 与图 9 给出了 11 个真实数据集的预测结果（标准化对数/原始尺度）。在 8 种经典/线性方法中，TVS-KF 的一步与多步 MSE 平均排名分别为 2.00 与 2.64；将 PATCHTST、N-BEATS、Chronos 三种深度/基础模型纳入后，11 种方法的统一平均排名为：TVS-KF 2.09/3.36、ETS-HW 2.82/4.00、FS-KF 3.45/4.82、DHR-W 6.09/4.73、DLinear 4.73/4.91、季节朴素 7.36/6.09、MLP 7.73/8.55、PatchTST 6.55/7.00、N-BEATS 7.27/6.00、Chronos 7.73/5.91、LLT-KF 10.18/10.64。平均排名只反映相对次序，且候选集变化会改变排名数值；因此本文不再以子集排名作为核心证据。补充说明：LLT-KF 无季节项，UKgas 测试段标准化均值约 2.18（强趋势）且 Nottem 为强季节序列，其较大误差来自基线缺季节项而非 NaN/发散；其拟合参数位于边界（如 Nottem $r\\approx3\\times10^{-7}$），已通过无 NaN/发散检查。")

replace_line("**DM 检验。** 表 11 汇总了",
             "**DM 检验。** 表 11 汇总了经 Holm 校正后的一步 DM 检验结果（家族：11 个数据集 × 10 个基线 = 110 个检验；负的 MSE 变化表示 TVS-KF 更低）。校正后显著性明显保守：TVS-KF 相对 LLT-KF 10 个数据集显著更好/0 更差/1 不显著；相对 MLP 6/0/5；相对季节朴素法与 FS-KF 各 5/0/6；相对 PatchTST 与 N-BEATS 各 4/0/7；相对 Chronos 2/0/9；相对 ETS-HW 与 DLinear 各 1/0/10；相对 DHR-W 0/0/11。平均 MSE 相对 ETS-HW 仅低约 1.7%，相对 DLinear 低 25.0%（被少数数据集驱动），相对 FS-KF 低 14.6%。这说明在真实中等规模数据上，TVS-KF 相对最强平滑/线性基线的预测优势并不稳健，只在弱基线与部分数据上明显；本文不将“平均排名最低”作为主要结论。以上均为一步预测检验；多步预测未做显著性检验，例如 Car sales 多步 MSE 上 Chronos 为 0.1637、TVS-KF 为 0.2587，不能根据一步不显著推断多步不劣。")

replace_line("**决策导向评估。**",
             "**决策导向评估。** 在非对称绝对损失（低估惩罚为高估的 3 倍）下，使用保存的一步预测计算 11 个数据集上的平均排名：TVS-KF 1.82，FS-KF 3.00，DLinear 3.45，ETS-HW 3.64，DHR-W 4.00，季节朴素法 5.91，LLT-KF 6.18。该指标未做配对显著性检验，排名差异受成本比和数据集影响，应作为预测/分解质量的下游参考而非方法优越性的证据。")

replace_line("**合成数据上的深度基线。**",
             "**合成数据上的深度基线。** 表 12 将 DLinear、PatchTST、N-BEATS 与 TVS-KF 并列比较（每格为一步/多步 MSE，10 个种子均值）。注意 PatchTST 与 N-BEATS 是**紧凑实现**（见 5.2 节），并非原论文规模；因此以下比较只说明该配置下的结果，不能外推为优于原版大模型。在此配置下，Stationary、Drift、Abrupt、Robust 上 TVS-KF 的 MSE 低于 PatchTST 与 N-BEATS；例如 Drift 上 TVS-KF 为 0.293/0.325，PatchTST 为 0.339/0.382，N-BEATS 为 0.314/0.359，DLinear 为 0.308/0.341。Chirp 上 DLinear 最好（0.448/0.668），TVS-KF 多步为 0.837，PatchTST/N-BEATS 分别为 0.798/0.723。经 Holm 校正的 DM 检验显示：TVS-KF 相对紧凑版 PatchTST 在 5 类机制上仍显著更好；相对紧凑版 N-BEATS 在 Stationary、Drift、Abrupt 上显著更好，在 Chirp、Robust 上不显著。由于基线能力受限，本文不以“优于 PatchTST/N-BEATS”作为核心贡献。")

replace_line("**真实数据上的深度/基础模型。**",
             "**真实数据上的深度/基础模型。** 表 13 仅比较参与深度/基础模型对比的 5 种方法（PatchTST、N-BEATS 为紧凑实现，Chronos 为 Tiny 零样本），**不能与表 9/10 的 8 方法排名或正文的 11 方法统一排名并列解读**。全部 11 种方法的统一平均排名已在上文与图 11(b) 给出（TVS-KF 2.09/3.36，ETS-HW 2.82/4.00，…）。经 Holm 校正（家族 110 个一步检验）后，TVS-KF 相对 PatchTST 4/11 个数据集显著更好、0 更差、7 不显著；相对 N-BEATS 4/0/7；相对 Chronos 2/0/9；没有显著更差的数据集。Chronos 零样本在个别数据上有竞争力（如 UKgas 一步 0.0371 vs. TVS-KF 0.0377，DM 不显著；Car sales、Bike 上也不显著），但在短历史/强漂移数据上通常明显落后（Airline 0.0673 vs. 0.0128，A10 0.2618 vs. 0.0372）。以上均为一步预测 DM 检验；多步预测未做显著性检验，例如 Car sales 多步 Chronos 0.1637 优于 TVS-KF 0.2587。由于深度基线为紧凑配置且 Chronos 未微调，这些结果不能推断为优于原版规模模型；基础模型仍需独立评估。")

replace_line("图 10 以柱状图形式",
             "图 10 以柱状图汇总 8 种经典/线性方法在真实数据上的一步/多步 MSE 平均排名与非对称损失平均排名；TVS-KF 三项排名最低，但平均排名差距有限，且经 Holm 校正后多数差异不显著（见 6.5、6.6 节），因此仅作描述性汇总。")

replace_line("图 11 可视化了表 12 与表 13",
             "图 11(a) 可视化表 12 的合成数据深度基线对比；(b) 给出全部 11 种方法在真实数据上的统一平均排名，不再使用子集排名作为证据。")

replace_line("图 12 可视化了表 14",
             "图 12 可视化表 14 的大尺度 ElecDemand 小时级结果：TVS-Multi 与 TVS-Multi-AR1 优于 FS-Multi，但纯点预测精度远不及 DLinear、PatchTST、N-BEATS。")

replace_line("**大尺度小时级多季节基准。**",
             "**大尺度小时级多季节基准。** 表 14 给出 ElecDemand 小时级数据的比较。TVS-Multi 的一步/多步 MSE 为 0.0339/0.2260，优于固定季节的 FS-Multi（0.0380/0.2877，多步降低约 21.4%）与 Chronos 零样本（多步 0.2386）；加入 AR(1) 残差状态后 TVS-Multi-AR1 为 0.0328/0.2187，仅带来边际改善，远不能弥合与 DLinear（0.0053/0.0799，一步约 6.4 倍、多步约 2.8 倍）、PatchTST（0.0507/0.1430）、N-BEATS（0.0976/0.1413）以及 DHR-Multi 多步（0.1444）的差距。这说明问题不只是缺少 AR(1) 残差项，而是参数化季节基与小时级高频局部动态/强短时自相关不匹配：TVS-Multi 的价值在于显式多季节分解与不确定性，纯点预测在小时级场景应使用 DLinear、PatchTST、N-BEATS 等局部动态/线性模型。该失败结果支持本文的核心论点——预测精度与分解可信度必须分开评价——而不是把它当作脚注回避。")

replace_line("**与强基线/深度模型的关系。**",
             "**与强基线/深度模型的关系及本文定位。** 本文的核心贡献不是“TVS-KF 打败所有基线”，而是在统一无泄漏协议下，将可识别性条件、因果在线参考分解、无泄漏测试、分量恢复/诊断与多类基线放入同一评测框架，并展示预测精度与分解可信度排序的背离：小时级 ElecDemand 上 DLinear/PatchTST/N-BEATS 预测最好但给不出可验证的季节包络，TVS-Multi 预测较差却能给出显式季节分解与不确定性；真实中等规模数据上经 Holm 校正后 TVS-KF 与 ETS-HW/DLinear 大多无显著差异。深度基线均为紧凑实现、Chronos 为 Tiny 零样本模型；更大规模 Transformer/基础模型、多季节与多变量扩展仍待后续工作。")

replace_line("**非谐波季节形状与多季节扩展。**",
             "**非谐波季节形状与多季节扩展。** 在 5 谐波尖锐季节形状实验中，$K=4$ 的 TVS-KF 一步/多步 MSE 为 0.336/0.396，优于 DLinear（0.350/0.406）、ETS-HW（0.392/0.421）、$K=4$ 的 FS-KF（0.506/0.743），也优于 $K=2$ 的 TVS-KF（0.406/0.456）。这说明当真实季节形状不是低阶谐波时，增加谐波数可显著降低误差，而时变季节建模仍带来相对固定季节模型的收益。在日+周双季节合成数据上，TVS-Multi 一步/多步 MSE 为 0.318/0.390，明显优于 FS-Multi（0.368/0.500）、DLinear（0.485/0.537）与 DHR-Multi（0.834/1.225），说明“时变包络 + 频带分离”的建模思想可以推广到多个季节块。严格的块级可识别性证明仍待补充；第 6.6 节的小时级 ElecDemand 基准进一步显示，在真实高频多季节数据上 TVS-Multi 虽优于 FS-Multi，纯点预测精度仍不及 DLinear/PatchTST/N-BEATS。")

replace_line("6. **实证范围与基线**：",
             "6. **实证范围与基线**：11 个公开数据集多数为中短长度经典序列，虽已补入小时级 ElecDemand 多季节数据，但仍未包含 M4/M5 大规模零售、交通等更大规模基准；本文已与 PatchTST、N-BEATS（均为紧凑实现）及零样本 Chronos-T5-Tiny 比较，尚未包含 TimeMixer、TimesFM、Moirai 等其他模型/基础模型，也未验证原版规模的 Transformer/基础模型；AR(1) 残差仅在 ElecDemand 上试验且仅带来边际改善；多步预测未做 DM 显著性检验；这些比较可能改变定量结论，需要在更广泛基准上验证。")

replace_line("在 5 类合成机制（10 个随机种子）与 11 个公开真实数据集上，我们与 ETS-HW",
             "本文围绕“时变季节分解是否可信、如何在线计算、如何验证无泄漏”三个问题，给出了从理论到实证的评测框架。我们首先用带惩罚最小二乘定义时变季节分解，证明唯一性；在频域给出可分离充分条件 $\\Omega+B<\\omega_1$，并用反例说明边界外分解不唯一。随后我们实现严格因果的 TVS-KF 作为可解释参照系（含缺失/鲁棒、满傅里叶基、多季节块与 AR(1) 扩展），并建立无泄漏信息流约束、未来扰动不变性测试与创新分配诊断量。实验覆盖 5 类合成机制（10 个种子）、11 个公开真实数据集、8760 小时 ElecDemand 多季节基准以及 ETS-HW、DLinear、MLP、PatchTST、N-BEATS、Chronos-T5-Tiny 等基线，并报告 Holm 校正 DM 检验、敏感性、未知周期与决策导向评估。核心结论是：**预测精度排序与分解可信度排序并不一致**——在合成漂移/突变/污染场景下 TVS-KF 的分量恢复和预测更好；在真实中等规模数据上，Holm 校正后它与 ETS-HW/DLinear 等强基线大多无显著差异；在小时级 ElecDemand 上 DLinear/PatchTST/N-BEATS 预测显著更好，AR(1) 残差的边际改善无法弥合差距，但 TVS-Multi 仍提供可解释的季节分解与不确定性。泄漏实验进一步表明，事后平滑器虽然分量误差约为因果滤波的一半，却无法通过未来扰动不变性测试。我们认为，时间序列分解的未来方向不应只追求单一预测误差排名，而应发展“可识别性条件 + 无泄漏协议 + 分量恢复/可信度诊断”的多维评测体系，并在统一协议下比较更多模型与真实场景。")

s = "\n".join(lines)

# other small text updates
s = s.replace("比较方法为 TVS-Multi、FS-Multi、DHR-Multi（窗口 672 小时）、DLinear、PatchTST、N-BEATS、Chronos-T5-Tiny 与周季节朴素法（$\\hat y_{t+h}=y_{t+h-168}$）。",
              "比较方法为 TVS-Multi、TVS-Multi-AR1（在状态向量中加入 AR(1) 残差状态，$\\phi$ 与 $q_u$ 由边际似然估计）、FS-Multi、DHR-Multi（窗口 672 小时）、DLinear、PatchTST、N-BEATS、Chronos-T5-Tiny 与周季节朴素法（$\\hat y_{t+h}=y_{t+h-168}$）。")
s = s.replace("`run_unknown_period.py`、多季节扩展 `run_multiseason.py`、非谐波形状 `run_nonharmonic.py`",
              "`run_unknown_period.py`、多季节扩展 `run_multiseason.py`、大尺度 AR 扩展 `run_large_scale_ar.py`、Holm 校正 `run_holm.py`、非谐波形状 `run_nonharmonic.py`")

io.open(PAPER, "w", encoding="utf-8").write(s)
print("critique revision written", len(s))
