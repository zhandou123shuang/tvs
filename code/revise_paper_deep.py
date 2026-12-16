"""Insert deep/foundation and large-scale benchmark sections into the revised paper."""
import io
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
s = io.open(PAPER, encoding="utf-8").read()
t = io.open(os.path.join(ROOT, "results", "tables_deep.md"), encoding="utf-8").read()
parts = re.split(r"(?=\*\*表 \d+\s)", t)
tables = {}
for part in parts:
    m = re.match(r"\*\*表 (\d+)\s", part)
    if m:
        tables[int(m.group(1))] = part.strip()

# 1) add deep baselines to 5.2
anchor = "所有状态空间方法与 DHR 的超参数/系数估计只使用各自预测原点之前的数据"
assert anchor in s
deep_baselines = r"""此外，我们在第 6.6 节加入三类深度/基础基线：**PatchTST（紧凑实现）** 采用通道独立的 patch Transformer（patch 长度 12、步长 6、$d_{\text{model}}=32$、2 个注意力头、2 层编码器、FFN 维数 64、dropout 0.1），输入做实例归一化；**N-BEATS（通用紧凑版）** 使用 2 个残差 block，每个 block 为 3 层 64 维全连接网络并输出 backcast/forecast；两者均在训练段滑动窗口上以 MSE、AdamW（学习率 $10^{-3}$、权重衰减 $10^{-4}$）训练，最多 50 个 epoch，并使用最后 10% 窗口做早停（耐心 10）。**Chronos-T5-Tiny** 为零样本基础模型（context 长度 $\le512$，采样 10 条路径取中位数作为点预测），不做任何微调。深度模型仅在训练段拟合（实例归一化/标准化参数也只来自训练段），预测完全按因果方式生成。

"""
s = s.replace(anchor, deep_baselines + anchor, 1)

# 2) add large-scale benchmark description after real datasets section (before 5.6)
anchor2 = "### 5.6 缺失、异常、谐波数、信噪比与未知周期实验"
assert anchor2 in s
large_desc = r"""此外，为验证大尺度多季节场景，我们在 ElecDemand 半小时数据上按小时平均得到的小时级序列（$T=8760$）上构造大尺度基准：前 60%（5256）训练、后 40%（3504）测试；周期块 $[24,168]$、谐波 $(3,2)$，$H=24$。一步预测在全部 3504 个测试小时上评价；多步预测在每 24 小时一个原点（共 145 个日原点）上预测 24 步并评价。比较方法为 TVS-Multi、FS-Multi、DHR-Multi（窗口 672 小时）、DLinear、PatchTST、N-BEATS、Chronos-T5-Tiny 与周季节朴素法（$\hat y_{t+h}=y_{t+h-168}$）。

"""
s = s.replace(anchor2, large_desc + anchor2, 1)

# 3) insert new subsection 6.6 before discussion and renumber discussion
anchor3 = "### 6.6 讨论与定位"
assert anchor3 in s
deep_section = r"""### 6.6 深度/基础模型对比与大尺度多季节基准

**合成数据上的深度基线。** 表 12 将 DLinear、PatchTST、N-BEATS 与 TVS-KF 并列比较（每格为一步/多步 MSE，10 个种子均值）。在 Stationary、Drift、Abrupt、Robust 上，TVS-KF 的一步/多步 MSE 均低于 PatchTST 与 N-BEATS；例如 Drift 上 TVS-KF 为 0.293/0.325，PatchTST 为 0.339/0.382，N-BEATS 为 0.314/0.359，DLinear 为 0.308/0.341。Chirp 上 DLinear 仍最好（0.448/0.668），TVS-KF 多步为 0.837，PatchTST/N-BEATS 分别为 0.798/0.723。DM 检验（10 个种子合并）显示：TVS-KF 相对 PatchTST 在全部 5 类机制上显著更好；相对 N-BEATS 在 Stationary、Drift、Abrupt 上显著更好（合并 p<0.001），在 Chirp 与 Robust 上差异不显著（p=0.675、0.228）。

""" + tables[12] + r"""

**真实数据上的深度/基础模型。** 表 13 比较 DLinear、PatchTST、N-BEATS、Chronos-T5-Tiny 与 TVS-KF（11 个数据集，每格为一步/多步 MSE）。在 5 种方法的比较中，TVS-KF 的一步与多步 MSE 平均排名分别为 1.27 与 1.91，仍为最低；DLinear 为 2.55/2.73，Chronos 为 3.91/3.36，PatchTST 为 3.27/3.82，N-BEATS 为 4.00/3.18。逐数据集 DM 检验显示：TVS-KF 相对 PatchTST 在 7/11 个数据集显著更好（0 个显著更差），相对 N-BEATS 6/11 显著更好（0 个更差），相对 Chronos 8/11 显著更好（0 个更差，其余 3 个不显著）。Chronos 零样本在个别数据上具有竞争力（如 UKgas 一步 0.0371 vs. TVS-KF 0.0377，DM 不显著；Car sales、Bike 上也不显著），但在短序列或强漂移数据上通常明显落后（如 Airline 0.0673 vs. 0.0128，A10 0.2618 vs. 0.0372）。这说明零样本基础模型并不能替代针对具体序列的时变季节分解与建模，尤其在短历史、强季节性数据上。

""" + tables[13] + r"""

**大尺度小时级多季节基准。** 表 14 给出 ElecDemand 小时级数据的比较。TVS-Multi 的一步/多步 MSE 为 0.0339/0.2260，优于固定季节的 FS-Multi（0.0380/0.2877，多步降低约 21.4%）与 Chronos 零样本（多步 0.2386），也优于此前的 TVS-Multi 日平均单周期结果所暗示的水平；但 **DLinear（0.0053/0.0799）、PatchTST（0.0507/0.1430）与 N-BEATS（0.0976/0.1413）在纯预测精度上明显更强**，DHR-Multi 的多步 MSE（0.1444）也优于 TVS-Multi。该结果揭示了一个重要边界：在小时级高频数据中，日内/周内季节形状复杂且短期自相关很强，仅用少量谐波加随机游走包络不足以刻画短时动态；TVS-Multi 的优势在于显式的多季节分解与不确定性，但若目标是纯点预测精度，应引入自回归残差状态/更强局部动态建模，或直接使用 DLinear/PatchTST 等方法。我们将此作为重要局限与后续改进方向，而非回避该结果。

""" + tables[14] + r"""

### 6.7 讨论与定位"""
s = s.replace(anchor3, deep_section, 1)

# 4) update abstract (Chinese and English) to mention deep/foundation + large-scale
old_c = "同时报告 Diebold–Mariano（DM）检验、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向指标。结果表明："
new_c = "同时报告 Diebold–Mariano（DM）检验、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向指标，并进一步与 PatchTST、N-BEATS、Chronos-T5-Tiny 以及小时级多季节 ElecDemand 基准进行比较。结果表明："
assert old_c in s
s = s.replace(old_c, new_c, 1)
old_c2 = "但在快速调频场景下不及 DLinear、部分真实数据上不及 ETS-HW。"
new_c2 = "但在快速调频场景下不及 DLinear、部分真实数据上不及 ETS-HW；在小时级 ElecDemand 多季节数据上，TVS-Multi 优于 FS-Multi，但纯预测精度仍不及 DLinear/PatchTST/N-BEATS。"
assert old_c2 in s
s = s.replace(old_c2, new_c2, 1)
old_e = "with an average rank of 1.82 under asymmetric loss; it is, however, outperformed by DLinear in fast-chirp regimes and by ETS-HW on some real datasets."
new_e = "with an average rank of 1.82 under asymmetric loss; it is, however, outperformed by DLinear in fast-chirp regimes and by ETS-HW on some real datasets. We further compare with PatchTST, N-BEATS and the zero-shot Chronos-T5-Tiny foundation model, and add a large-scale multi-seasonal hourly ElecDemand benchmark: TVS-Multi improves over FS-Multi but remains behind DLinear/PatchTST/N-BEATS in pure point-forecast accuracy."
assert old_e in s
s = s.replace(old_e, new_e, 1)

# 5) update intro contribution bullet 5
old_b = "- **系统实证**：在 5 类合成机制（10 个随机种子）与 11 个公开真实数据集上，与季节朴素、局部线性趋势状态空间、固定季节状态空间、滑动动态谐波回归、ETS-HW、DLinear、MLP 等基线在统一因果协议下比较，并报告 DM 检验、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向指标。"
new_b = "- **系统实证**：在 5 类合成机制（10 个随机种子）与 11 个公开真实数据集上，与季节朴素、局部线性趋势状态空间、固定季节状态空间、滑动动态谐波回归、ETS-HW、DLinear、MLP、PatchTST、N-BEATS 以及零样本 Chronos-T5-Tiny 在统一因果协议下比较，并报告 DM 检验、缺失/异常/谐波数/信噪比敏感性、未知周期实验、决策导向指标以及 8760 小时多季节 ElecDemand 大尺度基准。"
assert old_b in s
s = s.replace(old_b, new_b, 1)

# 6) update limitations point 1 and 6
old_l1 = "虽然第 6.3 节给出了日+周双季节的合成扩展实验，但其理论证明、真实小时级多季节数据与更多季节块（如日+周+年）的验证仍不充分。ElecDemand 仅按日平均为单周期序列。"
new_l1 = "第 6.3 节给出了日+周双季节的合成扩展实验，第 6.6 节给出了小时级 ElecDemand 多季节基准；但其理论证明、更多季节块（如日+周+年）的验证仍不充分，且 ElecDemand 上 TVS-Multi 的纯预测精度不及 DLinear/PatchTST/N-BEATS。"
assert old_l1 in s
s = s.replace(old_l1, new_l1, 1)
old_l6 = "6. **实证范围与基线**：11 个公开数据集大多为中短长度经典序列；未包含 M4/M5 大规模零售、小时级多季节电力/交通等更大规模数据；未与 PatchTST、N-BEATS、TimeMixer 等 Transformer/深度模型以及 Chronos、TimesFM、Moirai 等基础模型进行统一无泄漏对比；DM 检验在单序列真实数据上功效有限；这些比较可能改变定量结论，需要在更广泛基准上验证。"
new_l6 = "6. **实证范围与基线**：11 个公开数据集大多数为中短长度经典序列，虽已补入小时级 ElecDemand 多季节数据，但仍未包含 M4/M5 大规模零售、交通等更大规模基准；本文已与 PatchTST、N-BEATS、Chronos-T5-Tiny 比较，但尚未包含 TimeMixer、TimesFM、Moirai 等其他模型/基础模型；DM 检验在单序列真实数据上功效有限；这些比较可能改变定量结论，需要在更广泛基准上验证。"
assert old_l6 in s
s = s.replace(old_l6, new_l6, 1)

# 7) data availability update
old_da = "`run_unknown_period.py`、多季节扩展 `run_multiseason.py`、非谐波形状 `run_nonharmonic.py`、真实数据 `run_real.py`"
new_da = "`run_unknown_period.py`、多季节扩展 `run_multiseason.py`、非谐波形状 `run_nonharmonic.py`、真实数据 `run_real.py`、深度基线 `deep_baselines.py`/`run_deep_synthetic.py`/`run_deep_real.py`、Chronos 零样本 `chronos_baseline.py`/`run_chronos_real.py`/`run_chronos_large.py`、大尺度基准 `run_large_scale.py`"
assert old_da in s
s = s.replace(old_da, new_da, 1)
old_da2 = "（Airline、Car sales、A10、US electricity、AusBeer、Qcement、Nottem、Bike sharing、ElecDemand、UKgas、USAccDeaths 等公开数据）"
new_da2 = "（Airline、Car sales、A10、US electricity、AusBeer、Qcement、Nottem、Bike sharing、ElecDemand、UKgas、USAccDeaths 等公开数据）；Chronos-T5-Tiny 权重需从 HuggingFace 镜像下载到 `models/chronos-t5-tiny`（不随代码包分发）"
assert old_da2 in s
s = s.replace(old_da2, new_da2, 1)

io.open(PAPER, "w", encoding="utf-8").write(s)
print("deep/large sections inserted; chars", len(s))
