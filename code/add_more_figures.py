"""Insert additional figures (targeting a richer visual presentation) into the paper."""
import io
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
s = io.open(PAPER, encoding="utf-8").read()

# 1) protect existing figure references with tokens
s = re.sub(r"图 (\d+)", lambda m: f"[[FIGOLD{m.group(1)}]]", s)

# 2) rename image paths of old figures to their new numbers
s = s.replace("../figures/fig3_identifiability.png", "../figures/fig5_identifiability.png")
s = s.replace("../figures/fig4_sensitivity.png", "../figures/fig6_sensitivity.png")
s = s.replace("../figures/fig5_leakage.png", "../figures/fig8_leakage.png")
s = s.replace("../figures/fig6_real.png", "../figures/fig9_real.png")

lines = s.splitlines()


def insert_before_prefix(prefix, block_lines):
    global lines
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            lines = lines[:i] + block_lines + [""] + lines[i:]
            return
    raise AssertionError("prefix not found: " + prefix)


# Figure 3: component recovery, before the paragraph starting with 从表 1–4
insert_before_prefix("从表 1–4 与", [
    "图 3 进一步给出趋势与季节分量的恢复误差对比：在 Drift、Abrupt、Chirp 与 Robust 上，TVS-KF 的两类分量 RMSE 均显著低于 FS-KF；平稳季节下二者接近。",
    "",
    "![图 3  合成数据分量恢复误差对比（10 个种子均值，误差线为标准差）：(a) 趋势分量 RMSE；(b) 季节分量 RMSE。](../figures/fig3_component.png)",
])

# Figure 4: prediction intervals, before 6.2
insert_before_prefix("### 6.2 可识别性扫描与诊断量", [
    "图 4 展示了 Drift 与 Chirp 机制测试段前 120 个点的一步预测及 TVS-KF 的 90% 预测区间；区间在大多数时刻覆盖实际值，并随滤波状态在线更新。",
    "",
    "![图 4  Drift（左）与 Chirp（右）机制测试段前 120 个点的一步预测与 TVS-KF 90% 预测区间（种子 0）。](../figures/fig4_intervals.png)",
])

# Figure 7: K ablation and SNR, before unknown-period paragraph
insert_before_prefix("**未知周期。**", [
    "图 7 将表 6 与表 7 的结果绘制为曲线：Drift 上 $K=2$ 最优，而 Chirp 上 $K=1$ 最优，$K$ 增大导致 TVS-KF 过拟合；随噪声增大所有方法误差上升，但 TVS-KF 在各噪声水平下保持最低。",
    "",
    "![图 7  敏感性与消融：(a) 谐波数 K 对一步 MSE 的影响；(b) 噪声水平对一步 MSE 的影响（3 个种子均值）。](../figures/fig7_ksnr.png)",
])

# Figure 10: real average ranks, before 6.6
insert_before_prefix("### 6.6 深度/基础模型对比与大尺度多季节基准", [
    "图 10 以柱状图形式汇总真实数据上的一步/多步 MSE 平均排名与非对称损失平均排名：TVS-KF 在三项指标下均为最优。",
    "",
    "![图 10  真实数据上的平均排名（11 个数据集，越低越好）：(a) 一步 MSE；(b) 多步 MSE；(c) 非对称损失。](../figures/fig10_real_ranks.png)",
])

# Figure 11: deep/foundation comparison, before large-scale paragraph
insert_before_prefix("**大尺度小时级多季节基准。**", [
    "图 11 可视化了表 12 与表 13 的主要结果：合成数据上 TVS-KF 在多数机制上优于 PatchTST/N-BEATS，真实数据上其在 5 种深度/基础模型对比中的平均排名最低。",
    "",
    "![图 11  深度/基础模型对比：(a) 合成数据一步 MSE（10 个种子均值）；(b) 真实数据 5 种方法的平均排名。](../figures/fig11_deep.png)",
])

# Figure 12: large-scale benchmark, before discussion
insert_before_prefix("### 6.7 讨论与定位", [
    "图 12 可视化了表 14 的大尺度 ElecDemand 小时级结果：TVS-Multi 优于 FS-Multi，但纯点预测精度不及 DLinear/PatchTST/N-BEATS。",
    "",
    "![图 12  ElecDemand 小时级多季节基准：(a) 一步 MSE；(b) 多步 MSE（h=1..24，145 个日原点）。](../figures/fig12_large.png)",
])

s = "\n".join(lines)
mapping = {1: "图 1", 2: "图 2", 3: "图 5", 4: "图 6", 5: "图 8", 6: "图 9"}
for old, new in mapping.items():
    s = s.replace(f"[[FIGOLD{old}]]", new)

io.open(PAPER, "w", encoding="utf-8").write(s)
print("figures inserted; chars", len(s))
