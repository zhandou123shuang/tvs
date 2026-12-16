"""Insert multi-origin perturbation results (Table A3) and reframe evidence."""
import io
import os
import json

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
s = io.open(PAPER, encoding="utf-8").read()

# Abstract
s = s.replace("在全部 11 种方法的测试中，主流因果实现基本通过，真正的泄漏风险主要来自流程级误用",
              "在 11 种方法 × 30 个（序列,原点）组合上，主流因果实现全部通过，真正的泄漏风险主要来自流程级误用", 1)
s = s.replace("Across 11 methods, mainstream causal implementations essentially pass; the real leakage risk lies in workflow-level misuse",
              "Across 11 methods × 30 (series, origin) combinations, mainstream causal implementations all pass; the real leakage risk lies in workflow-level misuse", 1)

# 6.4 paragraph rewrite
old_start = "我们进一步把扰动测试跑遍 11 种方法"
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith(old_start):
        lines[i] = "我们进一步把扰动测试跑遍 11 种方法（附录 A 表 A1、表 A3）：所有 11 个因果实现在 origin=800、target=801 上的预测变化为 0；在 3 条序列（Drift、Abrupt、ElecDemand daily）×10 个随机原点共 30 个“序列×原点”组合上，每个因果方法均 30/30 通过；两个泄漏对照（RTS 平滑器、全样本 DHR）0/30 通过，按预期失败。**更重要的结论是：主流因果实现基本是干净的**；真正需要治理的泄漏风险主要来自流程级误用——全样本分解、全样本标准化、使用测试段调参/早停、把 RTS 平滑输出当作在线分解。测试还捕获了本文 `run_filter` 初版扩散先验使用全序列方差的约 $2\\times10^{-5}$ 级初始化细节泄漏（改为仅使用初始 30 个观测后修复）；它只是初始化瞬态，不应被解读为模型内部存在系统性泄漏。修复前后主要测试段指标在报告精度内不变。"
        break
s = "\n".join(lines)

# Conclusion remove redundancy
s = s.replace("全基线的未来扰动测试（附录 A）进一步表明，11/11 个因果实现可以通过，而平滑器与全样本 DHR 失败；该测试显示 11/11 个主流因果实现基本干净，真正的风险在流程级误用；本文自身一处 $10^{-5}$ 级初始化细节泄漏也已捕获并修复。",
              "全基线的未来扰动测试（附录 A）进一步表明，11 种因果实现各自 30/30 通过（3 条序列 ×10 个随机原点），而平滑器与全样本 DHR 全部失败；主流因果实现基本干净，真正的风险在流程级误用；本文自身一处 $10^{-5}$ 级初始化细节泄漏也已捕获并修复。", 1)

# Appendix A1 note reframing
s = s.replace("注：11/11 个因果实现通过（容差 $10^{-6}$）；两个泄漏对照按预期失败。测试还暴露了本文 `run_filter` 初版扩散先验使用全序列方差的细节泄漏（LLT/FS 变化约 $2\\times10^{-5}$）；改为仅使用初始 30 个观测后全部通过。",
              "注：11/11 个因果实现通过（容差 $10^{-6}$）；两个泄漏对照按预期失败。多原点结果见表 A3。更重要的结论是主流因果实现基本干净，真正的风险主要在流程级误用；测试还暴露了本文 `run_filter` 初版扩散先验使用全序列方差的 $10^{-5}$ 级初始化细节泄漏（LLT/FS 变化约 $2\\times10^{-5}$），改为仅使用初始 30 个观测后全部通过。", 1)

# Insert Table A3 before data availability
d = json.load(open(os.path.join(ROOT, "results", "leakage_multi.json")))
tbl = ["**表 A3  多原点未来扰动不变性测试通过率（3 条序列 × 10 个随机原点；每个方法 30 次）**", "",
       "| 方法 | 类型 | 通过数/总数 | 通过率 |", "|---|---|---|---|"]
for row in d["summary"]:
    typ = "因果" if row["category"] == "causal" else "泄漏对照"
    tbl.append(f"| {row['method']} | {typ} | {row['passes']}/{row['n']} | {row['pass_rate']:.2f} |")
tbl += ["", "注：3 条序列为 Drift（种子 0）、Abrupt（种子 0）与 ElecDemand 日数据；每个方法在每个序列上随机取 10 个原点，容差 $10^{-6}$。深层/MLP 在重复测试中使用较少训练轮数以控制计算量（10 个 epoch；MLP 100 个 epoch）。结果：11 种因果方法各自 30/30 通过，两个泄漏对照 0/30。"]
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith("## 数据与代码可用性"):
        lines[i:i] = tbl + [""]
        break
s = "\n".join(lines)

io.open(PAPER, "w", encoding="utf-8").write(s)
print("multi-origin revision written", len(s))
