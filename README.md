# 时变季节分解的可信度：无泄漏评测框架与可解释参照系（研究项目）

本目录包含研究方案、完整论文手稿、代码、扩展后的实验数据、原始结果与图表。英文翻译与 International Journal of Forecasting 的 LaTeX 项目位于 `ijf-latex/`（`main.tex`、`references.bib`、图表与 `elsarticle` 模板文件）。

## 目录结构

```
.
├── README.md
├── requirements.txt
├── code/
│   ├── tvs_core.py              # 时变季节状态空间模型、Kalman 滤波、RTS 平滑、拟合与指标
│   ├── baselines_extra.py       # ETS-HW、DLinear、MLP、DM 检验、周期估计
│   ├── synth.py                 # 合成数据生成器
│   ├── run_main_synthetic.py    # 主合成基准（10 seeds，扩展基线）
│   ├── run_identifiability.py   # 分离比扫描与诊断量
│   ├── run_sensitivity.py       # 缺失/异常/K/SNR 敏感性
│   ├── run_unknown_period.py    # 未知周期实验
│   ├── run_multiseason.py       # 日+周多季节扩展实验
│   ├── run_nonharmonic.py       # 5 谐波非谐波季节形状实验
│   ├── deep_baselines.py        # PatchTST / N-BEATS（PyTorch 紧凑实现）
│   ├── run_deep_synthetic.py    # 合成数据深度基线实验
│   ├── run_deep_real.py         # 真实数据深度基线实验
│   ├── chronos_baseline.py      # Chronos-T5-Tiny 零样本封装
│   ├── run_chronos_real.py      # 11 个真实数据 Chronos 零样本评估
│   ├── run_chronos_large.py     # 大尺度 ElecDemand 上 Chronos 多步评估
│   ├── run_large_scale.py       # 小时级 ElecDemand 多季节大尺度基准
│   ├── run_large_scale_ar.py    # ElecDemand 上 AR(1) 残差状态扩展
│   ├── run_holm.py              # 真实/合成 DM 检验与 Holm 校正
│   ├── make_deep_tables.py      # 表 12–14
│   ├── run_leakage.py           # 泄漏诊断与未来扰动不变性测试
│   ├── run_leakage_all.py       # 对全部 11 种方法做未来扰动不变性测试
│   ├── run_leakage_multi.py     # 3 条序列 x 10 个原点的多原点扰动通过率
│   ├── run_real.py              # 11 个公开真实数据集实验
│   ├── run_mlp_extra.py         # 补充 MLP 基线结果
│   ├── run_dm_tests.py          # Diebold-Mariano 检验
│   ├── run_decision_eval.py     # 非对称损失决策导向评估
│   ├── make_figures.py          # 生成 12 幅图（Pillow）
│   ├── make_tables.py           # 生成表 1–11
│   ├── make_deep_tables.py      # 生成表 12–14
│   ├── plot_utils.py            # Pillow 绘图工具
│   ├── md_to_docx.py            # Markdown -> DOCX（预览）
│   ├── revise_paper.py          # 初稿修订组装脚本（可选）
│   ├── revise_paper_deep.py     # 深度/大规模章节脚本
│   ├── revise_paper_critique.py # 评审意见修订（Holm/AR/定位）
│   ├── add_more_figures.py      # 补充图插入脚本
├── data/                        # 11 个真实数据集 + 辅助数据
```
## 复现实验在本目录执行：

```bash
python code/run_main_synthetic.py      # 约 10 分钟（10 seeds）
python code/run_identifiability.py     # 约 3-4 分钟
python code/run_sensitivity.py         # 约 5 分钟
python code/run_unknown_period.py      # 约 1 分钟
python code/run_multiseason.py         # 约 1-2 分钟
python code/run_nonharmonic.py         # 约 1 分钟
python code/run_deep_synthetic.py      # 约 5-10 分钟（需 torch）
python code/run_deep_real.py           # 约 1 分钟（需 torch）
python code/run_large_scale.py         # 约 1-3 分钟（需 torch）
python code/run_large_scale_ar.py      # 约 1-2 分钟（需 torch，AR(1) 扩展）
python code/run_chronos_real.py        # 约 2-5 分钟（需 chronos + 权重）
python code/run_chronos_large.py       # 约 1 分钟
python code/make_deep_tables.py
python code/run_leakage.py             # 约 30 秒
python code/run_leakage_all.py         # 全部 11 种方法的扰动测试（需 torch/chronos）
python code/run_leakage_multi.py       # 多原点/多序列扰动通过率（需 torch/chronos）
python code/run_real.py                # 约 40 秒（11 个数据集）
python code/run_mlp_extra.py           # 将 MLP 结果并入真实/合成 JSON
python code/run_dm_tests.py            # DM 检验
python code/run_holm.py                # Holm 校正 DM 检验（表 4/11 依赖）
python code/run_decision_eval.py       # 决策导向评估
python code/make_figures.py
python code/make_tables.py
python code/md_to_docx.py
```

说明：`run_mlp_extra.py` 会往 `main_synthetic_v2.json` 与 `real_results_v2.json` 追加 MLP 记录；建议先跑完 `run_main_synthetic.py` 与 `run_real.py`。所有随机种子固定；图表由 Pillow 绘制（环境中未安装 matplotlib）。
