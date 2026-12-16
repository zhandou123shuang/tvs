# 时变季节分解的可信度：无泄漏评测框架与可解释参照系（研究项目）

本目录包含研究方案、完整论文手稿、代码、扩展后的实验数据、原始结果与图表。英文翻译与 International Journal of Forecasting 的 LaTeX 项目位于 `ijf-latex/`（`main.tex`、`references.bib`、图表与 `elsarticle` 模板文件）。

## 目录结构

```
.
├── research-proposal-time-varying-seasonality.md   # 前期研究方案
├── README.md
├── requirements.txt
├── ijf-latex/                       # 英文论文的 IJF LaTeX 项目（elsarticle + references.bib）
├── paper/
│   ├── time-varying-seasonality-paper.md            # 完整论文手稿（中文，含英文摘要）
│   ├── time-varying-seasonality-paper.docx          # Word 版本（pandoc/公式版）
│   ├── time-varying-seasonality-paper.pdf           # PDF 版本（公式版）
│   ├── time-varying-seasonality-paper-custom.docx   # 早期自定义排版备份
│   └── time-varying-seasonality-paper-custom.pdf    # 早期自定义排版备份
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
├── results/                     # *_v2.json、dm_tests.json、decision_eval.json、multiseason.json、nonharmonic.json 等
└── figures/                     # 论文 12 幅图（600 dpi 高清 PNG）
    ├── fig1_example.png         # 分解示例
    ├── fig2_benchmark.png       # 合成基准 MSE
    ├── fig3_component.png       # 分量恢复误差
    ├── fig4_intervals.png       # 一步预测与 90% 区间
    ├── fig5_identifiability.png # 可识别性扫描与诊断量
    ├── fig6_sensitivity.png     # 缺失/异常鲁棒性
    ├── fig7_ksnr.png            # K 消融与 SNR 敏感性
    ├── fig8_leakage.png         # 泄漏诊断与未来扰动
    ├── fig9_real.png            # 真实数据预测示例
    ├── fig10_real_ranks.png     # 真实数据平均排名与非对称损失排名
    ├── fig11_deep.png           # 深度/基础模型对比
    └── fig12_large.png          # ElecDemand 小时级多季节基准
```

## 本轮补充实验（相对初稿）

1. 合成实验种子从 5 增至 10，并新增强基线 **ETS-HW、DLinear、MLP**。
2. 在 **11 个公开真实数据集**上评估（Airline、Car sales、A10、US electricity、AusBeer、Qcement、Nottem、Bike sharing、ElecDemand、UKgas、USAccDeaths）；真实数据使用满傅里叶季节基（偶数周期含 Nyquist 余弦）。
3. 新增 **Diebold–Mariano 检验**（含跨种子合并 p 值）。
4. 新增 **缺失值、离群点、谐波数 $K$、信噪比**敏感性实验。
5. 周期估计代码保留（`run_unknown_period.py`），但该零结果不再在论文正文报告。
6. 新增真实数据上的 **非对称损失（3:1）决策导向评估**。
7. 保留并强化 **无泄漏协议、未来扰动不变性测试、创新分配诊断量**。
8. 新增 **非谐波季节形状** 与 **日+周多季节扩展** 合成实验。
9. 新增 **PatchTST、N-BEATS 深度基线**（PyTorch 从零训练）与 **Chronos-T5-Tiny 零样本基础模型** 对比。
10. 新增 **小时级 ElecDemand（T=8760）多季节大尺度真实基准**，比较 TVS-Multi、FS-Multi、DHR-Multi、DLinear、PatchTST、N-BEATS、Chronos 与周季节朴素法。
11. 对 **DM 检验加入 Holm 多重比较校正**（真实家族 11×10=110 个一步检验；合成家族 5×9=45 个合并检验）。
12. 新增 **TVS-Multi-AR1**（AR(1) 残差状态）在 ElecDemand 上的验证。
13. 按评审意见重新定位为“**无泄漏评测框架 + 可解释参照系**”：删除子集排名卖点，统一报告全部 11 种方法排名，明确深度基线为紧凑实现，并在正文与摘要中如实呈现 ElecDemand 上预测精度与分解可信度的背离。
14. 补齐文献与定位：加入 DHR（Young et al., 1999）、STR（Dokumentov & Hyndman, 2021）、非容许性/季节分解（Fiorentini & Planas, 1998; Maravall, 2016）以及 2025–2026 泄漏评测文献（Meyer et al., 2025a/b; Chen et al., 2026; Li, 2026; Jeon et al., 2026），并改写引言/相关工作/讨论中隐含的“前人未做过”表述。
15. 将未来扰动测试跑遍全部 11 种方法（附录 A 表 A1）：11/11 个因果实现通过，两个泄漏对照失败；测试还捕获并修复了本文 `run_filter` 扩散先验使用全序列方差的 1e-5 级细节泄漏。真正有信息量的结论是：主流因果实现基本是干净的，泄漏风险主要来自流程级误用。
16. 摘要增加与滚动原点评估/预注册实时平台的区别说明；4.6 节与附录表 A2 将三层可信度诊断做成检查表。
17. 公式排版改用 pandoc 生成 OMML（真公式）的 DOCX，再用 LibreOffice 转 PDF；Markdown 仍为 LaTeX 源稿。`time-varying-seasonality-paper-custom.*` 为早期自定义排版备份。

## 核心结果速览

- **理论**：变分定义的适定性声明（定理 1，不作为主要贡献）；频域充分条件 \(\Omega+B<\omega_1\)，即 \(1/T_{\text{trend}}+1/T_{\text{modulation}}<1/P\)（定理 2）；边界外不可识别反例（定理 3）。
- **合成基准（10 seeds，P=24，K=2，T=1200）**：
  - Stationary：TVS-KF 0.263，FS-KF 0.262（DM 不显著）；
  - Drift：TVS-KF 一步 0.293 vs FS-KF 0.400（降低 26.8%），多步 0.325 vs 0.722（降低 55.0%）；DLinear 0.308/0.341，ETS-HW 0.379/0.423，MLP 0.332/0.384；
  - Abrupt：TVS-KF 0.304 vs FS-KF 0.416，多步 0.347 vs 0.834；
  - Chirp：DLinear 最好（0.448/0.668），TVS-KF 0.479/0.837，仍优于 FS-KF；
  - Robust：TVS-KF-R 0.616/0.662 最优，TVS-KF 0.657/0.708，FS-KF 0.815/1.123。
- **敏感性**：缺失 20% 时 TVS-KF 0.304（基本不退化）；10% 离群点时 TVS-KF-R 1.903（TVS-KF 2.072、DLinear 2.247）；K 消融显示过大 K 会过拟合；SNR 三种噪声下 TVS-KF 均最优；未知周期在 12 组实验均恢复 P=24。
- **真实数据（11 个）**：8 种经典/线性方法中 TVS-KF 一步/多步平均排名 2.00/2.64；纳入深度/基础模型后，11 种方法统一平均排名 TVS-KF 2.09/3.36、ETS-HW 2.82/4.00、FS-KF 3.45/4.82、DLinear 4.73/4.91。Airline 上 TVS-KF 0.0128/0.0341 最优；Car sales 上 ETS-HW 0.1235 最好；Bike/ElecDemand 上 DLinear 略优。
- **DM 检验（Holm 校正，110 个一步检验）**：相对 LLT-KF 10/0/1、MLP 6/0/5、SN 与 FS-KF 各 5/0/6、PatchTST 与 N-BEATS 各 4/0/7、Chronos 2/0/9、ETS-HW 与 DLinear 各 1/0/10、DHR-W 0/0/11（TVS 显著更好/更差/不显著）。真实中等规模数据上 TVS-KF 与 ETS-HW/DLinear 的预测优势不稳健；多步预测未做 DM 检验。
- **决策导向**：3:1 非对称损失平均排名 TVS-KF 1.82（FS-KF 3.00，DLinear 3.45，ETS-HW 3.64，DHR-W 4.00，SN 5.91，LLT-KF 6.18）。
- **非谐波/多季节**：5 谐波尖锐季节形状上 TVS-KF(K=4) 0.336/0.396 最优；日+周双周期合成数据上 TVS-Multi 0.318/0.390，优于 FS-Multi 0.368/0.500、DLinear 0.485/0.537。
- **深度/基础模型**：PatchTST/N-BEATS 为紧凑实现、Chronos 为 Tiny 零样本；合成数据上 TVS-KF 相对紧凑版 PatchTST（5 类）与 N-BEATS（Stationary/Drift/Abrupt）更好；真实数据 5 方法子集排名不作为主要证据，改由全 11 方法统一排名与 Holm 校正 DM 检验报告。Chronos 零样本在多数小数据集上不及 TVS-KF。
- **大尺度多季节 ElecDemand 小时级（T=8760）**：TVS-Multi 0.0339/0.2260，优于 FS-Multi 0.0380/0.2877 与 Chronos 多步 0.2386；AR(1) 残差扩展 TVS-Multi-AR1 仅降至 0.0328/0.2187，改善边际；纯预测精度远不及 DLinear（0.0053/0.0799）、PatchTST（0.0507/0.1430）、N-BEATS（0.0976/0.1413）。
- **泄漏诊断**：因果 TVS/因果 DHR 未来扰动变化为 0；事后平滑器 0.315，全样本 DHR 0.219；平滑器分量误差约为因果滤波的一半但不可用于在线评估。对全部 11 种方法的扰动测试 11/11 通过（附录 A 表 A1）；多原点测试（3 条序列 ×10 个原点）中每个因果方法 30/30 通过，泄漏对照 0/30（附录表 A3）。更重要的结论是主流因果实现基本是干净的，真正的风险来自流程级误用；该测试同时捕获了 `run_filter` 扩散先验使用全序列方差的 1e-5 级细节泄漏并已修复。

## 复现实验

基础依赖：Python 3、`numpy`、`pandas`、`Pillow`（生成 Word 还需 `python-docx`）。深度/基础模型实验另需 `torch`、`chronos-forecasting` 等，见 `requirements-deep.txt`；当前工作区的 `deps/` 与 `models/chronos-t5-tiny/` 为本地安装/权重缓存，不随代码压缩包分发（可用 `code/install_torch_manual.py`、`code/install_chronos_deps.py` 与 HuggingFace 镜像重新安装/下载）。在本目录执行：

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

## 说明与范围

- 论文为中文手稿，含英文摘要；公式以 LaTeX/Markdown 形式书写。
- 本文定位为**评测框架与可解释参照系**，不主张预测 SOTA：聚焦单变量、固定周期、谐波季节项；快速时变周期只作为失效边界压力测试；多变量、更大的 Transformer/基础模型与更多多季节真实场景为后续工作。
- 论文中所有数值均来自本目录中的实验输出，可通过上述脚本复现。
