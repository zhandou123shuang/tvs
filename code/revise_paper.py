"""Assemble the revised paper from section templates and generated tables/figures."""
import os
import re
import io

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
TABLES = os.path.join(ROOT, "results", "tables.md")
s = io.open(PAPER, encoding="utf-8").read()

# ---------------- abstract ----------------
abstract = r"""## 摘要

时间序列分解是预测、异常检测、变点分析与决策支持的共同基础。真实数据中的季节性往往并非固定不变：振幅会漂移、相位会移动、结构会突变、局部周期也会改变。现有深度分解模型多将分解视为网络内部模块，缺少对“何时能够唯一辨识分解”的理论刻画；同时，批处理预处理与评估流程中普遍存在使用未来信息的隐性泄漏，使结果难以在真实在线场景中复现。本文针对单变量可加模型，将时变季节性分解（局部线性趋势 + 慢变包络调制的谐波季节项 + 噪声）定义为一个正则化最小二乘问题，证明其分解的唯一性；进一步在频域给出可分离的充分条件 $\Omega+B<\omega_1$，并用显式反例证明该条件在边界外必然失效，将其解释为可操作的时间尺度判据 $1/T_{\text{趋势}}+1/T_{\text{调制}}<1/P$。据此，我们提出严格因果的状态空间滤波算法 TVS-KF：超参数仅由历史数据的边际似然估计，状态随观测逐点更新，并支持缺失值与异常值的鲁棒处理。我们还给出无泄漏评测协议、未来扰动不变性测试，以及基于“趋势/季节创新分配比”的分解可信度诊断量。实验覆盖 5 类合成机制（10 个随机种子）与 11 个公开真实数据集，并与季节朴素、局部线性趋势状态空间、固定季节状态空间、滑动动态谐波回归、ETS-HW、DLinear、MLP 等基线在统一因果协议下比较；同时报告 Diebold–Mariano（DM）检验、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向指标。结果表明：在平稳季节下 TVS-KF 与固定季节模型持平；在漂移、突变与含缺失/异常场景下，其预测精度与分量恢复显著优于固定季节基线，并优于或接近强基线；在 11 个真实数据集上，TVS-KF 的一步与多步 MSE 平均排名分别为 2.00 与 2.64（8 种方法中），在非对称损失下的平均排名为 1.82，但在快速调频场景下不及 DLinear、部分真实数据上不及 ETS-HW。我们还量化了事后平滑与全样本拟合的“未来信息收益”，说明这类流程无法通过未来扰动不变性检验，不应被当作在线分解或在线预测证据。

**关键词**：时间序列分解；时变季节性；可识别性；在线预测；无泄漏评估；状态空间模型

**Abstract (English).** Seasonal decomposition underpins forecasting, anomaly detection, change-point analysis and decision support, yet real-world seasonality is rarely stationary: its amplitude and phase drift, regimes change abruptly, and local periods evolve. Existing deep decomposition models usually treat decomposition as an internal architectural module and provide little theory on when a time-varying decomposition is identifiable; in addition, batch preprocessing and evaluation pipelines often leak future information, making reported gains hard to reproduce in genuinely online settings. We study a univariate additive model with local linear trend, slow-varying amplitude/phase modulated harmonics and noise. We define the time-varying seasonal decomposition as a penalised least-squares problem, prove uniqueness, and derive a frequency-domain sufficient condition $\Omega+B<\omega_1$, together with an explicit boundary counterexample; the condition translates into the operational rate criterion $1/T_{\text{trend}}+1/T_{\text{modulation}}<1/P$. We then propose a strictly causal state-space filter (TVS-KF) whose hyper-parameters are estimated by marginal likelihood using only past data, whose state is updated online, and which supports missing values and robust updates. We also formalise a leak-free evaluation protocol, a future-perturbation invariance test, and an exploratory diagnostic based on the fitted trend/seasonal innovation allocation. Experiments cover five synthetic regimes (ten seeds) and eleven public real datasets, compared with seasonal naive, local linear trend, fixed-seasonality state-space, sliding dynamic harmonic regression, ETS-HW, DLinear and MLP baselines under a unified causal protocol; we further report Diebold–Mariano tests, missing/outlier/harmonic-order/SNR sensitivity, an unknown-period experiment, and decision-oriented evaluation. TVS-KF matches fixed-seasonality models in the stationary regime, significantly improves forecasting and component recovery under drift, abrupt changes and contamination, and ranks on average 2.00 (one-step MSE) and 2.64 (multi-step MSE) among eight methods over eleven real datasets, with an average rank of 1.82 under asymmetric loss; it is, however, outperformed by DLinear in fast-chirp regimes and by ETS-HW on some real datasets. We also quantify the “future-information gain” of ex-post smoothing and full-sample fitting and show that such pipelines fail the invariance test, so they must not be reported as evidence of online decomposition or forecasting.

**Keywords**: time-series decomposition; time-varying seasonality; identifiability; online forecasting; leak-free evaluation; state-space models

---

"""
i0 = s.index("## 摘要")
i1 = s.index("## 1 引言")
s = s[:i0] + abstract + s[i1:]

# ---------------- introduction ----------------
intro = r"""## 1 引言

将时间序列拆分为趋势、季节与残差，是分析、预测和决策中最基础的操作之一。经典方法包括 STL 及其稳健变体、结构时间序列模型、动态谐波回归、TBATS 与 Prophet 等；近年来，Autoformer、DLinear、PatchTST、TimeMixer 等深度预测模型也把分解作为核心组件或强基线。分解的价值不仅在于提高点预测精度，更在于提供可解释的中间量：趋势决定长期规划方向，季节项反映周期性资源配置，残差承载异常与突发事件。

然而，真实数据中的季节性很难用“固定周期、固定振幅、固定形状”来刻画。电力负荷与零售需求会随经济结构和生活方式变化而改变季节振幅；交通出行在重大事件后会出现相位与模式突变；气候变量的季节循环会在几十年尺度上发生振幅与相位漂移；某些场景下局部周期本身也会变化。当这些时变特征被忽略时，模型会把季节性的漂移错误归因于趋势项，得到“看起来能预测、但分解不可信”的结果：一步预测可能仍有不错的 MSE，但趋势分量会扭曲、季节分量被平滑，进而影响长期预测、解释、异常归因与决策。

要认真处理时变季节性分解，至少需要回答三个问题：（1）**可识别性**：在什么条件下趋势、时变季节与残差能被唯一分离？条件不满足时会发生什么？（2）**在线性**：如何在严格不访问未来数据的流式设定下估计该分解，并保证计算可行、对缺失与异常稳健？（3）**可信度**：如何形式化并验证“没有偷看未来”，以及如何判断当前分解是否落在可识别区域内？现有文献对这些问题回答不足：深度分解模型多把分解作为架构模块，以预测 MSE 为主要指标；经典方法（STL、结构时间序列、TBATS、Prophet）对时变季节各有侧重，但很少给出显式可识别边界；在线分解工作解决了吞吐与增量更新，却多针对固定/稳定周期；同时大量预处理与评估代码存在隐性泄漏（全序列分解、全局标准化、用未来信息选周期或超参、把事后平滑当作在线分解），会系统性高估性能。

本文的目标不是再堆叠一个更复杂的预测骨干网络，而是回到问题本身：把时变季节分解定义清楚，给出可识别性条件与边界，构造严格因果的在线算法，并把“无泄漏”变成可验证的协议。本文贡献如下：

- **形式化与唯一性**：将时变季节分解定义为带平滑惩罚的最小二乘问题，证明分解唯一（定理 1）；
- **频域可识别条件与边界**：给出充分条件 $\Omega+B<\omega_1$ 及时间尺度判据 $1/T_{\mu}+1/T_{\mathrm{mod}}<1/P$，并通过显式构造证明边界外分解不唯一（定理 2、3）；
- **因果在线算法**：在状态空间中实现 Kalman 滤波的流式分解与预测；超参数仅由历史数据的边际似然估计，支持缺失值与 Huber 型鲁棒更新，并给出满傅里叶季节基（含偶数周期 Nyquist 余弦）的实现；
- **无泄漏协议与诊断**：形式化信息流约束，提出可自动执行的未来扰动不变性测试，并给出基于拟合创新分配的探索性诊断量；
- **系统实证**：在 5 类合成机制（10 个随机种子）与 11 个公开真实数据集上，与季节朴素、局部线性趋势状态空间、固定季节状态空间、滑动动态谐波回归、ETS-HW、DLinear、MLP 等基线在统一因果协议下比较，并报告 DM 检验、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向指标。

本文范围限定为单变量、已知固定周期、线性可加模型。慢变相位/周期漂移可由缓慢旋转的复数包络覆盖；更一般的快速非线性频率漂移、多季节周期、多变量与深度/基础模型比较作为未来工作。对于乘性季节或强异方差数据，建议先做对数等方差稳定变换。

---

"""
i0 = s.index("## 1 引言")
i1 = s.index("## 2 相关工作")
s = s[:i0] + intro + s[i1:]

# ---------------- small edits in theory / related work ----------------
s = s.replace("谐波数 $K<P/2$。", "谐波数 $1\\le K\\le P/2$；当 $P$ 为偶数且 $K=P/2$ 时，Nyquist 谐波只保留余弦项。")
s = s.replace("当 $K<P/2$ 时，各谐波在任意一个完整周期上正交且线性无关",
              "当 $K\\le P/2$ 且按上述方式处理偶数周期的 Nyquist 项时，各谐波在任意一个完整周期上正交且线性无关（$K=P/2$ 时张成全部 $P-1$ 个季节自由度）")
s = s.replace("状态向量\n\n$$x_t=[\\mu_t,\\ \\delta_t,\\ a_{1,t},\\ b_{1,t},\\ \\dots,\\ a_{K,t},\\ b_{K,t}]^\\top\\in\\mathbb R^{d},\\qquad d=2+2K,$$",
              "状态向量\n\n$$x_t=[\\mu_t,\\ \\delta_t,\\ a_{1,t},\\ b_{1,t},\\ \\dots,\\ a_{K,t},\\ b_{K,t}]^\\top\\in\\mathbb R^{d},\\qquad d=2+2K,$$\n\n（当 $P$ 为偶数且 $K=P/2$ 时，Nyquist 项只保留余弦，季节状态维数为 $P-1$；实现中按实际基函数列数调整 $d$。为简洁，下文公式仍按完整的余弦/正弦对书写。）")
s = s.replace("谐波数 $K$ 可由 BIC、边际似然或滚动验证选择（要求 $K<P/2$）。",
              "谐波数 $K$ 可由 BIC、边际似然或滚动验证选择。本文合成实验中取 $K=2$（与数据生成阶数一致）；真实数据中为覆盖可能的非正弦季节形状，取满季节傅里叶基 $K=P/2$（偶数 $P$ 时 Nyquist 项仅余弦；对 $P=7$ 取 $K=3$）。第 6.3 节给出 $K$ 的消融，表明模型选择仍需结合验证进行。")
s = s.replace("并与状态空间分解的理论条件结合。",
              "并与状态空间分解的理论条件结合。在评估层面，数据挖掘中的泄漏研究（Kaufman et al., 2012）提醒我们，预处理、特征构造与模型选择都可能引入未来信息；本文据此把无泄漏要求形式化为信息流约束并用未来扰动测试验证，同时使用 Diebold–Mariano 检验（Diebold & Mariano, 1995）做预测显著性比较。")

# ---------------- sections 5-8 ----------------
sections = r"""## 5 实验设置

### 5.1 合成数据

所有合成序列取 $P=24$、$K=2$、$T=1200$，前 60%（720 点）为训练/拟合段，后 40%（480 点）为测试段；噪声 $\varepsilon_t\sim\mathcal N(0,0.5^2)$；趋势为随机截距 + 小幅线性斜率 + 两个周期在 280–760 之间的慢正弦。五种机制定义为：

- **Stationary（平稳季节）**：$s_t=A[\cos(\omega_1 t+\phi_1)+0.35\cos(2\omega_1 t+\phi_2)]$，振幅 $A$ 与相位固定；
- **Drift（漂移）**：$A_t=1+0.35\sin(2\pi t/650+\psi_1)$，$\phi_t=\phi_0+0.7\sin(2\pi t/900+\psi_2)$，$s_t=A_t[\cos(\omega_1 t+\phi_t)+0.35\cos(2\omega_1 t+2\phi_t+0.7)]$；
- **Abrupt（突变）**：在 $t=450$（训练段内）与 $t=1000$（测试段内）改变振幅与相位，分别为 $(1.0,0.2)\to(1.4,1.3)\to(0.75,0.5)$；
- **Chirp（调频）**：局部周期从 26 平滑变化到 20，相位按二次函数积分，季节形状含两个谐波；
- **Robust（缺失+异常）**：漂移季节，但仅在测试段注入缺失（8% 观测，长度 12 的连续块）与 2% 的 $\pm 8\sigma$ 离群点；训练段保持干净。

每个机制运行 10 个随机种子（0–9）。在合成实验中，谐波类方法均取真实谐波数 $K=2$，以隔离时变季节性的影响；真实数据因季节形状未知采用满傅里叶基（见 5.5 节）。

### 5.2 基线与实现细节

参与比较的方法：

1. **Seasonal naive**：$\hat y_t=y_{t-P}$（一步与多步均使用已知历史值；$h\le P$ 时可用）；
2. **LLT-KF**：局部线性趋势 Kalman 滤波（$K=0$），无季节项；
3. **FS-KF**：与本文模型相同的状态空间结构，但 $q_s=0$（固定季节系数）；超参数由边际似然在训练段拟合；
4. **DHR-W**：滑动窗口动态谐波回归，窗口 $W=240$；对每个预测原点用最近 $W$ 个观测估计 $[1,t,\cos,\sin]$ 的 OLS 系数，并向后预测；
5. **ETS-HW**：加性 Holt–Winters / ETS，带阻尼趋势与加性季节项；平滑参数 $(\alpha,\beta,\gamma,\phi)$ 在训练段上以一步 SSE 为目标用 Nelder–Mead 拟合；
6. **DLinear**：对每个实例归一化的回看窗口做移动平均趋势/残差分解，再用闭式岭回归训练从 $2L$ 维特征到未来 $H$ 步的线性映射（$L$ 为回看长度），属于现代线性时序基线；
7. **MLP**：两层隐藏层（64、32）的全连接网络，ReLU 激活，Adam（学习率 0.003、250 个 epoch、权重衰减 $10^{-4}$），训练窗口与 DLinear 相同，代表浅层非线性神经基线；
8. **TVS-KF（本文）**：时变季节状态空间滤波；
9. **TVS-KF-R（本文鲁棒版）**：TVS-KF 加 Huber 方差膨胀（$c=2.5$），在 Robust 机制与异常敏感性实验中报告。

所有状态空间方法与 DHR 的超参数/系数估计只使用各自预测原点之前的数据；状态空间方法在测试段按新到观测逐步更新，超参数固定在训练段估计值（对测试段所有原点而言均为过去数据）。DHR、ETS、DLinear、MLP 在测试阶段也仅使用过去窗口/训练段参数。对于 Robust 与缺失/异常敏感性场景，非状态空间基线使用因果前向填充后的序列作为输入，TVS-KF 则直接使用带缺失的观测（缺失时跳过更新）；评估时跳过被掩码的缺失位置。

### 5.3 评价指标与统计检验

- **一步预测**：测试段每个 $t$ 的 $\hat y_t$ 仅由 $y_{1:t-1}$（协变量信息按定义）产生；报告 MSE、MAE 与高斯 CRPS；
- **多步预测**：对每个原点 $t\in\{720,\dots,1175\}$ 预测 $h=1,\dots,24$，报告所有 $(t,h)$ 上聚合的 MSE、MAE 与 CRPS；
- **分量恢复**：合成数据已知真实 $\mu_t,s_t$，在测试段计算 $\mathrm{RMSE}(\hat\mu,\mu)$ 与 $\mathrm{RMSE}(\hat s,s)$；
- **统计检验**：对一步预测损失序列做 Diebold–Mariano 检验（Newey–West HAC 协方差）；合成实验对 10 个种子分别做检验，并用带符号的 Stouffer 方法合并 p 值；真实数据按单个数据集检验；报告两侧 p 值；
- **决策导向指标**：在真实数据保存的一步预测上计算非对称绝对损失 $\mathrm{mean}(3\cdot\max(y-\hat y,0)+\max(\hat y-y,0))$（低估惩罚为高估的 3 倍），并报告 11 个数据集上的平均排名；
- 合成结果以 10 个种子的均值 ± 标准差报告；真实数据报告原始值、逐数据集最优（加粗）与平均排名。

### 5.4 可识别性扫描实验

构造带限过程：取 $T=1800$、$P=24$、$K=1$，噪声标准差 0.6。趋势为若干频率在 $[0,\Omega]$ 内随机正弦的叠加（$\Omega=0.03$ rad/sample），季节包络 $a_t,b_t$ 为频率在 $[0,B]$ 内的带限过程，$B$ 由目标分离比确定：

$$r=\frac{\Omega+B}{\omega_1}\in\{0.2,0.35,0.5,0.65,0.8,0.95,1.1,1.3\}.$$

用前 1000 点拟合超参数，在 1000–1600 点上计算相对分量 RMSE（除以真实分量的标准差）。每个 $r$ 运行 5 个种子（0–4）；同时记录拟合的 $\kappa_T=\log_{10}(\hat q_\mu/\hat q_s)$。

### 5.5 真实数据

使用 11 个公开真实数据集（括号内为样本数 $T$ 与周期 $P$）：Airline（144, 12）、Car sales（108, 12）、A10（204, 12）、US electricity（usmelec, 486, 12）、AusBeer（218, 4）、Qcement（233, 4）、Nottem（240, 12）、Bike sharing（731, 7）、ElecDemand（365, 7）、UKgas（108, 4）、USAccDeaths（72, 12）。数据来自公开 R 数据集（Rdatasets/fpp2）与 UCI Bike Sharing 数据集；ElecDemand 由半小时级电力需求按日平均聚合为日序列。

除 Nottem 外，其余序列均为正值且季节幅度随水平/增长变化，故先取自然对数；Nottem 保持原始尺度。所有序列再用训练段（前 60%）的均值和标准差标准化；在标准化序列上评估，$H$ 取一个完整周期（$H=P$）。DHR 滑窗长度取 4–12 个周期（具体配置见代码）；谐波类方法使用满季节傅里叶基 $K=P/2$（$P=4,12$ 时取 $K=2,6$；$P=7$ 时取 $K=3$）。

### 5.6 缺失、异常、谐波数、信噪比与未知周期实验

- **缺失值**：在 Drift 机制训练段拟合超参数后，于测试段按比例 $\{0,5\%,10\%,20\%\}$ 注入长度为 12 的缺失块，5 个种子（0–4）；比较 TVS-KF、FS-KF、DHR-W、ETS-HW、DLinear 与季节朴素法；
- **异常值**：在测试段按比例 $\{0,1\%,2\%,5\%,10\%\}$ 注入 $\pm 8\sigma$ 离群点，比较 TVS-KF、TVS-KF-R、FS-KF、DHR-W、ETS-HW、DLinear 与季节朴素法；
- **谐波数消融**：在 Drift 与 Chirp 机制上取 $K\in\{1,2,3,4\}$，3 个种子，比较 TVS-KF 与 FS-KF 的一步 MSE；
- **信噪比敏感性**：在 Drift 机制上取噪声标准差 $\sigma\in\{0.25,0.5,1.0\}$，3 个种子，比较 TVS-KF、FS-KF、DLinear 与 ETS-HW；
- **未知周期**：在 4 类机制上对每个训练段用去线性趋势后的周期图估计 $P$（搜索范围 4–100），3 个种子，比较使用真实 $P=24$ 与估计 $\hat P$ 的 TVS-KF 预测性能。

### 5.7 泄漏诊断实验

取 Drift 机制（种子 0），训练段拟合 TVS-KF 超参数，分别运行因果滤波与 RTS 事后平滑器，比较测试段分量 RMSE。取原点 $t=800$、目标 $t+1=801$，构造扰动序列：将 $y_{802:1200}$ 加入独立 $\mathcal N(0,5^2)$ 噪声。分别测试：因果 TVS 流程（只用 $y_{1:801}$ 重新拟合超参数并预测 $y_{801}$）、因果滑动 DHR（只用 $y_{:800}$ 拟合 OLS 并预测 $y_{801}$）、事后平滑器在 $y$ 与扰动序列上对 $t=800$ 状态的差异、全样本 DHR（在整条序列上拟合并预测 $y_{801}$）。记录扰动前后输出的最大绝对变化。

---

## 6 结果与分析

### 6.1 合成数据基准

图 1 展示了 Drift 机制（种子 0）下各分量的恢复情况。固定季节模型 FS-KF 为吸收季节振幅与相位漂移，把趋势过程噪声 $q_\mu$ 调大到约 $0.065$（训练段拟合值），导致趋势分量明显高频摆动并把漂移误归入趋势；TVS-KF 保持趋势平滑，季节包络与真实振幅基本同步。整个实验组中，TVS-KF 在 Drift、Abrupt、Chirp 上学到非零季节创新方差 $q_s$，而在 Stationary 上 $q_s$ 中位数仅约 $9\times10^{-6}$，说明模型自动退化为近似固定季节。

![图 1  Drift 机制（种子 0）下的分解示例：(a) 原始序列与训练/测试分界；(b) 测试段季节分量真值与两种方法的因果滤波估计；(c) 测试段趋势分量；(d) 第一谐波振幅真值与估计包络。](../figures/fig1_example.png)

{{TABLE1}}

{{TABLE2}}

{{TABLE3}}

![图 2  合成数据上一步与多步预测 MSE 对比（10 个种子均值，误差线为标准差；展示强基线）。](../figures/fig2_benchmark.png)

{{TABLE4}}

从表 1–4 与图 2 可以观察到：

1. **平稳季节下没有免费的午餐。** Stationary 上 TVS-KF 与 FS-KF 的一步 MSE 几乎相同（0.263 vs. 0.262），多步 MSE 也基本一致（0.285 vs. 0.284）；TVS-KF 的季节分量 RMSE 略高（0.038 vs. 0.032），这是额外随机游走自由度带来的少量方差。DM 检验显示二者差异不显著（DM 0.54）。ETS-HW、DLinear、MLP 的一步 MSE 分别为 0.284、0.298、0.317，均弱于两种季节状态空间模型。
2. **漂移季节下收益显著。** Drift 上 TVS-KF 将一步 MSE 从 FS-KF 的 0.400 降至 0.293（降低 26.8%），多步 MSE 从 0.722 降至 0.325（降低 55.0%）；MAE 同样下降（一步 0.518→0.438，多步 0.690→0.457，见 JSON 结果）。TVS-KF 也优于强基线 DLinear（一步 0.308，多步 0.341）、MLP（0.332/0.384）与 ETS-HW（0.379/0.423）；分量恢复差距更大：趋势 RMSE 从 0.476 降至 0.130，季节 RMSE 从 0.444 降至 0.175。
3. **突变。** Abrupt 上 TVS-KF 相对 FS-KF 降低一步 MSE 26.9%、多步 MSE 58.4%；相对 DLinear（0.325/0.370）和 ETS-HW（0.385/0.405）也更好；DM 检验显著优于所有基线（表 4）。
4. **快速调频的局限。** Chirp 上 DLinear 表现最好（一步 0.448，多步 0.668），TVS-KF 为 0.479/0.837，DM 检验显示 DLinear 显著优于 TVS-KF（DM 2.69***）；但 TVS-KF 仍明显优于 FS-KF（0.508/1.449）、ETS-HW（0.949/0.966）与 DHR-W（1.124/1.336）。谐波数消融（表 6）显示在 Chirp 上 $K=1$ 时 TVS-KF 的一步 MSE 可降至 0.441，提示合理的模型选择可以缩小差距。
5. **缺失与异常。** Robust 上 TVS-KF 已优于 FS-KF（一步 0.657 vs. 0.815）；Huber 鲁棒版 TVS-KF-R 进一步降至 0.616（相对 FS-KF 降低 24.4%），多步 MSE 降至 0.662，分量 RMSE 降至 0.137/0.185。DM 检验显示 TVS-KF 相对所有基线显著更好。
6. **经典与神经基线的定位。** 滑动 DHR 方差大（种子间标准差约 0.19–0.21）且对窗口/趋势假设敏感；LLT-KF 无季节项，多步预测严重发散；ETS-HW 在强季节变化下落后仍较多；DLinear 与 MLP 在几个场景中具有竞争力，尤其 DLinear 在 Chirp 上最强。这提示我们不应宣称 TVS-KF 在所有预测指标上普遍最优；其核心价值在于漂移/突变/污染场景下的预测与分量恢复，同时提供可解释分解与不确定性。

### 6.2 可识别性扫描、诊断量与泄漏诊断

表 5 与图 3 展示了带限过程实验的结果。随着分离比 $r=(\Omega+B)/\omega_1$ 从 0.20 增大到 1.30，趋势相对 RMSE 从 0.145 上升到约 0.205–0.221，季节相对 RMSE 从 0.198 上升到约 0.370；误差随 $r$ 增大而上升，并在 $r$ 越过 1 后保持较高水平。该现象与定理 2/3 的预测一致：带宽重叠时趋势与季节不可区分。有限样本下误差转变是平滑的；在 $r=0.5$ 时季节误差已开始明显上升，与“接近边界时方差也会增大”的直觉一致。

{{TABLE5}}

![图 3  (a) 分量相对 RMSE 随分离比 $r$ 的变化（均值 ± 标准差，5 个种子）；竖虚线为理论边界 $r=1$。(b) 拟合创新分配比 $\log_{10}(\hat q_\mu/\hat q_s)$ 随 $r$ 的变化；灰点为各种子，紫线为中位数 ± 标准差，水平虚线为 0。](../figures/fig3_identifiability.png)

图 3(b) 显示创新分配诊断量 $\kappa_T$ 的行为：在 $r\le0.5$ 时中位 $\kappa_T$ 约在 $-2.1$ 到 $-1.7$，表明模型把变化主要分配给季节创新；当 $r\ge0.65$ 时中位 $\kappa_T$ 迅速升至 0 以上（0.17–1.44），说明趋势创新开始主导。汇总所有种子后，$\kappa_T$ 与季节分量 RMSE 的相关系数为 0.69，与趋势分量 RMSE 的相关系数为 0.53。这支持把 $\kappa_T$ 作为分解可信度的经验预警：当它接近或超过 0 时，应重新审视周期、谐波数与趋势光滑性假设。其局限是：真实趋势本身可能确实粗糙，此时高 $\kappa_T$ 未必意味着模型错误；它是“需要人工检查”的信号，而非判决性检验。直接从滤波分量做 90% 能量谱带宽估计的尝试噪声较大，未作为主诊断量。

**泄漏诊断。** 表 8 与图 5 给出了泄漏实验的结果。因果滤波在测试段的分量 RMSE 为趋势 0.166、季节 0.173；事后平滑器则降至 0.076、0.091，约降低一半。但这个“提升”完全来自使用未来观测：在 $t=800$ 处扰动未来数据后，平滑器在该点的状态变化了 0.315，而因果 TVS 流程与因果 DHR 的变化均为精确的 0。全样本拟合的 DHR 变化了 0.219，同样无法通过不变性检验。因此，若把平滑器结果或全样本预处理结果报告为在线分解/预测证据，就会造成系统性乐观偏差。

{{TABLE8}}

![图 5  (a) 因果滤波与事后平滑器的分量 RMSE（Drift 机制，种子 0）；(b) 未来扰动不变性测试：因果流程输出不变，平滑器与全样本 DHR 输出发生变化。](../figures/fig5_leakage.png)

该实验也说明，未来扰动测试可以直接嵌入常规实验流程作为单元测试：它不需要真实标签，只需重跑流程并比较输出；任何全局预处理、全样本调参或平滑器误用都会被自动暴露。

### 6.3 缺失、异常、谐波数、信噪比与未知周期

![图 4  (a) 测试段缺失比例对一步 MSE 的影响；(b) 测试段离群点比例对一步 MSE 的影响（Drift 机制，5 个种子均值）。](../figures/fig4_sensitivity.png)

**缺失值。** 图 4(a) 显示 TVS-KF 的误差几乎不随缺失比例变化（0.301→0.304，缺失 0→20%），因为缺失时仅跳过观测更新、由状态预测继续；DLinear 从 0.313 退化至 0.454，ETS-HW 从 0.385 退化至 0.537，DHR-W 从 0.628 退化至 0.721，季节朴素法从 0.579 退化至 0.829。FS-KF 因不随新观测调整（固定季节），缺失比例下误差基本保持在 0.42 左右，但整体明显高于 TVS-KF。

**异常值。** 图 4(b) 显示 TVS-KF-R 在所有离群比例下最优；在 10% 离群点时，TVS-KF-R 一步 MSE 为 1.903，低于 TVS-KF 的 2.072、DLinear 的 2.247、ETS-HW 的 2.385、FS-KF 的 2.467 与季节朴素法的 3.588；在 2% 离群点时 TVS-KF-R 为 0.602，TVS-KF 为 0.631，DLinear 为 0.672。Huber 方差膨胀有效抑制了异常点对状态估计的污染。

**谐波数消融。** 表 6 显示：Drift 上 $K=2$（真实阶数）时 TVS-KF 最好（0.293），$K=1$ 欠拟合（0.342），$K=3,4$ 因多余自由度略升（0.303、0.311）；Chirp 上反而是 $K=1$ 最好（0.441），$K$ 增大会导致 TVS-KF 过拟合（$K=4$ 时 0.595）。FS-KF 对 $K$ 不敏感（约 0.405/0.50）。真实数据中为使满傅里叶基覆盖任意季节形状而取 $K=P/2$；该消融说明在低阶季节形状或快速漂移场景中，基于验证/边际似然的 $K$ 选择是值得研究的方向。

{{TABLE6}}

{{TABLE7}}

**信噪比。** 表 7 显示 TVS-KF 在三种噪声水平下均优于对比方法：噪声 0.25 时 TVS-KF 0.080，DLinear 0.083，ETS-HW 0.118，FS-KF 0.140；噪声 0.5 时 0.293 对 0.308/0.371/0.403；噪声 1.0 时 1.096 对 1.174/1.250/1.234。优势主要来自对季节漂移的建模，且在低噪声时更明显。

**未知周期。** 对 4 类机制、3 个种子（共 12 组）的训练段用周期图估计周期，估计值 $\hat P$ 全部等于 24；使用估计周期的预测 MSE/多步 MSE 与使用真实 $P=24$ 完全一致（如 Drift：0.293/0.324，Abrupt：0.306/0.348，Chirp：0.474/0.814，Stationary：0.262/0.285）。这说明在季节基频明显且训练段包含足够周期时，简单周期图已能恢复周期；更复杂的周期漂移与周期接近 Nyquist 的情形仍需更稳健的周期选择。

### 6.4 真实数据结果

表 9、表 10 与图 6 给出了 11 个真实数据集的预测结果（标准化对数/原始尺度）。在 8 种方法中，TVS-KF 的一步与多步 MSE 平均排名分别为 2.00 与 2.64，均为最低；ETS-HW 次之（2.64/3.27），DLinear 为 4.00/4.00，FS-KF 为 3.18/3.82，MLP 为 6.09/6.36。

{{TABLE9}}

{{TABLE10}}

![图 6  真实数据测试段的一步预测（标准化对数尺度）：(a) Airline；(b) A10；(c) Bike sharing；(d) ElecDemand。黑线为真实值，蓝线为 TVS-KF，橙线为 FS-KF，灰线为 DLinear；竖虚线为训练/测试分界（若在窗口内）。](../figures/fig6_real.png)

- **Airline**：TVS-KF 取得最好的一步与多步 MSE（0.0128/0.0341），明显优于 FS-KF（0.0186/0.0463）、ETS-HW（0.0214/0.0645）、DLinear（0.0232/0.0631）与季节朴素法（0.1381/0.1254）。对数尺度上仍存在季节振幅变化，TVS-KF 通过时变季节包络捕获了这种变化。
- **Nottem、USAccDeaths、US electricity、AusBeer、Qcement**：TVS-KF 在 Nottem 与 USAccDeaths 上一步最优（0.0747、0.0939），在 US electricity、AusBeer、Qcement 上与 ETS-HW/FS-KF 接近（0.0202 vs. 0.0189；0.0162 vs. 0.0159；0.0304 vs. 0.0304/0.0281）。这些数据集的季节形状较稳定，固定季节或 ETS 模型已经很强，TVS-KF 没有出现明显退化甚至略有提升。
- **失败案例与边界**：Car sales 上 ETS-HW 最好（0.1235），TVS-KF（0.1999）与 FS-KF 相同，说明该序列的季节模式稳定而 ETS 的平滑更新更有效；A10 上 FS-KF 略优（0.0349 vs. 0.0372）；Bike sharing 与 ElecDemand 上 DLinear 略优（0.7536 vs. 0.7802；0.1378 vs. 0.1412），这两个日序列含有未建模的年度/天气驱动。总体而言，TVS-KF 在没有强时变季节的真实数据上会退化为 FS-KF，且不一定优于专用平滑/线性模型；其优势集中在存在真实漂移或需要在线解释的场景。

**DM 检验。** 表 11 汇总了 11 个真实数据集上的显著性与平均 MSE 变化（负数表示 TVS-KF 更低）。TVS-KF 相对季节朴素法 7 个数据集显著更好、0 个显著更差、4 个不显著；相对 LLT-KF 10/0/1；相对 FS-KF 6/0/5；相对 DHR-W 4/1/6；相对 ETS-HW 2/1/8；相对 DLinear 6/0/5；相对 MLP 11/0/0。平均 MSE 相对 ETS-HW 仅低约 1.7%，相对 DLinear 低 25.0%，相对 FS-KF 低 14.6%。这说明 TVS-KF 的预测优势主要在相对经典分解/回归/神经基线的比较中成立，与 ETS-HW 的强弱取决于数据集。

{{TABLE11}}

**决策导向评估。** 在非对称绝对损失（低估惩罚为高估的 3 倍）下，使用保存的一步预测计算 11 个数据集上的平均排名：TVS-KF 1.82，FS-KF 3.00，DLinear 3.45，ETS-HW 3.64，DHR-W 4.00，季节朴素法 5.91，LLT-KF 6.18。TVS-KF 在决策导向损失下排名最好，说明提高的预测/分解质量能够转化为更低的非对称业务成本，但优势幅度需结合具体数据集与成本比解读。

### 6.5 讨论与定位

**为什么固定季节模型会“欺骗”我们。** 从表 3 与拟合超参数可以看到：在 Drift、Abrupt、Chirp 中，固定季节模型 FS-KF 的 $q_s=0$，但把 $q_\mu$ 拟合到较大的值，通过“让趋势更灵活”来吸收季节漂移。其结果是：一步预测可能仍能紧跟数据，但趋势分量被严重污染（趋势 RMSE 是 TVS-KF 的约 3.5–5 倍），季节分量也失真。TVS-KF 的关键优势正是把这种变化显式放到季节包络上，从而同时改善分解与预测。

**灵活性—方差权衡与模型选择。** 在平稳季节下 TVS-KF 由于多出 $q_s$ 自由度而略有方差损失（季节分量 RMSE 0.038 vs. 0.032），但预测 MSE 几乎不变；边际似然能自动把 $q_s$ 拟合到接近 0。风险主要出现在样本很短、谐波数/周期设定不当或强噪声时；表 6 也表明 $K$ 过大可能过拟合。因此在实践中建议结合滚动验证/BIC 选 $K$，并对 $q_s$ 加先验或上下界；真实数据中本文采用满基 $K=P/2$ 以覆盖未知季节形状，属于一种保守（高容量）设置。

**适用边界与使用建议。** 综合理论与实验，实际使用时可参考以下建议：（1）确认每个周期有足够采样点（至少 $>2$，建议 $\ge8$）且历史包含 2–3 个完整周期；（2）检查 $1/T_\mu+1/T_{\mathrm{mod}}<1/P$ 是否大致成立，漂移速率接近或超过季节频率时不要期待唯一、稳定的分解；（3）乘性季节/异方差先做对数或 Box–Cox 变换；（4）用 $\kappa_T$ 或“趋势创新是否远大于季节创新”作为诊断警报，并结合残差/变点检测复核；（5）若存在结构突变，可加入在线变点检测，在检测到突变后暂时增大过程噪声或重置局部状态。

**与强基线/深度模型的关系。** TVS-KF 可以独立部署，也可以作为深度时序模型的分解头或预处理/对照。本文在统一无泄漏协议下加入了 ETS-HW、DLinear 与 MLP 等强基线，并如实报告：TVS-KF 并非在所有数据/场景上预测最优（Chirp 上不及 DLinear、Car sales 上不及 ETS-HW），但在漂移/突变/污染与分量恢复、在线可解释分解方面具有独特优势，且在真实数据的决策导向损失下平均排名最好。与 Transformer 类模型（PatchTST、N-BEATS 等）及时间序列基础模型的公平比较仍是后续工作。

---

## 7 局限与未来工作

1. **模型范围**：本文理论与主实验针对单变量、已知周期、谐波季节项；多变量跨通道共享/特异季节分解、快速时变周期（显式相位/频率状态）、多重季节周期（如日+周+年）需要新的可识别性分析与滤波/扩展。ElecDemand 仅按日平均为单周期序列；小时级多季节性的验证尚未完成。
2. **季节形状与模型选择**：谐波表示对尖锐/非平滑季节形状可能需要较多谐波；本文在真实数据上使用满基 $K=P/2$，但 $K$ 的自动选择（验证/BIC/边际似然）尚未系统化；表 6 显示 $K$ 过大会过拟合。
3. **理论性质**：证明了正则化定义唯一性、频域充分条件和不可识别反例，但尚未给出完整的非参数极小极大误差率、超参数估计的有限样本保证或时变周期下的局部可识别性界；统计讨论依赖经典状态空间结论。
4. **在线适应与变点**：基础版本使用训练段固定超参数与随机游走包络适应变化，没有显式变点检测；突变很大或变化很快时适应有滞后。需要因果变点检测、自适应过程噪声与在线重估，并分析误报率/估计误差。
5. **诊断量**：$\kappa_T$ 是经验诊断，不是定理的直接可计算形式；直接从数据估计 $\Omega,B$ 的谱方法在初步实验中噪声较大；未来可研究更稳健的带宽估计、模型比较检验或基于后续预测校准的不确定性诊断。
6. **实证范围与基线**：11 个公开数据集大多为中短长度经典序列；未包含 M4/M5 大规模零售、小时级多季节电力/交通等更大规模数据；未与 PatchTST、N-BEATS、TimeMixer 等 Transformer/深度模型以及 Chronos、TimesFM、Moirai 等基础模型进行统一无泄漏对比；DM 检验在单序列真实数据上功效有限；这些比较可能改变定量结论，需要在更广泛基准上验证。
7. **概率与路径依赖**：本文给出逐点后验均值/方差与高斯 CRPS；对于路径依赖风险量（未来最大值、阈值持续时间等），需要联合路径预测或分层一致性分解。

---

## 8 结论

本文围绕“时变季节性分解何时可信、如何在线计算、如何验证无泄漏”三个问题，给出了从理论到实验的完整框架。我们首先用带惩罚最小二乘定义了时变季节分解，并证明其唯一性；随后在频域给出趋势与慢变季节可分离的充分条件 $\Omega+B<\omega_1$，将其解释为趋势变化率与季节调制速率之和小于季节基频，并通过显式反例说明条件失效时分解必然不唯一。基于这一理解，我们构建了严格因果的状态空间滤波算法 TVS-KF，利用边际似然仅用历史数据估计超参数、逐点更新状态，并支持缺失与异常值处理。我们还形式化了无泄漏信息流约束、未来扰动不变性测试与基于创新分配比的诊断量。

在 5 类合成机制（10 个随机种子）与 11 个公开真实数据集上，我们与 ETS-HW、DLinear、MLP 等强基线及经典分解方法进行统一无泄漏比较，并补充了 DM 检验、缺失/异常/谐波数/信噪比敏感性、未知周期实验与决策导向评估。总体结论是：TVS-KF 在平稳季节下与固定季节模型持平；在漂移、突变与缺失/异常场景下显著改善预测与分量恢复；在真实数据上取得了有竞争力的整体排名（一步/多步 MSE 平均排名 2.00/2.64，非对称损失平均排名 1.82），但并非所有场景的预测 SOTA（快速调频弱于 DLinear，部分数据弱于 ETS-HW）。泄漏实验进一步表明，事后平滑器虽然分量误差约为因果滤波的一半，却无法通过未来扰动不变性测试；在报告时间序列分解与预测结果时，“是否因果”是结论有效性的一部分。我们认为，时变季节分解的未来方向在于更精细的可识别性理论、多季节/多变量扩展、自动模型选择、在线变点适应，以及在统一无泄漏协议下与深度/基础模型的公平比较。

---

"""
i0 = s.index("## 5 实验设置")
i1 = s.index("## 数据与代码可用性")
s = s[:i0] + sections + s[i1:]

# ---------------- data/code availability ----------------
data_avail = r"""## 数据与代码可用性

本文的合成数据生成器、算法实现、基线、超参数拟合、诊断量、泄漏测试、敏感性实验与绘图脚本均包含在随附目录中：

- 代码：`code/`（核心模块 `tvs_core.py`、扩展基线 `baselines_extra.py`、合成数据 `synth.py`、主实验 `run_main_synthetic.py`、可识别性 `run_identifiability.py`、敏感性 `run_sensitivity.py`、泄漏 `run_leakage.py`、未知周期 `run_unknown_period.py`、真实数据 `run_real.py`、DM 检验 `run_dm_tests.py`、MLP 补充 `run_mlp_extra.py`、决策评估 `run_decision_eval.py`、图表生成 `make_figures.py`/`make_tables.py`）；
- 数据：`data/`（Airline、Car sales、A10、US electricity、AusBeer、Qcement、Nottem、Bike sharing、ElecDemand、UKgas、USAccDeaths 等公开数据）；
- 结果：`results/`（JSON 结果、日志与汇总表）；
- 图：`figures/`（论文所用 PNG 图）。

---

"""
i0 = s.index("## 数据与代码可用性")
i1 = s.index("## 参考文献")
s = s[:i0] + data_avail + s[i1:]

# ---------------- references ----------------
refs_add = r"""25. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
26. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.
27. Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2), 113–127.
28. Arel-Bundock, V. Rdatasets: A collection of datasets originally distributed in various R packages. https://vincentarelbundock.github.io/Rdatasets/ (accessed 2026).
"""
s = s.rstrip() + "\n" + refs_add

# ---------------- embed tables ----------------
ttext = io.open(TABLES, encoding="utf-8").read()
parts = re.split(r"(?=\*\*表 \d+\s)", ttext)
tables = {}
for part in parts:
    m = re.match(r"\*\*表 (\d+)\s", part)
    if m:
        tables[int(m.group(1))] = part.strip()
for n, block in tables.items():
    s = s.replace("{{TABLE%d}}" % n, block)
# remove any leftover markers
s = re.sub(r"\{\{TABLE\d+\}\}", "", s)

io.open(PAPER, "w", encoding="utf-8").write(s)
print("revised paper written", len(s))
