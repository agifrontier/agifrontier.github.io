---
layout: default
title: "ConformalEDA：面向芯片物理设计的有限样本风险校准"
seo_title: "ConformalEDA：面向芯片物理设计的有限样本风险校准"
description: "ConformalEDA 指出，保形预测在 EDA 落地的关键不在模型本身，而在依据物理设计数据结构重新定义可交换校准单元。在芯片物理设计流程中，借助机器学习预测布线拥塞、设计规则违例（Design-Rule Violation, DRV）、时序或最终可布通性早已司空见惯。"
arxiv_id: "2612.23665"
paper_published: "2026-12-15"
published_at: "2026-12-17T13:15:09.042604+08:00"
topics:
  - "基础模型"
tags:
  - "基础模型"
  - "AI论文解读"
related_tutorials:
  - "to-add-is-machine-to-delete-is-human-measuring-and-mitigating-deletion-avoidance"
  - "wait-for-the-signal-simple-frequency-aware-flow-matching"
  - "dont-offer-what-cant-be-done-deterministic-executability-gating-for-llm-skill-se"
  - "bunraku-turning-a-single-illustration-into-an-editable-live2d-character"
---

<p class="paper-original-title" lang="en">ConformalEDA: Coverage-Guaranteed ML Predictors and Risk-Controlled Decisions in the Physical Design Flow</p>

物理设计流程中的机器学习模型长期以 MAE、AUC 等精度指标衡量，却无法直接约束早停误杀率或热点漏报率等决策风险。ConformalEDA 指出，保形预测在 EDA 落地的关键不在模型本身，而在依据物理设计数据结构重新定义可交换校准单元。

> ArXiv 原文：https://arxiv.org/abs/2612.23665v1

## 决策风险的盲区

在芯片物理设计流程中，借助机器学习预测布线拥塞、设计规则违例（Design-Rule Violation, DRV）、时序或最终可布通性早已司空见惯。然而，一旦要把这些预测器真正接入自动化流程，工程师立刻会面临一道绕不过去的门槛。譬如，物理设计团队希望在全局布局结束后引入早停机制，只要模型判定某次运行注定无法收敛就提前终止以节省算力；又如，根据热点预测结果在布局阶段对局部区域实施单元膨胀。面对这类高成本决策，业界通用的平均绝对误差（MAE）、决定系数（$$R^2$$）或受试者工作特征曲线下面积（AUC）却显得力不从心。AUC 只能反映模型对样本的排序能力，却无法回答决定规则能否上线的核心问题：早停策略究竟会误杀多少本可顺利收敛的运行？热点预测器在下一个新设计上又会漏报多少真实热点？无论是常规精度指标，还是现有的集成学习与贝叶斯不确定性估计，都<span class="hl hl-red">无法为这类流程决策给出严格的有限样本错误率上界</span>。

为了给决策风险套上可量化的预算枷锁，保形预测（Conformal Prediction, CP）与保形风险控制（Conformal Risk Control, CRC）提供了一套极具吸引力的统计框架。它们作为独立的校准层包裹在已训练好的预测器外部，无需重新训练模型，也不依赖特定的数据分布假设，就能在有限样本条件下，为预测区间的覆盖率或单调决策损失的期望值提供数学保证。不过，这份保证牢牢建立在一条核心前提之上：校准集与测试集中的基本对象必须满足可交换性（Exchangeability），即任意调换它们的排列顺序都不会改变数据的联合分布。

当这套方法从通用机器学习迁移到芯片布局布线场景时，可交换性前提却极易在无声中崩塌。在物理设计数据中，决定保形保证能否成立的首要因素是校准单元（Calibration Unit）的界定，其重要性甚至超过预测模型与非一致性打分函数的选择。EDA 数据集通常是在少数几个芯片设计上扫描工艺与流程参数、再经由耗时的工具运行生成标签而得到的。在这种数据生成机制下，<mark class="hl hl-mark">单个样本与单次工具运行均不满足可交换单元假设</mark>。归根结底，物理设计数据中交织着三类特殊结构：不同配置衍生出的样本往往构成精确重复簇，可供校准的独立设计族数量极为稀缺，且工具固有噪声使得同一设计的标签本身呈现出分布形态。唯有先看清这三层数据结构并重构校准单元，有限样本下的风险控制才有可能在芯片设计流程中真正站稳脚跟。

## 校准单元重构

物理设计数据集通常通过在少数几个电路上扫描流程参数生成，数据天然呈现层级嵌套结构。若直接沿用传统机器学习的样本级随机划分，可交换性前提会在两个层级上先后失效：微观上是输入完全一致的重复样本，宏观上则是数量极其有限的设计族（design family）。重构校准单元，正是为了<span class="hl hl-blue">将统计保证重新锚定到真正可交换的对象上</span>。

### 精确重复簇

对 CircuitNet-N14 的 3,818 个样本做底层哈希审计，会发现其中仅包含 1,484 个独立输入。高度重复源于两类工程机制：一是填充单元插入（filler-insertion）的两种变体在 1,909 组孪生对中有 1,902 组输入比特完全一致；二是 `zero-riscy` 电路中宏单元布局编号 1 与 3 在全部 864 组配置下输入通道完全重合，属于同一布局的不同命名。

一旦忽略这种结构、按样本做 50/50 随机划分，校准集中就会有高达 $$\rho = 0.8075$$ 的样本在训练集里存在精确副本。高容量模型（譬如几乎插值训练集的梯度提升树 GBM，训练残差中位数仅 0.001）在这些“泄漏”样本上误差趋近于零，直接拉低了校准分位数阈值。当校准集泄漏比例为 $$\rho$$、目标失误率为 $$\alpha$$ 时，未见新布局的总体覆盖率下界会退化为：



{% raw %}$$\mathrm{Coverage}_{\mathrm{fresh}} \ge \frac{1 - \alpha - \rho}{1 - \rho}$${% endraw %}



其中 $$\alpha \in (0, 1)$$ 为预设失误率预算，$$\rho \in [0, 1-\alpha)$$ 为校准集中与训练集共享精确副本的样本占比。代入 CircuitNet-N14 的实测参数（$$\alpha = 0.1$$，$$\rho = 0.8075$$），理论下界骤降至 0.480；实测中，样本级校准下 GBM 对新布局的覆盖率从名义值 0.90 跌至 0.505，几乎贴着理论下界滑落。即便退一步按孪生对划分，跨宏布局编号的隐性副本仍会造成 22% 的泄漏，使新布局覆盖率跌至 0.874。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">划分粒度决定保证真伪</strong></div>
  <p class="article-callout__body">在芯片物理设计数据中，参数扫描与不同命名极易制造隐性精确副本。若未先做输入哈希去重与簇级隔离，样本级随机划分会将训练集泄漏进校准集，使保形覆盖率保证彻底形同虚设。</p>
</aside>

<img src="/images/2612.23665v1/fig_01.webp" alt="随着校准集中与训练集精确重复的样本占比 ρ 升高，新设计的实际覆盖率持续下滑，整体走势紧贴理论下界虚线。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*随着校准集中与训练集精确重复的样本占比 ρ 升高，新设计的实际覆盖率持续下滑，整体走势紧贴理论下界虚线。*

要恢复有限样本保证，必须将所有比特一致及孪生

## 标签分布认证

### 工具固有噪声

物理设计工具的运行结果常有波动，工程中习惯将其归咎于底层引擎的非确定性随机行为。不过，在 146 次 OpenROAD-flow-scripts（ORFS）实测运行中，相同输入始终产出比特级一致的结果。真正引发波动的是工具固有噪声（inherent tool noise），即<span class="hl hl-blue">工具对语义等价的微小输入微扰高度敏感</span>。在涵盖 Nangate45、SKY130HD 与 ASAP7 工艺的 14 个设计上，仅对时钟周期施加 $$\pm 0.5\%$$ 的微扰，最差负裕量（worst negative slack, WNS）的标准差就达到周期标准差的 1.1–9.2 倍；首轮详细布线后的设计规则违例（design-rule violation, $$\mathrm{DRV}_0$$）变异系数（coefficient of variation, CV）高达 73%，其中 `sky130/jpeg` 受单次极端运行影响升至 265%（布线总长度则相对平稳，10 个设计的 CV 低于 1.2%）。

因此，物理设计的标签天然具有分布属性，可建模为微扰 $$\nu$$ 诱导的条件分布 $$Y = T(x \oplus \nu) \sim P(\cdot \mid x)$$。传统边际覆盖只约束覆盖内容率的期望 $$\mathbb{E}[\pi_C(X)] \ge 1 - \alpha$$，这种平均口径会掩盖个体波动——即便整体期望达标，仍有大量设计在微扰下的多数运行结果落在区间之外。

<img src="/images/2612.23665v1/fig_03.webp" alt="固定网表在五个 ORFS 设计上的标签分布：时序与 DRV 离散度远大于线长，多数单旋钮调节效果落于固有噪声区间内。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*固定网表在五个 ORFS 设计上的标签分布：时序与 DRV 离散度远大于线长，多数单旋钮调节效果落于固有噪声区间内。*

### 多抽样校准

要为单个设计提供可落地的覆盖保证，需要直接约束其分布尾部的下限，即 $$(\tau, \alpha)$$ 标签分布覆盖（label-distribution coverage）。设 $$\pi_C(x) = \Pr_{Y \sim P(\cdot \mid x)}\{Y \in C(x)\}$$ 表示区间在设计 $$x$$ 处包住的标签比例，该目标要求新设计 $$X_{n+1}$$ 满足：



{% raw %}$$
\Pr\{\pi_{\hat{C}}(X_{n+1}) \ge \tau\} \ge 1 - \alpha
$${% endraw %}



其中 $$\tau$$ 为单设计须达到的最低运行覆盖比例，$$1 - \alpha$$ 为跨设计成立的置信度。为在有限样本下认证这一目标，多抽样校准（distribution calibration, DC）对每个校准单元施加 $$M$$ 次独立微扰抽样，取排序后的第 $$k$$ 阶归一化残差作为单元分数，再扣除单元内二项尾概率上界 $$\delta_k$$，以显著性水平 $$\alpha' = \alpha - \delta_k$$ 计算跨单元保形分位数。因 $$\delta_k \ge \tau^M$$，要使认证有效（$$\delta_k < \alpha$$），单单元抽样次数必须满足：



{% raw %}$$
M > \frac{\log \alpha}{\log \tau}
$${% endraw %}



譬如在 $$\alpha = 0.1$$ 时，$$\tau = 0.75$$ 至少需要 $$M \ge 9$$ 次抽样，$$\tau = 0.9$$ 则需 $$M \ge 22$$ 次。


| 校准策略 | 单元分数构造 | ORFS（14 设计 $$\times$$ 16 微扰） | MiniFlow（43,200 次布线仿真） |
| :--- | :--- | :--- | :--- |
| 单抽样校准 | 每输入取 1 次抽样残差 | 仅保证边际期望覆盖 | 单元含单输入时低于目标 |
| 均值校准 | 对多次运行标签取均值算残差 | WNS 仅 7/14 留出设计达 0.75 | 所有计数基准下均失守 |
| 多抽样校准（DC） | $$M$$ 次抽样取第 $$k$$ 阶残差并修正 $$\alpha'$$ | 无参预测器认证 $$(0.75, 0.1)$$ | 所有计数基准下均达标 |

实测结果清晰区分了三类策略。在 14 个 ORFS 设计（每设计 16 次时钟微扰）上，搭配两个无参预测器，多抽样校准成功认证了 $$(0.75, 0.1)$$ 覆盖目标（阈值取 14 个单元分数的最大值）；<span class="hl hl-red">均值校准因平均化压低了残差离散度</span>，对 WNS 仅在 7/14 个留出设计上达到 0.75 内容率。在以随机种子模拟微扰的 43,200 次 MiniFlow 全局布线仿真中，多抽样校准在按实例、按单元及单实例单元等所有计数基准下均达标，而单抽样与均值校准均告失守。

## 约束流程决策

预测区间只解决了数值估计的可信度，物理设计流程真正需要兜底的，是基于预测触发动作后的错误率上限。ConformalEDA 借助保形风险控制（CRC），<span class="hl hl-blue">将单调递减的决策损失直接绑定到可交换单元上</span>，使热点筛选与全局布局后早停这两类典型动作获得有限样本的风险约束。

### 热点漏报控制

在单元膨胀等拥塞修复场景中，模型为每个网格（tile）输出热点概率 $$\hat{p}(x)_g \in [0, 1]$$，并通过参数 $$\lambda$$ 圈定热点集合 $$\mathcal{H}_\lambda(x) = \{g : \hat{p}(x)_g \ge 1 - \lambda\}$$。工程上需要控制的是单个设计上的真实热点漏报比例，即单样本假阴性比例（False-Negative Proportion, FNP）：



{% raw %}$$\mathrm{FNP}(\lambda) = 1 - \frac{\lvert \mathcal{H}_\lambda(x) \cap \mathcal{Y} \rvert}{\lvert \mathcal{Y} \rvert}$${% endraw %}



其中 $$\mathcal{Y}$$ 为真实热点集合（$$\mathcal{Y}=\emptyset$$ 时该值为 $0$）。随着 $$\lambda$$ 增大，热点集合单调扩张，漏报比例单调不增。为满足可交换性，ConformalEDA 以精确重复簇为校准单元，取簇内各样本漏报比例的均值作为单元损失 $$\bar{L}_i(\lambda) = \frac{1}{m_i}\sum_j \mathrm{FNP}_{ij}(\lambda)$$，再由 CRC 选出满足预算 $$\alpha$$ 的最小阈值 $$\hat{\lambda}$$，从而在有限样本下保证新设计簇的期望单设计假阴性率满足 $$\mathbb{E}[\mathrm{FNP}] \le \alpha$$。

在 CircuitNet-N14 拥塞热点任务（全卷积网络预测器、300 次单元级划分）中，面对 $$\alpha = 0.1$$ 的预算，重复簇级 CRC 将单设计假阴性率控制在 0.091。相比之下，固定阈值 0.5 缺乏错误率界；像素级混合校准仅能约束全局像素维度的微平均召回率，在单设计粒度上同样会突破预算。

<img src="/images/2612.23665v1/fig_04.webp" alt="CircuitNet-N14 热点筛选对比：保形风险控制守住 0.1 漏报预算，像素级混合校准与 0.5 阈值均超标，控漏报伴随标记面积增加。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*CircuitNet-N14 热点筛选对比：保形风险控制守住 0.1 漏报预算，像素级混合校准与 0.5 阈值均超标，控漏报伴随标记面积增加。*

### 早停误杀约束

全局布局后提前终止必败运行可节省大量布线算力，但决定该规则能否启用的关键指标是误杀率（False-Abort Rate, FAR）——即错误终止本可收敛运行的概率。设早期分类器输出必败得分 $$\hat{d}(x)$$，在 $$\hat{d}(x) > \lambda$$ 时触发早停，并用 $$D \in \{0, 1\}$$ 标识继续运行是否会布线失败，则误杀率可写为：



{% raw %}$$\mathrm{FAR}(\lambda) = \Pr\{\hat{d}(X) > \lambda \mid D = 0\}$${% endraw %}



针对这一条件风险，ConformalEDA 采用标签条件校准（Label-Conditional Calibration），仅在最终成功收敛的校准单元（$$D = 0$$）上计算 $$\hat{d}$$ 的保形 $$(1-\alpha)$$ 分位数作为阈值 $$\hat{\lambda}$$。由于工具噪声或布线种子会影响运行成败，每个校准单元仅随机抽取一次运行进入校准集，以维持条件可交换性，从而使 $$\mathrm{FAR}(\hat{\lambda}) \le \alpha$$ 在设计与工具扰动的联合分布上成立。

在 MiniFlow 研究流程（梯度提升树分类器、300 次布局单元划分）中，面对 0.1 的误杀预算，该机制将<span class="hl hl-green">实际误杀率控制在 0.088，同时拦截了 0.878 的必败运行</span>，在守住误杀上限的同时省下了大量无效算力。

## 保证的边界

保形校准给出的有限样本错误率界严格依附于可交换前提与样本预算，既不会自动消除分布偏移，也无法绕过物理设计工具的计算成本。审视现有实验证据，ConformalEDA 的有效性存在三道清晰的边界。

在标签分布认证方面，ORFS 上的 $$(0.75, 0.1)$$ 认证仅依托 14 个设计与无参预测器完成，且在 $$\alpha = 0.1$$ 时，校准阈值仍退化为这 14 个单元分数的最大值，<span class="hl hl-red">样本量偏少直接将区间推向最保守的极值</span>。在跨设计族泛化方面，置信度上限 $$K / (K + 1)$$ 仅获得理论证明，要求预测器对所有 $$K+1$$ 个族保持独立；但在全部跨设计实验中，预测器均见过校准族，未满足该前提。在流程决策方面，热点漏报控制与早停误杀约束仅在 CircuitNet-N14 历史标签与 MiniFlow 中得到验证，尚未接入在线运行的 OpenROAD 或商业签核流程。


| 维度 | 当前证据边界 | 工程落地取舍 |
| :--- | :--- | :--- |
| 标签分布认证 | 14 个 ORFS 设计、无参预测器；$$\alpha=0.1$$ 阈值退化为最大值 | 需 $$M > \log\alpha / \log\tau$$ 次抽样，按算力预算权衡 $$(\tau, \alpha)$$ |
| 跨设计族泛化 | $$K/(K+1)$$ 仅获理论证明，实验模型均见过校准族 | $$K$$ 偏小时零样本迁移失效，须引入设计内重校准 |
| 流程控险决策 | 仅验证于 CircuitNet-N14 历史标签与 MiniFlow | 接入在线 OpenROAD 或商业签核前，须补充闭环评估 |

落到工程选型，核心取舍集中在算力开销与迁移策略两端。多抽样校准要刻画工具固有噪声，单个单元需执行多次扰动运行（如 $$\alpha = 0.1$$ 时，$$\tau = 0.75$$ 至少需 9 次，$$\tau = 0.9$$ 至少需 22 次），在耗时漫长的商业签核流程中，这笔算力只宜优先投向关键瓶颈模块。面对全新架构或工艺节点的设计，与其依赖有限的历史设计族强行外推，不如在流程早期预留少量试跑预算，<span class="hl hl-green">通过设计内重校准恢复可信的决策区间</span>。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">算力与外推的工程取舍</strong></div>
  <p class="article-callout__body">多抽样认证的扰动运行开销高昂，商业流程中应优先部署在关键瓶颈模块。面对新架构或新工艺节点时，与其依赖有限历史设计族强行外推，不如预留早期试跑预算做设计内重校准。</p>
</aside>
