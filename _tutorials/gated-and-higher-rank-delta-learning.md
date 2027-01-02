---
layout: default
title: "GDL-2 架构解析：以加权岭回归重塑层间高秩门控残差记忆"
seo_title: "GDL-2 架构解析：以加权岭回归重塑层间高秩门控残差记忆"
description: "GDL-2：本文剖析 Gated and Higher-Rank Delta Learning 如何从同一加权岭回归目标推导出全局门控与层间高秩窗口，并结合深度诊断实验与 H200 实测数据梳理其性能边界。"
arxiv_id: "2612.38228"
paper_published: "2026-12-23"
published_at: "2027-01-02T13:15:07.585220+08:00"
topics:
  - "基础模型"
tags:
  - "DDL-2"
  - "Deep Delta Learning (DDL)"
  - "GDL-2"
  - "Gated Delta Learning (GDL)"
  - "Higher-rank updates"
  - "Key-value memory"
related_tutorials:
  - "deep-delta-learning"
  - "fast-weight-product-key-memory"
  - "general-agentic-memory-via-deep-research"
  - "delta-decoupling-long-tailed-online-continual-learning"
---

<p class="paper-original-title" lang="en">Gated and Higher-Rank Delta Learning</p>

Deep Delta Learning 将残差连接视作层间关联记忆，但单步秩 1 更新难以遗忘正交旧信息，也易在键重叠时互相覆盖。本文剖析 Gated and Higher-Rank Delta Learning 如何从同一加权岭回归目标推导出全局门控与层间高秩窗口，并结合深度诊断实验与 H200 实测数据梳理其性能边界。

> ArXiv 原文：https://arxiv.org/abs/2612.38228v1

## 秩 1 记忆的盲区

在标准 Transformer 中，残差连接习惯将每一层的增量直接累加到单一隐藏向量上，信息一旦写入，后续子层只能靠持续叠加去稀释或覆写。深度增量学习（Deep Delta Learning，DDL）换了一种思路：它将残差状态横向扩展为一个矩阵 $$\mathbf{X}_l \in \mathbb{R}^{d \times d_v}$$，视作<span class="hl hl-blue">跨层演进的关联记忆</span>（associative memory）。其中 $$d$$ 是主干隐藏宽度，$$d_v$$ 是值通道数。每经过一个子层，网络先用当前键 $$\mathbf{k}_l \in \mathbb{R}^d$$ 从状态中读出预测值 $$\hat{\mathbf{v}}_l = \mathbf{X}_l^\top \mathbf{k}_l$$，再将预测误差 $$\mathbf{v}_l - \hat{\mathbf{v}}_l$$ 沿该键方向写回。为了在单步内压低当前键值对的瞬时平方误差 $$\frac{1}{2}\|\mathbf{X}^\top \mathbf{k}_l - \mathbf{v}_l\|_2^2$$，DDL 执行一次在线梯度更新：



{% raw %}$$\mathbf{X}_{l+1} = \left(\mathbf{I}_d - \eta_l \mathbf{k}_l \mathbf{k}_l^\top\right)\mathbf{X}_l + \eta_l \mathbf{k}_l \mathbf{v}_l^\top$${% endraw %}



式中 $$\eta_l \ge 0$$ 为数据依赖的写入步长，工程实现中常参数化为 $$\eta_l = \beta_l / (\|\mathbf{k}_l\|_2^2 + \varepsilon)$$，以便把无量纲增益 $$\beta_l$$ 与键向量的原始模长解耦。当 $$0 \le \eta_l \|\mathbf{k}_l\|_2^2 \le 1$$ 时，更新后的预测在旧值与目标 $$\mathbf{v}_l$$ 之间插值；一旦取 $$\eta_l = \|\mathbf{k}_l\|_2^{-2}$$，当前键上的旧预测便被精确替换为 $$\mathbf{v}_l$$。

不过，只要顺着算子 $$\mathbf{I}_d - \eta_l \mathbf{k}_l \mathbf{k}_l^\top$$ 的几何形态往下看，这种秩 1（rank-1）纠偏机制的盲区便暴露无遗。它只在键 $$\mathbf{k}_l$$ 张成的一维子空间内做擦写，其余正交方向原封不动。落到深层网络的逐层计算里，这会衍生出两大固有瓶颈：其一，当连续两层的键相互正交时，后一层对前一层的记忆方向毫无干预能力，即便旧预测已经过时，也无法主动衰减；其二，当连续两层的键存在重叠时，后一层为了修正新预测而改动重叠方向，势必扰动前一层刚刚写好的预测，但局部损失函数只盯住当前键值对，对这种干扰完全不设惩罚。

在动手改造这一更新规则之前，还需要把扩展残差架构里的几类接口边界厘清。为了让注意力与 MLP 主干保持原有的计算宽度 $$d$$，形状为 $$\mathbb{R}^{B \times T \times d \times d_v}$$ 的扩展状态在进出子层时必须经过压缩器 $$\mathcal{C}_l$$ 降维，形成“压缩—处理—重写”的流水线。其中，通道卷积（Channel-axis Convolution，CC）、词元卷积（Token-axis Convolution，TC）与可选的嵌入卷积（Embedding Convolution，EC）都作用在单层内部的通道轴或词元轴上，负责整理当前层的输入特征；而后续高秩演进引入的层轴窗口 $$\mathcal{I}_l$$ 则锁定在当前词元位置，沿网络深度回看最近若干子层的键值对。四类机制的职责划分如下：


| 算子 / 机制 | 作用轴 | 接口职责 | 依赖范围（参考配置） |
| :--- | :--- | :--- | :--- |
| 通道卷积（CC） | 值通道轴 | 混合当前词元的值通道，压缩为宽度 $$d$$ 的子层输入 | 同一词元的 $$d_v$$ 个通道（$$d_v=4$$） |
| 词元卷积（TC） | 词元轴 + 通道轴 | 先沿词元做因果深度卷积，再读出宽度 $$d$$ 的子层输入 | 同一层内前 $$k_t$$ 个词元（$$k_t=4$$） |
| 嵌入卷积（EC） | 词元轴 | 从词元嵌入经因果卷积生成 $$d_v$$ 个初始值通道 | 嵌入层前 $$k_e$$ 个词元（$$k_e=4$$） |
| 层轴窗口（$$\mathcal{I}_l$$） | 网络深度（层轴） | 供高秩更新联合重算历史预测误差，不改动主干宽度 | 同一词元下最近 $$r$$ 个子层（$$r=4$$） |

分清词元轴压缩与层轴记忆的接口边界后，接下来的核心命题就非常清晰：如何在不拉宽状态矩阵 $$d_v$$ 的前提下，同时补齐<span class="hl hl-red">“正交方向无法衰减”与“单步只能修正一维”</span>这两个结构性缺口。

## 加权岭回归推导

既然标准 Deep Delta Learning（DDL）的单步更新本质上是在最小化当前键值对的瞬时平方预测误差，那么要同时解决“正交旧记忆无法衰减”与“重叠键修正引发干扰”两个缺陷，最直接的办法便是改写这一局部优化目标。将状态正则项与层轴历史误差纳入同一个加权因果岭回归目标函数后，全局门控与高秩更新便<mark class="hl hl-mark">不再是启发式拼接的补丁，而是同一梯度步下的自然推论</mark>。

### 岭惩罚引出全局门控

DDL 之所以对与当前键 $$\mathbf{k}_l$$ 正交的历史状态无能为力，根源在于其局部损失仅约束 $$\mathbf{k}_l$$ 方向上的预测误差。门控增量学习（Gated Delta Learning，GDL）在此基础上引入针对残差状态 $$\mathbf{X} \in \mathbb{R}^{d \times d_v}$$ 的岭惩罚（Ridge Penalty），惩罚系数为 $$\lambda_l \ge 0$$。对这一带正则的瞬时误差执行一次步长为 $$\eta_l$$ 的梯度下降，即可得到 GDL 的状态更新规则：



{% raw %}$$\mathbf{X}_{l+1} = \gamma_l \mathbf{X}_l + \eta_l \mathbf{k}_l (\mathbf{v}_l^\top - \mathbf{k}_l^\top \mathbf{X}_l), \quad \gamma_l = 1 - \eta_l \lambda_l$${% endraw %}



其中 $$\gamma_l$$ 为全局保留因子（Global Retention Factor）。在叠加秩 1 误差修正前，输入状态 $$\mathbf{X}_l$$ 会整体乘以 $$\gamma_l$$，使得与 $$\mathbf{k}_l$$ 正交的子空间分量也能随层数推进而平滑衰减。为保证状态沿正方向延续而不发生符号翻转，工程实现需额外施加正向保留约束 $$\eta_l \lambda_l \le 1 - \varepsilon_\gamma$$；当 $$\lambda_l = 0$$ 时，$$\gamma_l = 1$$，公式随即退化为原始秩 1 DDL。

### 因果窗口构造高秩更新

仅有全局衰减还不足以防止新旧键重叠时的相互覆盖，子层还需要在更新时兼顾近期写入的历史键值对。将注意力与 MLP 子层按层轴连续编号为 $$l = 0, 1, \dots$$，DDL-2 与 GDL-2 为每个词元维护长度为 $$r$$ 的因果窗口（Causal Window），汇集包含当前层在内的最近 $$s_l = \min(l + 1, r)$$ 组键值对，按列拼成键矩阵 $$\mathbf{K}_l \in \mathbb{R}^{d \times s_l}$$，按行拼成值矩阵 $$\mathbf{V}_l \in \mathbb{R}^{s_l \times d_v}$$。同时，为窗口内各位置分配总和为 1 的非负权重，构成对角矩阵 $$\mathbf{\Pi}_l = \operatorname{Diag}(\pi_{l, l-s_l+1}, \dots, \pi_{l, l})$$。

由此确立统一的加权因果岭回归目标，用以在单次更新中同步压低窗口内多组预测的加权误差并约束状态范数：



{% raw %}$$\mathcal{L}_l^{(r,\pi)}(\mathbf{X}) = \frac{1}{2}\left\|\mathbf{\Pi}_l^{1/2}(\mathbf{K}_l^\top \mathbf{X} - \mathbf{V}_l)\right\|_F^2 + \frac{\lambda_l}{2}\|\mathbf{X}\|_F^2$${% endraw %}



固定 $$\mathbf{\Pi}_l$$ 对 $$\mathbf{X}_l$$ 求梯度并走一步 $$\eta_l$$，可将标量保留项与联合误差修正项清晰剥离：



{% raw %}$$\mathbf{X}_{l+1} = \gamma_l \mathbf{X}_l + \eta_l \mathbf{K}_l \mathbf{\Pi}_l \Delta_l, \quad \Delta_l = \mathbf{V}_l - \mathbf{K}_l^\top \mathbf{X}_l$${% endraw %}



这里 $$\Delta_l$$ 在当前输入状态 $$\mathbf{X}_l$$ 上统一重算窗口内全部 $$s_l$$ 组键值对的预测残差，而非沿用历史残差缓存。令 $$\lambda_l = 0$$ 即为无门控的 DDL-2，保留 $$\lambda_l > 0$$ 则构成完整的 GDL-2。将修正矩阵分解为 $$(\mathbf{K}_l \mathbf{\Pi}_l^{1/2})(\mathbf{\Pi}_l^{1/2} \Delta_l)$$ 可知，其秩受限于 $$\min(s_l, d_v) \le \min(r, d_v)$$。在 $$d_v = 4$$ 的典型配置下，<span class="hl hl-blue">窗口取 4 个键已足以支撑满秩 4 修正</span>；继续扩大 $$r$$ 虽能让子层回溯更多历史误差，但修正矩阵仍只有 4 列，秩上限不会再增加。围绕窗口权重 $$\mathbf{\Pi}_l$$ 的参数化，架构衍生出三种典型配置：


| 权重配置 | 初始分布 | 参数量与训练行为 | 退化与演进特性 |
| :--- | :--- | :--- | :--- |
| **Fixed** | 恒定等权 $1/s_l$ | 无新增可学参数，训练全程锁定 | 等价于均匀因果岭回归，开销最低 |
| **UniformInit** | 初始等权 $1/s_l$ | 每子层学习一组与输入无关的 Softmax 逻辑值 | 起点同 Fixed，训练中可自由重分配新旧键权重 |
| **CLI** | 权重集中于最新键 | 同上，采用当前层初始化（Current-Layer Initialization） | 独热极限（$$\pi_{l,l}=1$$）退化为秩 1 DDL/GDL，随训练按需向旧键分流 |

从优化稳定性来看，目标函数 $$\mathcal{L}_l^{(r,\pi)}$$ 的平滑常数为 $$L_l^{(r,\pi)} = \|\mathbf{K}_l \mathbf{\Pi}_l^{1/2}\|_2^2 + \lambda_l$$。只要步长满足 $$\eta_l \in (0, 2 / L_l^{(r,\pi)})$$，单步更新便严格保证局部目标下降；工程中常令 $$\eta_l = \beta_l / (\|\mathbf{K}_l \mathbf{\Pi}_l^{1/2}\|_2^2 + \lambda_l + \varepsilon)$$ 并限制 $$\beta_l \in (0, 2)$$ 以自动落入下降区间。进一步考察更新式中的齐次算子（Homogeneous Operator）$$\mathbf{A}_l = \gamma_l \mathbf{I}_d - \eta_l \mathbf{K}_l \mathbf{\Pi}_l \mathbf{K}_l^\top$$，设 $$\tau_1, \dots, \tau_{\tilde{q}_l}$$ 为 $$\mathbf{K}_l \mathbf{\Pi}_l^{1/2}$$ 的非零奇异值，则 $$\mathbf{A}_l$$ 在窗口键张成的列空间 $$\operatorname{range}(\mathbf{K}_l \mathbf{\Pi}_l^{1/2})$$ 上的特征值为 $$1 - \eta_l(\lambda_l + \tau_j^2)$$，而在与之正交的零空间 $$\operatorname{null}((\mathbf{K}_l \mathbf{\Pi}_l^{1/2})^\top)$$ 上统一等于 $$1 - \eta_l \lambda_l$$。这组特征谱直观刻画了 GDL-2 的双轨记忆机制：键子空间内部按各方向奇异值强弱精细擦写，键子空间之外则由岭门控执行全局衰减。

## 残差深层诊断

从公式形式上看，因果窗口拉高了状态更新的秩上限，全局门控加快了历史记忆的衰减速度。但在训练完成的 24 层网络（共 48 个注意力与 MLP 子层）内部，高秩方向与衰减门控究竟如何起效？针对预训练检查点的两项深层干预诊断，揭示了两个颇具反直觉的现象。

### 低能量分量的代价

对四个窗口化检查点（$$r=4, d_v=4$$，含 DDL-2-Fixed、GDL-2-UniformInit、DDL-2-CLI 与 GDL-2-CLI）的修正矩阵 $$\mathbf{U}_l$$ 做奇异值分解后，主奇异分量 $$\mathbf{U}_l^{[1]}$$ 平均占据了 95.8%–98.7% 的修正能量，前两个分量合计占比更超过 99.69%。单看谱能量分布，其余高秩方向似乎只是微不足道的长尾。

为了检验截断高秩尾部的实际代价，先以平方弗罗贝尼乌斯范数（Frobenius norm）衡量投影丢弃的能量占比：



{% raw %}$$E_{>1} = 1 - \frac{\sigma_1^2}{\sum_{j=1}^{d_v} \sigma_j^2}$${% endraw %}



其中 $$\sigma_1 \ge \cdots \ge \sigma_{d_v}$$ 为 $$\mathbf{U}_l$$ 的奇异值。干预实验冻结全部模型权重，在每个子层仍用全部可用键算出 $$\mathbf{U}_l$$，再将其强制截断为最佳秩 1 近似 $$\mathbf{U}_l^{[1]}$$ 写回残差流；为剥离截断造成的幅值缩水干扰，还设置了按原范数 $$\|\mathbf{U}_l\|_F$$ 重新缩放主分量的对照轮次。

结果与直觉相反：无论是否恢复范数，秩 1 截断均使四个检查点在全部 16 个测试窗口上的下一词元负对数似然（NLL）损失全面上升。下表汇总了全层干预与单子层干预中最具反差的对照数据：


| 诊断对象 | 截断移除能量 | 下一词元 NLL 增量（nats/token） |
| :--- | :---: | :---: |
| DDL-2-Fixed（全层干预） | 均值不足 4.2% | +0.151（恢复范数后 +0.148） |
| GDL-2-UniformInit（全层干预） | 均值不足 4.2% | +0.338（恢复范数后 +0.456） |
| GDL-2-UniformInit 首层 MLP（单层） | 中位数 1.49% | +0.321 |
| GDL-2-UniformInit 第 18 层 MLP（单层） | 中位数 30.18% | +0.003 |

GDL-2-UniformInit 恢复范数后，损失反而从 0.338 恶化至 0.456 nats/token，表明单纯的幅值衰减解释不了性能退化，<span class="hl hl-red">模型确实依赖低能量的次要正交方向</span>。单层干预的反差更为尖锐：首层 MLP 仅有 2 个可用键，投影只移除了中位能量仅占 1.49% 的第二奇异分量，却引发了 0.321 nats 的损失激增，远超第 18 层 MLP 移除 30.18% 能量带来的微弱波动。不过，此类干预刻画的是单个检查点内部的敏感度，无法直接用于解释不同独立训练模型之间的性能差异。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">莫以谱能量轻视次要方向</strong></div>
  <p class="article-callout__body">主奇异分量虽占修正能量的 95% 以上，但强行秩 1 截断仍会令所有测试窗口损失恶化，且恢复范数无法弥补。这说明模型在低能量正交方向上编码了关键纠偏信息，不可凭能量长尾贸然裁剪。</p>
</aside>

### 消退写入的余波

另一项常见直觉认为，既然门控因子 $$\gamma_l$$ 会持续衰减历史状态，某层写入在数层之后若已被大幅压低，它对深层计算的影响也该同步消散。

跨 5 组有无门控的模型对、12 个源层、共计 60 次对比测试却呈现出分裂的图景。从残差流的直接留存看，门控在全部 60 次对比中均压低了 6 层后的写入保留率，中位数从无门控时的 85.6%–91.5% 降至 46.9%–61.2%。但执行跳层实验——跳过源层并重算后续所有更新——后，有无门控时下游更新的扰动幅度却相差无几。譬如从 DDL-2-CLI 切换至 GDL-2-CLI，6 层写入保留率从 87.4% 骤降至 46.9%，跳层引发的下游更新中位变化率反而从 48.0% 略升至 51.5%；在全部 60 次对比中，门控模型因跳层蒙受更高损失惩罚的也恰好占 30 次。

<img src="/images/2612.38228v1/fig_03.webp" alt="源层写入经门控衰减后，下游残差流的直接保留率明显降低，但跳过该源层仍会对后续各层更新引发显著扰动。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*源层写入经门控衰减后，下游残差流的直接保留率明显降低，但跳过该源层仍会对后续各层更新引发显著扰动。*

背后的机理并不复杂：门控衰减的只是源层写入留在残差流里的直接分量。在写入尚未消退的前几层，中间子层已经读取了这部分状态，并将其转化为自身的新写入继续向深处传递。<mark class="hl hl-mark">写入的直接痕迹会逐渐淡去，但它激起的计算余波仍会借由后续层留存下来</mark>。

## 多任务性能分化

在 353M 至 358M 参数量级、固定 49.2B 词元预算（FineWeb-Edu 语料，上下文长度 1,024）的统一预训练设定下，采用 $$r=4, d_v=4$$ 的窗口化模型与 Pre-LN Transformer（带 RoPE）及多种残差变体展开对照。实测结果呈现出清晰的性能分化，<span class="hl hl-red">没有任何单一配置通吃全部榜单</span>，不同任务对层间记忆刷新与回溯机制有着截然不同的偏好。


| 领跑配置 | 优势基准与核心指标 | Pre-LN 基线 | 关键结构特征 |
| :--- | :--- | :--- | :--- |
| GDL-2-CLI | LAMBADA 困惑度 16.81（末词准确率 44.67%） | 24.29（39.96%） | 门控 + 4 键窗口，初始权重聚焦当前层 |
| GDL-2-UniformInit | BABILong 1K 均分 50.94%；AR-hit 75.00% | 33.48%（BABILong） | 门控 + 4 键窗口，等权初始化均衡回溯 |
| GDL-CC / GDL-TC-EC | MQAR 22.57%；StateBench 56.58% | 41.07%（StateBench） | 秩 1 门控更新（TC-EC 含词元轴卷积） |
| DDL-2-CLI / GDL-TC-EC | 十项下游零样本 54.56% / 单样本 55.58% | 52.86% / 53.45% | 高秩窗口与词元卷积在常规理解各占优势 |

在语言建模与长距证据提取中，高秩窗口优势明显。权重初始聚焦当前层的 GDL-2-CLI 兼顾局部预测敏锐度与跨层回溯能力，将 LAMBADA 困惑度（Perplexity）压低至 16.81。而在强干扰检索场景下，等权初始化的 GDL-2-UniformInit 反而领跑：它在含 1K 干扰项的 BABILong QA1–QA5 均分达到 50.94%，在稀缺双词关联召回（Associative Recall，AR-hit）取得 75.00%（跨度 65 至 1,024 词元的远距召回亦有 69.26%）。不过，当任务转向多查询并行提取或高频追踪变量覆写时，结构更轻量的秩 1 门控模型重占上风——GDL-CC 在多查询召回（MQAR）和 RULER 多值检索分别拿到 22.57% 与 80.65%，引入词元轴卷积的 GDL-TC-EC 则以 56.58% 登顶状态追踪基准 StateBench。

合成算术基准进一步揭示了不同结构的优化节奏。在 33 位加法长度外推任务（仅用 1 至 32 位操作数训练，五组随机种子取均值）中，单键 DDL-CC-EC 前期收敛明显更快，5,000 步时以 93.95% 的精确匹配率（Exact Match）与 99.82% 的词元准确率领先全部九种配置。但训练推进至 10,000 步后，双键 GDL-2-Fixed 实现反超，以 91.54% 的精确匹配率（词元准确率 99.72%）平均领先同期 DDL-CC-EC 4.77 个百分点（五组种子中胜出三组）。单键更新易于早期拟合，而带门控的高秩窗口<span class="hl hl-green">需要更充分的优化步数，方能兑现其在复杂组合泛化上的后劲</span>。

<img src="/images/2612.38228v1/fig_01.webp" alt="33 位加法外推任务中，单键 DDL-CC-EC 早期收敛更快，2k 步精确匹配率与词元准确率均显著领先两键 GDL-2-Fixed。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*33 位加法外推任务中，单键 DDL-CC-EC 早期收敛更快，2k 步精确匹配率与词元准确率均显著领先两键 GDL-2-Fixed。*

## 高秩计算的代价

任何残差记忆机制在投入生产前，都绕不开硬件吞吐与显存占用的硬约束。在单卡 NVIDIA H200 的实测中（353M–358M 参数规模），标准 Pre-LN Transformer 依然在训练、预填充（Prefill）与预热解码（Warm Decoding）全阶段保持最快速度，峰值训练显存仅 23.0 GiB。引入扩展残差状态后，单键 DDL-CC-EC 保留了 Pre-LN 约 80% 的训练吞吐、92% 的预填充速率与 68% 的解码速率；扩展至四键 GDL-2-CLI 后，三项比例温和回落至 76%、82% 与 63%。不过横向对比同为深度记忆路线的 Linear Depth Memory（LDM），GDL-2-CLI 无需在残差流之外维护逆协方差矩阵，训练与解码吞吐分别高出约三分之一和一倍以上，峰值显存也省去 8.4 GiB。


| 模型架构 | 训练吞吐 | 预热解码吞吐 | 峰值训练显存 |
| :--- | :--- | :--- | :--- |
| Pre-LN Transformer | 基准（100%） | 基准（100%） | 23.0 GiB |
| 四键 GDL-2-CLI | 135.8K tokens/s（76% Pre-LN） | 779 tokens/s（63% Pre-LN） | 31.1 GiB |
| Linear Depth Memory | 101.6K tokens/s | 354 tokens/s | 39.5 GiB |

在窗口长度 $$r$$ 的取舍上，硬件开销与表达能力之间存在清晰的拐点。当值通道数 $$d_v=4$$ 时，$$r=4$$ 是实现满秩 4 修正的最小窗口。在单卡 H200 的窗口扫描中，相对各自的单键基线，四键 DDL-2-Fixed 与 GDL-2-Fixed 分别保留了 94.2% 与 95.4% 的训练吞吐、90.5% 与 90.2% 的预填充吞吐，以及 95.9% 与 98.6% 的预热解码吞吐；而且全局门控本身几乎不拖慢计算，编译后的 DDL-2-Fixed 与 GDL-2-Fixed 在任意窗口下的训练速率差距均不足 1%。但只要将窗口继续扩至 $$r=8$$，由于修正矩阵的秩上限仍受限于 $$d_v=4$$，额外收益迅速收窄，<span class="hl hl-red">编译训练吞吐却骤降至单键速率的 62%，预填充速率也几乎腰斩</span>（仅预热解码仍稳定在单键速率的 1.4% 波动范围内）。

为了进一步压低扩展状态的显存读写开销，底层实现采用分块写回策略（Block Size），设定相邻两次全状态写入之间间隔 $$b = \max(4, r-1)$$ 次更新。该调度<span class="hl hl-green">在精确算术下与逐层写回严格等价</span>，却能把 24 层共 48 次子层更新在 $$r=4$$ 时合并为 12 次全状态写入；在全部测试窗口下，这一简单规则距实测最高 DDL-2-Fixed 训练速率的差距均在 0.54% 以内。

<img src="/images/2612.38228v1/fig_06.webp" alt="单卡 H200 上固定不同窗口长度时，分块写回间隔控制 DDL-2-Fixed 的状态写入开销，合理增大分块可有效压低读写成本。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*单卡 H200 上固定不同窗口长度时，分块写回间隔控制 DDL-2-Fixed 的状态写入开销，合理增大分块可有效压低读写成本。*

综合算力账与任务表现，工程选型的边界也就随之明朗：对吞吐与显存预算极为严苛的通用底座，仍以标准 Pre-LN 为首选；若业务重心落在多查询召回或变量状态追踪，单键 GDL 以极小的额外代价即可取得领先；当场景需要兼顾长距离干扰检索与语言建模质量，同时又希望避开 LDM 的显存与解码瓶颈时，取 $$r = d_v = 4$$ 并配合分块写回的 GDL-2 是更为均衡的落地点。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">窗口拐点与工程选型建议</strong></div>
  <p class="article-callout__body">窗口长度一旦超过值通道数，修正矩阵的秩上限不再增长，训练与预填充吞吐却会断崖式下跌。实际落地应将窗口严格锚定在值通道数附近，并开启分块写回以在不损精度的前提下压缩显存带宽。</p>
</aside>
