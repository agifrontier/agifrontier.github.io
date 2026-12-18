---
layout: default
title: "深度线性网络：千参撬动无监督 2D-to-3D Lifting"
seo_title: "深度线性网络：千参撬动无监督 2D-to-3D Lifting | Lifting with Nothing"
description: "最新研究表明，仅凭不含任何非线性激活的深度线性网络，其隐式低秩偏置就能以 1,785 个参数在 Human3.6M 上击败十亿参数级视觉大模型。单凭二维平面上的稀疏关键点反推三维几何，在数学上是一个典型的病态问题（Ill-posed Problem）。"
arxiv_id: "2612.25790"
paper_published: "2026-12-16"
published_at: "2026-12-18T13:15:09.063432+08:00"
topics:
  - "基础模型"
tags:
  - "基础模型"
  - "AI论文解读"
related_tutorials:
  - "to-add-is-machine-to-delete-is-human-measuring-and-mitigating-deletion-avoidance"
  - "dont-offer-what-cant-be-done-deterministic-executability-gating-for-llm-skill-se"
  - "bunraku-turning-a-single-illustration-into-an-editable-live2d-character"
  - "dexmani-human-derived-manipulability-guidance-for-dexterous-rotation"
---

<p class="paper-original-title" lang="en">Lifting with Nothing: Do We Need Complex Architectures for 2D-to-3D Lifting?</p>

无监督单目 2D-to-3D 升维本质上是病态逆问题，学界长期依赖庞大的 RGB 基础模型或复杂的瓶颈网络加以约束。最新研究表明，仅凭不含任何非线性激活的深度线性网络，其隐式低秩偏置就能以 1,785 个参数在 Human3.6M 上击败十亿参数级视觉大模型。

> ArXiv 原文：https://arxiv.org/abs/2612.25790v1

## 破局病态升维

单凭二维平面上的稀疏关键点反推三维几何，在数学上是一个典型的病态问题（Ill-posed Problem）。三维点云在投影瞬间丢失了深度维度，同一组二维骨架背后往往对应着无穷多种三维姿态与尺度组合。在缺乏三维真值监督时，无监督 2D-to-3D 升维（2D-to-3D Lifting）只能退而求其次，以二维重投影误差作为唯一信号。设观测到的 $$J$$ 个二维关键点为 $$\mathbf{X} \in \mathbb{R}^{J \times 2}$$，升维网络预测的规范坐标系三维结构为 $$\hat{\mathbf{Y}} = f_\theta(\mathbf{X}) \in \mathbb{R}^{J \times 3}$$，在弱透视投影（Weak Perspective Projection）假设下，训练目标可写为：



{% raw %}$$
\mathcal{L}_{\mathrm{reproj}} = \min_{s,\, \mathbf{R} \in SO(3)} \left\| \mathbf{X} - s \hat{\mathbf{Y}} \mathbf{R} \mathbf{P} \right\|_F^2
$${% endraw %}



其中，$$s$$ 为未知尺度，$$\mathbf{R} \in SO(3)$$ 为三维旋转矩阵，$$\mathbf{P} \in \mathbb{R}^{3 \times 2}$$ 为正交投影矩阵，$$\|\cdot\|_F$$ 表示 Frobenius 范数。训练时通常借助可微普氏对齐（Differentiable Procrustes Alignment）求解最优的 $$s$$ 与 $$\mathbf{R}$$，使网络剥离相机位姿干扰，专注恢复形状本身。不过，<span class="hl hl-red">重投影误差依然无法消除深度歧义</span>——任何沿投影射线畸变的错误点云，只要投影落点重合，都能拿到零误差。

近年来，以 VGGT、Depth Anything 3 和 SAM3D Body 为代表的十亿参数级 RGB 基础模型在单目重建上表现抢眼，但只要落到稀疏语义关键点任务上便会暴露短板。它们擅长输出稠密场景深度或表面网格，可物体表面点往往偏离解剖学关节中心与内部语义关键点，面对遮挡时也难以补全。因此，先检测二维点、再做神经升维的两阶段路线依然不可替代。

<img src="/images/2612.25790v1/fig_05.webp" alt="端点 GELU（紫）与深度线性网络（蓝）重建的 3D 骨架较 SAM3D、VGGT 及 Depth Anything 3（红）更贴近灰色虚线真值。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*端点 GELU（紫）与深度线性网络（蓝）重建的 3D 骨架较 SAM3D、VGGT 及 Depth Anything 3（红）更贴近灰色虚线真值。*


| 技术路线 | 代表方法 | 核心约束或先验 | 稀疏升维场景下的局限 |
| :--- | :--- | :--- | :--- |
| 经典几何优化 | 非刚体运动恢复结构（NR-SfM） | 显式低秩先验（如形状矩阵核范数惩罚） | 依赖人工先验，难以泛化至单帧复杂分布 |
| RGB 基础模型 | VGGT、Depth Anything 3、SAM3D Body | 十亿级参数有监督预训练，预测稠密深度或网格 | 稠密表面点偏离稀疏语义关键点与内部关节中心 |
| 无监督神经升维 | C3DPO、PAUL、2D-LFM | 低秩子空间、瓶颈 MLP 或跨层对应位置编码 | 架构组件高度耦合，有效归纳偏置沦为黑箱 |

既然仅靠重投影误差不足以求解，系统就必须引入额外约束。经典的非刚体运动恢复结构（NR-SfM, Non-Rigid Structure from Motion）做法很直白，<span class="hl hl-blue">通过显式限定三维形状落在低秩线性子空间内来收窄解空间</span>。现代无监督神经升维则把类似约束揉进了复杂架构中：譬如 C3DPO 引入规范化与低秩线性子空间，PAUL 借助瓶颈多层感知机（Bottleneck MLP）压缩潜在维度，2D-LFM 在每个 Transformer 块中注入位置编码以维持跨层关键点对应。这些方案虽在各自基准上奏效，高度耦合的组件却把核心机制掩盖成了黑箱——驱动无监督升维成功的归纳偏置（Inductive Bias）究竟是什么？复杂的非线性与瓶颈架构，当真不可或缺吗？

## 深度即偏置

剥离非线性激活与显式架构瓶颈之后，仅靠堆叠线性层便能在无监督 2D-to-3D Lifting 中学出合理的 3D 结构。这一反直觉现象的根源，藏在深度参数化所改变的优化动力学之中。

### 千参矩阵坍缩

从函数表达能力来看，只要隐藏层宽度满足 $$d \ge 2J$$（$$J$$ 为关键点数量），不含激活函数的多层线性网络与单层浅层线性映射完全等价。两者描绘的是同一个线性变换空间，训练结束后，深度线性网络的各层权重甚至可以直接连乘，坍缩为单个等效矩阵：



{% raw %}$$
\mathbf{W}_{\mathrm{eff}} = \mathbf{W}_n \mathbf{W}_{n-1} \cdots \mathbf{W}_1
$${% endraw %}



其中 $$\mathbf{W}_i$$ 为第 $$i$$ 层权重矩阵，$$n$$ 为网络深度，$$\mathbf{W}_{\mathrm{eff}} \in \mathbb{R}^{3J \times 2J}$$ 为最终执行映射的等效矩阵。

不过，表达空间相同，并不意味着梯度下降会走向同一个解。多层矩阵连乘重塑了优化轨迹的几何形态：对单层权重 $$\mathbf{W}_i$$ 的梯度更新会通过连乘结构彼此耦合，促使等效矩阵 $$\mathbf{W}_{\mathrm{eff}}$$ 的奇异值谱向少数主方向集中，形成隐式谱偏置（implicit spectral bias），从而自发偏好低秩解。

在 Human3.6M（17 个人体关键点，仅以 2D 重投影误差训练）的基准测试中，这种由深度催生的低秩倾向展现出可观的威力：相比单层浅层线性映射，单纯增加线性层深度即可将归一化 PA-MPJPE 降低 57.5%。训练收敛后，整个网络坍缩为仅含 1,785 个参数的单矩阵，其重构误差与带有非线性激活和显式瓶颈的 PAUL 相差不足 1 mm，而后者的参数量高出近 794 倍。

### 显式谱正则

为验证深度的收益确实源于低秩谱偏置，可以在单层浅层线性网络的权重矩阵 $$\mathbf{W}$$ 上施加显式的 Schatten $$p$$-范数（Schatten $$p$$-norm）惩罚，直接压制奇异值分布：



{% raw %}$$
\mathcal{R}_{S_p}(\mathbf{W}) = \lambda \sum_{k} \sigma_k(\mathbf{W})^p
$${% endraw %}



其中 $$\sigma_k(\mathbf{W})$$ 是 $$\mathbf{W}$$ 的第 $$k$$ 个奇异值，$$\lambda$$ 控制正则强度，$$p > 0$$ 决定对奇异值谱的压缩形态。当 $$p=1$$ 时该项退化为核范数（nuclear norm）；当 $$0 < p < 1$$ 时，惩罚项对小奇异值的压制更为剧烈，迫使矩阵谱高度集中。在 Human3.6M 上，标准核范数难以复现深度的效果，而取 $$p=0.125$$、$$\lambda=3.2 \times 10^{-11}$$ 时，浅层网络几乎能够完整找回深度带来的精度提升。

<img src="/images/2612.25790v1/fig_01.webp" alt="Human3.6M 上浅层线性、深度线性及施加不同显式正则的浅层网络对比，各正则化方案均选取最优强度。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Human3.6M 上浅层线性、深度线性及施加不同显式正则的浅层网络对比，各正则化方案均选取最优强度。*

尽管形式上与经典 NR-SfM 惩罚重构 3D 形状矩阵核范数 $$\|\hat{\mathbf{Y}}_{\mathrm{all}}\|_*$$ 的做法相似，两者的约束对象截然不同。借助辅助岭回归问题，对 2D 观测矩阵作奇异值分解 $$\mathbf{X}_{\mathrm{all}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$$，最优线性权重满足 $$\mathbf{W}_{\mathrm{LS}} = \hat{\mathbf{Y}}_{\mathrm{all}}\mathbf{V}\mathbf{D}\mathbf{U}^\top$$（$$\mathbf{D}$$ 为由输入奇异值与岭正则项决定的对角阵）。可见，约束权重矩阵 $$\mathbf{W}$$ 的奇异值，实际上是在约束 2D 输入与 3D 输出之间的联合谱关系。


| 机制类型 | 约束对象 | 偏置来源 | 谱约束本质 |
| :--- | :--- | :--- | :--- |
| 深度线性网络 | 等效权重 $$\mathbf{W}_{\mathrm{eff}}$$ | 多层连乘优化动力学（隐式） | 约束 2D 输入与 3D 输出的联合谱关系 |
| 浅层 + Schatten $$p$$-范数 | 单层权重 $$\mathbf{W}$$ | $$0 < p < 1$$ 显式谱惩罚 | 约束 2D 输入与 3D 输出的联合谱关系 |
| 经典 NR-SfM 核范数 | 3D 形状矩阵 $$\hat{\mathbf{Y}}_{\mathrm{all}}$$ | 显式低秩形状先验 | 仅约束重构 3D 形状本身的奇异值谱 |

## 纯线性的天花板

在 Human3.6M 这类单一铰接人体数据上，纯深度线性网络能将误差压到与非线性架构 PAUL 相差不足 1mm 的水准。不过，只要将场景切换到包含多类别刚体（每类含 6 至 12 个关键点）的 PASCAL3D+ 数据集，纯线性升维的短板便立刻暴露出来：其平均归一化 PA-MPJPE 停留在 31.045，明显落后于调优后的 PAUL 基线（27.84）以及非线性 Transformer 架构。这种差距背后，藏着线性映射在几何与谱空间上的三重数学天花板。

最直接的瓶颈来自子空间的硬性锁死。将 $$N$$ 个经过样本中心化的 2D 观测与预测 3D 形状分别按列拼成矩阵 $$\mathbf{X}_{\mathrm{all}} \in \mathbb{R}^{2J \times N}$$ 与 $$\hat{\mathbf{Y}}_{\mathrm{all}} \in \mathbb{R}^{3J \times N}$$，由于任意深度的线性网络最终都等价于单一矩阵 $$\mathbf{W}_{\mathrm{eff}} \in \mathbb{R}^{3J \times 2J}$$，输出必然满足如下线性约束：



{% raw %}$$
\hat{\mathbf{Y}}_{\mathrm{all}} = \mathbf{W}_{\mathrm{eff}} \mathbf{X}_{\mathrm{all}}, \quad \mathrm{row}(\hat{\mathbf{Y}}_{\mathrm{all}}) \subseteq \mathrm{row}(\mathbf{X}_{\mathrm{all}})
$${% endraw %}



其中 $$\mathrm{row}(\cdot)$$ 表示矩阵的行空间（row space）。这意味着，<span class="hl hl-red">预测出的 3D 形状变化完全被囚禁在 2D 输入张成的子空间之内</span>。线性层无论堆叠多深，都只能在既有 2D 坐标的线性组合范围内重新分配权重、塑形奇异值谱（singular-value spectrum），却无法像非线性激活那样折叠空间、催生出跨越原始输入子空间的新特征方向。

与此同时，深度带来的隐式低秩偏置是一把无差别的双刃剑。对于存在强关节联动的人体姿态，强低秩约束恰好贴合其低维流形；但面对 PASCAL3D+ 中本身并非亏秩（non-rank-deficient）、真实奇异值谱相对平坦的刚体类别时，<span class="hl hl-red">过深的线性网络反而会过度截断尾部的有效奇异值</span>。原本用于刻画精细几何差异的自由度被强行抹平，重建误差随之飙升。

更隐蔽的干扰源于弱透视投影（weak perspective projection）$$\mathbf{X} = s\mathbf{P}\mathbf{R}\mathbf{Y}$$ 下的视角耦合。同一刚体在不同相机旋转 $$\mathbf{R}$$ 与缩放 $$s$$ 下会投射出截然不同的 2D 坐标，从而向输入分布 $$\mathbf{X}_{\mathrm{all}}$$ 注入大量与物体固有几何无关的相机运动变化。虽然训练时的可微 Procrustes 对齐能在计算重投影误差时抵消相机姿态，却并未显式要求网络输出对视角保持不变。直接作用于 2D 坐标的线性映射很容易将这些相机相关的冗余变化编码进预测形状，导致输出矩阵的稳定秩（stable rank）被虚假抬高——表面上看秩更高了，实际上增加的只是视角噪声，对真实三维结构恢复毫无裨益。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">纯线性低秩偏置的失效边界</strong></div>
  <p class="article-callout__body">深度线性网络并非普适方案：当目标为多类别非亏秩刚体或存在视角剧烈变化时，硬性子空间约束与隐式低秩截断会抹平精细几何特征，导致重建精度大幅下滑。</p>
</aside>

## 端点激活网络

既然多层线性结构提供的低秩谱偏置本身极具价值，纯线性升维的短板又集中在难以跳出 2D 输入张成的子空间，那么在保留深度线性核心的前提下，仅引入极有限的非线性便成了顺理成章的解法。端点激活网络（Endpoint-Activated Networks）放弃了传统多层感知机逐层堆叠激活函数的做法，只在深度线性主干的首尾两处插入逐元素 GELU 激活函数，将中间层完整保留为无激活的线性堆叠。这一映射过程可写为：



{% raw %}$$\hat{\mathbf{y}} = \mathbf{W}_n \sigma\Big(\mathbf{W}_{n-1} \cdots \mathbf{W}_2 \sigma(\mathbf{W}_1 \mathbf{x})\Big)$${% endraw %}



其中 $$\mathbf{x} \in \mathbb{R}^{2J}$$ 与 $$\hat{\mathbf{y}} \in \mathbb{R}^{3J}$$ 分别表示展平后的 2D 输入与预测 3D 关键点，$$\sigma$$ 为 GELU 激活函数，$$\mathbf{W}_1$$ 至 $$\mathbf{W}_n$$ 为各层权重矩阵。这种结构既能借由首尾非线性突破子空间限制，推理阶段又依然可以把中间连续的线性层 $$\mathbf{W}_{n-1} \cdots \mathbf{W}_2$$ 坍缩为单一矩阵，延续极高的计算效率。

### 奇异值谱解耦

只在首尾添加两层激活之所以奏效，关键在于<mark class="hl hl-mark">实现了谱正则化与最终形状输出的解耦</mark>。在纯深度线性网络中，深度诱导的低秩偏置会直接作用在 3D 输出上；一旦目标物体本身并不亏秩，过深的网络便会过度截断输出形状的奇异值谱（singular-value spectrum），导致重建误差急剧升高。

以 PASCAL3D+ 中船只（boat）与椅子（chair）两类刚体的奇异值谱实验为例，无论是否加入端点激活，深度线性核心在进入末端 GELU 之前，都会将中间表征压缩为高度集中的低秩谱。但经过末端 GELU 激活与最终线性投影后，输出 3D 形状的奇异值谱会重新舒展，保留与真实 3D 形状高度贴近的平坦分布。低秩约束由此被隔离在隐空间内部，不再强行压缩最终的几何输出。

<img src="/images/2612.25790v1/fig_02.webp" alt="端点激活网络在末端激活前（橙）压缩为低秩奇异值谱、激活后（绿）重新舒展，与纯深度线性网络末层表征形成鲜明对比。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*端点激活网络在末端激活前（橙）压缩为低秩奇异值谱、激活后（绿）重新舒展，与纯深度线性网络末层表征形成鲜明对比。*

从形状基（shape basis）的视角观察，这种解耦还催生了类似稀疏字典学习的效果。纯深度线性网络往往需要密集组合几乎所有基向量来拼凑单个实例，学到的基多为难以直观解读的形变模式；而 GELU 会将负值输入大幅压近于零，促使最终线性投影层学出轮廓清晰的类别原型基（如椅子与龙形结构），重建单个实例时仅需稀疏激活少数几个基向量即可完成。

### 跨类别泛化表现

谱解耦带来的表达力提升，在跨类别基准测试中转化为了显著的精度跃升。在多类别刚体数据集 PASCAL3D+ 上，端点激活网络将平均归一化 PA-MPJPE 从纯深度线性网络的 31.045 降至 12.01，<span class="hl hl-green">较调优后的 PAUL 基线（27.84）降低 56.9%</span>，并在 11 个类别中的 9 类优于纯深度线性方案；在铰接人体数据集 Human3.6M 上，其误差从 39.62 降至 35.61，同样超越 PAUL 的 38.19。上述表现仅消耗了 PAUL 6.2% 的参数量。

这一设计还能无缝嵌入大规模无监督升维模型。将 2D-LFM 的前馈网络替换为 4 层端点激活网络后，模型仅增加 0.7% 的参数量，却在数据相对稀疏的 PASCAL3D+ 上展现出大幅增益：验证集平均 PA-MPJPE 从 22.175 降至 7.595，误差极差（error range）从 26.391 骤缩至 0.180，显著提升了少样本类别的训练稳定性；在 Human3.6M 上，平均误差也从 34.930 小幅降至 34.337。


| 模型架构 | PASCAL3D+（归一化 PA-MPJPE） | Human3.6M（归一化 PA-MPJPE） | 参数量与结构特征 |
| :--- | :---: | :---: | :--- |
| 深度线性网络 | 31.045 | 39.62 | 极简（推理期全网坍缩为单矩阵） |
| PAUL（调优基线） | 27.84 | 38.19 | 基准（含显式瓶颈的非线性 MLP） |
| 端点激活网络 | 12.01 | 35.61 | 仅 PAUL 的 6.2%（中间线性层可坍缩） |
| 2D-LFM（原版） | 22.175（极差 26.391） | 34.930 | Transformer 基准 |
| 2D-LFM + 端点激活 | 7.595（极差 0.180） | 34.337 | 较原版仅增 0.7% 参数 |

## 架构选型边界

把无监督 2D-to-3D Lifting 落到工程实践中，选型权衡集中在推理延迟、训练开销与调参成本之间。深度线性网络在部署端展现出极致的轻量化优势：训练结束后，<span class="hl hl-green">多层权重可直接连乘坍缩为单个矩阵，推理耗时与训练深度彻底脱钩</span>。在 RTX 6000 Ada 显卡上以 batch size 为 1 测试，Human3.6M 对应的坍缩模型仅含 1,785 个参数，FP32 下占用约 7 kB 存储，单次升维延迟低至 0.087 ms；作为参照，同等基准下 2D-LFM 的推理延迟达到 51.25 ms。

若追求更低的训练期算力与显存消耗，在浅层线性网络上直接施加 Schatten $$p$$-范数谱正则看似是一条捷径，确实能省去多层传播带来的 Gflops 与显存开销。不过，这种显式方案对超参数 $$p$$ 与 $$\lambda$$ 高度敏感：常规核范数（$$p=1$$）及其他多组取值均无法复现深度的降误收益，Human3.6M 上需反复搜索至 $$p=0.125$$、$$\lambda=3.2\times 10^{-11}$$ 才能逼近深度网络的表现，换用新数据集时往往还要重新调优。相比之下，直接训练深度线性网络，相当于<span class="hl hl-blue">用可控的训练算力换取了更稳健的隐式正则化</span>。


| 架构方案 | 推理形态与开销 | 训练与调参代价 | 适用场景边界 |
| :--- | :--- | :--- | :--- |
| 纯深度线性网络 | 坍缩为单次矩阵乘法；Human3.6M 仅 1,785 参数（约 7 kB）、延迟 0.087 ms | 深度可按类别微调，无需搜索敏感的谱正则超参 | 单一铰接类别、固定关键点拓扑、端侧极低算力与存储受限场景 |
| 显式谱正则浅层网络 | 单次矩阵乘法，推理开销与坍缩后的纯深度线性一致 | 训练期 Gflops 与显存最低，但对 $$p$$、$$\lambda$$ 极度敏感 | 训练显存极度受限且具备充分离线调参预算的单一类别任务 |
| 端点激活网络 | 仅保留首尾 GELU，中间线性核心可坍缩；参数量为 PAUL 的 6.2% | 需按类别选择深度与宽度，对 2D 坐标噪声容忍度更高 | 多类别刚体升维、非亏秩几何结构或上游 2D 检测含噪的轻量部署 |
| 融合线性核心的 2D-LFM | Transformer 主干，单帧延迟约 51.25 ms，参数增量仅 0.7% | 跨类别联合训练，少样本类别收敛稳定性显著提升 | 需单模型统一处理任意类别与可变关键点拓扑的大规模通用底座 |

沿着上述权衡，工程落地的适用边界便清晰浮现。针对固定关键点布局的单一铰接目标（如人体骨架），纯深度线性网络已足够胜任；即便业务涉及多个独立类别，由于单个坍缩模型仅占数千字节，在端侧直接按类别缓存多组线性矩阵依然极具性价比。面对几何形态多样的刚体类别，或是上游 2D 检测存在坐标噪声时，端点激活网络在保留中间层可坍缩特性的同时，以极小的参数量补齐了非线性表达短板。唯有当系统需要摆脱固定拓扑束缚、构建跨类别泛化的统一底座时，才适合引入 Transformer 架构，并将前馈网络替换为四层端点激活模块，以 0.7% 的参数增量换取少样本类别上的精度跃升与训练稳定性。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">三档架构的工程落地阶梯</strong></div>
  <p class="article-callout__body">单一铰接骨架首选纯深度线性网络并坍缩部署；多形态刚体或含噪检测改用首尾激活结构；仅在需跨拓扑统一建模时再引入 Transformer 与端点激活前馈层。</p>
</aside>
