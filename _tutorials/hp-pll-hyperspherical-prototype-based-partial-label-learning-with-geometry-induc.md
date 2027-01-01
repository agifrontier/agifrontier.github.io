---
layout: default
title: "HP-PLL：借超球面原型几何驾驭偏标记后验锐度"
seo_title: "HP-PLL：借超球面原型几何驾驭偏标记后验锐度"
description: "偏标记学习（PLL）中，样本候选集的歧义程度千差万别，仅靠标签空间置信度更新往往难以匹配恰当的预测锐度。HP-PLL 将候选标签映射为单位超球面上的方向向量，以原型几何一致性直接监督实例级后验集中度，为高歧义场景下的消歧提供了结构化约束。"
arxiv_id: "2612.38300"
paper_published: "2026-12-23"
published_at: "2027-01-01T13:15:08.881979+08:00"
topics:
  - "基础模型"
tags:
  - "Candidate prototype coherence"
  - "Geometry-induced concentration supervision"
  - "HP-PLL"
  - "Hyperspherical prototypes"
  - "Instance-wise concentration"
  - "Partial-label learning (PLL)"
related_tutorials:
  - "multi-agent-ai-systems-outperform-human-teams-in-creativity"
  - "losa-locality-aware-sparse-attention-for-block-wise-diffusion-language-models"
  - "skydive-duo-bridge-don-t-swallow-a-differentiable-latent-harness-for-frozen-lm-m"
  - "intellect-4-technical-report"
---

<p class="paper-original-title" lang="en">HP-PLL: Hyperspherical Prototype-Based Partial-Label Learning with Geometry-Induced Concentration Supervision</p>

偏标记学习（PLL）中，样本候选集的歧义程度千差万别，仅靠标签空间置信度更新往往难以匹配恰当的预测锐度。HP-PLL 将候选标签映射为单位超球面上的方向向量，以原型几何一致性直接监督实例级后验集中度，为高歧义场景下的消歧提供了结构化约束。

> ArXiv 原文：https://arxiv.org/abs/2612.38300v1

## 失控的后验锐度

在偏标记学习（Partial Label Learning, PLL）中，每个训练样本仅附带一个包含真实标签的候选集合，模型需在消歧中识别真实类别。以 PRODEN 为代表的渐进式置信度细化与伪标签更新方法已取得显著进展，不过，这类标签空间策略主要解决“应当偏好哪个候选标签”，却缺乏明确机制去控制“以多高的锐度押注这一判断”。

所谓后验锐度（posterior sharpness），衡量的是预测概率分布的集中程度：概率质量越向少数类别聚拢，峰值概率越高、信息熵越低，后验就越锐利。它刻画的是分布形态，与预测正确性或校准度（calibration）并不等同；只有当高锐度缺乏可靠证据支撑时，才会沦为过度自信（overconfidence）。

在偏标记训练里，锐度失控会直接动摇消歧稳定性。不同样本的候选歧义本就悬殊，若分类器缺少按歧义调节锐度的能力，往往顾此失彼：高歧义样本一旦分配到过于锐利的后验，<span class="hl hl-red">早期尚不牢靠的错误猜测会在自训练中不断强化</span>；而候选标签本已趋于一致的低歧义样本若只得到过于平滑的分布，则会拖慢消歧节奏，削弱判别力。

仅靠无约束欧氏空间中的逻辑值（logit），很难直接刻画候选标签彼此是否冲突。但如果将样本特征与类别原型一并归一化到单位超球面（unit hypersphere），离散的候选标签便转化为球面上的一组方向向量。候选歧义由此具备了清晰的几何形态：方向聚拢在主导轴附近时，一致性高、方向歧义低，适合输出锐利后验；方向四散冲突时，歧义严重，则应压低锐度保持平滑。<mark class="hl hl-mark">以超球面方向几何显式约束后验锐度</mark>，正是打破传统标签细化瓶颈的切入点。

## 超球面集中度监督

在欧氏空间中，分类器输出的逻辑值把特征方向与向量模长混在一起，难以将“偏好哪一类”与“以多高把握押注”拆开处理。HP-PLL 将特征与类别原型一并约束到单位超球面（unit hypersphere）上，借候选方向的几何一致性来显式监督后验锐度。

<img src="/images/2612.38300v1/fig_01.webp" alt="HP-PLL 整体架构：特征与类别原型归一化至单位超球面，借助候选方向合成长度显式监督实例级集中度参数并驱动原型更新。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*HP-PLL 整体架构：特征与类别原型归一化至单位超球面，借助候选方向合成长度显式监督实例级集中度参数并驱动原型更新。*

### 实例级 vMF 分类器

给定输入样本 $$\mathbf{x}_i$$，骨干网络 $$f_\theta$$ 与投影头 $$g_\psi$$ 先提取出特征 $$\mathbf{h}_i$$，随后经 $$\ell_2$$ 归一化映射到单位超球面 $$\mathbb{S}^{d-1}$$，得到单位特征 $$\mathbf{z}_i$$；每个类别 $$c$$ 同样维护一个归一化的自适应原型 $$\mathbf{p}_c \in \mathbb{S}^{d-1}$$。如此一来，样本的候选标签集合 $$S_i$$ 便对应超球面上一组离散的候选方向。

受冯·米塞斯-费舍尔分布（von Mises–Fisher distribution，简称 vMF 分布）启发，HP-PLL 在 $$\mathbf{h}_i$$ 上接出轻量预测头 $$g_\phi$$，为每个样本预测正值的实例级集中度参数 $$\kappa_i = \mathrm{softplus}(g_\phi(\mathbf{h}_i)) > 0$$，并将类别得分定义为 $$\kappa_i \mathbf{z}_i^\top \mathbf{p}_c$$。虽然 $$\mathbf{z}_i$$ 与 $$\kappa_i$$ 同源于 $$\mathbf{h}_i$$，但职责分明：内积 $$\mathbf{z}_i^\top \mathbf{p}_c$$ 度量方向契合度，决定类别排序；正标量 $$\kappa_i$$ 则<span class="hl hl-blue">在不改变排序的前提下控制得分间距</span>——$$\kappa_i$$ 越大，最高得分项的概率质量越集中，后验分布的熵越低，预测也就越锐利。由于真实标签必然位于候选集 $$S_i$$ 内，模型在全类别后验之外进一步将概率质量截断并归一化到 $$S_i$$ 上，构造出候选掩码后验（candidate-masked posterior）：



{% raw %}$$
\hat{p}_{ic} = \frac{\tilde{y}_{ic} \exp(\kappa_i \mathbf{z}_i^\top \mathbf{p}_c)}{\sum_{j \in S_i} \exp(\kappa_i \mathbf{z}_i^\top \mathbf{p}_j)}
$${% endraw %}



其中 $$\tilde{y}_{ic} \in \{0, 1\}$$ 为候选集指示符（$$c \in S_i$$ 时取 $1$，否则取 $0$$）。$$\hat{\mathbf{p}}_i$ 既反映当前对候选标签的偏好，也为后续几何一致性度量提供混合权重。

### 尺寸校准的合成长度

仅靠分类损失反向传播，$$\kappa_i$$ 容易<span class="hl hl-red">退化为不受约束的缩放因子</span>，无法真正响应样本的歧义程度。为此，HP-PLL 引入方向统计中度量方向聚集程度的合成长度（resultant length），以当前候选掩码后验 $$\hat{p}_{ic}$$ 为权重混合候选原型，再取混合向量的模长：



{% raw %}$$
\rho_i = \left\| \sum_{c \in S_i} \hat{p}_{ic} \mathbf{p}_c \right\|_2
$${% endraw %}



从几何性质看，$$\rho_i^2$$ 恰好等于候选原型之间加权成对离散度的补数。当候选方向紧密簇拥在同一主导方向附近时，向量彼此叠加使 $$\rho_i$$ 逼近 $1$，表明歧义较低；若候选方向相互冲突，向量彼此抵消使 $$\rho_i$$ 明显缩小，对应高歧义状态。

不过，原始合成长度 $$\rho_i$$ 天然受候选集尺寸 $$s = \lvert S_i \rvert$$ 的影响。譬如，只有两个候选标签的样本，即便权重完全均匀，其合成长度在统计上也往往高于包含五个候选标签的样本。为剔除这种尺寸偏置，HP-PLL 在预热（warm-up）阶段结束时保存一份类别原型快照 $$\mathbf{p}_c^{\mathrm{warm}}$$，针对每种候选尺寸 $$s$$，计算该尺寸样本在均匀候选权重下的平均合成长度作为基线 $$\rho_0(s)$$，再以 $$\rho_0(\lvert S_i \rvert)$$ 对原始 $$\rho_i$$ 做尺寸校准，得到落在 $$[0, 1]$$ 区间内的校准一致性得分 $$\bar{\rho}_i$$。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">为何必须校准候选集尺寸</strong></div>
  <p class="article-callout__body">候选标签数量越少，方向向量的统计合成长度天然越高。若直接拿原始合成长度监督锐度，模型会误将少候选样本一律视作低歧义；借助预热快照建立均匀基线，才能剥离尺寸偏置。</p>
</aside>

依托合成长度与 vMF 集中度的单调关系，HP-PLL 经由严格单调递增函数 $$g$$ 将 $$\bar{\rho}_i$$ 映射为几何目标集中度 $$\kappa_{i,\mathrm{geo}} = g(\bar{\rho}_i)$$，并在每个小批次 $$\mathcal{B}$$ 上通过显式监督损失 $$\mathcal{L}_{\mathrm{geo}}$$ 约束 $$\kappa_i$$ 向 $$\kappa_{i,\mathrm{geo}}$$ 靠拢。这一目标值属于由原型几何诱导出的启发式监督信号，旨在把候选集的方向一致性稳定传导至后验锐度，无需承担严格统计参数估计的职责。

## 原型自适应机制

经尺寸校准的几何一致性信号 $$\bar{\rho}_i$$ 固然能指导实例级集中度 $$\kappa_i$$ 的学习，但整个几何框架依赖一个隐含前提：超球面上的类别原型方向本身必须足够可靠。类别原型在训练中动态演化，若任由候选标签严重冲突的样本无差别地参与更新，错误方向就会反向拉偏原型，进而扭曲后续的一致性估计。HP-PLL 通过原型加权更新与两阶段调度，将几何一致性闭环反哺给表示学习。

### 加权抑制高冲突样本

常规的原型更新通常只依据候选掩码后验 $$\hat{p}_{ic}$$ 对样本加权，以此体现样本对类别 $$c$$ 的归属支持度。不过，这一权重只能反映样本在当前分类器下的相对偏好，无法甄别其候选集在几何上是否自洽。当某个样本的候选方向彼此分散时，即便分类器勉强给出了某个偏高的后验概率，该特征方向仍可能夹杂大量假阳性噪声。

为在原型演进中压低这类高冲突样本的影响，HP-PLL 引入了几何感知更新因子 $$r_i$$，并结合基础系数 $$a \in (0,1)$$ 构造样本对类别 $$c$$ 的联合更新权重：



{% raw %}$$
r_i = a + (1 - a)\bar{\rho}_i, \qquad w_{ic} = r_i \hat{p}_{ic}
$${% endraw %}



其中 $$\bar{\rho}_i$$ 为校准后的候选方向一致性。引入小常数 $$a$$ 的用意在于保留一条权重底线，防止低一致性样本在训练早期被彻底剔除而丢失潜在的有效语义；随着 $$\bar{\rho}_i$$ 升高，样本的更新权重随之放大，让方向高度一致的样本主导原型精修。

在每个小批次内，系统依据联合权重 $$w_{ic}$$ 聚合各类样本特征得到批次原型估计 $$\tilde{\mathbf{p}}_c$$，再通过指数移动平均（Exponential Moving Average, EMA）平滑更新单位超球面上的类别原型：



{% raw %}$$
\mathbf{p}_c \leftarrow \frac{\mu \mathbf{p}_c + (1 - \mu)\tilde{\mathbf{p}}_c}{\left\|\mu \mathbf{p}_c + (1 - \mu)\tilde{\mathbf{p}}_c\right\|_2}
$${% endraw %}



式中 $$\mu \in [0,1)$$ 为动量系数，分母的 $$\ell_2$$ 归一化保证原型始终落在单位超球面上。这一机制形成了正向闭环：<span class="hl hl-blue">原型方向越干净，候选合成长度对歧义的刻画就越准确</span>；几何监督越可靠，高冲突样本就越难污染原型。

### 两阶段训练调度

几何一致性依赖成型后的原型结构，而训练伊始的原型方向近乎随机。若在冷启动阶段直接启用几何集中度监督，反而会将随机噪声固化进 $$\kappa_i$$。针对这一先后依赖，HP-PLL 将训练拆分为热身（warm-up）与正式几何监督两个阶段，并在推理时剥离所有候选集依赖。


| 运行阶段 | 启用范围 | 原型更新方式 | $$\kappa_i$$ 来源与约束 | 是否依赖候选集 |
| :--- | :--- | :--- | :--- | :--- |
| 热身阶段 | 前 $$T_w$$ 轮（默认 $$T_w = 10$$） | 仅按候选掩码后验 $$\hat{p}_{ic}$$ 做 EMA | 轻量头预测，关闭几何监督 | 是 |
| 正式阶段 | 第 $$T_w + 1$$ 轮至结束 | 按联合权重 $$w_{ic} = r_i \hat{p}_{ic}$$ 做 EMA | 轻量头预测，受 $$\kappa_{i,\mathrm{geo}}$$ 监督（权重 $$\lambda_{\mathrm{geo}} = 0.2$$） | 是 |
| 推理阶段 | 测试与部署 | 固定原型，不再更新 | 轻量头直接由特征 $$\mathbf{h}_i$$ 预测 | 否 |

热身阶段的首要任务是让类别原型迅速确立初步的空间布局。在默认 500 轮训练的前 $$T_w = 10$$ 轮内，分类器只优化偏标记分类损失，原型则依据当前的候选掩码软预测持续做 EMA 更新。热身结束瞬间，系统保存当前原型快照 $$\mathbf{p}_c^{\mathrm{warm}}$$，并据此一次性统计各候选集尺寸的均匀基线 $$\rho_0(s)$$。

<img src="/images/2612.38300v1/fig_02.webp" alt="实例级集中度参数与训练动态分析，呈现热身期结束后几何监督如何引导集中度分布演化并稳定偏标记消歧过程。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*实例级集中度参数与训练动态分析，呈现热身期结束后几何监督如何引导集中度分布演化并稳定偏标记消歧过程。*

进入正式阶段后，总训练目标叠加几何集中度监督损失（平衡系数 $$\lambda_{\mathrm{geo}} = 0.2$$），几何感知原型加权同步激活。与此同时，每个训练样本维护的软目标分布 $$\mathbf{q}_i$$ 也在候选集范围内由当前候选掩码后验 $$\hat{\mathbf{p}}_i$$ 渐进细化，使分类边界与原型方向协同收敛。在 CIFAR-10（$$q=0.1$$）与 CIFAR-100（$$q=0.01$$）的敏感性测试中，随着 $$T_w$$ 从 0 增至 10，准确率稳步提升；继续延至 15 或 20 轮则基本持平，说明短暂热身已足以稳住原型几何。

落到推理阶段，测试样本不再附带候选标签集，整个几何一致性计算与原型更新分支全部退出。经过训练的轻量预测头直接从骨干特征 $$\mathbf{h}_i$$ 输出 $$\kappa_i$$，驱动全类别后验保留与样本难度相匹配的锐度，并取最大概率类别作为最终预测。正因几何模块只停留在训练期，HP-PLL 在 ResNet18 架构、批大小 256 的测试条件下，单批推理耗时仅为 26.797 ms，与常规同架构模型保持在同一量级，实现了<span class="hl hl-green">训练期几何正则与推理期轻量部署的兼顾</span>。

## 偏标记选型边界

从实证表现看，将候选标签几何直接耦合到后验锐度，在异质歧义场景下带来了稳定的收益。在统一 ResNet18 骨干与三组随机种子的 15 个合成偏标记设定中（涵盖 MNIST、Fashion-MNIST、Kuzushiji-MNIST、CIFAR-10 与 CIFAR-100 的多档翻转概率 $$q$$），HP-PLL 在 14 项上取得最高平均准确率；唯一的例外是 $$q=0.5$$ 的 CIFAR-10，其 93.37% 的表现仅比 PiCO（93.58%）低 0.21 个百分点。在五折交叉验证的 5 个真实特征基准上，HP-PLL 在 Lost（79.75%）、MSRCv2（61.36%）和 BirdSong（76.70%）三项领先，而在 Soccer Player（56.51%）和 Yahoo! News（65.55%）上落后于 ED-PLL 与 PLOD。计算开销方面，由于几何监督与原型加权仅在训练期生效，ResNet18（批大小 256、RTX 4090）下参数量为 11.174M，单步训练耗时 76.610 ms（与 ED-PLL 的 75.626 ms 相近，快于 PiCO 与 PLOD），推理耗时 26.797 ms，几乎不增加线上延迟。

<img src="/images/2612.38300v1/fig_03.webp" alt="三维（上）与二维（下）嵌入空间中学到的特征表示分布，各坐标轴对应嵌入维度，直观反映超球面几何约束下的类间分离形态。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*三维（上）与二维（下）嵌入空间中学到的特征表示分布，各坐标轴对应嵌入维度，直观反映超球面几何约束下的类间分离形态。*

不过，这套机制也有清晰的前提与代价。其一，尺寸基线 $$\rho_0(s)$$ 依赖预热期结束时的一次性原型快照 $$\mathbf{p}_c^{\mathrm{warm}}$$。虽然在图像基准上将预热轮数 $$T_w$$ 设在 10 至 15 之间即可保持稳定，但如果任务本身特征区分度较弱、早期类别原型尚未形成合理排布，一次性基线估计就会引入偏差，这也在一定程度上解释了它在部分真实低维特征集上优势收窄的原因。其二，模型引入了预热轮数 $$T_w$$、几何损失权重 $$\lambda_{\mathrm{geo}}$$（默认 0.2）、基础更新系数 $$a$$ 以及动量 $$\mu$$ 等额外超参，跨模态迁移时仍需适度调优。其三，目标集中度 $$\kappa_{i,\mathrm{geo}}$$ 本质上是基于方向一致性的几何启发式信号，而非严格的 vMF 总体参数统计估计；它刻画的是候选方向在表示空间的聚合程度，<span class="hl hl-red">高锐度并不自动等价于概率校准正确</span>。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">一次性基线与校准边界</strong></div>
  <p class="article-callout__body">几何监督高度依赖预热结束时的原型排布，面对低区分度传统特征时一次性基线易带入系统偏差。此外，方向一致性驱动的高锐度不等价于概率校准，高风险场景仍需外接共形预测等覆盖保障。</p>
</aside>

在工程选型时，HP-PLL 与其他主流偏标记路线各有侧重，且存在直接的互补空间：


| 方法路线 | 代表方法 | 核心机制 | 不确定性与锐度刻画 | 适用场景与定位 |
| :--- | :--- | :--- | :--- | :--- |
| 标签细化与对比原型 | PRODEN、PiCO | 迭代更新候选软标签或对比对齐特征原型 | 缺乏显式实例级锐度调节 | 歧义度适中、追求实现简洁的通用基线 |
| 超球面集中度监督 | HP-PLL | 候选原型合成长度映射为实例级集中度 $$\kappa_i$$ | 训练期显式约束后验锐度，推理零额外候选依赖 | 样本歧义差异大、需端到端防过自信的深度视觉任务 |
| 证据不确定性建模 | ED-PLL | 基于证据理论输出类别证据与可信度 | 显式量化消歧证据不足带来的认知不确定性 | 特征噪声高、需直接输出不确定性分数的场景 |
| 共形预测框架 | CP-PLL | 作为模型无关包装层构建覆盖保证预测集 | 在标准共形假设下提供统计覆盖率保证 | 医疗或风控等需集合预测与覆盖保证的下游决策 |

实际落地时，这些路线无需非此即彼。若业务关注端到端分类精度与训练期抗噪稳定性，且具备较强的深度表示骨干，HP-PLL 能在<span class="hl hl-green">几乎不增加推理负担的前提下改善高歧义样本的消歧质量</span>；若输入为表征能力有限的传统特征向量，且类别边界模糊，基于约束聚类的 PLOD 或显式建模证据可信度的 ED-PLL 往往更稳妥。至于需要严格统计覆盖率保证的高风险应用，则完全可以将 HP-PLL 作为底层分类器，在其输出之上叠加 CP-PLL，将几何感知的点预测与共形预测集结合起来使用。
