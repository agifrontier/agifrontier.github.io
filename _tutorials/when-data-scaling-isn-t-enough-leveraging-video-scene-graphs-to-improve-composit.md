---
layout: default
title: "SGCR-Vid：用极少量视频场景图激活视频语言模型组合推理"
seo_title: "SGCR-Vid：用极少量视频场景图激活视频语言模型组合推理"
description: "SGCR-Vid 仅利用不足预训练数据 0.5% 的视频场景图，通过文本与视觉双分支显式注入结构化关系，为突破数据规模瓶颈提供了轻量路径。沿袭图像预训练的成功经验，扩充网络视频—文本对规模，一直是提升判别式视频基础模型（Video Foundation Models, ViFMs）泛化能力的标准路径。"
arxiv_id: "2612.14188"
paper_published: "2026-12-09"
published_at: "2026-12-17T13:15:09.042604+08:00"
topics:
  - "推理"
  - "多模态&视觉"
tags:
  - "Compositional Reasoning"
  - "Data-Efficient Learning"
  - "Negative Sampling"
  - "SGCR-Vid"
  - "Structured Relational Information"
  - "VELOCITI"
related_tutorials:
  - "visualpatchworld-code-world-models-as-latent-structured-representations-for-plan"
  - "scaling-properties-of-text-conditioning-in-visual-generation"
  - "crayotter-learning-long-horizon-video-editing-agents-via-group-relative-preferen"
  - "large-language-monkeys-scaling-inference-compute-with-repeated-sampling"
---

<p class="paper-original-title" lang="en">When Data Scaling isn&#x27;t Enough: Leveraging Video Scene Graphs to Improve Compositional Reasoning in Video-Language Models</p>

将视频文本对扩展至数亿规模虽能稳步提升检索等通用任务表现，却难以同步改善视频基础模型的组合推理能力。SGCR-Vid 仅利用不足预训练数据 0.5% 的视频场景图，通过文本与视觉双分支显式注入结构化关系，为突破数据规模瓶颈提供了轻量路径。

> ArXiv 原文：https://arxiv.org/abs/2612.14188v1

## 数据扩展的盲区

沿袭图像预训练的成功经验，扩充网络视频—文本对规模，一直是提升判别式视频基础模型（Video Foundation Models, ViFMs）泛化能力的标准路径。围绕对比学习范式构建的模型，其预训练数据量在几年间完成了数个量级的跃升：从 InternVideo 的 13M、UMT 的 26M，扩张至 ViCLIP 的 200M，再到 InternVideo2 突破 400M 大关。在通用视频—文本检索与动作识别等下游任务上，这套规模法则确实屡试不爽。

不过，一旦评测视角转向组合推理（Compositional Reasoning），数据红利便迅速失灵。组合推理要求模型超越孤立的物体或动作识别，去理解开放世界视频中的结构化概念——譬如对象间的空间与交互关系，以及动作演进的先后时序（如分辨“放下毛巾”与“拿起健身器材”谁先发生）。在针对这一能力的 VELOCITI 与 VideoCon 基准上，现有主流模型的表现常常接近随机猜测。对比同一模型家族在不同数据规模下的走势，这种分化尤为清晰：


| 模型家族 | 预训练数据规模 | 通用检索（MSRVTT / MSVD） | 组合推理（VELOCITI） | 组合推理（VideoCon） |
| :--- | :--- | :--- | :--- | :--- |
| ViCLIP | 10M → 200M | 持续提升 | 随规模扩大而下降 | 随规模扩大而下降 |
| InternVideo2 | 26M → 超 400M | 持续提升 | 随规模扩大有所提升 | 随规模扩大而下降 |

除了 InternVideo2 在 VELOCITI 上仍获得部分收益外，其余组合均呈现出与通用检索背道而驰的退化趋势，<mark class="hl hl-mark">单纯堆砌数据规模很难稳定换来结构化推理能力</mark>。

<img src="/images/2612.14188v1/fig_01.webp" alt="视频基础模型组合推理示例，以及 ViCLIP 与 InternVideo2 在不同预训练数据规模下的组合推理性能对比。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*视频基础模型组合推理示例，以及 ViCLIP 与 InternVideo2 在不同预训练数据规模下的组合推理性能对比。*

究其根源，数据扩张虽帮模型习得了更丰富的物体与动作词表，足以支撑粗粒度匹配；但海量网络视频—文本对中充斥着大量重复、低复杂度的浅层关联。在常规对比学习目标下，<span class="hl hl-red">模型极易过拟合到高频出现的简单共现模式</span>，却缺乏动力去辨析跨对象关系与事件时序。要走出这片盲区，与其继续在低信息密度的网络语料中扩容，不如借助规模极小、却显式刻画了对象关系与时序演进的视频场景图（Video Scene Graph, VidSG）来注入细粒度监督。

## 锚定场景图语义

要让视频基础模型跳出浅层模式匹配，需要显式的结构化监督信号，视频场景图（Video Scene Graph, VidSG）恰好提供了这种高密度语义。一段视频 $$V$$ 通常包含多个片段级场景图 $$\{G_g\}_{g=1}^{N_G}$$，每个 $$G_g$$ 锚定在连续帧区间 $$[I^{k_g}, I^{e_g}]$$ 上，由若干〈主语，谓词，宾语〉三元组构成。其中，主语和宾语附带实体类别标签与贯穿该区间的边界框轨迹（Bounding-box Trajectory），谓词则标明二者在此期间的交互或空间关系。同一视频内的多个场景图在时间轴上形态各异，可能部分重叠、完全嵌套，也可能彼此独立。不过，直接将原始 VidSG 送入模型训练并不奏效，在进入双分支建模前，还需先通过两项策略锚定其时空与外观语义。

<img src="/images/2612.14188v1/fig_02.webp" alt="SGCR-Vid 整体框架：基于视频场景图完成帧采样与属性补全后，通过文本与视觉双分支协同激活视频基础模型的组合推理能力。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*SGCR-Vid 整体框架：基于视频场景图完成帧采样与属性补全后，通过文本与视觉双分支协同激活视频基础模型的组合推理能力。*

### 场景图驱动的帧采样

受限于计算开销，视频编码器只能从视频中抽取固定数量 $$T'$$ 帧作为输入。若沿用常规做法在单个场景图区间内随机抽帧，既容易采到关系稀疏的冗余画面，又会<span class="hl hl-red">割裂不同场景图之间的先后顺序</span>。

SGCR-Vid 转而利用场景图自带的起始帧索引 $$k_g$$ 来指导采样：系统先从视频中随机挑选两个互不重叠的场景图 $$G_F$$ 与 $$G_B$$（满足 $$k_F < k_B$$），确保二者存在明确的时序间隔；同时要求存在第三个场景图 $$G_O$$，其帧区间同时覆盖 $$G_F$$ 与 $$G_B$$。确定这组关联后，采样器从三者的重叠帧中，在 $$G_F$$ 对应区间内均匀抽取前半段 $$[\hat{I}^1, \dots, \hat{I}^{T'/2}]$$，再在 $$G_B$$ 对应区间内均匀抽取后半段 $$[\hat{I}^{T'/2+1}, \dots, \hat{I}^{T'}]$$。


| 场景图角色 | 时序与区间约束 | 采样分配与下游作用 |
| :--- | :--- | :--- |
| $$G_F$$（前置图） | 与 $$G_B$$ 无重叠，且 $$k_F < k_B$$ | 贡献前半段均匀采样帧，表征先发事件 |
| $$G_B$$（后置图） | 晚于 $$G_F$$ 发生，存在时间间隔 | 贡献后半段均匀采样帧，与 $$G_F$$ 构成时序对比 |
| $$G_O$$（跨度图） | 帧区间同时横跨 $$G_F$$ 与 $$G_B$$ | 锁定重叠采样范围，为文本分支提供完整图内关系 |

经过这番约束，送入后续文本与视觉双分支的 $$T'$$ 帧画面<span class="hl hl-green">既保留了密集的实体交互，也在帧序上锁定了清晰的时序演进</span>。

### 目标属性的显式补全

静态图像场景图（如 Visual Genome）普遍提供物体属性标注，但视频逐帧标注属性的人工成本极高，导致现有 VidSG 数据集大多缺失这一维度。而在真实视频中，运动模糊与局部遮挡屡见不鲜，仅靠宽泛的实体类别名称，模型很难将视觉目标与文本描述精准对齐，颜色、形态等外观属性往往是消歧的关键依据。

为此，SGCR-Vid 利用每个采样帧 $$\hat{I}^t$$ 自带的真实边界框（Ground-Truth Bounding Box）标注，构建了一条轻量的属性补全管线：先由区域描述生成器（Region-to-Caption Generator）为各个真实边界框生成局部文字描述，再调用 SpaCy 自然语言处理工具包从中解析出目标属性。经由帧采样与属性补全两步前置锚定，原本偏重骨架的 VidSG 补齐了时空顺序与外观细节，为后续细粒度的对比学习打下基础。

## 文本场景图分支

完成帧采样与属性补全后，视频片段已对应到结构清晰的 $$G_O$$、$$G_F$$ 与 $$G_B$$。不过，对比学习框架下的视频基础模型（ViFM）面向图文对齐，无法直接消化图结构。文本场景图分支（Text-based Scene Graph branch，TSG）将场景图展平为“主语—谓词—宾语”的自然语言序列，譬如将 $$G_O$$ 转为“adult sitting on floor. adult holding thin stick”（记作 $$G_O^{\text{Text}}$$），再围绕图内关系与跨图时序构造困难负样本，迫使模型超越词袋匹配去分辨细粒度结构。

### 图内关系的细粒度扰动

为了刻画对象间的属性与交互，TSG 分支以跨越采样区间的 $$G_O^{\text{Text}}$$ 为正例，从属性、谓词与主被动关系三个维度生成负样本。前两类分别替换目标属性（如 `thin`）与关系谓词（如 `sitting on`、`holding`）。如果直接从词表中随机抽词，容易引入伪负例——譬如将 `thin` 随机换成 `long`，画面中的木棍可能本就又细又长，强行标为负例反而会误导模型。为此，该分支<span class="hl hl-blue">借助大语言模型（LLM）为各属性与谓词预定义语义对立的反义词</span>（如 `thin` 对应 `thick`），确保负例在视觉语境下必然为假。第三类则互换主语与宾语（如对调 `adult` 与 `floor`），让模型区分动作的施事者与受事者。基于 $$G_O^{\text{Text}}$$ 与这三类负样本的对比学习，即可得到图内关系损失 $$\mathcal{L}_{\text{TSG}}^{\text{R}}$$。

### 跨图时序的反转构造

单张场景图只能表达同一时段的交互，难以捕捉事件演进。针对时间顺序，TSG 分支利用无重叠且先后分明的 $$G_F^{\text{Text}}$$ 与 $$G_B^{\text{Text}}$$，通过 7 种预定义时序模板构造样本对：正例顺应真实流向，用 `before`、`after` 等指示词拼接二者（如“After $$G_F^{\text{Text}}$$, $$G_B^{\text{Text}}$$”）；负例保留完全相同的词汇，仅反转先后位置（如“After $$G_B^{\text{Text}}$$, $$G_F^{\text{Text}}$$”）。由于<span class="hl hl-blue">正负文本的词袋分布几乎一致，模型唯有捕捉帧间时间演进</span>，才能最小化对应的时序损失 $$\mathcal{L}_{\text{TSG}}^{\text{T}}$$。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">打破词袋捷径的关键</strong></div>
  <p class="article-callout__body">常规对比学习易靠物体共现蒙混过关。TSG 分支通过反义词替换消除伪负例，并保持时序正负例词袋完全一致，迫使模型真正学习跨对象关系与事件先后。</p>
</aside>


| 负样本维度 | 作用对象 | 构造方式 | 核心设计要点 | 对应损失 |
| :--- | :--- | :--- | :--- | :--- |
| 属性扰动 | $$G_O^{\text{Text}}$$ | 替换属性（如 `thin` 改为 `thick`） | LLM 预定义反义词，规避伪负例 | $$\mathcal{L}_{\text{TSG}}^{\text{R}}$$ |
| 谓词扰动 | $$G_O^{\text{Text}}$$ | 替换谓词（如 `holding`） | LLM 预定义对立谓词，保证有效性 | $$\mathcal{L}_{\text{TSG}}^{\text{R}}$$ |
| 主宾语互换 | $$G_O^{\text{Text}}$$ | 对调主语与宾语 | 区分动作的施事与受事角色 | $$\mathcal{L}_{\text{TSG}}^{\text{R}}$$ |
| 时序反转 | $$G_F^{\text{Text}}, G_B^{\text{Text}}$$ | 7 种模板拼接后反转先后顺序 | 词袋一致，单独施压时序建模 | $$\mathcal{L}_{\text{TSG}}^{\text{T}}$$ |

将图内关系与跨图时序两项对比损失相加，便构成 TSG 分支的总优化目标，联合约束模型在关系结构与时间顺序上的图文对齐能力：



{% raw %}$$
\mathcal{L}_{\text{TSG}} = \mathcal{L}_{\text{TSG}}^{\text{R}} + \mathcal{L}_{\text{TSG}}^{\text{T}}
$${% endraw %}



其中 $$\mathcal{L}_{\text{TSG}}^{\text{R}}$$ 负责细粒度关系判别，$$\mathcal{L}_{\text{TSG}}^{\text{T}}$$ 负责跨片段先后顺序辨识。

## 视觉场景图编码

仅在文本侧强化负样本对比，视频编码器面对的依然是一堆扁平的图像块令牌（Patch Tokens），物体间的空间与动作关联只能依赖海量数据隐式习得。视觉场景图（Visual-based Scene Graph，VSG）分支的做法，是在视觉主干中显式辟出一条轻量通路，直接承载场景图的结构语义。具体而言，针对每个采样帧 $$t$$，系统会在原有的 $$M$$ 个图像块令牌 $$P^t$$ 之前，拼接少量可学习的场景图令牌（Scene Graph Tokens）$$Z_{SG}^t \in \mathbb{R}^{S' \times d_p}$$。每帧新增的令牌数量 $$S'$$ 极少，与图像块数量之比仅为 $$S'/M = 0.061$$，<span class="hl hl-green">几乎不增加主干网络的计算负担</span>。

不过，视频画面随时间不断演变，若直接将初始化的场景图令牌与图像块一同送入深层网络，它们很难稳定锚定动态目标。为此，在进入视频主干编码器前，这些场景图令牌会先经历三个轻量级的时空交互阶段，且每个阶段仅更新 $$Z_{SG}^t$$ 本身，冻结庞大的图像块特征：


| 交互阶段 | 运算机制 | 交互范围 | 核心作用 |
| :--- | :--- | :--- | :--- |
| 帧内视觉锚定 | 跨注意力（Cross-Attention） | 当前帧 $$Z_{SG}^t$$ 与 $$P^t$$ | 将场景图令牌对齐到当前画面的局部视觉内容 |
| 帧内结构整合 | 自注意力（Self-Attention） | 当前帧 $$Z_{SG}^t$$ 内部 | 汇总同帧内的主体、客体与交互关系结构 |
| 跨帧时序演化 | 因果自注意力（Causal Self-Attention） | 当前帧与先前帧的 $$Z_{SG}$$ | 沿时间轴单向聚合，捕捉对象关系的动态演变 |

经过上述三阶段上下文建模后，场景图令牌与图像块令牌以及全局令牌 $$z_{[\text{CLS}]}$$ 拼接，按 $$[z_{[\text{CLS}]}, Z_{SG}^1, P^1, \dots, Z_{SG}^{T'}, P^{T'}]$$ 的序列送入视频主干编码器，得到第 $$t$$ 帧的输出特征 $$\bar{Z}_{SG}^t$$。

训练阶段的目标是让这些输出特征准确还原每帧内的结构化三元组：前半段采样帧负责编码 $$G_F$$ 与 $$G_O$$，后半段则对应 $$G_B$$ 与 $$G_O$$。为了避免受限于预设的封闭类别集合，VSG 分支舍弃了传统的固定维度分类头，<span class="hl hl-blue">转而实现开放词表（Open-Vocabulary）对齐</span>——直接调用视频基础模型自身的文本编码器，提取当前训练批次内所有实体与谓词类别的文本嵌入，再与 $$\bar{Z}_{SG}^t$$ 计算相似度来获得类别概率。与此同时，空间位置信息通过两个可学习线性投影矩阵 $$W_s^b, W_o^b \in \mathbb{R}^{d_p \times 4}$$ 直接从 $$\bar{Z}_{SG}^t$$ 回归出主语与宾语的边界框坐标。最后，借助匈牙利匹配算法（Hungarian Matching）将预测结果与真实三元组一一配对，计算视觉场景图损失 $$\mathcal{L}_{\text{VSG}}$$。

到了推理阶段，测试视频不再附带任何真实场景图标注，视频帧按常规方式均匀采样。此时，已训练完成的场景图令牌会自动通过前述三阶段交互从原始画面中抽取结构语义，并在主干编码器内部将信息持续注入 $$z_{[\text{CLS}]}$$。针对编码器各层注意力的追踪分析表明，这些场景图令牌在较浅网络层（第 2 至 12 层）向 $$z_{[\text{CLS}]}$$ 贡献了显著的注意力权重，且在组合推理预测正确的样本中尤为突出，印证了显式视觉结构编码对视频全局表征的实质性增益。

<img src="/images/2612.14188v1/fig_04.webp" alt="VELOCITI 数据集上预测正确与错误样例的各层注意力分布对比，反映场景图令牌与图像块令牌在编码器浅层至深层的交互差异。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*VELOCITI 数据集上预测正确与错误样例的各层注意力分布对比，反映场景图令牌与图像块令牌在编码器浅层至深层的交互差异。*

## 极小数据的适用边界

将文本与视觉双分支接入预训练主干后，SGCR-Vid 在 $$\text{ViCLIP}_{10\text{M}}$$（预训练于 10M InternVid）和 $$\text{InternVideo2}_{26\text{M}}$$（预训练于 26M InternVid 与 WebVid）上展现出极高的数据效率。微调阶段采用 LoRA 更新参数，总计仅使用 41K 条样本——包括 9K 条来自 VidVRD 与 VidOR 的视频场景图数据，以及 32K 条用于维持原有表征的 InternVid 图文对，整体不足预训练数据量的 0.5%。在这一极小预算下，两个主干在 VELOCITI 与 VideoCon 基准上均取得显著且一致的准确率提升；而在 MSRVTT、MSVD、DiDeMo 检索与 Kinetics-400 动作识别等通用任务上，<span class="hl hl-green">平均指标相比原主干仅下降不到 1%，守住了模型的零样本泛化能力</span>。此外，在 41K 样本的配比分析中，InternVid 子集在 32K 的 80% 之后便出现收益递减，但 VidSG 数据增至 9K 时性能仍在稳步攀升，尚未触及饱和点。


| 对比维度 | 纯规模扩展路径 | SGCR-Vid 结构化微调路径 |
| :--- | :--- | :--- |
| 数据规模 | 千万至数亿级网络图文对（10M–400M+） | 41K 样本（9K VidSG + 32K InternVid，不足 0.5%） |
| 标注与管线依赖 | 弱监督网络字幕，前处理简单 | 依赖边界框轨迹、时序三元组及区域描述/SpaCy/LLM 管线 |
| 组合推理表现 | 随规模扩大缺乏一致提升，部分场景退化 | 在 VELOCITI 与 VideoCon 上取得显著一致提升 |
| 通用下游任务 | 检索与动作识别指标持续增长 | 较原主干平均下降不足 1%，保持较强竞争力 |

不过，以极小样本撬动组合推理的背后，也存在清晰的适用边界与工程代价。首先，该方法面向基于对比学习的判别式视频基础模型，聚焦双塔嵌入空间中的细粒度对齐，并不直接覆盖面向开放文本生成的生成式多模态大语言模型（Multimodal Large Language Models, MLLMs）。其次，尽管推理阶段只需输入原始视频并沿用标准均匀帧采样，无需场景图标注即可直接推导出结构关系表征，但训练阶段高度依赖高质量边界框轨迹、片段级时序三元组标注，以及区域描述、属性抽取和反义词预置等多段辅助管线。说到底，这一路径是<mark class="hl hl-mark">以极高的标注信息密度换取数据规模的大幅缩减</mark>；鉴于 9K 场景图数据仍未饱和，借助自动化管线低成本构建高质量视频场景图，将成为打破人工标注瓶颈的关键方向。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">范式边界与工程代价</strong></div>
  <p class="article-callout__body">该方案仅适用于对比学习双塔主干，无法直接迁移至生成式多模态大模型；虽实现了推理期零标注开销，但训练期仍强依赖高密度轨迹与三元组标注管线。</p>
</aside>
