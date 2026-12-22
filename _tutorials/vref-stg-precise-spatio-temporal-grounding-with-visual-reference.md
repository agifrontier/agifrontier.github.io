---
layout: default
title: "VRef-STG：以跨源视觉参考精准定位视频时空事件"
seo_title: "VRef-STG：以跨源视觉参考精准定位视频时空事件"
description: "VRef-STG 将实体指代交由像素独立的外部参考图、将事件意图留给自然语言，借助冷启动微调与强化学习让 9B 模型在时空定位基准上超越主流闭源大模型。"
arxiv_id: "2612.20330"
paper_published: "2026-12-13"
published_at: "2026-12-22T13:15:08.759485+08:00"
topics:
  - "多模态&视觉"
tags:
  - "多模态&视觉"
  - "AI论文解读"
related_tutorials:
  - "mirror-learning"
  - "procedural-vfx-generation-with-ai-agents"
  - "qwen-cua-native-computer-use-for-almost-everything"
  - "actfovea-runtime-safeguarding-for-vla-policies-via-spatiotemporal-visual-action-"
---

<p class="paper-original-title" lang="en">VRef-STG: Precise Spatio-Temporal Grounding with Visual Reference</p>

当视频中出现外貌相近的多个目标时，纯文本描述往往难以区分具体身份，导致事件定位偏移。VRef-STG 将实体指代交由像素独立的外部参考图、将事件意图留给自然语言，借助冷启动微调与强化学习让 9B 模型在时空定位基准上超越主流闭源大模型。

> ArXiv 原文：https://arxiv.org/abs/2612.20330v2

## 纯文本定位的盲区

视频时空定位（Video Spatio-Temporal Grounding, Video-STG）要求模型在未裁剪的视频中，同时圈定目标事件的时间起止与空间位置。长期以来，这一领域习惯用一段纯文本同时交代“目标是谁”和“发生了什么”。在人物单一的画面里，这种做法足够顺手；可一旦镜头中出现外观接近的多个个体，语言表达的颗粒度瓶颈就会立刻暴露。譬如查询“一位留着棕色波浪长发的年轻女性拿起咖啡”，若视频中恰有两位符合该描述的女性在不同时段端起杯子，仅靠文字很难精确区分二者的细微长相，模型极易锁定错误的人物与时间区间。在日常沟通中，人类往往把身份与意图拆开处理：递出一张照片指明目标个体，再用语言说明想找的动作。

沿着这一直觉，既有研究曾尝试在视频定位中引入视觉参考，但大多停留在局部环节，未能真正打通跨源时空定位的闭环。具体来看，现有方案存在三类典型局限：其一，VGD-Agg 与 Video-Locator 等方法虽结合了图像与文本来消除实例歧义，却只输出时间区间，缺少空间边界框预测；其二，VQLoC 与 RELOCATE 等纯视觉查询方案能根据参考图定位物体最后一次出现的位置，却缺乏文本事件约束，无法筛选特定动作；其三，不少既有协议直接从原视频或目标事件中截取参考图，保留了参考图与视频帧之间的直接像素对应关系。这种同源截取方式会让定位<span class="hl hl-red">退化为近乎像素级的匹配捷径</span>，无法检验模型在外观、视角、姿态与环境变化下的跨源身份关联（Cross-source Identity Association）能力。


| 技术路线 | 代表方法 | 参考图来源 | 事件文本约束 | 时空联合输出 |
| :--- | :--- | :--- | :--- | :--- |
| 纯文本 Video-STG | LLaVA-ST、STVG-o1 | 无 | 支持 | 支持（易受身份歧义干扰） |
| 图文时间定位 | VGD-Agg、Video-Locator | 外部或同源图像 | 支持 | 仅时间定位，无空间框 |
| 纯视觉查询定位 | VQLoC、RELOCATE | 原视频同源截取 | 不支持 | 仅物体定位，无事件约束 |
| 视觉参考时空定位 | VRef-STG | 像素独立的跨源图像 | 支持 | 联合输出时间区间与空间框 |

此外，虽然 Qwen、Gemini 等通用视觉语言模型（VLM）在接口上支持同时输入参考图与文本，但缺乏针对跨源身份绑定的专项训练，实际定位表现依然受限。视觉参考时空定位（Visual Reference-based Spatio-Temporal Grounding, VRef-STG）正是为了补齐这块拼图：<span class="hl hl-blue">以像素独立的外部参考图锚定目标身份</span>，以文本查询限定具体事件，迫使模型在复杂干扰中完成真正的跨源时空定位。

## 构建像素独立基准

要让模型真正学会跨源识别目标并定位事件，必须先界定清晰的输出形式，再从数据源头切断“看图找原帧”的捷径。

### 端点锚定机制

面对一段时长为 $$D$$ 的未剪辑视频 $$V$$、一张外部参考图 $$R$$ 和一条文本事件查询 $$q$$，VRef-STG 要求模型先判断参考实体是否参与了目标事件，再给出其时空位置。对于满足身份与事件双重条件的正样本，系统用起止时间区间与首尾边界框共同刻画目标事件：



{% raw %}$$
G = (\tau, S), \quad \tau = [t_s, t_e], \quad S = (b_s, b_e)
$${% endraw %}



其中 $$0 \le t_s \le t_e \le D$$ 表示事件的时间区间，$$b_s$$ 与 $$b_e$$ 分别为目标在起始帧 $$t_s$$ 和结束帧 $$t_e$$ 的空间边界框（Bounding Box）。如果视频中不存在同时匹配身份与查询的事件，模型则输出无匹配标记 $$\varnothing$$。

传统视频时空定位往往要求逐帧预测完整轨迹，不过在真实场景里，目标在事件中途极易被遮挡（譬如穿过门廊），强行标注或回归全程轨迹会引入大量插值噪声。将空间定位锚定在 $$(t_s, t_e)$$ 两个边界帧上，既能准确刻画事件的起始与完成，又<span class="hl hl-green">避开了中途遮挡带来的误差干扰</span>。同时，引入显式的无匹配拒答机制，迫使模型在跨源比对失败时如实返回 $$\varnothing$$，避免在目标缺席的视频里硬凑出虚假坐标。

### 剥离像素捷径

如果直接从目标视频中截取一帧作为参考图，画面光照、背景与原视频高度一致，模型只需做像素级模板比对就能蒙混过关。为此，训练语料 VRef-STG-55K 汇总了六个公开的定位与跟踪数据集，通过九步构造管线整理出 54,844 条样本（覆盖 29,880 段独立视频）。该管线先剥离文本查询中的显式身份描述，迫使模型依赖视觉参考识别目标，再提取事件端点框，并重新合成像素独立（Pixel-disjoint）的参考图。为防止合成图像偏离原目标身份或残留原视频像素，管线串联了视觉语言模型（VLM）校验与感知哈希（Perceptual Hashing）过滤，确保参考图在保持身份一致的前提下<span class="hl hl-blue">彻底剥离原帧像素对应关系</span>。

评估基准 VRef-STG-Bench 则采用人工精选策略，包含 325 条高难度正样本与 325 条成对负样本。每条负样本保留相同的参考图与文本查询，但替换为不含该实体的干扰视频，专门检验模型在相似场景与着装干扰下的误匹配拒答能力。

<img src="/images/2612.20330v2/fig_05.webp" alt="VRef-STG-55K 九步数据构造与 VRef-STG-Bench 构建流程，将多源视频标注转化为跨源视觉参考样本，阻断像素捷径。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*VRef-STG-55K 九步数据构造与 VRef-STG-Bench 构建流程，将多源视频标注转化为跨源视觉参考样本，阻断像素捷径。*


| 对比维度 | VRef-STG-55K（训练集） | VRef-STG-Bench（评估基准） |
| :--- | :--- | :--- |
| 样本规模与正负比 | 54,844 条（45,703 正 / 9,141 负，5:1） | 650 条（325 正 / 325 负，1:1 配对） |
| 视频来源 | 6 个公开定位与跟踪数据集 | 93 段网络视频 + 232 段 CG-Bench 视频 |
| 参考图构造 | 合成像素独立图，经 VLM 校验与感知哈希过滤 | 经校验的外部参考图或生成图 |
| 负样本设计 | 按比例混入无匹配样本，建立拒答能力 | 保留原图与查询，替换无目标干扰视频 |

## 时间门控强化微调

在不改动视觉语言模型底座架构的前提下，要让模型同时掌握跨源身份关联、端点定位与无匹配拒答，直接上强化学习往往难以收敛——<span class="hl hl-red">未经校准的底座模型很难稳定输出合法坐标格式</span>，多数采样轨迹只能拿到零分。为此，VRef-STG-9B（基于 Qwen3.5-9B，同套配方亦用于基于 Qwen3-VL-8B 的 VRef-STG-8B）采用“监督冷启动 + 可验证奖励强化学习（Reinforcement Learning with Verifiable Rewards, RLVR）”的两阶段后训练策略。

### 难度分层冷启动

第一阶段先在全量 VRef-STG-55K 上执行 1 轮监督微调（Supervised Fine-Tuning, SFT），通过自回归负对数似然建立基础定位能力与规范输出格式。进入强化学习阶段后，长视频多轨迹采样的计算开销极高，在 55K 全量数据上直接做群组相对策略优化（Group Relative Policy Optimization, GRPO）并不划算。

因此，两阶段之间加入了一步离线难度筛选：不更新参数，直接用 SFT 检查点对训练样本离线推理打分，再按难易分层抽样，组合成兼顾难度覆盖与长视频样本的 12K 子集。与 TimeLens 使用底座模型打分不同，底座模型本身定位能力薄弱，在多数样本上都会给出近零分，反而抹平了难易差异；SFT 检查点则能拉开区分度，让分层采样落到实处。两阶段核心配置对照如下：


| 阶段 | 数据规模 | 优化与采样配置 | 学习率 |
| :--- | :--- | :--- | :--- |
| SFT | 55K 全量（1 轮） | 自回归负对数似然 | $$10^{-5}$$（余弦衰减） |
| RLVR | 12K（难度分层 + 长视频） | GRPO，每例 8 条，温度与 top-$$p$$ 为 1.0 | $$10^{-6}$$ |

### 设计时空耦合奖励

由于 VRef-STG 的端点框绑定在预测起止时间上，若将时间与空间得分独立相加，模型即便猜错时段，也可能凭借目标体量较大或位置巧合蹭到空间高分。为杜绝这类巧合刷分，强化学习阶段引入时间门控联合定位奖励，<mark class="hl hl-mark">用时间重叠度作为空间得分的阀门</mark>。对正样本的有效预测，奖励定义为：



{% raw %}$$
r_{\text{joint}} = \lambda T + (1 - \lambda) T \cdot B
$${% endraw %}



其中，$$T$$ 为预测区间与真值的时间交并比（temporal Intersection over Union, tIoU），$$B = (B_s + B_e) / 2$$ 为起止两帧端点框 IoU 的均值，$$\lambda \in (0, 1)$$ 用于平衡时间精度与联合时空精度，训练中取 $$\lambda = 0.7$$。一旦时间完全错位（$$T = 0$$），无论空间框多准，奖励都会归零；只要时间产生重叠（$$T > 0$$），更准的端点框即可推高总回报，而 $$\lambda T$$ 项也能在空间框尚不精确时保留有效的时间学习信号。正样本中的漏检或格式错误一律记 0 分。

<img src="/images/2612.20330v2/fig_02.webp" alt="时间门控联合定位奖励结构：正样本以时间交并比 T 作为端点框精度的权重阀门，促使模型先对齐时段再优化空间定位。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*时间门控联合定位奖励结构：正样本以时间交并比 T 作为端点框精度的权重阀门，促使模型先对齐时段再优化空间定位。*

针对参考实体缺席的负样本，$$T$$ 与 $$B$$ 的权重归零，改用严格的 0/1 拒答奖励：仅当输出标准无匹配语句时得 1 分，任何虚构时间戳、边界框或格式错误均判 0 分。正负规则相互制约，使模型在精准定位与可靠拒答之间保持平衡。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">奖励防刷分与拒答闭环</strong></div>
  <p class="article-callout__body">时间门控将时间重叠度设为空间得分的前提，避免猜错时段却靠大目标蹭高分；配合负样本严格 0/1 拒答奖励，迫使模型在精准定位与克制幻觉之间取得平衡。</p>
</aside>

## 双基准定位实测

衡量视觉参考时空定位的真实水准，不能把时间区间和空间框拆开孤立看待。譬如目标在画面中占比较大时，即便预测的起止时刻偏离了数秒，端点框仍可能碰巧拿到很高的交并比。因此，VRef-STG-Bench 在常规时间与空间指标之外，引入了联合定位得分（Joint Grounding Score, JGS）——将每个正样本的时间重叠度与端点框平均交并比相乘再取均值，并据此构造加权综合分 VRef Score（$$0.7\bar{T}+0.3\bar{W}$$），同时用负样本拒答准确率（Negative Accuracy, Neg Acc）检验模型在目标缺席时能否克制“强行作答”的冲动。

在 VRef-STG-Bench（各基线均按其最大支持帧数评测）与外部基准 OmniCompass-VL（`Text+Image` 设定，空间定位遵循官方协议在给定时间区间下评测端点框）上，基于 Qwen3.5-9B 训练的 VRef-STG-9B 与基于 Qwen3-VL-8B 训练的 VRef-STG-8B 交出了颇具说服力的实测数据：


| 模型 | 评测基准与条件 | 核心定位指标 | 拒答率 / 相对表现 |
| :--- | :--- | :--- | :--- |
| VRef-STG-9B | VRef-STG-Bench（最大帧预算） | JGS 30.57 / VRef Score 47.58 | Neg Acc 99.69%；JGS 领先 Gemini-3.8-Flash 8.95% |
| VRef-STG-8B | VRef-STG-Bench（最大帧预算） | JGS 29.37 / VRef Score 45.14 | Neg Acc 100.00%；JGS 位列全部模型第二 |
| 专用定位基线 | VRef-STG-Bench（TimeLens 仅测 TG；LLaVA-ST 文本转译适配） | LLaVA-ST VRef Score 17.62 | Neg Acc 仅 17.50%（TimeLens）/ 0.00%（LLaVA-ST） |
| VRef-STG-9B | OmniCompass-VL（448 帧 / 64 帧） | 448 帧：TG 35.04% / SG 38.14%（64 帧：24.41% / 31.89%） | 448 帧超越全部已报告开源模型；64 帧 SG 优于 235B 开源模型 |

VRef-STG-Bench 的结果呈现出两层明显的反差。其一，<mark class="hl hl-mark">单纯堆砌参数量并不足以解决跨源身份关联问题</mark>：9B 与 8B 两个轻量模型包揽了 JGS 前两名，均高于最强闭源基线 Gemini-3.8-Flash（28.06），其中 VRef-STG-9B 的相对优势达到 8.95%；在 VRef Score 上，VRef-STG-9B（47.58）也微幅反超闭源最佳 Qwen3.8-Flash（47.50），并明显拉开与开源最强基线 Qwen3.8-27B（43.29）的差距。其二，正样本能框准，并不意味着面对干扰视频时能守住底线。TimeLens-8B 与通过参考图文本描述适配的 LLaVA-ST-Qwen2-7B 拒答率分别只有 17.50% 和 0.00%，只要画面里出现衣着或场景相近的路人便极易输出虚假时间戳；而经过正负样本联合后训练的 9B 与 8B 模型，拒答率分别达到 99.69% 与 100.00%。

把考场换到更具泛化考验的 OmniCompass-VL，跨源视觉参考训练的价值依然稳固。在与训练配置对齐的 448 帧预算下，VRef-STG-9B 取得 35.04% TG mIoU 与 38.14% SG mIoU，超越了全部已报告的开源模型；其中时间定位高于所有已报告闭源基线，空间定位也与 GPT-6-Astra（38.3%）处于同一梯队，并领先于 Gemini-3.1-Pro（37.3%）及所有已报告的 GPT-5 变体。即便将输入拉平到同为 64 帧的公平预算，VRef-STG-9B 仍能拿到 24.41% TG mIoU 和 31.89% SG mIoU——对比参数量大出一个量级的 Qwen3-VL-235B-A22B（26.0% TG mIoU、25.0% SG mIoU），在时间定位接近的前提下，空间定位反而高出近 7 个百分点。此外，将 VRef-STG-55K 并入常规文本基准 VidSTG 联合训练后，两个底座在纯文本 Video-STG 测试集上的四项指标也同步提升，说明<span class="hl hl-green">跨源身份对齐数据对传统文本定位同样具备正向迁移效应</span>。

## 帧数预算的工程边界

模型在基准上跑出高分只是落地的起点，在真实视频检索与审计系统中，决定能否上线的往往是推理开销与上下文预算。在 OmniCompass-VL 的图文（Text+Image）设定下，VRef-STG-9B 的定位精度随输入帧数上限单调攀升，但<span class="hl hl-red">边际收益呈现出明显的递减规律</span>。


| 帧数上限 | TG mIoU (%) | SG mIoU (%) | 工程定位与基线对照 |
| :--- | :---: | :---: | :--- |
| 32 帧 | 17.73 | 25.79 | 轻量初筛，已超越同尺寸开源基座 |
| 64 帧 | 24.41 | 31.89 | 空间精度反超 235B 开源大模型（25.0%） |
| 128 帧 | 30.82 | 36.32 | 性价比拐点，超越全部 7 个大型开源模型 64 帧成绩 |
| 448 帧 | 35.04 | 38.14 | 训练期上限，精度登顶但视觉 Token 开销剧增 |

从 32 帧增至 128 帧，时间定位（TG mIoU）跃升 13.09 个百分点，空间定位（SG mIoU）提升 10.53 个百分点；但继续把帧数预算拉高 3.5 倍至 448 帧，两项指标分别仅再涨 4.22 和 1.82 个百分点。由于视频帧对应的视觉 Token 数量与显存占用、首字延迟近乎线性挂钩，工程部署不必盲目对齐 448 帧的训练上限。对延迟敏感的在线服务，<span class="hl hl-green">采用 64 至 128 帧即可兼顾吞吐与精度</span>；只有长视频精排或离线取证，才值得放开到 448 帧换取最后几个百分点的边界微调。

<img src="/images/2612.20330v2/fig_03.webp" alt="VRef-STG-9B 在 OmniCompass-VL 上 32 至 448 帧上限的定位精度曲线及基线对照，直观呈现帧数扩展的边际递减。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*VRef-STG-9B 在 OmniCompass-VL 上 32 至 448 帧上限的定位精度曲线及基线对照，直观呈现帧数扩展的边际递减。*

底座选型同样存在取舍。沿用相同训练配方，基于 Qwen3-VL-8B 的 VRef-STG-8B 在 VRef-STG-Bench 上取得了更高的端点框交并比（IoU）与 100.00% 的负样本拒答率（JGS 29.37，VRef Score 45.14）；基于 Qwen3.5-9B 的 VRef-STG-9B 则在时间区间精度上占优，JGS 与 VRef Score 分别达到 30.57 和 47.58（负样本拒答率 99.69%）。若下游更看重起止时刻的目标抓拍精度与显存控制，8B 版本更顺手；若侧重精准切分事件起止区间，9B 版本则是更稳妥的选择。

最后还需厘清端点框范式的能力边界。用起止两帧的坐标框 $$(b_s, b_e)$$ 替代全程逐帧轨迹，省去了自回归解码海量坐标的延迟，也避开了中途遮挡的插值噪声，非常适合视频片段检索、合规抽检与素材粗剪。但若业务需要逐帧连续的时空管（Spatio-Temporal Tube）以支持精细跟踪、动态打码或运动分析，VRef-STG 模型更适合作为前置锚点，将定位出的区间与起止框交由专用跟踪器接力补全。此外，现有数据与评估均限定为单张参考图，尚未覆盖“同一目标在同段视频中执行非查询动作”这类细粒度负样本；在多视角参考输入或强动作干扰场景下，系统仍需结合业务规则做二次校验。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">生产部署的帧数与范式选型</strong></div>
  <p class="article-callout__body">在线检索优先选 64–128 帧平衡吞吐与精度；若下游需要逐帧连续时空管，应将本模型作为前置锚点，输出区间与起止框后交由专用跟踪器接力补全。</p>
</aside>
