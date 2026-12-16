---
layout: default
title: "解耦能量优化：保护CLIP语义空间的零样本跨域异常分割"
seo_title: "解耦能量优化：保护CLIP语义空间的零样本跨域异常分割"
description: "本文解析一种基于 CLIP 的开放词表异常分割框架，探讨其如何通过解耦能量优化，在不重训模型的前提下实现从城市道路到室内场景的零样本跨域泛化。自动驾驶车辆与移动机器人很少长期停留在单一、静止的环境中。"
arxiv_id: "2612.15289"
paper_published: "2026-12-09"
published_at: "2026-12-16T13:15:08.830475+08:00"
topics:
  - "多模态&视觉"
tags:
  - "CLIP"
  - "Domain Generalization"
  - "Dynamic Class Vocabulary"
  - "OOD Segmentation"
  - "Open-Vocabulary Anomaly Segmentation"
  - "Semantic Shift"
related_tutorials:
  - "cofactvla-deconfounding-vision-language-action-models-via-counterfactual-interve"
  - "hifi-rag-hierarchical-content-filtering-and-two-pass-generation-for-open-domain-"
  - "st-wam-semantic-temporal-world-action-model-for-robust-manipulation-under-visual"
  - "toollift-lifting-tool-specific-trajectories-into-function-level-graphs-for-gener"
---

<p class="paper-original-title" lang="en">Robust Open Vocabulary Anomaly Segmentation Across Domain and Semantic Shifts</p>

自动驾驶与移动机器人在跨地域、跨场景部署时，传统闭集异常分割模型往往难以区分无害的环境纹理变化与真正的语义异常。本文解析一种基于 CLIP 的开放词表异常分割框架，探讨其如何通过解耦能量优化，在不重训模型的前提下实现从城市道路到室内场景的零样本跨域泛化。

> ArXiv 原文：https://arxiv.org/abs/2612.15289v1

## 分布偏移下的误报

自动驾驶车辆与移动机器人很少长期停留在单一、静止的环境中。一次常规行驶往往需要从标线清晰的城市柏油路切入坑洼的乡村土路，甚至驶入室内停车场。传统的闭集语义分割只能识别训练集内预定义的类别，一旦路面出现流浪动物或散落货物，系统便会视而不见。为了兜底这类长尾风险，以 Rba、SML、Mask2Anomaly 为代表的闭集异常分割（anomaly segmentation）方法相继出现，通过度量像素与已知类别的偏离程度来标出未知障碍物。

不过，这类模型大多在 Cityscapes 等同质化程度较高的城市街景中训练，其判别边界紧紧锚定在单一训练域的视觉统计特征上。只要部署环境发生协变量偏移（covariate shift）——譬如路面从干燥沥青变为泥泞土路、遭遇雨雪天气，或者车辆从欧洲街道开往长满棕榈树与仙人掌的新地域——无害的背景纹理变化就会让对应像素落出原有的内点（inlier）分布。模型<span class="hl hl-red">无法区分“换了外观的正常背景”与“真正的语义异常”</span>，结果便是将异域植被或湿滑路面大面积误报为障碍物。

为缓解环境变化带来的误报，以 Generalize or Detect（GoD）为代表的方案尝试在训练期引入扩散模型，合成多种天气与光照风格的偏移图像，并借此约束背景特征的一致性。这种做法在受控的风格变换下确实有效，但只要进入 Mapillary 这类高度多样的真实未知场景，其泛化瓶颈依然明显。人工合成的风格增强很难穷尽现实世界的地域地貌、植被种类与道路结构变化；与此同时，当画面中出现未曾被合成数据覆盖的全新异物时，模型同样难以准确检出。

面对变化无穷的物理世界，依托互联网级图文数据预训练的视觉语言模型（Vision-Language Model，VLM，如 CLIP）提供了一条更自然的出路。基于此类主干的开放词表分割模型（如 CAT-Seg、SAN）本身就具备横跨室内外与全球地貌的语义先验，推理期只需更换文本词表即可切换目标域。但只要直接将这类模型微调用于异常分割，就会立刻陷入一场棘手的拉锯战：在驾驶场景中，真实异常不仅罕见，且在画面中的面积占比往往不足 1%，极易被庞大的道路与天空背景淹没。为了强迫网络敏锐捕捉这些微小异物，训练过程必须在高度不平衡的数据上进行激进的梯度更新；而高强度的参数改动会<span class="hl hl-red">破坏 VLM 原本精细对齐的图文语义空间</span>，引发灾难性遗忘（catastrophic forgetting），令模型丧失最宝贵的零样本跨域泛化能力。

<img src="/images/2612.15289v1/fig_01.webp" alt="视觉语言开放词表异常分割与传统闭集方案对比：后者受限于训练域内点分布易在偏移时误报，前者依托语义先验实现零样本跨域识别。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*视觉语言开放词表异常分割与传统闭集方案对比：后者受限于训练域内点分布易在偏移时误报，前者依托语义先验实现零样本跨域识别。*


| 技术路线 | 代表方法 | 核心应对思路 | 跨域异常分割的核心瓶颈 |
| :--- | :--- | :--- | :--- |
| 闭集异常分割 | Rba、SML、Mask2Anomaly | 基于固定训练域的内点分布度量像素偏离度 | 遭遇土路、雨雪、跨地域植被等协变量偏移时极易产生大面积误报 |
| 合成偏移增强 | Generalize or Detect（GoD） | 借助扩散模型合成风格偏移图像与异常物体 | 合成样本难以穷尽真实地貌变化，对 Mapillary 等未知环境及全新异物泛化受限 |
| 直接微调开放词表 VLM | 朴素微调 CAT-Seg 等 | 复用 CLIP 广域图文先验并端到端拟合异常目标 | 极端正负样本失衡下的激进微调会破坏图文对齐空间，导致灾难性遗忘 |

如何在强化微小异常检测能力的同时，完整保留预训练视觉语言模型的开放语义空间，正是零样本跨域异常分割必须正面解决的矛盾。

## 重构像素级异常能量

### 密集匹配架构选型

要让异常分割摆脱固定训练类别的束缚，首先需将底座切换至开放词表语义分割（Open Vocabulary Semantic Segmentation, OVSS）。不同于受限于封闭训练类别 $$\mathcal{T}_{\text{train}}$$ 的传统网络，OVSS 依托视觉语言模型的联合嵌入空间，允许在推理期任意指定文本词表 $$\mathcal{T}_{\text{test}}$$，对未见类别完成像素级标注。

不过，主流 OVSS 架构在异常检测上存在明显分歧。SAN、FC-CLIP 等掩码提议（mask proposal）方法习惯先将像素聚合成离散候选区域，再与文本嵌入对齐。这类流程隐含着较强的物体先验（objectness prior），处理轮廓清晰的常规物体时十分高效，但只要路面出现散落货物、破碎残骸等无固定形态的异物，往往难以触发有效的区域提议，在进入分类环节之前就会被直接漏检。

转而采用 CAT-Seg 架构，恰好能绕开物体先验的盲区。CAT-Seg 跳过区域提议，直接在图像特征与文本嵌入之间构建<span class="hl hl-blue">密集的像素-文本匹配代价体</span>（cost volume），让每个像素都以完整分辨率接受语义评估，连支离破碎的不规则异物也能被逐点捕捉。在默认配置下，CAT-Seg 通过标准交叉熵损失 $$\mathcal{L}_{ce}$$ 进行端到端训练，同步更新分割头以及 CLIP 内部注意力层的查询、键、值权重。

### 动态词表自由能

有了逐像素的密集匹配输出后，还需确定异常打分机制：如何在推理期任意切换 $$\mathcal{T}_{\text{test}}$$ 的前提下，准确判定像素是否落在当前词表之外。三种常见思路各有取舍：


| 打分思路 | 核心机制 | 跨域与动态词表适配表现 |
| :--- | :--- | :--- |
| 静态未知类嵌入 | 引入显式“未知”文本向量参与分类 | 人造语义易破坏 CLIP 预训练对齐，难以随新词表动态更新 |
| 可学习能量适配器 | 外挂网络将原始分数映射至 $$[0,1]$$ 概率 | 易过拟合训练集的绝对能量尺度，跨域时破坏异常相对排序 |
| 密集 logits 直接自由能 | 对当前词表的匹配 logits 直接做聚合计算 | 零额外参数，严格依赖实时语义匹配，天然支持词表切换 |

为规避静态嵌入与额外适配器的泛化隐患，可直接基于密集匹配 logits，通过像素级自由能（free energy）衡量像素 $$i$$ 与当前词表的整体契合度，其计算采用对数求和指数（Log-Sum-Exp, LSE）聚合：



{% raw %}$$
E_i = -\log \sum_{c=1}^{C} \exp(z_{i,c})
$${% endraw %}



其中，$$z_{i,c}$$ 为像素 $$i$$ 对应当前推理词表 $$\mathcal{T}_{\text{test}}$$ 中第 $$c$$ 类（$$c \in \{1, \dots, C\}$$）的密集匹配 logit。

只要像素 $$i$$ 与 $$\mathcal{T}_{\text{test}}$$ 中的至少一个已知类别高度契合，较高的 logit 便会主导求和项，使 $$E_i$$ 保持在较低水平；反之，当视野中出现词表之外的分布外异物时，所有类别的 $$z_{i,c}$$ 均普遍偏低，从而推高 $$E_i$$。由于整个计算过程不绑定任何特定训练域的静态异常参数，推理时只需替换文本提示（譬如从城市道路类别切换为室内场景类别），<span class="hl hl-green">无需重新训练即可即时生效</span>。

## 解耦能量优化机制

拿到像素级自由能后，训练期面临一对棘手矛盾：既要拉大内点与异常的能量边界，又不能破坏 CLIP 原本的开放词表空间。

### 梯度截断保护主干

PEBAL 等闭集方法习惯对全图有效像素做全局能量聚合，但在开放词表视觉语言模型（VLM）中，主干特征由粗粒度图文对齐主导，面积不足 1% 的微小异常极易被大面积背景淹没。为此需引入类别平衡的对数求和指数（LSE）能量损失，分别对内点集 $$\mathcal{D}_{\text{in}}$$ 与外点集 $$\mathcal{D}_{\text{ood}}$$ 求平均能量，配合边界阈值（$$\tau_{\text{id}}, \tau_{\text{ood}}$$）和外点权重（$$\lambda_{\text{ood}}$$）施加均等优化压力。

不过，放大稀有异常像素的梯度并直接回传，会剧烈冲击 CLIP 精细对齐的图文空间，引发零样本灾难性遗忘。解耦能量优化（Decoupled Energy Optimization）通过梯度截断（Stop-Gradient）化解了这一冲突：在计算能量损失时，<mark class="hl hl-mark">将 CLIP 特征与视觉引导信息从计算图中分离</mark>，使 $$\mathcal{L}_{\text{energy}}$$ 的梯度严格限制在分割头内部；而交叉熵损失 $$\mathcal{L}_{ce}$$ 照常回传，仅微调分割头与 CLIP 注意力层的 $$q/k/v$$ 参数（其余主干保持冻结）。总损失函数定义为：

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">解耦优化的核心直觉</strong></div>
  <p class="article-callout__body">能量损失的高幅值梯度仅作用于分割头，常规分类损失则负责温和对齐主干注意力层。这种分工让模型既能敏锐拉开微小异物的能量边界，又守住了视觉语言主干的零样本泛化底座。</p>
</aside>

<img src="/images/2612.15289v1/fig_02.webp" alt="解耦能量优化架构与梯度流向：绿色路径的类别平衡能量损失在主干处截断梯度，仅橙色交叉熵损失用于更新视觉与文本编码器。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*解耦能量优化架构与梯度流向：绿色路径的类别平衡能量损失在主干处截断梯度，仅橙色交叉熵损失用于更新视觉与文本编码器。*



{% raw %}$$\mathcal{L}_{\text{total}} = \mathcal{L}_{ce}(\theta_{\text{head}}, \theta_{\text{CLIP}}^{qkv}) + \lambda_{\text{energy}} \mathcal{L}_{\text{energy}}(\theta_{\text{head}})$${% endraw %}



其中 $$\theta_{\text{head}}$$ 与 $$\theta_{\text{CLIP}}^{qkv}$$ 分别为分割头和 CLIP 注意力层参数，$$\lambda_{\text{energy}}$$ 用来校准能量项与分类项的量级，避免动态范围过大的能量梯度压过常规语义分类。三种优化路径的取舍如下：


| 优化策略 | 能量梯度作用范围 | 微小异常检出 | CLIP 语义空间 |
| :--- | :--- | :--- | :--- |
| 全局能量损失（PEBAL） | 分割头 + 主干 | 易漏检（<1% 区域被淹没） | 较完整，判别力弱 |
| 直接类别平衡能量损失 | 分割头 + CLIP 注意力层 | 显著提升 | 易坍塌，触发零样本遗忘 |
| 解耦能量优化（梯度截断） | 仅分割头（$$\mathcal{L}_{ce}$$ 微调 $$q/k/v$$） | 显著提升 | 完整保留（开放分割波动 $$\le 0.1$$ mIoU） |

### 自然空洞数据监督

数据侧同样需要摆脱单一领域绑定。传统方案要么在道路数据（Cityscapes、BDD100K）上人工粘贴外部物体（如 PEBAL），要么借助生成模型合成异常（如 UNO、Generalize or Detect），极易过拟合特定路况或合成伪影。该方案直接选用语义丰富的 COCO-Stuff 训练：以 171 个标注类作为已知词表 $$\mathcal{T}_{\text{train}}$$（内点集 $$\mathcal{D}_{\text{in}}$$），以天然未标注的“空洞”（void）区域作为外点集 $$\mathcal{D}_{\text{ood}}$$。

在原始掩码分辨率下，原生空洞像素占总训练像素的 6.16%，单张图像的中位占比仅为 1.25%，<span class="hl hl-green">无需任何拼贴或生成管线即可提供自然稀疏的多样化异常监督</span>。消融实验表明，固定使用原生空洞类的训练稳定性明显优于每图随机剔除已知类（Dynamic COCO Omit），也省去了容易过拟合特定数据集能量幅值的概率映射适配层。

## 跨域评测协议设计

常规驾驶异常基准（如 RoadAnomaly19、SMIYC）大多取材于铺装城市道路，难以将背景偏移与物体新颖性拆开考察。为此，评测体系新增了 Mapillary-POC 基准：从 Mapillary 精选 40 张包含土路与跨地域植被的非典型道路图像，经基于 Stable Diffusion 的上下文物体置入（Placing Objects in Context，POC）管线合成异常场景，并拆分为两组对照。其中，Unseen OOD 置入 ADE-OOD 物体，同时用 LVIS 标注过滤掉 COCO-Void 训练集里含目标测试类的图像以防语义泄漏，专门检验严重协变量偏移下的零样本检测能力；Seen OOD 则在相同偏移背景中置入常见 COCO 物体，从而<span class="hl hl-blue">解耦背景偏移与物体新颖性</span>。此外，评测还以 KITTI 与 COCO 物体合成了 KITTI-POC 作为验证集。

训练沿用 CAT-Seg 配置，采用 ViT-B/16 CLIP 主干，以批大小 4 迭代 80,000 步；能量边界阈值设为 $$\tau_{\text{id}}=0.0$$、$$\tau_{\text{ood}}=1.0$$，外点与总能量权重分别取 $$\lambda_{\text{OOD}}=0.27$$ 和 $$\lambda_{\text{energy}}=0.1$$。这组超参数在验证集选定后保持固定，直接零样本迁移至全部测试基准，核心结果如下：


| 评测基准 | 场景特征与测试条件 | 核心指标与对比结论 |
| :--- | :--- | :--- |
| ADE-OOD | 室内外通用场景，150 类内点，无 ADE 训练 | AUPR 67.42%、FPR95 28.71% 刷新最优（Clipomaly 为 60.03% / 41.22%） |
| Mapillary-POC | 非典型道路背景，拆分 Unseen / Seen OOD | 双切片均居首位；Unseen AUPR 81.7%（超 UNO 7.5 点），Seen 89.8%（超 GoD 3.9 点） |
| RoadAnomaly19 / SMIYC | 真实道路异常，无 Cityscapes 微调 | RoadAnomaly19 达最优；SMIYC 整体 AUPR 偏低，但 ObstacleTrack 的 FPR95 低于 0.1% |
| ACDC-POC | 雨雪雾天气偏移，仅 COCO 训练 | 与未做天气增强的 Mask2Anomaly 持平；较同配置 Clipomaly，AP 由 7.4 升至 71.2，FPR95 由 37.3 降至 3.0 |
| 标准 OVSS 基准 | ADE20K、PASCAL Context 与 PASCAL VOC | 三项基准的 mIoU 与原版 CAT-Seg 差距均不超过 0.1 个百分点，语义空间未受损 |

整体而言，在背景与物体同时偏移的 Mapillary-POC（Unseen OOD）及通用场景 ADE-OOD 上，解耦能量优化的优势最为突出，且<span class="hl hl-green">完整保留了开放词表分割精度</span>。不过在 SMIYC 与背景贴近 Cityscapes 的 KITTI-POC（Seen OOD）上，经城市场景专项微调的方案在整体 AUPR 上仍占优，这也如实划出了零样本通用路线与垂直域特化路线之间的能力边界。

<img src="/images/2612.15289v1/fig_03.webp" alt="基于对齐 ADE847 标注，对比 ADE150 与 COCO-Stuff 的原生空洞区域、标注覆盖度及与 ADE-OOD 测试概念的重叠分布。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*基于对齐 ADE847 标注，对比 ADE150 与 COCO-Stuff 的原生空洞区域、标注覆盖度及与 ADE-OOD 测试概念的重叠分布。*

## 零样本方案的边界

将开放词表视觉语言主干引入异常分割，换来了推理期免重训的跨域泛化能力，但工程落地时仍须直面显存开销、超参敏感度与词表完备性这三道约束。

首先是硬件资源上的取舍。基于 CLIP（ViT-B/16）的双编码器与密集像素级匹配代价体在推理吞吐上表现尚可——在单卡 Tesla T4 的 RoadAnomaly19 评测中，其处理速度比两个 UNO 变体快 1.76 至 1.78 倍；不过，密集代价体显著推高了显存占用，峰值显存达到 4.64 GiB，几乎是 UNO（2.50 至 2.52 GiB）的两倍。对于显存捉襟见肘的车载或嵌入式边缘节点，这一资源门槛不容忽视。

其次是超参数与推理词表的双重敏感性。自由能的数值动态范围极大，能量损失权重一旦失衡，异常梯度极易压过常规语义分类目标。在 KITTI-POC 验证集上的消融实验表明，将能量损失权重 $$\lambda_{\text{energy}}$$ 从 0.10 调高至 1.0，AUPRC 会从 71.7% 骤降至 50.2%；外点权重 $$\lambda_{\text{ood}}$$ 与能量边界 $$(\tau_{\text{id}}, \tau_{\text{ood}})$$ 同样需要仔细标定。而在推理阶段，由于异常得分完全相对于人工给定的目标词表 $$\mathcal{T}_{\text{test}}$$ 计算，<span class="hl hl-red">词表若遗漏场景中的常见正常类别，模型就会将其判为高能量外点并触发误报</span>。此外，在分布高度一致的同域场景中，纯零样本方案的精度上限仍逊于针对目标域微调的专有模型：譬如在背景接近 Cityscapes 的 KITTI-POC（Seen OOD）上，UEM（LLR）的 AUPR 达到 93.3%，高出零样本方案 11.3 个百分点；在 SMIYC 障碍物赛道和 ACDC-POC 极端雨雪场景下，未经目标域或恶劣天气数据拟合的零样本模型在排序精度上同样存在差距。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">零样本部署的三重防线</strong></div>
  <p class="article-callout__body">推理词表的完备性直接决定误报下限，漏写常见背景类会立刻引发误检。工程落地前须核实边缘端显存能否承受密集代价体开销，并在同域高精度与跨域免重训之间明确取舍。</p>
</aside>


| 选型维度 | 闭集/单域专有方案（如 UNO、UEM、GoD） | 零样本开放词表方案（解耦能量 CAT-Seg） |
| :--- | :--- | :--- |
| **典型适用场景** | 固定路线自动驾驶、工业产线、封闭园区 | 跨地域车队、室内外穿梭移动机器人 |
| **硬件开销特征** | 显存占用低（UNO 约 2.5 GiB），利于边缘部署 | 推理较快但显存偏高（约 4.64 GiB） |
| **精度与泛化取舍** | 同域分布及特定恶劣天气下精度上限更高 | 强协变量偏移与未知物体下优势显著 |
| **主要工程依赖** | 依赖目标域标注数据与周期性重训 | 依赖推理期目标词表 $$\mathcal{T}_{\text{test}}$$ 的完整性 |

因此，架构选型取决于运行环境的稳定程度。若作业区域固定、障碍物分布可控且边缘显存受限，依托目标域数据精调闭集模型依然是更稳妥的选择；反之，当移动机器人需要在柏油路、乡间土路与室内仓库间频繁切换，或目标类别随时变更时，<mark class="hl hl-mark">以适度显存换取零样本跨域适应力</mark>的解耦能量方案，便具备了难以替代的工程价值。
