---
layout: default
title: "Uspace：让原生 MLLM 在单次因果前向中完成在线三维重建"
seo_title: "Uspace：让原生 MLLM 在单次因果前向中完成在线三维重建"
description: "Uspace 证明，无需外挂任何独立几何网络，单个原生多模态大模型即可在单次因果前向中同步解码逐帧深度、相机位姿并自主把握应答时机。在具身感知（Embodied Perception）等流式视频场景中，模型需要在画面逐帧抵达的过程中实时回答空间问题，譬如估算物体间距、辨别相对方位或追踪相机运动轨迹。"
arxiv_id: "2612.41456"
paper_published: "2026-12-24"
published_at: "2026-12-29T13:15:10.647565+08:00"
topics:
  - "推理"
  - "多模态&视觉"
tags:
  - "Camera pose estimation"
  - "Dense depth estimation"
  - "Early temporal modeling"
  - "MLLM"
  - "Spatial reasoning"
  - "StreamLink"
related_tutorials:
  - "calm-before-the-storm-unlocking-native-reasoning-for-optimization-modeling"
  - "patch-policy-efficient-embodied-control-via-dense-visual-representations"
  - "helloworld-enabling-socially-interactive-characters-in-video-world-models"
  - "sekai2-from-world-exploration-to-interactive-world-modeling"
---

<p class="paper-original-title" lang="en">One Native MLLM to Unify Streaming Spatial Reasoning and Reconstruction</p>

在流式具身感知场景中，三维几何重建与空间问答长期由两套独立模型割裂承担。Uspace 证明，无需外挂任何独立几何网络，单个原生多模态大模型即可在单次因果前向中同步解码逐帧深度、相机位姿并自主把握应答时机。

> ArXiv 原文：https://arxiv.org/abs/2612.41456v1

## 外挂几何的代价

在具身感知（Embodied Perception）等流式视频场景中，模型需要在画面逐帧抵达的过程中实时回答空间问题，譬如估算物体间距、辨别相对方位或追踪相机运动轨迹。这类推理归根结底依赖场景的三维几何结构——要知道物体相对于相机的位置以及观测瞬间相机身处何处，这在数学上正对应逐帧的稠密深度（Dense Depth）与相机位姿（Camera Pose）。将这两项几何量显式重建出来，能让模型的空间理解变得可直接监督和度量，避免把几何认知模糊地藏在文本回答背后。

不过，在线三维重建与空间语言推理长期分属两套独立的模型体系。以 CUT3R 和 StreamVGGT 为代表的专用在线重建模型，能够随着视频流增量恢复深度与位姿，却完全不具备语言理解和问答能力。反观多模态大语言模型（Multimodal Large Language Model, MLLM），虽然擅长处理复杂的空间问答，但在如何引入三维几何这件事上，现有路线大多陷入了妥协。


| 现有技术路线 | 代表模型 | 几何输出能力 | 流式架构局限 |
| :--- | :--- | :--- | :--- |
| 专用在线重建 | CUT3R、StreamVGGT | 逐帧稠密深度与相机位姿 | 缺乏语言推理能力，无法响应空间问答 |
| 隐式 3D 监督 | 3DRS、Ross3D | 推理期无显式几何输出 | 仅在训练阶段借 3D 教师对齐特征，几何能力不可度量 |
| 残缺或离线几何 | DepthVLM、Cambrian-P、$$G^2$$VLM | 单图深度、单一位姿或全视角重建 | 几何要素不全，或需同时观测全部视角，阻碍在线推理 |
| 外挂 3D 编码器 | Stream3D-VLM、SpaTime | 依赖并联外部骨干提供几何先验 | 每帧双路前向，带来显存冗余、流式延迟与容量受限 |

在流式推理场景下，最直接的折中方案是外挂独立的几何模块。譬如 Stream3D-VLM 与 SpaTime，会在 LLM 之外并联一个参数量达 1.2B 的冻结 StreamVGGT 骨干，每到来一帧便同步运行两套网络，再将提取出的 3D 特征融回视觉 Token。这种双塔拼接虽然绕开了重构主干的麻烦，代价却相当明显：额外的骨干网络占用了可观的显存与计算带宽，显著拉高了单帧处理延迟；同时，由于外挂编码器处于冻结状态，<span class="hl hl-red">其几何表达容量被锁死在预训练上限</span>，无法随空间推理任务协同演进。

换个角度看，因果自回归 MLLM 处理视频流的方式与在线重建模型本就同构：每一帧只需编码一次，历史信息沉淀在键值缓存（KV Cache）中供后续帧增量查询。既然 MLLM 自身已经具备了流式记忆的骨架，完全有机会甩掉外挂的 3D 编码器，<mark class="hl hl-mark">在单次因果前向中将空间推理与在线三维重建统一起来</mark>。

## 原生因果流式解码

撇开外挂三维模块，让原生多模态大语言模型（MLLM）直接承担在线重建任务，在机制上其实相当顺理成章。因果大语言模型按序读取输入并维护历史状态的运行方式，与在线三维重建逐帧累积几何观测的逻辑高度契合。Uspace 基于 Qwen3.5 系列构建了这套统一流式范式，把视频理解与几何解码收束到了同一条因果前向链路中。

### 因果交错序列

常规视频 MLLM 通常会将相邻两帧合并为一个时间块以压缩序列长度，但这种做法在流式场景下会引入等待延迟，也会把两帧的几何信息混在一起。Uspace 改为对视频流 $$I_1, I_2, \dots$$ 逐帧独立编码：只要第 $$t$$ 帧 $$I_t$$ 抵达，视觉编码器与合并层便立刻产出仅包含该帧稠密特征的视觉 Token 序列 $$\mathbf{v}_t$$。

紧随 $$\mathbf{v}_t$$ 之后，系统追加一个可学习的保留查询 Token `<camera>`，记为 $$\mathbf{c}_t$$。其中首帧使用独立嵌入以锚定全局坐标系，后续各帧共享另一组嵌入。若该时刻存在用户提问或模型回复，对应的对话 Token $$\mathbf{d}_t$$ 会顺次接在 $$\mathbf{c}_t$$ 后面（无对话时为空）。为了让大语言模型在同一次因果前向中同步维护视觉几何与对话上下文，Uspace 将多模态流排布为单一交错序列：



{% raw %}$$
\mathbf{x} = [\mathbf{v}_1, \mathbf{c}_1, \mathbf{d}_1, \dots, \mathbf{v}_t, \mathbf{c}_t, \mathbf{d}_t, \dots]
$${% endraw %}



基于截至 $$\mathbf{c}_t$$ 的前缀隐状态 $$\mathbf{H}(\mathbf{x}_{\leq \mathbf{c}_t})$$，模型通过预测头 $$\Phi$$ 解码当前帧的稠密深度图 $$\hat{D}_t$$、相机位姿 $$\hat{g}_t$$ 与场景尺度 $$\hat{s}_t$$，并在同一上下文中按自回归分布 $$p_\theta(\cdot \mid \mathbf{x}_{<\mathbf{a}_t})$$ 生成文本回答 $$\mathbf{a}_t$$：

<img src="/images/2612.41456v1/fig_01.webp" alt="Uspace 整体架构：视觉端以 StreamLink 关联锚帧与近邻帧，语言端交错读入图像与相机查询并统一解码几何与文本。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Uspace 整体架构：视觉端以 StreamLink 关联锚帧与近邻帧，语言端交错读入图像与相机查询并统一解码几何与文本。*



{% raw %}$$
(\hat{D}_t, \hat{g}_t, \hat{s}_t) = \Phi\big(\mathbf{H}(\mathbf{x}_{\leq \mathbf{c}_t})\big)
$${% endraw %}



由于第 $$t$$ 帧的所有输出仅依赖历史帧 $$I_{1:t}$$ 与既有对话，整条链路支持严格的增量前向计算。Qwen3.5 的底层架构交替排布了全注意力层与门控德尔塔网络（Gated DeltaNet）线性注意力层：每帧图像只需编码一次，全注意力层直接复用键值缓存（KV Cache），线性注意力层则将递推状态向后传递，无需重复计算历史帧。

### 共享隐状态解码

在解码端，Uspace 彻底移除了外部三维教师网络的先验引导，所有几何预测头均<span class="hl hl-blue">直接读取语言模型用来生成文本的同一套隐状态</span>，并纯粹依托三维真值进行监督。三类预测头的分工与结构如下表所示：


| 预测头 | 读取的隐状态 | 核心网络结构 | 输出几何量 |
| :--- | :--- | :--- | :--- |
| 深度头（DPT） | 多个中间层及末层的 $$\mathbf{v}_t$$ 隐状态 | 稠密预测变换器（DPT） | 单帧稠密深度图 $$\hat{D}_t$$ |
| 相机头（VGGT 风格） | 末层的 $$\mathbf{c}_t$$ 隐状态 | 跨帧因果 Transformer 主干 | 相机到世界平移 $$\hat{\tau}_t$$、单位四元数旋转、视场角 |
| 尺度头 | 末层的 $$\mathbf{c}_t$$ 隐状态 | 轻量回归头 | 对数绝对尺度 $$\log \hat{s}_t$$ |

不过，单目视频流天生存在绝对尺度模糊问题——仅凭像素观测很难直接判定场景的真实物理尺寸。为稳定训练与推理，Uspace 将整条视频流的几何量统一相对于首帧的有效平均深度 $$\sigma_0$$ 进行归一化：监督信号中的真值深度与相机平移均除以 $$\sigma_0$$，模型预测的深度则除以预测首帧的对应均值 $$\hat{\sigma}_0$$。与此同时，挂载在 $$\mathbf{c}_t$$ 上的尺度头会通过辅助损失将 $$\log \hat{s}_t$$ 回归至 $$\log \sigma_0$$，使模型在具备尺度不变性的同时，仍能在<span class="hl hl-green">无需事后对齐的情况下直接恢复带有物理度量单位的三维几何</span>。

## 补齐早期时序建模

顺着流式解码的思路看，把视频帧逐一送入 LLM 并复用 KV 缓存，确实已经能够以因果方式完成在线重建。但只要细看视觉编码器到 LLM 之间的数据流，就会发现一个分辨率瓶颈：常规多模态大模型的视觉编码器独立处理每一帧，在输出前还会通过 $$2\times 2$$ 的块合并（Patch Merging）压缩序列长度。经过这一步，每个视觉 Token 在进入 LLM 时已经覆盖了 $$32\times 32$$ 像素的图像区域。对于高层语义问答而言，这种粗粒度表征足够应对，可跨帧几何重建依赖像素级的视差与纹理对应；<span class="hl hl-red">等到特征压缩完毕再在 LLM 内部建立时序关联，细粒度的空间线索早已折损</span>。

为了在特征变粗之前建立跨帧对应，Uspace 在视觉编码器末端与合并层之间插入了名为 StreamLink 的早期时序模块。它由 $$L_g = 4$$ 层 Transformer 构成，直接拷贝视觉编码器最后四层的权重作为初始化，工作在合并前 $$16\times 16$$ 像素的块分辨率上。面对第 $$t$$ 帧，模块将该帧的图像块 Token $$\mathbf{P}_t$$ 与一个可学习的相机 Token $$\mathbf{q}_t$$ 作为查询，去注意一个流式几何 KV 缓存。该缓存借鉴了流式 Transformer 的注意力汇聚（Attention Sink）设计，由三部分共同构成：固定在首帧以锚定全局坐标系的锚点帧（Anchor Frame）、提供邻近视角细粒度对应的 8 帧滑动窗口（$$W = 8$$），以及浓缩过往轨迹的所有历史相机 Token。注意力<span class="hl hl-blue">在帧内保持双向交互、在帧间严格因果</span>，因此每帧只需固定数量的图像块键加上每历史帧一个相机键，便能以可控开销完成细粒度的早期时序对齐。

与外挂式重建网络不同，StreamLink 并不直接输出深度或位姿，只负责在视觉编码器内部精炼特征，最终几何仍交由 LLM 统一解码。为了在不扰动预训练大模型原有表征的前提下接入新模块，经过最后一层 StreamLink 输出的图像块特征 $$\tilde{\mathbf{P}}_t$$ 与相机特征 $$\tilde{\mathbf{q}}_t$$，会分别经由两个零初始化（Zero-initialized）的线性层 $$\mathbf{Z}$$ 和 $$\mathbf{Z}_c$$ 以残差形式汇入主干路径：



{% raw %}$$
\mathbf{P}_t^{\mathrm{out}} = \mathbf{P}_t + \mathbf{Z}\tilde{\mathbf{P}}_t, \qquad \mathbf{e}^{\mathrm{out}}(\mathbf{c}_t) = \mathbf{e}(\mathbf{c}_t) + \mathbf{Z}_c\tilde{\mathbf{q}}_t
$${% endraw %}



其中 $$\mathbf{e}(\mathbf{c}_t)$$ 表示送入 LLM 的 `<camera>` 查询嵌入。初始化阶段，两个零初始化分支的输出严格为零，模型前向行为与原始预训练权重完全一致；进入训练后，再借助挂载在 $$\tilde{\mathbf{q}}_t$$ 上的辅助位姿头（仅在训练期启用）施加直接监督，逐步将跨帧几何线索平稳注入主干。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">早期时序对齐的设计要点</strong></div>
  <p class="article-callout__body">在块合并压缩前插入早期跨帧注意力，能在像素级视差尚未折损时建立对应；配合零初始化残差接入，可在不破坏原有多模态预训练表征的前提下平稳注入几何线索。</p>
</aside>

在延续双端联合训练基线继续迭代 12K 步的消融实验中，这种早期时序链接的价值得到了清晰印证：


| 消融配置（继续训练 12K 步） | 跨帧建模方式 | Sintel 视频深度 AbsRel（越低越好） |
| :--- | :--- | :---: |
| 无 StreamLink | 仅靠 LLM 在 $$32\times 32$$ 粗粒度下跨帧建模 | 0.380 |
| 单帧窗口版 | 仅在 $$16\times 16$$ 分辨率做帧内精炼，无锚点与相机记忆 | 0.366 |
| 完整 StreamLink | 锚点帧 + 8 帧滑动窗口 + 历史相机记忆 | **0.322**（较单帧版降 12%） |

可以看到，即便退化为单帧窗口、关闭所有跨帧链接，合并前的四层细粒度精炼也能将 Sintel 视频深度的绝对相对误差（AbsRel）从 0.380 压低至 0.366；当完整启用流式缓存链接历史视角后，误差进一步下降 12% 至 0.322。与此同时，NYU-v2 单目深度与相机位姿指标基本持平，说明 StreamLink 补齐的正是连续视频深度估计中最依赖细粒度对应的跨帧时序一致性。

## 单阶段混合训练

把三维重建与空间问答塞进同一个因果序列后，剩下的工程难题集中在两点：模型如何在画面持续涌入时拿捏开口时机，以及如何在同一套权重里平衡几何精度与语言推理能力。

### 三态流式对话

在线视频流与离线问答最大的区别在于，提问往往早于关键证据出现。譬如用户询问“前方白板在什么方向”，此时摄像头可能尚未转到对应视角。为此，Uspace 将视频流组织为标准的多轮对话：每个用户回合携带最新一帧图像与 `<camera>` 查询，若该时刻有提问则紧随其后；每个助手回合均以三个状态控制词之一开头：

- **`<silence>`**：当前没有待回答的问题，保持静默；
- **`<standby>`**：已有提问在途，但画面证据尚不充分，继续等待；
- **`<response>`**：已观测到足够线索，随即输出正式回答。

推理阶段，模型每收到一帧便先解码状态词，仅在触发 `<response>` 后才展开文本生成，并用焦点损失（Focal Loss）强化状态判定。在 Stream3D-Bench 流式基准上，这一机制使 Uspace 的应答时机准确率（Answer-Timing Accuracy, ATA）达到 96.1%，大幅领先外挂 3D 骨干的 Stream3D-VLM-4B（68.5%），后者常在证据尚未入画时抢答或错过最佳窗口。

由于 `<camera>` 查询紧贴每一帧的视觉 Token 之后，几何解码的序列模式与是否夹杂对话完全解耦。纯几何训练样本只需省去对话回合，离线问答则自然退化为单轮对话，全场景共用同一套前向格式。

### 渐进式数据配比

如果沿用常见的两阶段方案——先做纯几何预训练，再用纯语言指令微调——<span class="hl hl-red">后续的语言更新会迅速抹除已习得的三维重建能力</span>。Uspace 转而采用单阶段混合训练，在 64 张 H100 上共迭代 41K 步，混合了来自 36 个公开数据集的 190.8K 条几何序列（约 8,600 万帧）与 100 万条空间及通用语言样本。

<img src="/images/2612.41456v1/fig_05.webp" alt="单阶段混合训练数据构成：按类别划分的几何序列采样占比与去重数量，以及 100 万条多来源语言样本的分布比例。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*单阶段混合训练数据构成：按类别划分的几何序列采样占比与去重数量，以及 100 万条多来源语言样本的分布比例。*

训练过程中，每个更新步都同时包含几何与语言梯度，其中分配给几何窗口的 GPU 算力占比从 95% 线性衰减至 30%，其余算力处理语言样本（每条仅遍历一次）。模型借此先建立扎实的三维重建表征，再逐步将重心转向空间问答，同时借持续的几何监督防止遗忘。实测表明，这种<span class="hl hl-green">显式几何监督反而能反哺语言推理</span>，在全量语言数据下使 VSI-Bench 得分比纯语言微调高出 8.1 分。

参数更新方面，视觉编码器、StreamLink 与各预测头全量微调，LLM 所有线性层则挂载秩为 16 的 LoRA 适配器共同训练。同数据、同步数的消融实验证实，多帧几何计算依赖视觉端与语言端的协同，冻结任意一侧都会导致多帧指标显著退化（仅单帧单目深度不受影响）：


| 消融实验 | 对比条件 | 评测基准与指标 | 结果变化 |
| :--- | :--- | :--- | :---: |
| 冻结视觉编码器 | 仅几何消融（对比联合微调） | Co3Dv2 相机位姿（AUC@30 ↑） | 73.8 → 61.5 |
| 冻结 LLM | 仅几何消融（对比联合微调） | Sintel 轨迹旋转误差（$$\mathrm{RPE}_r$$ ↓） | 1.43 → 2.40 |
| 移除几何监督 | 全量语言微调（对比混合训练） | VSI-Bench 空间推理得分 ↑ | 下降 8.1 分 |

视觉端负责抽离细粒度跨帧线索，LLM 则承担长程因果聚合与空间推理，联合微调与渐进式混合配比缺一不可。

## 流式推理的边界

将三维重建直接并入多模态大语言模型的因果前向后，工程收益在实测中非常直观。Uspace-4B 仅在基座上新增 0.31B 几何专属参数（预测头与 StreamLink），远低于 Stream3D-VLM 外挂的 1.2B 冻结 StreamVGGT。在单张 H100 GPU 上，它完成每帧编码、稠密深度与相机位姿解码平均只需约 33 ms，比 Stream3D-VLM-4B 快 4.7 至 5.7 倍；随着视频流从第 32 帧推进到第 360 帧，单帧延迟仅从 31 ms 温和升至 40 ms，峰值显存从 11 GiB 增至 14 GiB。


| 模型与范式 | 几何参数 | Co3Dv2 位姿 (AUC@30) | KITTI 视频深度 (AbsRel) | 空间推理与效率表现 |
| :--- | :--- | :--- | :--- | :--- |
| Uspace-4B（原生因果流式） | 0.31B | 75.8 | 0.077 | VSI-Bench 74.2；单卡约 33 ms/帧 |
| CUT3R（专用流式重建） | 独立骨干 | 75.4 | 0.111 | 无语言推理；速度与 Uspace 接近 |
| Stream3D-VLM-4B（外挂 3D） | 1.2B（冻结） | — | — | Stream3D-Bench 低 10.9 分；慢 4.7–5.7 倍 |
| VGGT / $$\pi^3$$（离线全局重建） | 独立骨干 | 领先流式约 13 分 | — | 无语言推理；ETH3D 误差不及流式方案一半 |

在精度层面，同一组权重在几何与语言两端也未出现明显妥协。Uspace-4B 在 Co3Dv2 相对位姿上追平专用流式重建模型 CUT3R 与 StreamVGGT（75.3），在 KITTI 视频深度上反超 CUT3R；在空间理解上，它在 32 帧相同输入下将 VSI-Bench 推至 74.2，领先 7B 参数的 Cambrian-P 7.0 分，同时在 StreamingBench 与 POPE 等通用基准上与原生 Qwen3.5 的差距保持在 1.0 分以内。放大到 Uspace-9B 后，MindCube-Tiny 进一步升至 92.5。

不过，单次因果前向也有清晰的物理边界。在 ETH3D 这类视角分散、无时序连续性的点图重建任务中，Uspace 与 CUT3R、StreamVGGT 等在线方案一样，误差仍是离线全局模型 VGGT 和 $$\pi^3$$ 的两倍以上。消融定位显示，<span class="hl hl-red">瓶颈主要出在大幅度视角切换下的相对位姿估计</span>：只要把 Uspace 预测的相机参数替换为真值，其 ETH3D 完整度误差便会从 0.847 骤降至 0.192（甚至优于 $$\pi^3$$ 的 0.214），其中仅替换旋转与相机位置就能挽回 97% 的差距。此外，全注意力层的 KV 缓存仍会随视频流长度线性增长，超长时程场景下还需配合有界视觉记忆或历史帧检索来控制显存。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">在线因果重建的适用边界</strong></div>
  <p class="article-callout__body">单次因果前向难以修正大幅度视角跳转带来的位姿漂移，且全注意力缓存会随帧数线性膨胀。若面向无序多视角的高精度离线测绘，全局优化模型仍是更稳妥的选择。</p>
</aside>

<img src="/images/2612.41456v1/fig_06.webp" alt="7-Scenes、ScanNet 与 ETH3D 场景的定性重建对比：每组上方为点图重建，下方为俯视相机轨迹（虚线为真值）。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*7-Scenes、ScanNet 与 ETH3D 场景的定性重建对比：每组上方为点图重建，下方为俯视相机轨迹（虚线为真值）。*

因此，工程选型的分界线十分明确：面对具身智能体导航、实时视频问答等强调低延迟、边看边建图与适时应答的在线场景，Uspace 证明了一套原生因果 MLLM 足以兼顾感知与推理；但若业务目标是无序多视角的高精度离线测绘或稠密三维资产重建，能够全局回看所有视角的离线几何模型依然不可替代。
