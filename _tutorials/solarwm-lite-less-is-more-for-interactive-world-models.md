---
layout: default
title: "SolarWM-Lite：5%精筛数据重构免重蒸馏交互世界模型"
seo_title: "SolarWM-Lite：5%精筛数据重构免重蒸馏交互世界模型"
description: "SolarWM-Lite 用不到 5% 的精筛片段将 FVD 降低 23%，并让事件与记忆 LoRA 绕过重蒸馏直接接入 4 步实时推理学生模型。"
arxiv_id: "2612.39765"
paper_published: "2026-12-23"
published_at: "2026-12-31T13:15:08.054736+08:00"
topics:
  - "模型优化"
tags:
  - "Audio-video generation"
  - "Camera-controlled video generation"
  - "DMD"
  - "Interactive world models"
  - "LoRA"
  - "Scene memory"
related_tutorials:
  - "limi-less-is-more-for-agency"
  - "limo-less-is-more-for-reasoning"
  - "when-less-is-more-8-bit-quantization-improves-continual-learning-in-large-langua"
  - "less-llm-more-documents-searching-for-improved-rag"
---

<p class="paper-original-title" lang="en">SolarWM-Lite: Less Is More for Interactive World Models</p>

交互式视频世界模型常陷入数据堆料与全流程重训的成本泥潭。SolarWM-Lite 用不到 5% 的精筛片段将 FVD 降低 23%，并让事件与记忆 LoRA 绕过重蒸馏直接接入 4 步实时推理学生模型。

> ArXiv 原文：https://arxiv.org/abs/2612.39765v1

## 堆料路线的成本困局

交互式视频世界模型（Interactive Video World Model）根据相机运动、操作指令或语义提示预测未来画面，将视频生成器转化为可供探索的虚拟环境。从短视频迈向长时程交互推演时，模型既要维持画质与时间连贯性，又要精准响应每一次控制信号。面对这一要求，主流做法往往是不断做加法：扩充语料、拉长训练步数，并在扩展功能时反复重跑流水线。

这种堆料路线很快面临双重扩张瓶颈。在数据侧，多源异构语料潜藏着高昂代价。譬如整合 10 个来源、约 143 万条片段（约 25.85 TB）的混合语料池，各来源在时间尺度、画质、运动分布与相机约定上差异显著。海量清洗与训练开销居高不下，更麻烦的是，<span class="hl hl-red">异构来源之间容易产生冲突的监督信号</span>，反而干扰模型学习清晰的相机控制。

在模型侧，少步因果生成器通常依赖三阶段流水线：双向训练、教师强制（Teacher-Forced）自回归（Autoregressive, AR）因果初始化，以及分布匹配蒸馏（Distribution Matching Distillation, DMD）。蒸馏后的学生模型与原有条件紧密绑定，此后每新增一项交互能力——譬如响应文本触发的动态事件，或在相机折返时记住旧场景——往往都得重采数据并将三阶段从头跑一遍。研发成本由此随着语料规模与能力数量双线膨胀。

不过，这些开销究竟有多少是真正必要的？SolarWM-Lite 转向轻量化路线，基于 330 亿参数（33B）的音视频基座 MiniMax-H3 构建了相机控制世界模型 SolarWM-H3-Lite。该模型全程冻结主干权重，仅靠低秩适配器（LoRA）增量更新，并将投影位置编码（Projective Positional Encoding, PRoPE）直接融合进现有自注意力层，无需独立分支或额外注意力计算即可注入相机几何控制。依托这一紧凑基座，整套方案<span class="hl hl-blue">从精筛数据与免重蒸馏扩展两处同步做减法</span>。

## 精筛核心训练数据

扩充视频语料往往会遭遇边际收益递减。在百万级多源数据中，同时满足画面清晰、镜头平稳、音画同步且包含有效动态变化的片段只占极小比例，其余大量样本不仅拉高了算力开销，还会向模型灌入相互冲突的监督信号。SolarWM-H3-Lite 直接复用 SolarWM 的统一多源数据引擎，把重心从堆砌总量转向提纯质量。

这套数据引擎在入库阶段会保留全部原始素材，先将来自 10 个数据源的约 143 万条片段统一转换为帧对齐的标准契约，涵盖视频、音频、经 ViPE 几何链路估算的度量尺度（metric-scale）6-DoF 相机轨迹、稠密文本描述以及多维质检元数据；针对行人、车辆等干扰导航监督的不可控前景，还会额外衍生洁净底板（Clean Plate）版本。在此基础上，离线筛选流程按模态分工：由 Kimi-K3 负责视觉质量筛查，由 Qwen3-Omni 生成对齐的音频描述，<span class="hl hl-blue">围绕“高动态事件、音画对齐、干净相机轨迹”三条标准平衡抽样</span>。最终留下的基础训练集仅有 6.7 万条（精确为 67,074 条，占原语料 4.7%），全部统一为 24 fps、768×1344 分辨率的 158 帧片段，且将事件描述保留在场景文本内以维持原生的多模态对应关系。

<img src="/images/2612.39765v1/fig_01.webp" alt="SolarWM 数据精筛与多源构成流程：依据动态性、画质与相机运动过滤素材，并借助 Qwen3-Omni 补全音频描述。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*SolarWM 数据精筛与多源构成流程：依据动态性、画质与相机运动过滤素材，并借助 Qwen3-Omni 补全音频描述。*

收缩数据规模带来的收益十分直接。下表汇总了同在 MiniMax-H3 基座上、基于全量语料训练的 SolarWM-H3 与精筛版 SolarWM-H3-Lite 在双向相机控制阶段（Stage 0.5）的核心指标对比：


| 对比维度 | SolarWM-H3（全量语料） | SolarWM-H3-Lite（精筛语料） | 变化幅度 |
| :--- | :--- | :--- | :--- |
| 基础训练片段数 | 143 万条 | 6.7 万条（占比 4.7%） | 缩减超 95% |
| 双向适应步数（Stage 0.5） | 20k 步 | 4k 步 | 减少 80% |
| 双向 FVD（128 样本测试集） | 214.87 | 164.55 | 降低 23% |
| WBench 导航总分（双向模型） | 74.8 | 82.7（排名第一） | 提升 7.9 分 |

注：FVD（Fréchet Video Distance，弗雷歇视频距离）均在同一 128 样本留出测试集上测得；WBench 导航分项的五个维度全部改善，其中视频质量由 77.4 升至 84.7，场景设定由 72.3 升至 88.2。

除了量化指标反超，<mark class="hl hl-mark">短周期、高纯度的微调还守住了预训练基座的原有能力</mark>。在文本提示事件的对比测试中，经过 20k 步全量语料适应的 SolarWM-H3 出现了明显遗忘，面对走廊光环或机场金属化变形等指令时画面模糊失真；仅用 4k 步完成相机控制适应的 SolarWM-H3-Lite，在提升导航精度的同时，完整保留了 MiniMax-H3 原生的音视频联合生成与文本事件响应能力。

## 免重蒸馏迁移能力

在 SolarWM-H3-Lite 的三阶段基座训练中，33B 参数的 MiniMax-H3 预训练权重 $$W_0$$ 全程保持冻结，所有更新都局限在同一组低秩适配器（LoRA）的演进路径 $$\Delta_{0.5} \rightarrow \Delta_1 \rightarrow \Delta_2$$ 上。三个阶段各司其职，将双向视频基座逐步塑造成支持长程自回归滚出的四步因果学生模型：


| 阶段 | 权重形态 | 训练步数 | 注意力机制与核心目标 |
| :--- | :--- | :--- | :--- |
| Stage 0.5 | $$W_0 + \Delta_{0.5}$$ | 4k | 双向注意力与流匹配，学习相机控制并充当后续教师 |
| Stage 1 | $$W_0 + \Delta_1$$ | 2k | 因果注意力与教师强制（AnyFlow），建立因果初始化器 |
| Stage 2 | $$W_0 + \Delta_2$$ | 1k | 因果注意力与分布匹配蒸馏（DMD），在自生成历史中实现 4 步采样 |

按照常规做法，给交互世界模型新增事件响应或场景记忆等条件控制，往往得重跑一遍双向教师训练、因果初始化与蒸馏流水线。不过，拆解上述演进路径后会发现，<mark class="hl hl-mark">蒸馏与能力扩展其实分属两个正交维度</mark>：分布匹配蒸馏（Distribution Matching Distillation，DMD）改变的是模型**如何采样**——通过对齐冻结的 Stage 0.5 教师分布，把多步去噪压缩到 4 步，同时弥合教师强制历史与自回归推理之间的分布偏差；而能力 LoRA 改变的是模型在新条件下**生成什么**。由于 Stage 2 学生权重可以视作在 Stage 1 基础上的蒸馏增量（$$\Delta_2 = \Delta_1 + \delta_{\mathrm{DMD}}$$），两者恰好从同一个因果锚点 $$W_0 + \Delta_1$$ 分叉而出，共享相近的参数切空间结构，这为免重蒸馏组合奠定了基础。

具体实施时，每新增一项交互能力只需冻结 Stage 1 因果初始化器 $$W_0 + \Delta_1$$，在其上单次训练一个全新的能力适配器 $$\Delta_{\mathrm{cap}}$$。训练沿用 Stage 1 的教师强制 AnyFlow 目标，且必须在能力样本中混入不带附加条件（$$A_k = \emptyset$$）的普通基础片段，防止模型在无指令时产生多余幻觉、确保基础导航画质不退化。训练完成后，将该适配器直接挂载到固定的 Stage 2 四步学生模型上即可投入推理：



{% raw %}$$W_{\mathrm{deploy}} = W_0 + \Delta_2 + \Delta_{\mathrm{cap}}$${% endraw %}



其中 $$W_0$$ 为冻结主干，$$\Delta_2$$ 提供四步长程滚出稳定性，$$\Delta_{\mathrm{cap}}$$ 负责响应新增的交互条件。这样一来，扩展新能力既不需要重新训练专属双向教师，也省去了高成本的 DMD 重蒸馏，使世界模型<span class="hl hl-green">从耦合的单体流水线转变为可按需挂载的模块化基座</span>。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">免重蒸馏组合的底层前提</strong></div>
  <p class="article-callout__body">能力 LoRA 与蒸馏增量共享同一因果初始化锚点，使采样加速与条件控制得以解耦。工程上只需训练一次基座蒸馏模型，后续新交互能力即可按需热插拔。</p>
</aside>

<img src="/images/2612.39765v1/fig_02.webp" alt="共享基座三阶段训练与能力迁移框架：经双向控制、教师强制因果训练与少步蒸馏后，新增能力适配器无需重蒸馏即可直接挂载。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*共享基座三阶段训练与能力迁移框架：经双向控制、教师强制因果训练与少步蒸馏后，新增能力适配器无需重蒸馏即可直接挂载。*

## 即插适配器设计

既然能力适配器能直接从教师强制阶段迁移至四步学生模型，剩下的核心问题便是如何把具体交互需求转化为无侵入的条件注入。针对文本触发事件与长程场景记忆，系统分别设计了 Event LoRA 与 Memory LoRA：


| 适配器 | 增量数据 | 条件注入机制 | 历史与隔离策略 |
| :--- | :--- | :--- | :--- |
| **Event LoRA** | 1.24 万事件片段（混入普通片段） | 起始块注意力可见性掩码 | 事件 token 不入 KV 缓存，多事件按需替换 |
| **Memory LoRA** | 3.3 千全景重访序列（1:1 混合） | 视角重叠与位姿检索 + PRoPE | 固定时间 RoPE（$$-1$$）+ 因果掩码隔离 |

### 按需加载流式事件

文本事件控制需同时解决“变什么”与“何时变”。前置诊断发现，<span class="hl hl-red">仅靠文本时间戳提示在四步学生模型中完全失效</span>（12 项探针均未准时触发）。为此，Event LoRA 在 6.7 万基础数据上混入 1.24 万条手部交互与想象事件片段，同时保留约半数无事件片段防止空闲期产生幻觉；时机控制则交由结构化注意力掩码完成。

事件文本经冻结编码器转为 token 集合 $$E$$，仅读取共享条件 $$C$$ 与自身（$$\mathcal{V}(E)=C\cup E$$），且禁止 $$C$$ 读取 $$E$$。若事件在块 $$k_e$$ 触发，当前块 $$X_k$$ 的可见范围便按块号切换：



{% raw %}$$
\mathcal{V}(X_k) = \begin{cases}
\mathcal{V}_0(X_k), & k < k_e \\
\mathcal{V}_0(X_k) \cup E, & k \ge k_e
\end{cases}
$${% endraw %}



其中 $$\mathcal{V}_0(X_k)$$ 为基础因果可见范围。由于触发前计算图与无事件状态完全一致，历史画面无需重算即可在任意块边缘插入事件。

多事件流采用按需替换策略：新事件到达起始块时卸载旧事件并复用同一槽位，事件 token 始终不入 KV 缓存，单块开销恒定。已完成变化（如积雪、光照切换）经由滚动视频 KV 缓存 $$H$$ 自然延续；8 组多事件对比显示，该策略胜出或打平 6 组，而保留全部历史事件 token 的累积做法无一胜出，常导致动作重复或同一物体冲突修改。

### 几何检索场景记忆

长程漫游中，最近 5 块的滚动 KV 缓存无法覆盖相机离开较久的区域。Memory LoRA 基于 3.3 千条（3,282 条）静态与移动全景图渲染的重访序列（与基础片段 $$1:1$$ 混合），让模型在视角折返时找回旧景。

每完成一块，其 5 个潜变量帧连同相机位姿便存入潜变量库 $$\mathcal{B}$$。生成新块时，系统在超出最近 5 块窗口的历史中做几何筛选：在查询相机视锥内采样 256 个点，以落入候选帧视野的重叠比例扣除相机距离与光轴夹角惩罚，挑出最多 5 个高分历史帧作为记忆 token $$M$$。

这些干净视频 token 直接注入注意力，<span class="hl hl-blue">无需独立记忆编码器、可学习检索器或显式 3D 重建</span>。它们共享固定时间旋转位置编码（RoPE）索引 $$-1$$ 以屏蔽生成先后，同时保留空间坐标并借 PRoPE 表达相对相机位姿。访问权限上，当前块读取 $$M$$ 与 $$H$$，但 $$M$$ 仅能读取 $$C$$、自身与更早历史，$$C$$ 对 $$M$$ 不可见，且训练期不同查询块的记忆组互相隔离，严防未来目标泄漏。在 Orbia 长程基准上，挂接 Memory LoRA 的四步学生模型总分达 81.41（排名第一），持久性（Persistence）指标较无记忆四步基线（SolarWM-H3）从 70.28 升至 79.89。

<img src="/images/2612.39765v1/fig_06.webp" alt="场景记忆重访定性对比：从相同初始帧出发，相机历经初访、偏离探索与折返重访，验证几何检索记忆对历史场景的一致性还原。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*场景记忆重访定性对比：从相同初始帧出发，相机历经初访、偏离探索与折返重访，验证几何检索记忆对历史场景的一致性还原。*

## 实时推理的工程边界

将采样压缩至 4 步，只是拿到了实时交互的入场券。要在 33B 参数、50 层 Transformer 的主干上跑出流畅帧率，算子调度与解码延迟同样必须压低。稳态推理时，每个块生成 17 帧（5 个潜变量），需经历 4 次去噪前向与 1 次 KV 缓存刷新。在默认急切执行（Eager Execution）下，大量归一化、激活与张量重排带来的 Python 调度和显存读写开销，会把单块耗时拖到 2,396.5 ms，折合仅 7.1 FPS。

针对这一瓶颈，推理侧分四步压缩 DiT 耗时：先以 `torch.compile` 全图编译（`fullgraph=True`）融合跨层算子，将单块耗时降至 1,036.6 ms；再按条件、音频与视频查询组挑选最优注意力后端，复用去噪步间不变的中间计算，最后通过 CUDA Graph 重放去噪与 KV 刷新过程。四重优化叠加，DiT 单块耗时压至 539.9 ms，等效吞吐升至 31.5 FPS。配合单潜变量流式 VAE 解码器，系统无需等待后续块的潜变量即可逐段输出画面，在 768×1344 分辨率下达成 24.4 FPS 串行稳态吞吐，后端动作首帧延迟从 6.90 s 降至 0.58 s。


| 推理阶段（768×1344，17 帧/块） | 单块耗时 / 首帧延迟 | 等效吞吐 | 关键优化手段 |
| :--- | :--- | :--- | :--- |
| DiT 原始急切执行 | 2,396.5 ms | 7.1 FPS | 4 步去噪 + 1 次 KV 刷新 |
| DiT 全模型图编译 | 1,036.6 ms | 16.4 FPS | TorchInductor 全图算子融合 |
| DiT 四阶段优化完成 | 539.9 ms | 31.5 FPS | 后端优选 + 步间复用 + CUDA Graph |
| DiT + 流式 VAE 端到端 | 首帧 0.58 s（原 6.90 s） | 24.4 FPS | 单潜变量流式解码，无需等待后续块 |

不过，这套轻量化范式依然存在清晰的工程边界。其一，精简训练高度依赖前置数据引擎的筛选质量——用不足 5% 的语料承担全部监督，一旦相机位姿估计、动态质检或音画对齐混入噪声，<span class="hl hl-red">小规模数据的抗干扰余量远不如海量混训</span>。其二，尽管单步注意力读取的缓存窗口与检索槽位有界，但历史潜变量记忆库仍会随滚出时长线性增长，超长时程交互下势必触及存储与检索开销上限。其三，流式事件受限于单活跃槽位约束，必须在新事件抵达时严格替换旧词元，才能避免动作重复或状态冲突；同时触发粒度被锁定在 17 帧（约 0.71 s）的块边界上，既难以实现亚块级瞬时响应，也无法在未引入组合监督前对同一物体叠加并发编辑。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">轻量化范式的三重落地约束</strong></div>
  <p class="article-callout__body">5% 精筛数据放大了前端清洗噪声的破坏力；超长交互下潜变量记忆库仍会线性膨胀；单槽位块级事件切换也制约了亚秒级响应与多事件并发编辑。</p>
</aside>
