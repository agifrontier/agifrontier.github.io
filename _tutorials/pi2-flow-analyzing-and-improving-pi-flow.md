---
layout: default
title: "π²-Flow：长跳跃下教师失灵，渐进蒸馏1-2步追平DMD"
seo_title: "π²-Flow：长跳跃下教师失灵，渐进蒸馏1-2步追平DMD"
description: "针对扩散模型少步蒸馏的画质与多样性权衡，π²-Flow 揭示长跳跃将学生推入教师失灵区这一症结，借助两阶段渐进蒸馏在 Qwen-Image 与 Wan2.1 的 1–4 步生成中追平 DMD 画质并保留更高多样性。"
arxiv_id: "2612.15428"
paper_published: "2026-12-09"
published_at: "2026-12-14T13:15:08.250880+08:00"
topics:
  - "模型优化"
tags:
  - "Diffusion Model Distillation"
  - "Distribution Matching Distillation (DMD)"
  - "Few-Step Generation"
  - "Jump-Length Curriculum"
  - "Number of Function Evaluations (NFE)"
  - "On-Policy Distillation"
related_tutorials:
  - "inpainting-guided-policy-optimization-for-diffusion-large-language-models"
  - "joyai-video-edit-real-time-open-ended-video-editing-with-autoregressive-diffusio"
  - "alayaworld-interactive-long-horizon-world-modeling-full-technical-report"
  - "sead-competence-aware-on-policy-distillation-via-entropy-guided-supervision"
---

<p class="paper-original-title" lang="en">$$\pi^2$$-Flow: Analyzing and Improving $$\pi$$-Flow</p>

扩散模型少步蒸馏长期困于画质与多样性的权衡，$$\pi$$-Flow 虽能保住多样性，但在 2 步生成时画质明显掉队。新方法 $$\pi^2$$-Flow 揭示，症结在于长跳跃会把学生推入教师模型的失灵区；借助两阶段渐进蒸馏，它在 Qwen-Image 与 Wan2.1 的 1–4 步生成中追平 DMD 画质，同时保留了更高的样本多样性。

> ArXiv URL：https://arxiv.org/abs/2612.15428

### 少步蒸馏的路线之争，以及 $$\pi$$-Flow 的未解难题

图像与视频扩散模型在生成质量上已经非常成熟，但动辄几十步的迭代去噪让推理成本居高不下。为了把采样步数（NFE，函数评估次数）压到 4 步甚至 1–2 步，少步蒸馏逐渐分化出两条主流技术路线。

第一条路线是**分布匹配蒸馏**（Distribution Matching Distillation, DMD）。它不强求学生模型一步步复刻教师的去噪轨迹，而是直接借助冻结教师与辅助假分数网络（fake score network）之间的分数差，去最小化学生与教师输出分布的逆向 KL 散度（reverse-KL divergence）。DMD 在大规模文生图与视频模型上屡试不爽，画面锐度与视觉美感极高；但逆向 KL 天生具有“寻模”（mode-seeking）倾向，容易把多样化的生成结果坍缩到少数高概率样本上，同时训练阶段还得额外维护一个辅助分数网络。

第二条路线是**流映射蒸馏**（flow-map distillation），目标直截了当：让学生用很少的步数直接拟合教师的概率流常微分方程（probability-flow ODE）轨迹。由于忠实还原了教师轨迹，这类方法天然能保住样本多样性，也无需辅助判别器或分数网络。然而，传统的欧拉自蒸馏（ESD）与拉格朗日自蒸馏（LSD）在求导时依赖雅可比向量积（Jacobian-vector products, JVPs），一旦放到十亿乃至百亿参数的图像和视频骨干网络上，计算开销与训练不稳定性立刻成为瓶颈。

此前提出的 $$\pi$$-Flow 巧妙绕开了 JVP 难题。它不再直接对流映射求导，而是让学生在源状态 $$(x_s, s)$$ 做一次前向传播，输出一条随时间变化的速度策略（velocity policy）$$\pi = f_\theta(x_s, s)$$，再利用在线策略蒸馏（on-policy distillation）去模仿教师速度。凭借无需 JVP 的优势，$$\pi$$-Flow 及其后续参数化变体（如 SMD 和 PDD）很快在大型图像与视频模型上跑通。

可问题随之浮现：在视觉质量上，$$\pi$$-Flow 依然落后于 DMD，而且一旦把步数压缩到 2 NFE，这种差距会急剧拉大。从 4 步减到 2 步，意味着每一步必须在去噪轨迹上跨越更长的距离。为什么同样是模仿教师轨迹，$$\pi$$-Flow 一到“长跳跃”就会显著掉点？

### 症结不在学生，而在教师的“状态依赖可靠性”

$$\pi^2$$-Flow 论文的核心贡献，首先在于把 $$\pi$$-Flow 长跳跃失败的根因扒了出来。在 $$\pi$$-Flow 的训练循环中，学生从状态 $$x_s$$ 出发，沿着自己预测的策略 $$\pi$$ 积分推演到一个中间状态 $$\hat{x}_t$$，随后在这个学生自己走出来的状态点上查询教师的速度 $$v_\phi(\hat{x}_t, t)$$，并要求学生策略 $$\pi(\hat{x}_t, t)$$ 向其对齐。

这套机制本质上属于模仿学习里的 DAgger 范式。DAgger 之所以有效，隐含着一个极强的前提：无论学生自己跑偏到什么状态，专家（教师）都能在那个位置给出正确的纠偏信号。但论文作者指出，扩散模型作为教师并不满足这一前提。扩散教师只在靠近自身去噪轨迹的区域内是可靠的；一旦查询点落入远离教师轨迹的分布外（OOD）区域，教师给出的速度监督就会迅速失效。作者将这一现象命名为**状态依赖的教师可靠性**（state-dependent teacher reliability）。

<img src="/images/2612.15428v1/31da85c200bb7bf3259d1f75c58d719920d468d6ab1c251eafd64520122c1e6b_fig_01.webp" alt="状态依赖的教师可靠性与π²-Flow框架示意" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

跳跃长度 $$\lvert s - t \rvert$$ 恰好把这一缺陷成倍放大了。因为状态 $$\hat{x}_t$$ 是通过将学生策略 $$\pi$$ 在区间 $$[t, s]$$ 上积分得到的，学生预测与教师速度之间的任何微小偏差，都会随着跳跃长度的增加不断累积。短跳跃时，$$\hat{x}_t$$ 仍贴近教师轨迹，教师给出的监督准确有效；长跳跃时，尤其是训练初期学生尚未学好时，误差累积会把 $$\hat{x}_t$$ 甩出安全区。

为了验证这一判断，作者做了一个非常直观的诊断实验：让刚初始化的学生从纯噪声（$$s=1$$）出发，单步跳跃到不同时刻 $$t$$ 得到 $$\hat{x}_t$$，再把剩下的 $$[0, t]$$ 区间交给引导教师（guided teacher）继续积分跑完，最后观察生成视频的质量。实验结果一目了然：当跳跃较短时，教师几乎能无损接管并还原出干净视频；但随着跳跃长度拉大，教师的续写质量断崖式下跌，最终彻底崩坏。这说明，当长跳跃把 $$\hat{x}_t$$ 带偏到一定程度后，连教师自己都无法从那里救回正常画面，此时强行让学生去拟合 $$v_\phi(\hat{x}_t, t)$$，无异于用错误答案给学生做监督。

<img src="/images/2612.15428v1/8050329400b25df82cbfcdf611f1d755df66c2cdcae0d5e5b26627773d883834_fig_02.webp" alt="不同跳跃长度下扩散教师的可靠性变化" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

这一诊断直接确立了后续方法的设计铁律：在线蒸馏要想奏效，必须始终把学生的查询点 $$\hat{x}_t$$ 留在教师的可靠区域内；而当步数少到无论如何都无法保证查询点不偏离时，就必须果断放弃查询速度教师。基于此，作者提出了两阶段渐进蒸馏框架 $$\pi^2$$-Flow（progressive $$\pi$$-Flow）。

### 第一阶段（4 NFE）：课程学习与动作加权缺一不可

在第一阶段，$$\pi^2$$-Flow 的目标是先把 4-NFE 模型训到足够扎实。为了防止学生一上来就在长跳跃上撞墙，框架引入了三项紧密咬合的机制。

首先是**引导初始化**（guided initialization）。学生网络通常从无引导的基础模型启动，而目标教师 $$v_\phi$$ 带有无分类器引导（CFG）以及可选的跳层引导（skip-layer guidance）。如果让在线 $$\pi$$-Flow 同时承担“吸收引导信息”和“学习流映射跳跃”两项任务，收敛会明显变慢。因此，在进入第一阶段之前，框架先通过标准的知识蒸馏（KD），直接用加噪样本 $$x_t = (1-t)x_0 + t x_1$$ 让学生把引导教师的速度场吸收下来，实现两类学习目标的解耦。

进入 4-NFE 在线蒸馏后，核心改动是**跳跃长度课程**（jump-length curriculum）。标准 $$\pi$$-Flow 在四个时间段内会直接均匀采样任意长度的跳跃，学生刚起步就要面对整段长度 $$\Delta_{\max}$$ 的长跳跃。$$\pi^2$$-Flow 则用训练进度 $$\mathrm{iter} / \mathrm{total_iter}$$ 去动态限制最大跳跃长度。训练初期，学生只被允许迈出小碎步，确保查询点 $$\hat{x}_t$$ 紧贴教师轨迹；随着策略在短跳跃上逐渐精准，采样范围再平滑扩张到完整分段。前述诊断实验中的蓝色曲线证实，经过课程训练后，学生在整个 4-NFE 分段上的查询点都能稳稳停留在教师可靠区内。

不过，课程学习顺带制造了一个新隐患：长跳跃直到训练中后期才被放开，总体采样频次远低于短跳跃，容易欠拟合。为了修补这种不平衡，作者引入了 **$$\Delta\sigma$$ 动作加权**（$$\Delta\sigma$$ action weighting）。在偏移噪声调度下，教师的离散步长 $$\Delta\sigma_k = \sigma_k - \sigma_{k+1}$$ 会随着从 $$s$$ 到 $$t$$ 的跳跃拉长而增大。用 $$\Delta\sigma_k$$ 为每个查询时刻加权，从 DAgger 视角看，相当于让学生去匹配教师的单步位移（即动作 $$\Delta\sigma_k v_\phi$$），而不是原始速度 $$v_\phi$$。由于最后一个分段临近 $$t=0$$ 时 $$\Delta\sigma_k$$ 会变得过大，框架在该分段主动关闭了课程与加权。

消融实验揭示了一个颇具启发性的细节：在 Wan2.1-1.3B 上，去掉引导初始化或去掉“课程 + $$\Delta\sigma$$ 加权”都会拉低 VBench 指标；更关键的是，如果只开跳跃长度课程而不加 $$\Delta\sigma$$ 权重，或者只加 $$\Delta\sigma$$ 权重而不开课程，效果竟然还不如最朴素的均匀采样。这说明两者并非简单的叠加技巧，而是必须成对出现的互补机制——课程负责把长跳跃推迟到学生羽翼丰满之后，而动作加权则确保这些姗姗来迟的长跳跃获得足够的话语权。

### 第二阶段（1–2 NFE）：告别速度教师，用 64 条固定轨迹破局

当目标进一步压榨到 1–2 NFE 时，单步跨越的时间区间实在太长。消融实验表明，哪怕套上第一阶段的跳跃长度课程，直接用在线 $$\pi$$-Flow 训练 2-NFE 学生，效果依然显著落后。原因很简单：在如此极端的步长下，学生推演出的中间状态 $$\hat{x}_t$$ 终究还是会滑出教师的可靠区。

$$\pi^2$$-Flow 的应对方式非常干脆：在第二阶段彻底不再查询原始速度教师 $$v_\phi$$，而是借鉴**渐进自蒸馏**（progressive self-distillation, PSD）的思想，把第一阶段训好的 4-NFE 模型冻结作为新教师 $$\pi^T$$，训练 2-NFE 学生 $$\pi^S$$ 把教师的两小步合并成一大步（1-NFE 则是把完整的四步轨迹压缩进单步）。

这里还藏着一个工程与数学上的优雅简化。在 SMD 和 PDD（离散速度策略 DV）等现代 $$\pi$$-Flow 参数化中，速度策略 $$\pi(\tau)$$ 仅依赖于时间 $$\tau$$，而不依赖中间状态 $$x_\tau$$。这意味着在第二阶段模仿 4-NFE 教师轨迹时，学生根本不需要自己做 rollout 去访问中间状态，优化目标直接退化为在各个动作区间 $$\Delta\sigma$$ 上对齐累计位移。学生只需在初始噪声和 4-NFE 轨迹中点做出预测，就能直接向冻结教师的轨迹靠拢。

但真正让第二阶段实现质变的，是一个反直觉的训练策略。按常规思路，蒸馏轨迹时每一步都采样全新的提示词和随机噪声，数据越丰富泛化应该越好。可作者实测发现，每次更新都用全新轨迹时，第二阶段的训练损失很快就会陷入平台期，2-NFE 的生成质量始终上不去。

于是，作者转而采用了一种极度克制的做法：在训练开始前，用冻结的 4-NFE 模型预先生成一小批**固定的教师轨迹集合**（在视频消融实验中仅包含 64 条轨迹），随后在每一步训练中都在这个固定集合上执行全批量（full-batch）更新。结果令人意外：训练损失不再停滞，而是稳步下降；更重要的是，这套看似“死磕小数据集”的优化方式，在完全未见过的测试提示词上大幅抬高了 2-NFE 的视觉质量。虽然相比使用全新轨迹，固定集合会让 2-NFE 的样本多样性出现温和回落，但即便如此，其多样性依然稳压同步数的 DMD 基线。

### 图像与视频双线验证：画质追平，多样性守住底线

为了证明 $$\pi^2$$-Flow 不绑定于某一种特定网络或策略写法，论文横跨文生图与文生视频两大任务，分别测试了两种截然不同的 $$\pi$$-Flow 参数化方案：在 1024×1024 分辨率的 Qwen-Image 上采用 SMD 策略，并在 81 帧、832×480 分辨率的 Wan2.1-1.3B 与 Wan2.1-14B 视频模型上采用 PDD 的离散速度（DV）策略。

在 Qwen-Image 文生图评测中，对比对象囊括了分布匹配路线的 DMD2、TwinFlow，以及 $$\pi$$-Flow 路线的原版 $$\pi$$-Flow、SMD 和 PDD。跨越 4 NFE、2 NFE 乃至极限的 1 NFE，基于 SMD 构建的 $$\pi^2$$-Flow 在 OneIG-Bench、DPG-Bench、GenEval、HPSv2.1 和 PickScore 等绝大多数基准上全面领先此前的 $$\pi$$-Flow 变体，并且超越了 DMD2 与 TwinFlow。视觉定性对比同样显示，无论是 4 步、2 步还是单步出图，$$\pi^2$$-Flow 都能保持清晰的细节结构与连贯的图文对齐，没有出现低步数下常见的纹理糊化或构图崩坏。

<img src="/images/2612.15428v1/827cae9d0c703b94dbf8a97aef472d6cf4feac55430c859565091359ef5fadb2_fig_03.webp" alt="Qwen-Image在4步与2步生成上的定性对比" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

<img src="/images/2612.15428v1/9591ee2d8c80b93d3ba99ebacb241f43318f1ce66d63af145439dafb16d36b0c_fig_04.webp" alt="Qwen-Image在1步生成上的定性对比" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

在更具挑战性的视频生成任务 Wan2.1 上，$$\pi^2$$-Flow 的表现同样经受住了规模检验。在 1.3B 模型上，无论 4 NFE 还是 2 NFE，$$\pi^2$$-Flow 都拿下了 VBench 总分（Total）与画质分（Quality）的双料第一，不仅击败了 PDD 和 SMD，还超越了 rCM 与 AnyFlow 等 DMD 路线强手。在 14B 大模型上，$$\pi^2$$-Flow 在 4 步和 2 步下均取得了最高的 VBench 画质分与动态幅度（dynamic degree），总分则与 DMD 基线持平或极为接近，全面领先所有 $$\pi$$-Flow 系方法。

<img src="/images/2612.15428v1/679d6482eec49dc77688f3260a9b7a9edd437c42ac0428a8a3b413133ea38576_fig_05.webp" alt="Wan2.1-1.3B在4步与2步视频生成上的定性对比" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

最能体现 $$\pi^2$$-Flow 价值的地方在于样本多样性。论文在 Wan2.1 上用 5 个随机种子生成视频，计算同一提示词下视频在 V-JEPA 2 和 VideoMAE V2 特征空间中的两两余弦距离与 L2 距离。结果显示，由于直接蒸馏轨迹而非优化寻模损失，$$\pi^2$$-Flow 在 1.3B 和 14B 两个尺度上的样本多样性都明显高于 DMD 基线；在 Qwen-Image 上，它同样在 4 步时超过 DMD2，并在 1 步时拿到全场最高多样性，没有在极低步数下发生模式坍缩。

<img src="/images/2612.15428v1/2c8ac356617b63586e1610f49a226f8dc309327c3d3d9543c56157aac9022113_fig_06.webp" alt="Wan2.1-1.3B在不同随机种子下的样本多样性对比" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

### 边界在哪里？对少步蒸馏的后续启示

论文并没有掩饰新方法的短板，而是把两处尚未完全解决的局限摆在了台面上。第一，尽管 $$\pi^2$$-Flow 在 Wan2.1 上拿到了最高的 VBench 画质分与动态表现，但它的语义分（Semantic）依然落后于 DMD 类基线，这一差距在 14B 模型上尤为明显。换言之，纯轨迹模仿虽然把画面质感和运动自然度拉到了顶尖水准，但在复杂语义指令的精准贴合上，分布匹配目标似乎仍保有某种独特优势。第二，在视频模型的第二阶段，借助固定轨迹集合换取 2-NFE 画质跃升的同时，样本多样性相比 4-NFE 模型确实出现了一定折损。如何在不牺牲 4-NFE 原有多样性的前提下，把 2-NFE 甚至 1-NFE 的语义对齐同步拉齐，仍是留给后续研究的开放问题。

即便带着这些边界，$$\pi^2$$-Flow 的意义依然相当清晰。它打破了“流映射蒸馏在 1–2 步下天生画质不如 DMD”的刻板印象，证明真正的瓶颈不在于轨迹模仿本身的能力上限，而在于直接套用在线模仿学习范式时忽略了扩散教师的几何边界。当训练过程被严格约束在教师可靠区内，无需维护昂贵的辅助分数网络、也不必承受严重的模式坍缩，大模型少步蒸馏依然可以走出一条兼顾高画质与高多样性的务实路径。
