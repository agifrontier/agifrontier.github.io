---
layout: default
title: "Frame Attention：不丢长尾而是模板重建，视频扩散提速5.3倍"
seo_title: "Frame Attention：不丢长尾而是模板重建，视频扩散提速5.3倍"
description: "针对视频扩散 Transformer 长序列注意力开销高且稀疏丢弃易损细节的痛点，Frame Attention 仅用约 10% 精确计算结合离线模板重建其余区域，在 Wan2.1 等模型实现 5.3 倍算子加速与 1.7 倍端到端提速。"
arxiv_id: "2612.16349"
paper_published: "2026-12-10"
published_at: "2026-12-14T13:15:08.250880+08:00"
topics:
  - "多模态&视觉"
  - "模型优化"
tags:
  - "Attention Mass Estimation"
  - "Block Routing"
  - "Frame Attention"
  - "Frame-Aware Attention"
  - "Per-Head Spatial Attention Templates"
  - "Regional Attention Decomposition"
related_tutorials:
  - "trainable-log-linear-sparse-attention-for-efficient-diffusion-transformers"
  - "spade-an-input-adaptive-sparse-attention-engine-for-fast-video-diffusion-models-"
  - "sigmoid-head-for-quality-estimation-under-language-ambiguity"
  - "optimizing-mixture-of-block-attention"
---

<p class="paper-original-title" lang="en">Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion</p>

视频扩散 Transformer 在长序列生成中受困于高昂的注意力计算开销，而现有稀疏方法直接丢弃未选中区域的做法往往损失背景与细节。针对这一瓶颈，新提出的 **Frame Attention** 利用视频帧内空间注意力的高度规律性，仅用约 10% 的精确计算配合离线校准模板重建其余区域，在 Wan2.1、LTX-Video 与 33B 参数的 MiniMax-H3 上均取得最接近稠密注意力的生成效果，并实现 5.3 倍算子加速与 1.7 倍端到端提速。

> ArXiv URL：https://arxiv.org/abs/2612.16349

在 Wan、CogVideoX 和 HunyuanVideo 等视频扩散模型中，一段 81 帧的 480p 视频在潜空间中就对应 32,760 个时空 Token，全注意力（Full Attention）占据了绝大部分算力消耗。由于视频注意力本身高度集中，SparseVideoGen、VMoBA 等块稀疏方法选择只对少量重要块计算 Softmax，将剩余块直接舍弃。

这种“硬丢弃”策略背后隐藏着一个常被忽视的代价。在 Wan 模型中，10% 的计算预算平均只能覆盖约 67% 的注意力总权重，意味着近三分之一的注意力落在未选中块上。硬稀疏化在丢弃这部分权重后，会在保留块上重新归一化，把本属于长尾区域的权重强行转移给高权重块，最终导致画面背景结构丢失、局部纹理失真。

## 拆解稀疏盲区：从硬丢弃到区域混合视角

为了看清未选中区域究竟该如何处理，研究者借鉴 FlashAttention 等分块算子的在线 Softmax 机制，提出了一种“区域级混合输出”的统一视角。对于任意查询向量 $$\mathbf{q}$$，如果把键（Key）划分为若干互不相交的区域 $$\{\mathcal{R}_r\}$$，稠密注意力的输出可以被精确拆解为两个独立因子的乘积之和：




{% raw %}$$\mathbf{o} = \sum_{r} \pi_r (\mathbf{\rho}_r \mathbf{V}_r)$${% endraw %}



这里的 $$\pi_r$$ 是区域注意力质量（Regional Attention Mass），决定区域 $$r$$ 整体分到多少注意力；$$\mathbf{\rho}_r$$ 则是区域内部归一化后的条件分布，决定这些注意力在区域内部如何分配。

这一分解把现有稀疏注意力方法放进了同一个坐标系。以 Radial Attention 和 VMoBA 为代表的硬稀疏方法，本质上是把未选中区域的权重直接置零，设选中区域覆盖的总质量为 $$\alpha$$，这种做法引入的注意力图 $$L_1$$ 误差恰好为 $$2(1-\alpha)$$——被丢掉的尾部与被强行抬高的保留块各贡献一半。另一条路线如 SLA（Sparse-Linear Attention），则试图引入一条独立的线性注意力分支，用低秩核函数近似未选中区域，但线性核并未利用视频 Token 在帧内特有的空间几何结构。

<img src="/images/2612.16349v1/3bd5ea73947d66f547ae5b62e19191c3b39d2d4c4886db09d017f6689fcf346a_fig_01.webp" alt="不同稀疏方法对未选中区域的处理方式对比" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

理想的稀疏近似应当保留未选中区域的贡献，只以极低成本近似其内部空间分布。问题在于，如果不做 Token 级别的显式交互，这部分内部空间分布从何而来？

## 视频注意力的隐藏规律：跨帧复现的空间模板

答案藏在视频模型预训练形成的空间结构里。如果把每一个完整的键帧（Key Frame）视作一个区域，查询 $$\mathbf{q}$$ 对第 $$f$$ 帧的注意力就可以拆成帧级权重 $$\pi_f$$ 和帧内空间分布 $$\mathbf{\rho}_f$$。

对预训练 Wan 模型的实测揭示了一个出人意料的现象：尽管同一个查询分配给不同时间帧的权重 $$\pi_f$$ 差异巨大，但只要在每个键帧内部单独归一化，其空间分布 $$\mathbf{\rho}_f$$ 在不同帧之间却呈现出高度一致的几何形态。更关键的是，这种空间形态具有强烈的“头特异性”（Head-Specific）——不同注意力头各司其职，有的关注局部邻域，有的呈现条带或全局衰减，而同一个头的空间模式不仅跨越时间帧保持稳定，甚至在更换完全不同的输入视频提示词后依然稳固复现。

<img src="/images/2612.16349v1/d20ff3a31725bb9c27723f43ed8f9a8c67a8d070c336ed061651c84eb3856f54_fig_02.webp" alt="预训练 Wan 模型中跨帧共享的空间注意力模板" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

量化分析印证了这一规律的强度。在预训练 Wan 中，仅凭其他输入样本离线校准出的“每头专属模板”，相比均匀分布可将平均条件 KL 散度（Conditional KL Divergence）降低 66.3%，拟合精度远超跨头借用模板或空间打乱后的对照组。论文还验证了去噪时间步的影响，发现为每个去噪步单独校准模板几乎没有额外收益，这意味着每一层、每一个注意力头只需离线校准并固定一张非负行归一化模板 $$\mathbf{S} \in \mathbb{R}_{\ge 0}^{M \times M}$$（$$M$$ 为单帧空间 Token 数），即可在推理时反复使用。

从理论上看，在质量加权 KL 散度目标下，最优的共享模板就是注意力的空间边缘分布，其不可消除的残差恰好等于空间位置与帧身份之间的互信息。由于模板无法捕捉极少数帧特有的局部动态变化，最合理的架构分工便水到渠成：将算力集中在最核心的动态区域做精确计算，用离线模板接管其余本该被丢弃的长尾区域。

## 双分支架构与跨帧计算复用

**Frame Attention** 正是基于这一分工构建的双分支机制，将块级精确注意力与模板重建融为一体，并通过定制的 Triton 算子实现硬件级加速。

在路由与精确分支上，如果直接按整帧池化来打分，会抹平帧内局部的细粒度交互。因此，模型将每一帧进一步划分为更小的空间块，利用均值池化后的查询块 $$\bar{\mathbf{q} }$$ 与键块 $$\bar{\mathbf{k} }_r$$ 计算路由得分，筛选出预算内最重要的若干块执行精确 Softmax 注意力，输出 $$\mathbf{o}_{\mathrm{ex} }$$。考虑到视频扩散模型中部分注意力头存在类似大语言模型的“注意力汇聚”（Attention Sink）现象——习惯将大量权重压在第一帧潜特征上，路由策略会从总预算中为这类头预留少量第一帧槽位，确保基础语义不漂移。

在模板重建分支上，未选中区域的价值聚合过程展现了极为巧妙的计算复用。对于任意未选中块 $$r=(f, a)$$，先将对应注意力头的固定模板 $$\mathbf{S}$$ 裁剪到该块的空间位置 $$I_a$$ 并重新行归一化，得到局部模板 $$\mathbf{S}_a$$，再对块内的值向量（Value）做一次加权汇总：$$\mathbf{B}_r = \mathbf{S}_a \mathbf{V}_r$$。由于模板 $$\mathbf{S}_a$$ 只取决于空间坐标，与查询 Token 位于哪一帧完全无关，因此每个键块的汇总结果 $$\mathbf{B}_r$$ 在一次注意力调用中只需计算一次，就能被所有时间帧上的查询直接共享。

这一特性彻底压低了重建分支的开销。设视频包含 $$F$$ 帧、每帧 $$M$$ 个空间 Token、头维度为 $$d$$，稠密注意力的复杂度为 $$\mathcal{O}(F^2 M^2 d)$$，而模板分支的计算量仅为 $$\mathcal{O}(F M^2 d)$$，相当于稠密注意力的 $$1/F$$。在 480p 分辨率的 Wan2.1（$$F=21$$）上，整个模板分支的开销不到稠密注意力的 5%，系统总耗时几乎完全由精确分支的稀疏预算决定。

为了把各未选中块的汇总向量 $$\mathbf{B}_r$$ 准确加权，**Frame Attention** 采用了层次化的质量估计方法：先对所有块的路由得分做 Softmax 并在帧内求和，得到依赖当前输入的帧级权重 $$\widehat{\pi}_f$$；再借助离线模板的空间先验，把帧级权重细分到帧内各个未选中块，归一化后聚合得到模板分支输出 $$\mathbf{o}_{\mathrm{tpl} }$$。最后，考虑到不同查询落在选中块之外的权重比例各不相同，模型引入了一个依赖当前查询隐藏状态 $$\mathbf{h}$$ 的轻量级可学习门控 $$g(\mathbf{h}) = \sigma(\mathbf{w}^\top \mathbf{h} + b)$$，动态融合两路输出：




{% raw %}$$\mathbf{o} = (1 - g(\mathbf{h})) \mathbf{o}_{\mathrm{ex}} + g(\mathbf{h}) \mathbf{o}_{\mathrm{tpl}}$${% endraw %}



从误差界来看，如果区域质量估计准确，模板重建引入的注意力图 $$L_1$$ 误差为 $$\sum_{r \notin \Omega} \pi_r \|\mathbf{\rho}_r - \mathbf{S}_r\|_1$$。由于任意两个概率分布之间的 $$L_1$$ 距离上限为 2，只要模板具备一定的空间预测能力，其近似误差就严格优于硬丢弃的 $$2(1-\alpha)$$。

## 从 1.3B 到 33B：精度与速度的双重验证

在评估模型生成效果前，研究者先在三个训练好的视频模型上直接测量了完整注意力图的近似误差。在 540 个固定查询组成的测试集上，保持路由选中的精确块不变，分别用硬丢弃、线性注意力核、块均值以及每头空间模板填充剩余区域。结果显示，尽管离线模板在块内分布上完全不依赖当前查询和键的动态交互，其全图误差却在三个模型上均居最低，比线性注意力核低出 15% 到 17%。

真正的视频生成评测覆盖了三个量级的骨干网络：Wan2.1-1.3B、LTX-Video，以及参数量高达 33B、生成 5 秒 1280×704 视频的 MiniMax-H3。对比基线包括混合稀疏代表 SLA、块稀疏代表 VMoBA 以及由粗到细的 VSA，所有稀疏方法均作用于全部自注意力层，精确计算预算统一控制在 10% 左右，并与同设置微调的稠密注意力基线（Dense）对照。

在 100 条 EvalCrafter 提示词上，**Frame Attention** 在 Wan2.1 和 LTX-Video 两个模型上的 PSNR、SSIM 和 LPIPS 指标全部领先其他稀疏方法，说明其生成画面最忠实于稠密基线。为了避免传统像素指标与人类观感脱节，评测还引入了多模态大模型裁判（GPT-6.1-sol），从主体、构图、局部细节、光影色彩和时序一致性五个维度进行 0 到 10 分的参考打分。**Frame Attention** 在 Wan 和 LTX-Video 上分别拿到 5.69 和 5.60 分，同样位列稀疏方法第一；在与复现版 SLA2 的 480p 专项对比中，也以 5.69 对 5.30 胜出。

这种高保真度并没有牺牲视频自身的综合质量。在 VBench 综合评分上，**Frame Attention** 在 Wan 上达到 84.94%，在 LTX-Video 上达到 81.69%，均为稀疏方案最高；在 VideoScore2 评测中，也在 Wan 的视觉质量与文本对齐维度以及 LTX-Video 的总分上拔得头筹。当模型规模放大到 33B 的 MiniMax-H3 时，这一优势依然稳固——**Frame Attention** 不仅在相似度和综合质量上全面压过 SLA 与 VMoBA，其 VBench 与 VideoScore2 总分甚至略高于稠密注意力基线。

<img src="/images/2612.16349v1/b2b0a1ebe0ef616f81a37bff865bff35d8d53c5107cbcdd2e195908d304a1fc0_fig_03.webp" alt="MiniMax-H3 与 Wan2.1-1.3B 上的定性生成效果对比" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

从视觉样例可以直观感受到差异：相比其他稀疏方法容易出现的局部变形或构图偏移，**Frame Attention** 在整体场景布局上紧贴稠密参考视频，连眼镜边框、钥匙齿纹这类高频局部细节都得以完整保留。

速度表现同样具有说服力。在单张 H100 GPU、9.4% 精确计算预算下，面对 32K Token 序列（Wan2.1 尺度），包含路由与模板分支在内的 **Frame Attention** 推理速度达到 FlashAttention-2 的 5.3 倍，训练提速 4.0 倍；同条件下 SLA 的推理与训练加速比为 3.5 倍和 2.9 倍，VMoBA 则为 1.8 倍和 3.1 倍。当序列拉长至 128K Token 时，其相对稠密注意力的推理优势进一步扩大到 9.8 倍，训练提速达 4.7 倍。落实到端到端生成，用 Wan2.1-1.3B 生成一段 81 帧 480p 视频仅需 56.7 秒，比稠密基线快 1.74 倍，比 SLA 快 8%，而剩余耗时主要集中在注意力之外的模块（包括 10.3 秒的 VAE 解码）。

消融实验则直接回应了“每头专属模板是否真的必要”的疑问。在 Wan 上同条件重新训练时，如果把每头模板替换成均匀分布，VBench 总分会从 84.94% 跌至 83.94%；如果让同一层的所有头共享一张模板，总分更会下滑至 83.80%，其中语义分降幅最为明显。相比之下，在路由策略上把 Sink-aware 路由换成全局路由或额外保留相邻帧块，最终得分分别在 84.92% 与 84.90%，差距微乎其微。这组对照清楚表明，**Frame Attention** 的核心增益并非来自复杂的路由技巧，而是源于对每个注意力头特有空间结构的精准建模。

## 紧凑表示、跨分辨率迁移与设计转向

除了主实验中的精度与速度，**Frame Attention** 还展现出两项极受工程落地欢迎的特性。

其一是极高的推理期稀疏弹性。无需重新训练，直接调整推理时的稀疏度，**Frame Attention** 在不同稀疏档位下均保持最高 VBench 得分；即便将精确计算压缩到仅剩 5%（即 95% 稀疏度），生成视频在所有稀疏方法中依然最接近稠密基线。

其二是模板的紧凑化与零微调跨分辨率泛化。原始模板需要为每个头存储一张 $$M \times M$$ 的矩阵，不仅随分辨率平方增长，也绑定了固定尺寸。研究者发现，只要将模板改写为查询与键之间“二维相对空间偏移量”的概率分布，存储开销即可大幅压缩，且在 Wan 上直接替换训练好的模板后，VBench 总分几乎纹丝不动，维持在 84.93%。基于这种与绝对尺寸解耦的相对偏移表示，在 480p 下训练的模型可以直接在 720p（1280×704）分辨率上运行，无需任何额外微调就能保持稳定的画面构图与时空连贯性。

<img src="/images/2612.16349v1/c406337691c1129d4f7ae6c9761a784baa884e29948313595bed79efa83bde4a_fig_04.webp" alt="Wan2.1-1.3B 从 480p 到 720p 的零微调跨分辨率迁移效果" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

回顾整个视频稀疏注意力的演进路径，过去绝大多数工作都在回答同一个问题：如何利用视频的时空规律，更聪明地决定“在哪里计算注意力”。**Frame Attention** 迈出了颇具启发性的下一步——它证明视频注意力的内在结构不仅能指导算力分配，更可以用来低成本地重建那些“决定不去计算”的注意力。在长视频与高分辨率生成逐步成为主流的当下，这种“精确聚焦核心、先验补齐长尾”的混合范式，为突破 Transformer 序列长度瓶颈提供了一条兼顾理论简洁性与工程效率的新路径。
