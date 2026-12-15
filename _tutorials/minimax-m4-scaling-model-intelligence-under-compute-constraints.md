---
layout: default
title: "MiniMax-M4：2.74T开源MoE，MSA2与28专家RL破局算力墙"
seo_title: "MiniMax-M4：2.74T开源MoE，MSA2与28专家RL破局算力墙"
description: "面对长程智能体（long-horizon agent）时代日益严峻的显存容量与异构算力瓶颈，MiniMax 推出了总参数 2.74T、单 Token 激活 66B 且支持 1M 上下文的原生多模态开源权重 MoE 模型 MiniMax-M4。"
arxiv_id: "2612.11484"
paper_published: "2026-12-07"
published_at: "2026-12-15T13:15:08.463834+08:00"
topics:
  - "基础模型"
tags:
  - "1M-Token Context Window"
  - "Hardware-Aware Model-System Co-Design"
  - "MFlashKV"
  - "MOPD"
  - "MSA2"
  - "MiniMax-M4"
related_tutorials:
  - "the-art-of-scaling-reinforcement-learning-compute-for-llms"
  - "an-information-theoretic-perspective-on-agentic-system-design"
  - "predicting-task-performance-with-context-aware-scaling-laws"
  - "kimi-k3-open-frontier-intelligence"
---

<p class="paper-original-title" lang="en">MiniMax-M4: Scaling Model Intelligence Under Compute Constraints</p>

面对长程智能体（long-horizon agent）时代日益严峻的显存容量与异构算力瓶颈，MiniMax 推出了总参数 2.74T、单 Token 激活 66B 且支持 1M 上下文的原生多模态开源权重 MoE 模型 MiniMax-M4。通过将硬件感知的稀疏注意力 MSA2 与 MFlashKV 结合，该模型得以在不牺牲延迟的前提下将运行时 KV 缓存直接卸载至 SSD，并借助 28 个领域强化学习专家的多教师在线蒸馏，在六项核心智能体基准上刷新了开源权重模型的最高水平，甚至在昇腾 Ascend 950DT 上跑出了优于 GB300 运行多款更小开源模型的吞吐与延迟表现。

> ArXiv URL：https://arxiv.org/abs/2612.11484

过去一年里，大模型竞争的重心已经从单轮对话转向了动辄消耗数十万 Token 的长程编程、终端操作与跨应用桌面工作流。这一转向不仅让预训练、中训练与强化学习（RL）的算力需求持续攀升，更让推理开销在模型全生命周期中占据了越来越高的比重。当模型参数迈向数万亿级别时，工程团队很快会撞上一堵比纯粹算力更棘手的墙——高带宽内存（HBM）容量墙。在长程智能体任务中，每个活跃请求的轨迹都会不断累积 KV 缓存，迅速吞噬显存空间；而万亿级模型本身的权重又占据了大头，留给并发请求的余量所剩无几。这不仅拖慢了线上服务的吞吐，也直接卡住了模型研发阶段 RL 采样的效率。

MiniMax-M4 的核心思路并不在于盲目堆砌单一旗舰算力，而是通过深度的模型—系统—硬件协同设计（co-design），把训练与推理负载推向不同加速器的功耗墙（power wall），从而把异构算力池里的每一瓦电力都榨干为模型智能。这种策略让 MiniMax 能够同时调动多种硬件加速研发与生产部署，并在开源权重赛道上逼近甚至在部分领域反超闭源前沿模型。

<img src="/images/2612.11484v1/e9d90acf77e519e465e0ffee36027dfeed9f937f5fd6d132a50f50ad0a98443c_fig_01.webp" alt="MiniMax-M4在六项核心智能体基准上的表现与服务效率总览" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

### MSA2：不是单纯少算 Token，而是为硬件算术强度重写注意力

稀疏注意力在直觉上似乎天然能提速，但论文在系统分析中点破了一个常被忽视的工程现实：选更少的 Token 并不必然让注意力变快。在现代加速器上，决定执行耗时的往往不是理论浮点运算量，而是内存搬运开销、矩阵乘加单元（MMA）的瓦片利用率，以及特殊功能单元（SFU）计算指数函数（softmax）的相对瓶颈。如果 KV 数据的复用率不够高，或者为了凑齐矩阵乘法形状而引入大量填充与掩码，稀疏化省下的算力很容易被访存延迟和硬件空转抵消掉。

为此，MiniMax-M4 在所有注意力层全面部署了 MiniMax Sparse Attention 2（MSA2）。MSA2 延续了轻量级索引分支（Index Branch）筛选块、主分支（Main Branch）执行精确 softmax 注意力的双分支范式，但在四个关键设计上彻底向硬件特性靠拢。

最核心的改动是引入了共享 KV 的多查询注意力（MQA）以及无旋转位置编码的值向量。在 MSA2 的主分支中，$$H_q = 128$$ 个查询头共享唯一一个键值头（$$H_{kv} = 1$$），每个 Token 在每层只需缓存一个 $$d_h = 256$$ 维的共享向量 $$\mathbf{c}_j$$。相比初代 MSA，这种设计直接将单 Token 的 KV 显存占用压缩了 $$4\times$$。更重要的是，从屋顶线模型（roofline）来看，当选中的 KV 读取成为主导开销时，算术强度近似满足：



{% raw %}$$I \approx \frac{G}{s_{\mathrm{KV}}}(2d_k + 2d_v)$${% endraw %}



其中 $$G = H_q / H_{kv}$$ 为查询头与键值头之比，$$s_{\mathrm{KV}}$$ 为单 Token 共享 KV 的字节数。将 $$G$$ 拉高到 128，意味着每从显存读入一份 KV 数据，就能支撑 128 个查询头复用计算，不仅把核函数的算术强度拉升了一个数量级以上，还刚好贴合了硬件矩阵单元的形状要求，同时摊薄了 softmax 与反向传播梯度累加的全局通信开销。

在位置编码的处理上，MSA2 展现了对低精度数值稳定性的敏锐洞察。旋转位置编码（RoPE）只作用于每个头的 $$d_R = 64$$ 个维度，将共享向量拆分为旋转子空间 $$\mathbf{c}_j^R$$ 与非旋转子空间 $$\mathbf{c}_j^N$$。如果值向量直接复用旋转后的完整键向量，输出就会混入绝对位置信息；DeepSeek-V4 曾采用 VO-RoPE 在输出端做逆旋转来抵消这一项，但论文指出，这种抵消仅在精确算术下成立。一旦中间表示以 BF16 或 FP8 存储，旋转通道对中的离群值会在两次旋转间引入不可逆的舍入误差，导致自注意位置（$$j=i$$）的尾部 Token 梯度出现严重的相对误差。MSA2 的解法干脆利落：直接将值向量 $$\mathbf{v}_j$$ 限制在 192 维的非旋转子空间内，既彻底省去了逆旋转和数值误差，又保留了完整的 256 维键向量，且没有增加任何 KV 缓存体积。

<img src="/images/2612.11484v1/4f4481e2ba6d57f5104fc1b63edce3c1503297705d25fdcf67dfc6894c03182f_fig_03.webp" alt="MiniMax-M4整体架构与MSA2双分支前瞻索引机制" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

由于 $$G = 128$$ 的高算术强度不再依赖大块尺寸来维持计算密度，MSA2 得以将稀疏选择的粒度与硬件效率解耦。初代 MSA 需要 128 Token 的大块（选 16 块）才能撑起核函数效率，而 MSA2 把块大小缩小到 $$B_k = 16$$、选择数量提高到 $$k = 128$$，在保持 2,048 Token 总注意力预算不变的情况下，将筛选精度提升了 $$8\times$$，能够更细致地捕捉长上下文中分散的关键信息。与此同时，保留 16 Token 的块结构又避免了逐 Token 选择（$$B_k = 1$$）带来的索引爆炸和 I/O 碎片化，确保每次读取都是连续的内存段，天然契合 HBM 与 SSD 卸载的传输粒度。

为了压低全上下文索引自身的二次方开销，MSA2 的索引分支配置了 $$H_I = 16$$ 个索引查询头与 1 个 128 维索引键头，并引入了键序列压缩：利用每层学习到的查询向量 $$\hat{\mathbf{q}}$$，将文档内每 4 个连续的索引键池化为 1 个代表键，使索引计算量和键缓存同时缩减 $$4\times$$。推理打分仅依赖矩阵乘法和最大值归约，完全不含指数运算。训练时索引分支则与主干梯度分离，通过 KL 散度损失向其对应的 8 个主查询头的平均注意力分布对齐。

真正让 SSD 卸载落地而不拖垮延迟的，是 MSA2 的前瞻索引（lookahead）机制。对于第 $$n \ge 2$$ 层，索引分支并不等待当前层输入，而是提前读取第 $$n - 2$$ 层注意力之后、MoE 之前的残差流 $$\mathbf{x}'_{n-2}$$ 来完成块筛选。这个 $$m = 2$$ 的提前量，恰好为系统腾出了两个 MoE 块加一个注意力块的调度窗口。配合 MFlashKV 引擎，系统可以把索引计算与专家并行（EP）通信重叠，并在这个窗口内从主机内存或 SSD 异步预取所需的 KV 块，从而将索引打分与外部存储搬运彻底移出解码的关键路径。

<img src="/images/2612.11484v1/5fd4c83ff1af62897663d29b30204b3b1e75c683d7b878bf79db5789d921649f_fig_06.webp" alt="不同稀疏注意力核函数在BF16训练与FP8推理下的相对算力表现" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

### 原生多模态、路由防热点与端到端 FP4 量化

MiniMax-M4 并非在文本模型之后外挂视觉模块，而是从预训练起点就联合吸收文本、图像与视频数据的原生多模态架构。其视觉编码器 MiniMax ViT 拥有约 6.31 亿参数、32 层结构，支持动态分辨率输入，并将图像或采样视频帧的高宽对齐到 28 像素的整数倍。在视觉通路内部，视频按最多 4 个压缩帧（对应 8 个采样输入帧）切分片段，片段内执行跨帧双向自注意力，并引入三维旋转位置编码（3D RoPE），在 80 维注意力头中为时间 $$t$$、高度 $$h$$ 和宽度 $$w$$ 各分配 26 个旋转维度，从而在不插值绝对位置编码的前提下自然适配任意分辨率和长宽比。

视觉 Token 的压缩分两步完成：输入端先以等效于 $$2 \times 14 \times 14$$ 三维卷积的方式对相邻两帧做时间压缩（静态图像则复制成对），输出端再经由两层 GELU MLP 对 $$2 \times 2$$ 空间窗口内的四个特征进行融合。这使得每个送入语言主干的视觉嵌入对应 $$28 \times 28$$ 的像素区域，相比常规 $$14 \times 14$$ 切块，图像 Token 数量减少了 $$4\times$$，视频帧对则减少了 $$8\times$$。进入语言主干后，所有文本与视觉 Token 统一采用一维位置编码；在扩展到百万上下文时，模型使用 YaRN 缩放旋转频率，且因为 MSA2 选中的 Token 数量恒定为 2,048，刻意省去了 YaRN 的注意力温度缩放。

<img src="/images/2612.11484v1/7327cd2ca2a1c3398279e5890383350c8688853bd69647e64442825605f28cb0_fig_04.webp" alt="MiniMax-M4视觉通路与时空压缩流程" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

将视觉与文本放进同一个大规模 MoE 主干里，很快会暴露一个隐蔽的系统隐患：视觉 Token 之间往往高度相似，如果沿用文本的路由机制，它们极易扎堆涌向少数几个专家，在长上下文训练中制造严重的负载热点。MiniMax-M4 对两种模态采取了分而治之的路由策略。文本 Token 继续使用带偏置项的无辅助损失负载均衡，并通过有界带符号不平衡计数器动态调节偏置更新步长——连续同向失衡时逐步放大步长，方向反转时立即回调并清零。视觉 Token 则改为块级专家选择路由（block-wise expert-choice routing）：在每个连续的视觉片段内，由每个专家独立挑选亲和度最高的固定数量 Token，既从根本上封死了视觉负载上限，又避免了跨片段的因果泄漏，同时视觉 Token 不参与文本路由偏置的统计更新，防止两种模态的分布互相干扰。

在底层训练基础设施上，MiniMax-M4 同样做了大量细致的数值工程。全流程采用了改进版 Muon 优化器来更新绝大多数二维矩阵参数，但保留了 AdamW 用于词嵌入、输出头以及由 AdamW 预训练初始化的 ViT（论文实测显示将 ViT 切换至 Muon 会导致下游性能退化）。为了对齐 AdamW 约 0.2 的更新均方根（RMS）幅度，团队按 $$0.2\sqrt{\max(m, n)}$$ 缩放正交化更新，并将 QKV 投影按头拆分、MLP 第一层拆分为门控与升维投影后分别正交化。针对 TF32 精度下早期和晚期层动量矩阵存在极小奇异值、导致常规 Polar Express 迭代无法将其拉近到 1 的问题，团队专门设计了 10 步 Newton-Schulz 调度表，能把低至 $$10^{-5}$$ 的归一化奇异值拉升至 1 附近，确保全模型 Muon 参数的更新幅度均匀稳定。

为了打通训练、RL 采样与线上推理的精度鸿沟，MiniMax-M4 从 1M 上下文的中训练阶段起就全面开启了量化感知训练（QAT），并一直延续到 SFT 与 RL。路由 MoE 专家的线性层采用一维块缩放 FP4 量化（不依赖随机 Hadamard 变换），注意力投影与共享专家采用 FP8，稀疏注意力本身使用 FP8 E4M3，甚至连索引器的查询与键也接受了块缩放 FP4 量化，让稀疏选择机制在训练期就适应索引量化误差。反向传播则利用反量化的前向操作数执行 BF16 矩阵乘，并在值梯度计算中重放前向缩放与 FP8 舍入统计，保证前后向数值一致。此外，模型在预训练阶段用单层多 Token 预测（MTP）加速收敛，进入 1M 长上下文阶段后则切换为 5 层稠密 DSpark 草稿模型联合训练，且阻断草稿损失向主模型的梯度回传，在不扰动主干表征的前提下为推理投机采样铺路。

### 先扩后收的 RL 范式：28 个领域专家融为一体

有了高效且支持异构硬件的底座，MiniMax-M4 把省出来的算力大举投入到了中训练与强化学习上。按预训练总算力折算，中训练与 RL 分别占到了 20% 和 21% 的惊人比重。中训练分为三步：先将上下文从 24K 依次拉长至 192K 和 1M，同时大规模注入精选的智能体轨迹，平滑弥合预训练与后训练的分布差异；第三步再以轨迹为主的混合数据进行监督微调（SFT），为策略模型完成冷启动。

真正具有范式启发意义的是其后训练的“先扩后收”（scale-out-then-scale-in）策略。当 RL 任务横跨代码工程、系统内核优化、桌面 GUI 操作与金融税务等截然不同的垂直领域时，试图在单一超大集群上把所有奖励函数和环境揉进一次联合训练，不仅工程协调成本极高，也很难让各个领域的探索都触及天花板。MiniMax 的做法是先横向“扩出去”：跨越多个计算集群，与各领域专家协作，并行训练出 28 个高度特化的领域 RL 专家模型；随后再纵向“收回来”，通过多教师在线策略蒸馏（Multi-Teacher On-Policy Distillation，MOPD），把这 28 个专家的顶尖能力整合进同一个统一模型中。

<img src="/images/2612.11484v1/48b5ce71eaa9a2060ccb124465c3e0177c2299b04231501cdb93ddcb98326619_fig_02.webp" alt="MiniMax-M4先扩后收的后训练与28个领域RL专家蒸馏架构" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

这种解耦架构不仅天然契合异构多集群的现实条件，还带来了极佳的训练稳定性。论文提到，M4 在整个预训练、中训练与 RL 过程中没有出现任何一次损失尖峰（loss spike），各阶段能力都在持续增长，尤其是 RL 阶段尚未显现出明显的饱和迹象。

从实际落地的能力版图来看，这套组合拳在四个高难度智能体方向上结出了果实：

- **智能体编程与创意生成**：在 FrontierCode-AA 2.0、ProgramBench 和 Vibe Code Bench 等基准上表现突出，能够完成从日常缺陷修复到端到端应用开发的全流程任务；同时将代码作为统一接口，在 Code Arena 与 Design Arena 展现网页与 HTML 设计能力之外，还把生成边界延伸到了 3D 建模、游戏开发与视频生成。

- **科研、通用桌面与金融商业工作流**：在 Posttrain Bench v1.2、Terminal Bench Science 与 RSI-Infra Bench 上展现出长程规划与底层内核优化实力；在 Agent Arena 和 OSWorld v2.1 中能够融合 GUI 交互与工具调用，跨多应用稳定执行桌面长程任务；在 Finance Agent v2、Frontier Finance、Banker Tool Bench、Tax Agent Bench 与 YC-Bench 等专业金融与商业基准上同样具备了实战级的工具编排精度。

### 算力受限时代的另一种解法

回看 MiniMax-M4 的整套技术路线，它传递出一个非常清晰且务实的行业信号：在前沿模型迈向数万亿参数与百万级上下文的当下，决定智能上限的已经不再是单纯的集群卡数或单一芯片的峰值算力，而是算法架构对硬件内存层级和计算单元的适配深度。

通过 MSA2 的 128:1 共享键值设计、16 Token 细粒度块稀疏以及提前两层的前瞻索引，MiniMax-M4 成功把原本死死绑定在昂贵 HBM 上的 KV 缓存解放到了大容量 SSD 中；再加上原生 FP4 量化感知训练与多集群并行的 28 专家 MOPD 蒸馏，研发团队得以在算力受限的条件下持续推高模型智能，并让 2.74T 规模的大模型在昇腾 Ascend 950DT 这类非英伟达旗舰硬件上，跑出了比 GB300 运行更小开源模型更高的吞吐和更低的延迟。当然，当前公开材料侧重于架构设计与核心结论，SSD 卸载在极端多租户高并发下的尾延迟分布，以及 28 个专家蒸馏过程中潜在的跨领域能力权衡，仍有待完整技术细节与社区实测的进一步检验。但毫无疑问，MiniMax-M4 已经为开源大模型如何在异构算力与显存约束下继续向通用智能体演进，提供了一份极具工程含金量的参考范本。
