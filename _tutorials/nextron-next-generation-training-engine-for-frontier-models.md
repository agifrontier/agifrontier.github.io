---
layout: default
title: "NexTron：打破显存容量束缚的跨平台前沿模型训练引擎"
seo_title: "NexTron：打破显存容量束缚的跨平台前沿模型训练引擎"
description: "Physion Labs 推出的 NexTron 引擎将持久状态迁回主机内存，在多代 NVIDIA、AMD 芯片上大幅推高了训练吞吐上限。在大模型训练中，保存模型状态所需的内存，往往远超计算本身。"
arxiv_id: "2612.20313"
paper_published: "2026-12-12"
published_at: "2026-12-19T13:15:08.880374+08:00"
topics:
  - "模型训练"
  - "AI工程"
tags:
  - "模型训练"
  - "AI工程"
  - "AI论文解读"
related_tutorials:
  - "post-training-on-office-work-improves-software-engineering-a-behavioral-account-"
  - "robostral-navigate"
  - "training-ngpt"
  - "miniworld-democratizing-the-training-of-video-world-models-from-scratch"
---

<p class="paper-original-title" lang="en">NexTron: Next-Generation Training Engine for Frontier Models</p>

前沿大模型训练长期受制于 GPU 显存容量，大量闲置的优化器状态迫使系统付出高昂的并行通信代价。Physion Labs 推出的 NexTron 引擎将持久状态迁回主机内存，在多代 NVIDIA、AMD 芯片上大幅推高了训练吞吐上限。

> ArXiv 原文：https://arxiv.org/abs/2612.20313v1

## 显存容量的枷锁

在大模型训练中，保存模型状态所需的内存，往往远超计算本身。工业界普遍采用混合精度训练搭配 Adam 优化器：前向与反向传播使用半精度（BF16 或 FP16）以提升算力吞吐，但为了防止低精度截断导致收敛退化，必须在内存中维护全精度（FP32）的主权重（Master Weights）与优化器状态。以 BF16 为例，其有效尾数仅 8 位，任何小于权重绝对值 0.2%–0.4% 的微小更新都会被直接舍弃；在 $$10^{-5}$$ 的微调学习率下，绝对值大于 0.005 的权重甚至无法通过单步 Adam 完成有效更新。这种数值精度要求，使得单个参数在训练期至少消耗 16 字节的静态内存：


| 持久状态组件 | 数据精度 | 单参数占用 | 计算期访问特征 |
| :--- | :--- | :--- | :--- |
| 模型权重与梯度 | BF16 / FP16 | 4 字节（各 2 字节） | 仅在对应层前向或反向计算时活跃 |
| 主权重（Master Weights） | FP32 | 4 字节 | 仅在参数更新阶段读写 |
| Adam 一阶与二阶动量 | FP32 | 8 字节（各 4 字节） | 仅在参数更新阶段读写 |

一旦模型规模迈入万亿参数量级，尚未计入前向传播产生的激活值（Activations），仅上述静态状态就会膨胀至数十 TB。传统的训练框架——无论是依赖张量、流水线等模型并行（Model Parallelism）的 Megatron-LM，还是采用数据并行参数分片（Sharding）的 ZeRO 与 PyTorch FSDP——都将这些状态全部常驻在 GPU 的高带宽显存（High-Bandwidth Memory, HBM）之中。然而，在任意计算时刻，GPU 真正需要的只是当前网络层的权重与梯度，占据 12 字节的主权重和优化器动量在整个前向与反向传播期间都处于闲置状态。让<span class="hl hl-red">大量闲置状态长期占据昂贵的 HBM</span>，直接挤压了批大小（Batch Size）与上下文长度的可用空间，迫使训练引擎通过激进的激活重计算（Activation Recomputation）以时间换空间，白白消耗大量有效算力。

到了稀疏激活的混合专家（Mixture-of-Experts, MoE）架构上，这种显存耦合的矛盾进一步放大。MoE 模型的总参数量远远大于单个 Token 实际激活的参数量，为了将庞大的专家权重容纳进 HBM，系统不得不引入更深维度的专家并行与模型切分。但单纯为了满足显存容量而堆叠的并行度，很难转化为吞吐收益，反而会急剧推高跨卡通信开销，并加剧专家间的负载不均（Load Imbalance）。譬如在单 Token 计算量偏低的细粒度 MoE 模型上，传统 HBM 驻留后端往往需要重计算全部激活值才能勉强运行，导致硬件算力大量空转在显存周转与通信等待中。追根溯源，<mark class="hl hl-mark">训练中的显存墙本质上是一道状态放置的架构题</mark>，只要能将闲置的持久状态从 HBM 中剥离出去，模型规模与计算效率便有望挣脱显存容量的束缚。

## 内存中心架构

大模型训练遭遇的显存瓶颈，根源在于状态放置方式，强行压缩数值精度往往会付出收敛受损的代价。NexTron 采用的内存中心架构（RAM-centric Architecture）从软件层解耦了“持久状态存储”与“活跃算力执行”两类需求，把高带宽显存（HBM）彻底还给计算本身。

### 状态流式重叠

在混合精度训练中，FP32 主权重（Master Weights）与优化器状态很难省去。BF16 仅有 8 位有效数字，任何小于权重幅值 0.2%–0.4% 的微小改动都会被舍入忽略；譬如在 $$10^{-5}$$ 量级的微调学习率下，幅值超过 0.005 的参数几乎无法通过单步 Adam 更新产生变化。不过，这些庞大的持久状态只在参数更新的瞬间才被读写，让它们常驻昂贵的 HBM 显然得不偿失。

NexTron 将所有持久模型状态——包括 FP32 主权重、梯度与 Adam 优化器状态——统一驻留在容量充裕的主机内存（Host RAM）中，GPU 显存仅保留当前计算所需的工作集（Working Set），即活跃层权重与前向激活值。为了掩盖主机内存与 GPU 之间的数据搬运延迟，运行时直接接管并协同调度三条链路：按层在主机内存与 HBM 之间流式传输状态（State Streaming）、经由节点内 NVLink 与节点间 RDMA 完成梯度同步，以及在 CPU 端执行参数更新。<span class="hl hl-blue">三条链路均与 GPU 的前向和反向矩阵计算深度重叠</span>。自此，可训练的模型规模主要取决于主机内存容量，腾出的 HBM 空间得以容纳更大批次并大幅削减激活重计算，单卡有效吞吐反而随之跃升。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">内存中心架构的核心权衡</strong></div>
  <p class="article-callout__body">将 FP32 主权重与优化器状态迁至主机内存，并非简单的显存换空间，而是借助流式传输与计算重叠，把昂贵的 HBM 彻底释放给活跃权重、大批量与长上下文激活值。</p>
</aside>

### 算子解耦扩展

存储与计算的物理分离，使引擎在序列长度、算子精度与优化器规则三个维度上自然具备了扩展能力。

面对超长上下文时，训练瓶颈会从权重转向激活值与注意力计算——前者随序列长度 $$L$$ 线性膨胀，后者的计算量呈平方级增长。持久状态迁出后，HBM 得以承接高额激活缓存；配合上下文并行（Context Parallelism，CP），单条长序列及其激活值与注意力计算可被切分到多张 GPU 上协同推进。实测中，8 卡 H100 训练 256K 长度的 Qwen3.8-27B 可保持 42.7% MFU；扩展至 1M 长度时，Qwen4-35B-A3B 在单节点 8 卡上即可达到每秒每卡 5,504 token，2.8T 参数的 Kimi-K3.1-Pro 也能在 224 卡 H100 上完成全参数训练。

<img src="/images/2612.20313v1/fig_05.webp" alt="H100 SXM 超长上下文与上下文并行（CP）训练实测：柱高为单卡吞吐（Token/s），标注对应含注意力的单卡算力与 MFU。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*H100 SXM 超长上下文与上下文并行（CP）训练实测：柱高为单卡吞吐（Token/s），标注对应含注意力的单卡算力与 MFU。*

同时，这套架构对底层算子精度与优化器更新规则保持中立。在 MLPerf Training 的 `gpt-oss-20B` MoE 预训练基准（32 专家、单 token 激活 4 专家，C4 数据集，序列长 8,192，全局批大小 192，梯度裁剪 1.0）上，将专家层矩阵乘法（GEMM）切换为 FP8（前向采用 E4M3，激活梯度采用 E5M2，权重梯度保持 BF16），并对比 AdamW 与 Muon 优化器的表现，核心扩展实测汇总如下：


| 扩展场景与模型 | 硬件与精度配置 | 单卡实测性能 | MFU（对应峰值基准） |
| :--- | :--- | :--- | :--- |
| 1M 上下文 · Kimi-K3.1-Pro（2.8T） | 224×H100 · BF16 | 310 TFLOPS | 31.4%（989 TFLOPS） |
| FP8 专家层 + AdamW · gpt-oss-20B | 8×H100 · FP8/BF16 | 452 TFLOPS（19,757 tok/s） | 36.1%（1,979 TFLOPS） |
| FP8 专家层 + Muon · gpt-oss-20B | 8×H100 · FP8/BF16 | 425 TFLOPS（18,587 tok/s） | 34.0%（1,979 TFLOPS） |

在 `gpt-oss-20B` 上将 AdamW 替换为计算更复杂的 Muon 后，反向传播耗时几乎不变（7.60 秒对 7.68 秒），单步总耗时仅从 9.96 秒增至 10.58 秒。主机端更新与设备端计算的流水重叠，使<span class="hl hl-green">新优化器与低精度算子的引入几乎不改变既有执行骨架</span>。

## 突破吞吐上限

把持久状态移出显存后，计算单元能否真正吃满、百卡扩展会不会被通信拖垮，最终要靠实测数据说话。以下基准测试除特别说明外，均采用 BF16 计算与 FP32 主权重、Adam 优化器状态。

### 百卡集群扩展

在单节点 8 卡、配备 NVLink 与 RDMA 互联的 NVIDIA H100 SXM（80 GB 显存，BF16 峰值 989 TFLOPS）集群上，NexTron 测试了从 4B 到 2.8T 参数的 14 个开源模型。5 个稠密模型（4B–30B）均在单节点内完成训练，模型浮点运算利用率（Model FLOPs Utilization，MFU）达到 44.8%–54.9%，其中 Qwen3.5-9B 最高跑出 54.9% MFU（单卡 543 TFLOPS）。9 个 MoE 模型横跨 1 至 28 个节点，MFU 落在 16.5%–41.1% 之间；2.8T 参数的 Kimi-K3.1-Pro 在 224 卡上取得 34.6% MFU（342.7 TFLOPS），而在全参数百万（1M）上下文长度下，仍能维持 31.4% MFU（310 TFLOPS）。

<img src="/images/2612.20313v1/fig_02.webp" alt="NexTron 训练吞吐实测：（a）1–28 节点 8 卡 H100 SXM 上 14 个模型的扩展表现；（b）单节点 8 卡 AMD MI325X 上 6 个模型的吞吐结果。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*NexTron 训练吞吐实测：（a）1–28 节点 8 卡 H100 SXM 上 14 个模型的扩展表现；（b）单节点 8 卡 AMD MI325X 上 6 个模型的吞吐结果。*

弱扩展实测进一步验证了状态流式重叠的收益：采用 Muon 优化器预训练 35B-A4B MoE 模型时，集群从 8 卡扩至 224 卡，总算力升至 110.9 PFLOPS，线性扩展效率达 97.5%；Qwen3.8-Flash-Next-180B 从 16 卡扩至 64 卡，扩展效率更是达到 99.8%。若以不依赖 FLOP 统计口径的单卡每秒 Token 吞吐量横向对照，NexTron 在同模型上达到 NVIDIA 已公布最快 Megatron Bridge 方案的 1.13–6.6 倍——譬如在 Muse-Glimmer-30B 上，NexTron 仅用 BF16 便反超对方四倍卡数的 FP8 方案 1.13 倍；在细粒度 MoE 模型 Gemma-4-26B-A4B 上，同为 8 卡配置，Megatron Bridge 因显存受限被迫全量激活重计算，单卡仅 1,028 Token/s，NexTron 则达到 6,805 Token/s（6.6 倍）。对比 16 卡 ms-swift 前端下的 Megatron Core 与 DeepSpeed ZeRO-3，NexTron 的吞吐优势进一步拉大至 3.35–21.4 倍。

### 跨架构芯片实测

脱离对特定显存容量的硬绑定后，<span class="hl hl-blue">同一套引擎无需针对厂商重构并行策略</span>，即可直接运行在 NVIDIA 与 AMD 平台上。单节点 8 卡、同模型与同数据条件下的跨架构实测如下：


| 硬件平台（单节点 8 卡） | Qwen3.8-27B（Token/s/卡） | Gemma-4-26B-A4B（Token/s/卡） | Qwen3.8-Flash-Next-180B（Token/s/卡） | 相对同平台 Megatron 优势 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA H200（141 GB） | 2,782 | 7,197 | 3,082 | 1.37–3.26×（180B 对手无法容纳） |
| AMD MI325X（256 GB） | 3,403 | 11,097 | 5,148 | 2.06–4.44×（180B 对手无法容纳） |
| NVIDIA B300（2.1 TB/节点） | 5,782（944 TFLOPS） | 16,979 | 6,802 | 1.27–7.1× |

在 AMD Instinct MI325X（单卡 BF16 峰值 1,307.4 TFLOPS）上，3 个稠密模型的 MFU 达到 41.0%–45.6%，其中 Qwen3.5-9B 单卡输出 595.7 TFLOPS（45.6% MFU）。在 Megatron 体系下，MI325X 在 Qwen3.8-27B 上的吞吐仅为 H200 的 0.81 倍；换用 NexTron 后，MI325X 凭借 256 GB 大显存（在 180B 模型上可承载 160K 打包序列，H200 为 64K）与更高的算力峰值，反而全线反超 H200 1.22–1.67 倍，相对 ROCm + Megatron 的领先幅度最高达到 4.44 倍。而在新一代 NVIDIA B300（单卡 BF16 峰值 2,250 TFLOPS）上，NexTron 在 Qwen3.8-27B 上跑出单卡 944.0 TFLOPS（42.0% MFU），并在 180B MoE 模型上将相对 Megatron 的吞吐优势扩大到 7.1 倍。

## 加速在线强化学习

在预训练与监督微调之外，在线强化学习（Online RL）同样受困于显存墙。以组相对策略优化（Group Relative Policy Optimization, GRPO）为例，每一轮迭代都需要依次完成推理采样（Rollout）、对数概率重计算、策略更新与权重同步四个环节。当持久化模型状态占据大量 HBM 时，策略更新与重计算阶段往往只能以极小的微批次运行，拖慢整轮迭代的周转节奏。

将 NexTron 接入 veRL 框架作为策略更新后端，在 16 张 H100 上对 Qwen3.8-27B 执行多模态 GRPO 训练（基于 ViRL39K 与 Video-R1 数据，每轮 256 条提示、每条采样 8 个最长 2,048 Token 的回复并执行 1 次优化器更新），其与 PyTorch FSDP2、Megatron Core 及 Miles（Megatron Core 配合 SGLang 采样）的实测耗时对比如下：


| 系统组合 | 单轮总耗时 | 策略更新耗时 | 重计算与同步等开销 | NexTron 迭代提速 |
| :--- | :---: | :---: | :---: | :---: |
| veRL + NexTron | 239.6 s | 80.4 s | 28.1 s | — |
| veRL + PyTorch FSDP2 | 310.9 s | 129.6 s | 49.8 s | 1.30× |
| veRL + Megatron Core | 525.6 s | 274.9 s | 115.0 s | 2.19× |
| Miles（Megatron + SGLang） | 780.1 s | 299.3 s | — | 3.26× |

在 veRL 的三组对比中，vLLM 推理采样耗时稳定落在 131–136 s 区间，可见 1.30–2.19 倍的迭代提速完全来自训练后端（对比 Miles 则达 3.26 倍），且各系统在十项下游基准上的最终评测表现相当。拆解后端耗时可以看到两处关键压缩：一方面，策略更新耗时从 129.6–299.3 s 降至 80.4 s，提速 1.61–3.72 倍；另一方面，对数概率重计算、权重同步与其他辅助开销从 FSDP2 的 49.8 s 和 Megatron Core 的 115.0 s 压低至 28.1 s。这得益于显存中腾出的充裕工作空间——单次前向传播能够容纳更多 Token，直接减少了重计算阶段遍历全部采样序列所需的轮次。

进一步在 DAPO-Math-17k 数据集上配合 vLLM 0.34 将 GRPO 扩展至 26B–763B 规模的 8 个模型（8 至 96 张 H100），NexTron 展现出一致的吞吐表现：策略更新速率达到 1,851–7,110 Token/s/GPU，保持了对应监督微调吞吐的 72%–104%，而权重同步仅需 2.1–6.7 s。譬如 8 卡运行 Gemma-4-26B-A4B 单轮耗时 48.5 s，96 卡运行 DeepSeek-V4.1-Flash 单轮耗时 210.0 s。随着训练后端大幅提速，系统瓶颈也随之迁移：在 Qwen3.8-27B 与 Muse-Glimmer-30B 等稠密模型上，推理采样与策略更新耗时大致相当；到了大型 MoE 模型上，策略更新占比降至 14.0%（MiniMax-M3.1-Flash）与 16.0%（DeepSeek-V4.1-Flash），<mark class="hl hl-mark">超过 80% 的迭代时间重新集中到推理采样环节</mark>。

## 收敛边界考量

训练引擎跑得再快，若牺牲数值精度或稳定性便难以落地。将持久状态迁至主机内存后，工程上最需核实两点：收敛是否等价，以及横向评测是否存在口径差异。

### 数值等价验证

混合精度训练离不开 FP32 主权重（Master Weights）：BF16 仅有 8 位有效数字，在 $$10^{-5}$$ 微调学习率下，幅值小于权重 $$0.2\%$$–$$0.4\%$$ 的更新会被直接截断。NexTron 在主机 RAM 中保留完整 FP32 主权重与 Adam 状态，守住了数值底线，并经三层实验验证：


| 验证维度 | 测试配置与基线 | 核心量化结果 |
| :--- | :--- | :--- |
| 同数据 Loss | 同序打包数据，对比 H200 上 Megatron Core 0.22/Bridge（Adam，$$\beta_2=0.999$$，LR $$10^{-5}$$） | Qwen3.8-27B 均差 0.11%（最大 0.35%），低于 Megatron 跨 H200/MI325X 自身差异（0.31%）；Gemma-4-26B-A4B 均差 0.23%（均值 0.7611 对 0.7615） |
| 下游微调基准 | 16 卡 H100，ms-swift 同超参微调 1 轮，10 项多模态与长文本基准均值 | Qwen3.8-27B 达 0.651（Megatron Core 0.657、ZeRO-3 0.626）；Gemma-4-26B-A4B 达 0.638（0.628、0.616），单项差距均 $$\le 0.044$$ |
| 预训练稳定性 | 8,640 步、544B Token 连续预训练 | Loss 由 12.83 降至 1.15；39B Token 后仅 3 步梯度范数越过 0.3（最高 0.58）且次步回落，后 6,640 步中位数 0.071、P99 为 0.152 |

将学习率置零以隔离前向计算时，两引擎 Loss 差距不超过 0.07%，微小浮游落在浮点累加顺序差异的正常区间内。

### 评测差异权衡

看清收益之余，也需客观看待物理天花板与评测口径差异。

首先是 MoE 算存比偏低带来的 MFU 落差。H100 上稠密模型 MFU 可达 44.8%–54.9%，而 9 个 MoE 模型分布在 16.5%–41.1%（MI325X 上同样呈 41.0%–45.6% 对 18.1%–29.7% 的落差）。<span class="hl hl-red">稀疏激活架构每搬运一字节专家参数触发的浮点运算量远低于稠密层</span>，即便消除显存溢出，其算力利用率上限仍会低于同规模稠密模型。

其次是与 Megatron Bridge 同模型对比时的两处条件差异。一是序列打包：基线采用定长 4,096 Token 序列，而 NexTron 将真实 SFT 样本（Dolci/MedCalc 均长 661–1,534 Token，LongAlign-10k 均长约 14K）打包进长序列且仅在样本内计算注意力，注意力开销与定长 4K 有别。二是单步 Token 数：Gemma-4-26B-A4B 上 NexTron 单步处理约 105 万 Token，高于基线的 13.1 万；不过在 Muse-Glimmer-30B（约 39.4 万对 78.6 万）与 Nemotron-3-Super-120B（约 105 万对 524 万）上，NexTron 反而在更小步长下取得更高吞吐，且在均长 12.5K–14.7K 的 LongAlign-10k 上依然全面领先。

<img src="/images/2612.20313v1/fig_03.webp" alt="单节点 8 卡 AMD MI325X 与 NVIDIA H200 SXM 上，NexTron 与 Megatron 在同模型、同数据条件下的训练吞吐横向对比。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*单节点 8 卡 AMD MI325X 与 NVIDIA H200 SXM 上，NexTron 与 Megatron 在同模型、同数据条件下的训练吞吐横向对比。*

落实到工程选型，内存中心架构最契合显存受限场景——譬如细粒度 MoE、数十万至百万级超长上下文、卡数吃紧的大参数训练及 NVIDIA/AMD 异构集群，前提是<span class="hl hl-red">宿主机配足主机内存、PCIe 带宽与 CPU 算力以隐藏搬运与更新开销</span>；若业务以中小稠密模型、短序列为主且 HBM 充裕，传统显存驻留方案依然足够轻便。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">落地选型与宿主机配比建议</strong></div>
  <p class="article-callout__body">优先在细粒度 MoE、超长上下文及异构集群中引入该架构；部署前须重点核算宿主机内存容量、PCIe 带宽与 CPU 算力，避免主机端参数更新成为新的流水线瓶颈。</p>
</aside>
