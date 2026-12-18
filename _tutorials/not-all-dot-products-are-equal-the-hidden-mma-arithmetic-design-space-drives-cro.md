---
layout: default
title: "跨代 GPU 推理偏差溯源：MMA 累加微架构隐藏的算术设计空间"
seo_title: "跨代 GPU 推理偏差溯源：MMA 累加微架构隐藏的算术设计空间"
description: "同一份低精度量化大模型在 Hopper 与 Blackwell GPU 上会跑出不同的确定性推理结果。这篇研究通过比特级仿真引擎证明，OCP MX 规范中未定义的 MMA 内部累加微架构是跨代偏差的唯一根源，并借此发现了兼具高能效与等价精度的硬件新边界。"
arxiv_id: "2612.26952"
paper_published: "2026-12-16"
published_at: "2026-12-18T13:15:09.063432+08:00"
topics:
  - "推理"
  - "AI工程"
tags:
  - "推理"
  - "AI工程"
  - "AI论文解读"
related_tutorials:
  - "not-all-parameters-are-created-equal-smart-isolation-boosts-fine-tuning-performa"
  - "rethinking-cross-lingual-gaps-from-a-statistical-viewpoint"
  - "aospec-action-and-observation-co-speculation-for-low-latency-agent-serving"
  - "imagebind-one-embedding-space-to-bind-them-all"
---

<p class="paper-original-title" lang="en">Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps</p>

同一份低精度量化大模型在 Hopper 与 Blackwell GPU 上会跑出不同的确定性推理结果。这篇研究通过比特级仿真引擎证明，OCP MX 规范中未定义的 MMA 内部累加微架构是跨代偏差的唯一根源，并借此发现了兼具高能效与等价精度的硬件新边界。

> ArXiv 原文：https://arxiv.org/abs/2612.26952v1

## 规范留白的代价

在大语言模型推理中，数值精度一路从 FP16、BF16 收窄至 FP8 与 4 比特微缩放（Microscaling, MX）格式。按工程直觉，只要模型权重、量化格式与软件栈完全一致，同一模型在不同 GPU 上理应给出一致的输出。然而在 NVIDIA Hopper 与 Blackwell 两代 GPU 上，即便锁定所有软件与解码配置，同一量化模型仍会出现确定性的推理分歧，并在基准测试中产生不同的预测结果。

这一跨代偏差的源头，藏在行业标准的留白之中。开放计算项目（Open Compute Project, OCP）推出的 MX 规范统一了分块共享缩放因子的存储格式，并定义了单块内积（Dot）与跨块累加（DotGeneral）的数学语义。不过，为了给各家厂商保留微架构设计空间，规范将矩阵乘累加（Matrix Multiply-Accumulate, MMA）单元内部的<span class="hl hl-blue">累加精度与求值顺序留作“实现定义”</span>（implementation-defined）。因此，同一量化格式在不同代际或不同厂商的硬件上，底层算术行为可能存在显著差异。

这一隐性变量长期被既有评估与工程实践所忽略。一方面，学术界普遍依赖伪量化（pseudo quantization）评估低精度格式，先量化张量再转回 FP32 或 BF16 执行点积，仅反映格式表示误差，却掩盖了硬件内部的截断累加逻辑。另一方面，一线工程虽已察觉累加精度的隐患——譬如 DeepSeek-V3 在训练中定期将 Hopper FP8 Tensor Core 的部分和提权至 CUDA 核心，SageAttention2 在 FP8 注意力核函数中加入软件级累加修补——但这些手段均只能干预软件可见的跨块 DotGeneral 循环。至于固定功能 MMA 单元内部单块 Dot 级的点积精度，<span class="hl hl-red">早已由硅片电路锁死，软件层面无从触及</span>。

## MMA 算术设计空间

在商用 GPU 的规格书里，低精度矩阵乘加（MMA）指令往往统称为“FP32 累加”。但硬件内部很少真正按照 IEEE 754 标准，以完整的 23 位尾数逐项执行浮点加法。为了在有限的芯片面积与功耗内堆叠算力，不同厂商乃至同一厂商的不同代际架构，都会<span class="hl hl-blue">在定点对齐阶段对小数位宽施以不同程度的截断</span>，由此演化出一个隐蔽的 MMA 算术设计空间。

### 三类累加算法

商用硬件的 MMA 内部累加逻辑可以归为三类算法。最基础的是融合点积加（Fused-Dot-Add, FDA），也是多数 NVIDIA Tensor Core 指令的底层构件。硬件先算出 $$K$$ 对低精度元素的乘积（尾数相乘、指数相加），将这 $$K$$ 个部分积对齐到最大指数，采用向零舍入（Round-to-Zero, RZ）截断至 $$F$$ 位小数，随后在定点数域内完成求和并规格化输出为 FP32。其中，小数位宽 $$F$$ 直接决定了单次对齐累加的精度。

在此基础上，微架构延伸出两种变体。链式融合点积加（Chain-of-FDA, CoFDA）将 $$K$$ 个操作数切分为 $$\lceil K/CS \rceil$$ 个长度为 $$CS$$ 的数据块，按顺序串联执行 FDA；当 $$CS=K$$ 时，CoFDA 便退化为单次 FDA。面向 MXFP4 与 NVFP4 这类块缩放格式，硬件进一步引入了分组点积融合求和（Group-Dot-Fused-Summation, GDFS）。GDFS 按组大小 $$GS$$ 划分输入，并拆出两个独立的精度参数：组内精度 $$G$$ 控制每组 $$GS$$ 个元素的局部点积，组间精度 $$F$$ 则控制各组点积和与累加器 $$C$$ 的汇总。

<img src="/images/2612.26952v1/fig_01.webp" alt="FDA、CoFDA 与 GDFS 三类 MMA 累加微架构框图，呈现部分积指数对齐、定点截断及跨组缩放求和的数据通路差异。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*FDA、CoFDA 与 GDFS 三类 MMA 累加微架构框图，呈现部分积指数对齐、定点截断及跨组缩放求和的数据通路差异。*


| 累加算法 | 核心机制 | 关键微架构参数 | 典型商用部署 |
| :--- | :--- | :--- | :--- |
| **FDA** | $$K$$ 个部分积一次性对齐、截断并定点求和 | 小数位宽 $$F$$ | Hopper（$$F=13$$）与 Blackwell（$$F=25$$）的 FP8 指令 |
| **CoFDA** | 将 $$K$$ 拆为长度为 $$CS$$ 的数据块，串行执行 FDA | 分块大小 $$CS$$、小数位宽 $$F$$ | 多步长分块累加实现 |
| **GDFS** | 先按 $$GS$$ 做组内点积，再将各组结果与 $$C$$ 汇总 | 组大小 $$GS$$、组内 $$G$$、组间 $$F$$ | Blackwell 的 MXFP4 / NVFP4（$$G=6, F=35, GS=16$$） |

### 两级精度边界

对应 OCP MX 规范中的 `Dot` 与 `DotGeneral` 两类运算，MMA 的算术精度同样存在清晰的上下两级边界。**Dot 级精度**管辖单次块内点积，也就是 $$K$$ 个元素乘积的定点求和过程，由硬件内部的 $$F$$（及 GDFS 中的 $$G$$）锁死，软件层无法干预。**DotGeneral 级精度**则决定跨块循环中，每次新算出的 Dot 结果如何并入持续更新的累加器 $$C$$；由于跨块累加循环暴露在编程模型中，软件尚有机会在外部介入修正。

围绕累加器 $$C$$ 的并入方式，商用硬件分化出两条路线。NVIDIA 采用 **C 融合（C-fused）** 架构，让累加器 $$C$$ 与 $$K$$ 个部分积共同进入低精度定点通路，对齐到同一最大指数并截断至 $$F$$ 位小数，将 Dot 级与 DotGeneral 级精度捆绑在同一个参数 $$F$$ 上。AMD 则采用 **C 解耦（C-decoupled）** 架构，先在 $$F$$ 位小数下完成 $$K$$ 个部分积的内部求和，再于第二个更宽位宽的定点对齐级里把点积和与 $$C$$ 合并后规格化为 FP32，从而将跨块累加精度从 $$F$$ 中剥离出来。

即便是同一厂商的相邻代际，这套隐蔽参数也会发生明显偏移。以 FP8-E4M3 指令为例，Hopper 与 Blackwell 虽然都沿用 FDA 算法、RZ 舍入和 C 融合结构，但 Hopper（及 Ada Lovelace）的内部小数位宽仅有 $$F=13$$，<span class="hl hl-red">比标准 FP32 的 23 位尾数整整窄了 10 位</span>，却依然归类为“FP32 累加”；到了 Blackwell，这一位宽才放宽至 $$F=25$$。同样的模型权重与量化格式，落到这两代硬件上，底层算术早已分道扬镳。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">规格书中的累加位宽盲区</strong></div>
  <p class="article-callout__body">商用 GPU 标注的 FP32 累加常在硬件内部大幅截断小数位宽。评估低精度推理时不能仅看外部量化格式，必须将底层 MMA 的定点对齐位宽与 C 融合/解耦架构纳入变量。</p>
</aside>

## 比特级仿真引擎

要想系统排查累加微架构对大模型推理的影响，最大的工程障碍在于 Tensor Core 属于固定功能硬件（Fixed-Function Hardware），其内部的指数对齐、截断与累加流水线全部固化在硅片里，软件层面根本无法插手修改。为了将累加算法与位宽参数变成可自由调节的实验变量，开源仿真框架 NADPE 采取了以吞吐换可控性的思路：绕开不可编程的 Tensor Core，<span class="hl hl-blue">直接在通用 CUDA 核心上重写可配置的 MMA 仿真核</span>。在 CUDA 核心上，每一次乘积对齐、舍入截断与定点求和都能通过代码显式控制，从而以比特级精度完整复现前文所述的三类累加算法及各类参数组合。

单有底层矩阵乘法核还不足以观察端到端的推理行为，仿真核必须顺畅融入主流推理引擎。NADPE 以无侵入的方式接入 vLLM，直接接管线性层（包括 QKV 投影、输出投影与前馈网络）中的原生 Tensor Core GEMM 调用，既无需改动模型结构定义，也不触碰上层调度与解码逻辑；至于注意力计算，则保留 vLLM 默认的 BF16 路径。配合 lm-eval-harness 与 lmms-eval 评测套件，这套管线可以直接驱动大语言模型及视觉语言模型（VLM）完成端到端基准测试。

仿真结果是否可信，最终要回到真实芯片上做比特级校验。在 Ada Lovelace（RTX 4090）、Hopper（H100）与 Blackwell（RTX PRO 6000）三代 GPU 平台上，针对 LLaMA-3.1-70B 典型层形状的五种商用 MMA 配置进行核验，NADPE 输出的逐元素 GEMM 结果<span class="hl hl-green">与原生 Tensor Core 逐比特完全吻合</span>，接入 vLLM 后的端到端困惑度与任务准确率也保持严格一致。


| 方案/工具 | 比特级点积仿真 | 累加参数可配置 | 端到端 LLM 评测 | 相对吞吐与实用性 |
| :--- | :---: | :---: | :---: | :--- |
| 原生 Tensor Core | 硬件原生 | 不支持 | 支持 | 基准吞吐（1×），微架构固化 |
| Microsoft MX 库 | 不支持 | 不支持 | 支持 | GPU 加速，仅模拟格式级伪量化 |
| MATLAB Tensor Core v0.2 | 支持 | 支持 | 不支持 | 仅限小规模验证，大矩阵极慢 |
| **NADPE** | **支持** | **支持** | **支持** | **较原生慢 69–207×，较 MATLAB 快超 1,000×** |

从工程实用性来看，用 CUDA 核心仿真确实会带来 69 至 207 倍的减速，但相较于同样具备比特级可配置能力的 MATLAB Tensor Core v0.2，它在 LLM 规模的矩阵形状上实现了超过 1,000 倍的加速。在单张 RTX PRO 6000 上，跑完一轮 LLaMA-3.1-8B-Instruct（FP8-E4M3）的端到端配置评测仅需数小时，这使得在数十种微架构参数之间展开系统性扫描成为现实。

## 锁定跨代偏差根源

借助比特级仿真工具，便能沿着“算子误差—逐 Token 概率偏移—任务预测翻转”的链路，查清 FP8-E4M3 量化模型在 Hopper（$$F=13$$）与 Blackwell（$$F=25$$）上产生确定性推理分歧的真实病因。

### 截断误差量化

在浮点计算中，跨平台数值偏差通常首先归因于浮点非结合律（floating-point nonassociativity）——规约顺序改变会引起中间舍入差异，从而划定一道不可消除的误差底噪。不过，在低精度 MMA 单元里，这道底噪很快会被累加对齐时的向零截断（RZ）彻底淹没。

以 FP64 CPU 矩阵乘为真值、IEEE 754 FP32 累加为误差底噪基线，对提取自 Qwen-7B、LLaMA-3.1-8B 与 LLaMA-3.1-70B 的 6 种典型 GEMM 形状进行高斯输入测试，不同架构的数值误差分化极为悬殊：


| 累加实现 | 核心算术配置 | $$q$$-proj 中位误差 | 6 种 GEMM 形状 RMSE 区间 |
| :--- | :--- | :--- | :--- |
| IEEE 754 FP32 基线 | RNE 舍入，完整 FP32 | $$1\times$$（底噪基线） | 与 Blackwell 同量级（小 $$K$$ 略高） |
| Blackwell 原生 | FDA 算法，RZ 舍入，$$F=25$$ | 基线的 $$2\times$$ | $$10^{-5}$$ – $$10^{-4}$$ |
| Hopper 原生 | FDA 算法，RZ 舍入，$$F=13$$ | Blackwell 的 $$10,153\times$$ | $$10^{-2}$$ – $$10^{0}$$ |

在 LLaMA-3.1-70B 的 $$q$$-proj 算子（$$M=128, K=8192, N=8192$$）上，Blackwell 与 FP32 底噪分布几乎重叠，说明舍入模式差异（RZ 与 RNE）对逐元素误差影响甚微。反观 Hopper，它在算法与舍入模式上与 Blackwell 一致，唯独分数位宽缩至 $$F=13$$，中位误差便飙升至 Blackwell 的 $10,153$ 倍，相当比例的输出元素绝对误差超过 $$10^{-1}$$。横跨全部 6 种 LLM 矩阵形状，两者的均方根误差（RMSE）始终相隔 3 至 4 个数量级，证实分数位宽截断才是压倒非结合律底噪的主导误差源。

<img src="/images/2612.26952v1/fig_03.webp" alt="FP8 累加相对 FP64 真值的误差对比：LLaMA-3.1-70B q-proj 绝对误差分布与六种大模型 GEMM 形状的 RMSE。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*FP8 累加相对 FP64 真值的误差对比：LLaMA-3.1-70B q-proj 绝对误差分布与六种大模型 GEMM 形状的 RMSE。*

### 比特级复现验证

算子级数值偏差沿前向链路累积后，会在多项选择评测中演变为直观的预测翻转。这类任务依据续写 Token 的条件对数概率（log-probability）累积和择优排序。在 WinoGrande 的一道代词消歧题中，前三个 Token 上两代显卡的累积概率差（“Craig”减“Michael”）走势相近，但越过“all”后迅速分叉：Hopper 的累积差最终收于正值并选中正确答案“Craig”，Blackwell 则落入负值误选“Michael”。

这类双向翻转在零样本基准中并不罕见，四项任务的预测翻转率介于 1.6%（PIQA）至 5.2%（WinoGrande）之间。落实到最终得分，Hopper 在 WinoGrande 上领先 $1.42$ 个百分点，在 ARC-E 上落后 $0.42$ 个百分点，在 ARC-C 上则持平。可见更高的累加精度未必单向抬升榜单分数，却<span class="hl hl-red">足以瓦解跨平台评测的可复现性</span>。

不过，仅凭原生对比尚无法排除存储层次或线程调度等微架构差异的干扰。交叉架构仿真实验在相同 Docker 镜像、vLLM 版本与静态量化缩放因子的严格控制下，分别在 Blackwell（RTX PRO 6000）上仿真 Hopper 配置（$$F=13$$），在 Hopper（H100）上仿真 Blackwell 配置（$$F=25$$）。原生执行调用 Tensor Core 上的 CUTLASS 内核，仿真执行则运行独立的 CUDA 核心实现，两套代码的分块策略、调度方式与浮点求和次序截然不同。结果只要 MMA 累加参数保持一致，仿真输出就在全部 6 项基准上复现了原生 BF16 的比特级对数概率，任务准确率与困惑度完全对齐，由此排除了浮点非结合律及其他微架构因素的干扰，证实 <mark class="hl hl-mark">MMA 累加配置是跨代推理偏差的唯一根源</mark>。

## 帕累托硬件选型

既然跨代推理偏差完全源于 MMA 累加微架构，接下来的工程问题便很直接：大模型推理究竟需要多高的内部累加精度，商用芯片当前的配置又是否存在冗余？基于 28 nm 工艺、500 MHz 主频的 RTL 硬件综合（单块 $$K$$ 维上限 64 元素），对 FP8-E4M3、MXFP4 与 NVFP4 展开设计空间扫描后可以发现，模型的等价精度阈值（iso-accuracy threshold，即 WikiText-2 困惑度相对基线波动不超过 $$1\%$$）<mark class="hl hl-mark">远低于现有商用 GPU 的部署水准</mark>。在 CoFDA 架构下，C 融合模式只需 $$F \ge 13$$（FP8 与 NVFP4）或 $$F \ge 11$$（MXFP4）即可守住等价精度，分块大小 $$CS$$ 几乎不影响结果；若改用 C 解耦模式（跨块保持 $$F=23$$），点积级位宽甚至可下探至 $$F=7$$。而在面向分组格式的 GDFS 架构中，组内精度 $$G$$ 才是决定能否进入等价精度区间的关键（三种格式均只需 $$G \ge 4$$），继续拉高组间精度 $$F$$ 难以改善困惑度，只会抬升运算能耗。

<img src="/images/2612.26952v1/fig_06.webp" alt="LLaMA-3.1-8B-Instruct 上 CoFDA 累加设计空间，对比 C 融合与 C 解耦随位宽 F 变化的困惑度与单次运算能耗。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*LLaMA-3.1-8B-Instruct 上 CoFDA 累加设计空间，对比 C 融合与 C 解耦随位宽 F 变化的困惑度与单次运算能耗。*


| 数据格式 | 帕累托最优配置 $$(G, F, GS)$$ | 对比基线 | 芯片面积降幅 | 运算能耗降幅 | 零样本任务最大跌幅 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MXFP4 | $$(4, 11, 16)$$ | Blackwell 原生 $$(6, 35, 16)$$ | $$-20.4\%$$ | $$-16.3\%$$ | $$-0.6$$ 个百分点（WinoGrande） |
| NVFP4 | $$(4, 11, 16)$$ | Blackwell 原生 $$(6, 35, 16)$$ | $$-18.6\%$$ | $$-16.7\%$$ | $$-1.1$$ 个百分点（WinoGrande） |
| FP8-E4M3 | $$(4, 13, 8)$$ | 高精度参考 $$(32, 35)$$ | $$-54.1\%$$ | $$-51.1\%$$ | $$-0.5$$ 个百分点（ARC-E） |

如表所示，商用芯片在组间位宽 $$F$$ 上留出了可观的余量。MXFP4 与 NVFP4 的帕累托最优配置在下游零样本任务跌幅不超过 $1.1$ 个百分点的前提下，相对 Blackwell 原生实现可削减 $$18.6\%$$ 至 $$20.4\%$$ 的芯片面积与 $$16.3\%$$ 至 $$16.7\%$$ 的能耗。针对 MXFP4 还有一个容易被忽略的细节：尽管 OCP MX 规范定义了 $32$ 元素共享缩放块，但硬件上按 $$GS=16$$ 做组内累加反而更划算——采用 $$GS=32$$ 在相同 $$(G, F)$$ 下会因组内逻辑膨胀多占 $$9.7\%$$ 至 $$21.4\%$$（均值 $$16.8\%$$）的面积，却换不来任何困惑度收益。这套精度边界规律同样适用于 7B 至 70B 的 LLaMA、Mistral、Qwen 稠密模型、稀疏激活的 Qwen3-30B-A3B（MoE）、多模态模型 Qwen2.5-VL-7B（MMStar），以及 GSM8K 与 HumanEval 自回归解码任务。

沿着这组实证数据往前看，OCP MX 规范演进与未来低精度芯片设计都有了清晰的边界。标准层面，将累加精度留作“实现定义”虽在早期方便了各厂商兼容既有架构，却让跨平台评测失去了可复现性；后续修订有必要把 $$F$$、$$G$$、$$CS$$、$$GS$$ 及 C 融合/解耦模式纳入显式语义，在基准评测中像标注随机种子一样公开 MMA 配置。硬件选型层面则可归纳为三条准则：面积允许引入解耦级时，<span class="hl hl-green">优先采用 C 解耦架构以释放点积级位宽</span>；采用 GDFS 时把精度预算倾斜给组内位宽 $$G$$（守住 $$G \ge 4$$），避免在 $$F$$ 上过度投入；实现 MXFP4 时将 $32$ 元素存储块拆成 $16$ 元素分组累加。不过，上述结论建立在 BF16 注意力与低精度线性层的默认配置之上；一旦注意力路径也切入 FP8，累加误差的放大效应还会进一步抬高，全链路低精度硬件设计仍需同步评估这一边界。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">低精度评测与硬件选型准则</strong></div>
  <p class="article-callout__body">跨平台复现低精度评测结果时，应将 MMA 累加配置视同随机种子显式公开；芯片设计则应优先采用 C 解耦或将预算倾斜给组内位宽，同时对全链路 FP8 注意力保持谨慎。</p>
</aside>
