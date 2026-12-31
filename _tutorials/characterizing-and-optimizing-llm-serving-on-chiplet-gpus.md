---
layout: default
title: "Chiplet GPU 性能悬崖：MI300X 推理五倍吞吐重构"
seo_title: "Chiplet GPU 性能悬崖：MI300X 推理五倍吞吐重构"
description: "一项基于八卡 MI300X 的系统剖析揭示了潜藏在芯粒边界之下的四大性能根因，并给出了面向 vLLM 的软硬件协同解法。当单片芯片的尺寸逼近光刻机掩膜极限（Reticle Limit）时，通过高带宽片上互连将计算、存储与 I/O 拆分到多颗小芯片（Chiplet）上，便成了新一代 AI 加速器的主流路径。"
arxiv_id: "2612.39729"
paper_published: "2026-12-23"
published_at: "2026-12-31T13:15:08.054736+08:00"
topics:
  - "推理"
  - "AI工程"
tags:
  - "Chiplet GPUs"
  - "Cross-die synchronization"
  - "Die-level partitioning"
  - "Disaggregated prefill-decode serving"
  - "LLM serving"
  - "Shared I/O contention"
related_tutorials:
  - "prefill-vs-decode-bottlenecks-sram-frequency-tradeoffs-and-the-memory-bandwidth-"
  - "efficient-memory-management-for-large-language-model-serving-with-pagedattention"
  - "speculate-wide-answer-narrow-lossless-speculative-tool-execution-for-reasoning-a"
  - "twincore-native-exact-heterogeneous-cpu-gpu-serving-for-memory-constrained-moe-m"
---

<p class="paper-original-title" lang="en">Characterizing and Optimizing LLM Serving on Chiplet GPUs</p>

当多芯粒 GPU 被软件层伪装成统一的逻辑单卡，仅占 HBM 带宽 1% 的跨卡拉取流量便足以引发 15.5 倍的注意力计算骤降。一项基于八卡 MI300X 的系统剖析揭示了潜藏在芯粒边界之下的四大性能根因，并给出了面向 vLLM 的软硬件协同解法。

> ArXiv 原文：https://arxiv.org/abs/2612.39729v1

## 单卡抽象的失效

当单片芯片的尺寸逼近光刻机掩膜极限（Reticle Limit）时，通过高带宽片上互连将计算、存储与 I/O 拆分到多颗小芯片（Chiplet）上，便成了新一代 AI 加速器的主流路径。从 AMD MI300X、MI350X 到 NVIDIA Blackwell，芯粒架构在扩展算力的同时，也重塑了 GPU 内部的物理拓扑。以八卡服务器上的 MI300X 为例，单卡封装内集成了 8 颗计算芯粒（Accelerator Complex Die，XCD）、4 颗 I/O 芯粒（I/O Die，IOD）及 8 组 HBM3 堆栈，对外通过全互联（Full-mesh）的 7 条 xGMI 链路连接其余七张卡。

<img src="/images/2612.39729v1/fig_01.webp" alt="MI300X 芯粒物理布局、八卡基板互联拓扑与片上/片外带宽层级结构，直观呈现计算芯粒、I/O 芯粒与显存的分布式架构。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*MI300X 芯粒物理布局、八卡基板互联拓扑与片上/片外带宽层级结构，直观呈现计算芯粒、I/O 芯粒与显存的分布式架构。*


| 物理层级 | 数量与核心配置 | 聚合带宽 / 链路规格 | 资源共享边界 |
| :--- | :--- | :--- | :--- |
| 计算芯粒（XCD） | 8 颗，每颗 38 CU、独立调度器（MEC）与 4 MiB 私有 L2 | L1 38.6 TB/s；L2 25.5 TB/s；XCD–IOD 6.2 TB/s | 每 2 颗 XCD 接入同一颗 IOD |
| I/O 芯粒（IOD） | 4 颗，每颗含 64 MiB 末级缓存（MALL）与 4 个 SDMA 引擎 | IOD–IOD 2.4 TB/s；共 256 MiB MALL、16 个 SDMA | 本地显存访问与外部通信共用通路 |
| 显存（HBM3） | 8 组堆栈，共 192 GiB | 聚合 4.4–5.3 TB/s（IOD–MEM 实测 4.4 TB/s） | 每颗 IOD 直连 2 组 HBM3 |
| 外部互连（xGMI） | 7 条，按 `{1,2,2,2}` 分布于 4 颗 IOD（IOD 0 含 PCIe Gen5 ×16） | 单向有效载荷约 50 GB/s / 条 | 仅占聚合 HBM 带宽的约 1% |

尽管硬件高度分布式，现有软件栈仍将整卡抽象为一台逻辑单卡（Logical GPU），提供统一的地址空间与执行接口。大语言模型推理广泛采用预填充与解码分离（PD 分离）、张量并行（TP）及混合专家（MoE）架构，必须将短小且受显存带宽制约的 Decode 算子，与高频、细粒度的跨卡通信紧密重叠（Compute–Communication Overlap）。

一旦进入这种并发状态，逻辑单卡假设便会迅速失效。按常规带宽比例估算，单条 xGMI 链路的 50 GB/s 仅占 MI300X 聚合 HBM3 带宽的 1%，理应几乎不干扰本地计算。但实测表明，单对端远程拉取（Pull）并发度跨过 16–24 个线程块（Thread Block）阈值后，并发运行的 Decode Paged Attention 延迟骤增 92.2%；并发达 128 个线程块时，xGMI 吞吐仍停留在 50 GB/s，本地 HBM 带宽却暴跌 93.6%，Attention 减速高达 15.5 倍。反观远程推送（Push），四对端以 198 GB/s 总带宽写入数据时，Attention 延迟仅增加 7%。

抽象失配还会直接危及运行时稳定。在 94 层 Qwen3-235B 模型的未修改 PD 分离部署中，64 条并发通信流推送 KV Cache 会反复触发 ROCm HSA 队列段错误（SIGSEGV），导致进程崩溃。显然，<mark class="hl hl-mark">仅靠聚合带宽指标或逻辑流隔离已无法解释这些非线性崩塌</mark>，必须揭开单卡外壳，顺着物理路径分别剖析计算芯粒与 I/O 芯粒内部的资源耦合。

## 计算芯粒耦合

单卡抽象在计算芯粒（XCD）层面率先失效。即便数据尚未离开计算侧，分布式硬件调度与逻辑全局同步的错配，以及私有缓存的物理边界，也会让并发的计算与通信在芯粒内部深度纠缠。

### 跨芯粒同步放大

在 MI300X 默认的单分区模式（Single Partition Mode, SPX）下，八颗 XCD 合并为一张 304 个计算单元（Compute Unit, CU）的逻辑 GPU，但每颗 XCD 仍各自维护四条独立的硬件命令调度管道（MEC Pipe）。ROCm 运行时按轮询将软件流映射到每个优先级的四个硬件队列，超出数量的队列依然共享这四条物理管道。只要通信流与计算流落入同一条管道，调度器便会在核函数边界以约 95 微秒的时间片轮转切换。

由于各 XCD 的调度器彼此异步，时间片切换很快会演变为跨芯粒相位漂移。在 SPX 全局完成屏障的约束下，哪怕只有一颗 XCD 被调度延迟卡住，其余七颗已执行完毕的 XCD 也只能原地空等。在单核 201.5 微秒纯算术负载的对照测试中，于 Pipe 0 挂载未决跨卡事件后，碰撞管道上的停顿在核心分区模式（Core Partition Mode, CPX，每颗 XCD 独立暴露为 38 CU）下仅为 3.29 微秒，进入 SPX 后却升至 23.17 微秒，放大 7.0 倍；独立管道的波动则不足 0.01 微秒。若假设各 XCD 遭遇停顿相互独立，单芯粒停顿概率 $$p \approx 3.3 / 95.5 \approx 3.5\%$$，则八颗 XCD 在全局屏障前至少触发一次停顿的概率为：

<img src="/images/2612.39729v1/fig_04.webp" alt="碰撞硬件管道上的八颗 XCD 全局执行轨迹，揭示异步调度引发的跨芯粒相位漂移与全局屏障停顿放大机制。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*碰撞硬件管道上的八颗 XCD 全局执行轨迹，揭示异步调度引发的跨芯粒相位漂移与全局屏障停顿放大机制。*



{% raw %}$$
P_{\text{stall}} = 1 - (1 - p)^8 \approx 24.5\%
$${% endraw %}



其中 $$p$$ 为单颗 XCD 的停顿概率，指数 8 对应八颗 XCD 的并行规模，理论放大 7.1 倍与实测 7.0 倍高度吻合。在七节点 SDMA 并发与逐次事件同步场景下，管道碰撞既让 Decode Attention 降速 34–36%，也将聚合 SDMA 吞吐压制在 134.4–139.5 GB/s。当多流超订硬件队列时还会诱发崩溃：在 94 层 Qwen3-235B 的 PD 分离部署中，未修改的 Push 连接器开启 64 条通信流，便反复触发 ROCm HSA 队列多线程提交竞争并导致段错误（SIGSEGV）。

### 缓存隔离失效

为避免算力争抢，传统推理系统习惯预留部分 CU 专供通信。不过 MI300X 上每颗 XCD 的 38 个 CU 共享一块 4 MiB 私有 L2 缓存，且 SPX 仅支持全卡对称的 CU 掩码，软件无法划出整颗 XCD 专跑通信，只能将每颗 XCD 一律拆分为 34+4 或 30+8。计算与通信虽然拿到了互不重叠的 CU，却<span class="hl hl-red">依然挤在每颗 XCD 的私有 L2 缓存里互相驱逐</span>。

以 64 线程块通信压力与 BF16 GEMM、L2 微基准并发为例，不同隔离方式的表现对比如下：


| 分区模式与配置 | 资源划分方式 | GEMM 降速 | L2 访存降速 |
| :--- | :--- | :--- | :--- |
| SPX 共享 | 8 颗 XCD 共享全部 CU | 11.5× | 26.9× |
| SPX 34+4 对称掩码 | 每颗 XCD 内部按 34+4 划分 | 11.0× | 8.0× |
| SPX 30+8 对称掩码 | 每颗 XCD 内部按 30+8 划分 | 17.8×（含 72.3% 波量化损耗） | — |
| CPX 同芯粒共置 | 通信与计算同处单颗 XCD | 11.8× | 32.4× |
| CPX 跨芯粒隔离 | 通信与计算分驻独立 XCD | 2.5% | -0.1% |

SPX 下的对称掩码无法解开缓存耦合，30+8 配置反而因波量化损耗将 GEMM 降速推高至 17.8 倍；只有通过 CPX 按物理芯粒硬隔离，GEMM 降速才降至 2.5%。在八卡 128 MiB RCCL All-to-All 与 GEMM 重叠时，计算和通信耗时分别增加 54.1% 和 53.3%，并发执行反而比串行慢 6%。<span class="hl hl-blue">逻辑 CU 切分绕不开物理缓存边界</span>，有效解耦必须对齐 XCD 实体，或将通信彻底卸载出计算芯粒。

## 共享通路的带宽踩踏

计算芯粒层面的调度与缓存隔离只是硬币的一面，当数据跨出计算单元流向显存或邻卡时，I/O 芯粒（IOD）上的共享通路会成为另一处性能陷阱。在 MI300X 上，每颗 IOD 同时挂载 2 颗 XCD、2 个 HBM3 堆叠以及最多 2 条外部 xGMI 链路。单看纸面带宽，一条 xGMI 链路约 50 GB/s 的单向载荷带宽，仅占整卡聚合 HBM3 带宽（4.4–5.3 TB/s）的 1% 左右，即便 7 条全开也不足 8%。但只要本地访存与外部通信共用 IOD 内部数据通路，传输方向、在途并发度与物理端口的细微差异，就会让这 1% 的外部流量引发剧烈的本地带宽踩踏。

### 拉取拥塞悬崖

通信对本地访存的干扰，首先取决于数据流向。远端写入（Push）通过 xGMI 向目标端显存发出投递写（posted writes），源端发完即释放；远程拉取（Pull）则由消费端向数据源卡发起读请求，数据源卡的 IOD 必须先从本地 HBM 取出数据，生成大量读响应（read responses），再经由共享 IOD 队列从 50 GB/s 的窄口 xGMI 链路逐一排空。

本地显存与外部链路之间存在两个数量级的带宽落差。按 50 GB/s 带宽与约 600 ns 往返延迟折算，单条 xGMI 链路的带宽延迟积（Bandwidth-Delay Product, BDP）仅 30 KiB。零 CU 占用的 SDMA 引擎受硬件队列深度约束，在途请求有上限；由 CU 驱动的远程拉取却会随线程块（thread block）数量线性放大在途请求。一旦并发跨过拐点，外部链路早已饱和，多余的读响应便<span class="hl hl-blue">在共享 IOD 内部堆积并向上游产生背压</span>（backpressure），堵死同属该 IOD 的本地 HBM 访存。硬件计数器印证了这一传播链路：跨过拐点后，外部读延迟激增 5.35 倍，L2 标签流水线停顿放大 12.2 倍，CU 波前等待暴涨 9.56 倍，而 L2 命中率稳定在 8.91–9.03% 且无一致性侦听，排除了缓存污染的可能。

<img src="/images/2612.39729v1/fig_06.webp" alt="共享 I/O 芯粒上的通路争用与读响应背压机制，刻画远程拉取流量如何阻塞本地显存访问并诱发带宽踩踏。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*共享 I/O 芯粒上的通路争用与读响应背压机制，刻画远程拉取流量如何阻塞本地显存访问并诱发带宽踩踏。*


| 传输模式 | 并发与对端规模 | 实测 xGMI 吞吐 | 本地 HBM 带宽降幅 | 本地算子降速 |
| :--- | :--- | :--- | :--- | :--- |
| CU-Pull（拐点下） | 7 对端 × 8 线程块 | 296.0 GB/s | 轻微 | Decode Attention +4.7% |
| CU-Pull（拐点上） | 1 对端 × 128 线程块 | ~50.2 GB/s | -93.6% | Decode Attention 15.5× |
| SDMA Pull | 7 对端 | 303.6–309.6 GB/s | -42.6% | 典型算子 +50.1%–135.7% |
| CU-Push / SDMA Push | 4 对端 / 7 对端 | 198.0 / 340.4 GB/s | 极低 | Attention +7% / 算子 +0.3%–11.2% |

从实测数据看，单对端 CU-Pull 的悬崖落在 16–24 个线程块之间：刚跨过拐点时，xGMI 停在 50.16 GB/s，本地 HBM 带宽已骤降 57.8%，Decode Attention 延迟跃升 92.2%；并发推至 128 个线程块后，HBM 带宽暴跌 93.6%，Attention 慢至 15.5 倍。七对端并发时，拐点进一步前移至每对端 8–16 个线程块，过载后 MoE 分组 GEMM 降速高达 26.2 倍，聚合 xGMI 吞吐反而倒跌 41%。反观 Push 路径，四对端远程写跑出 198 GB/s（单链路 4 倍吞吐）仅致 Attention 降速 7%；七对端 SDMA Push 飙至 340.4 GB/s 时，各类算子降幅也仅在 0.3–11.2% 之间。

### 异构端口失衡

即便避开了高并发过载，逻辑上完全对等的 xGMI 链路在物理层也暗藏失衡。MI300X 的每颗 IOD 集成两个 $$\times 16$$ 外部端口：Port 0（Even，偶数口）是支持 PCIe Gen5 与 xGMI 切换的复用口，Port 1（Odd，奇数口）则是专用 xGMI 口。由于 IOD 0 必须将 Even 口留给主机 PCIe，其余三颗 IOD 两口全作 xGMI，四颗 IOD 上的外部链路形成 $$\{1, 2, 2, 2\}$$ 的不均分布。整机八卡全互联的 28 条物理链路，由此分化为 14 条 Odd–Odd、4 条 Odd–Even 混合链路与 10 条 Even–Even 链路。

在 16 线程块 CU-Pull、链路吞吐相近（47.8–49.6 GB/s）的测试中，同一颗 IOD 上两条链路的干扰截然不同：Odd 出口仅使本地 HBM 带宽下降 9.1–12.7%（跨三张源卡均值 7.4–8.6%），Even 出口的降幅却达 25.4–36.4%（跨三张源卡均值 29.0–34.4%），平白高出 15–25 个百分点。在混合链路上反转拉取方向后，吞吐维持在 49.0–49.7 GB/s，Odd 出口仅损失 5.4–8.1% HBM 带宽，切回 Even 出口立刻飙至 26.8–28.3%；且更低往返延迟的 Even 链路（499 ns，降 30.7%）干扰远重于高延迟 Odd 链路（594 ns，降 8.6%）。这指向 IOD 内部端口仲裁（port arbitration）的非对称——<span class="hl hl-red">Even 口比 Odd 口更早触发背压</span>，将 CU-Pull 拐点从 16 线程块提前至 12–14 线程块。

在全卡内存交错（memory striping）下，单条 Even 口的局部拥塞（如 64 线程块）还会沿 IOD 间互连扩散，令其余三颗 IOD 的 HBM 带宽暴跌 74–92%。放到八卡 Qwen3-235B 的未修改 vLLM PD 分离部署中，仅是将对端放置在 Even 而非 Odd 出口上，Decode 阶段的 p95 TPOT 就升高了 15.8%（从 35.00 ms 升至 40.52 ms），跨次运行波动扩大 5.1–7.5 倍。不过一旦改用 Push 传输，端口差异便会大幅抹平，SDMA Push 下两类端口的本地干扰均收敛至 6.2%。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">警惕 1% 流量的背压放大</strong></div>
  <p class="article-callout__body">远程拉取的读响应受限于窄口 xGMI 排空速度，在共享 IOD 内堆积形成背压，且 Even 复用口比 Odd 专用口更早触发拥塞，极易拖垮整卡本地 HBM 访存。</p>
</aside>

## 重构芯粒调度

底层芯粒布局短期内无法更改，推理系统要绕开上述性能悬崖，只能打破“逻辑单卡”的盲区，让软件调度顺应物理硬件的真实脉络。围绕传输选型、执行协同与物理边界三条准则，借助轻量级 HIP/Python 钩子即可在 vLLM 中完成改造，无需改动推理引擎核心或 ROCm 驱动。

### 匹配物理通路

语义等价的通信原语，在物理通路上代价迥异。传统 PD 分离连接器（如 NIXL、Mooncake）习惯由持有 KV 缓存槽位的 Decode 端发起 Pull，结果导致读响应在源端 IOD 堆积。重构的关键在于<span class="hl hl-blue">将缓冲所有权与传输发起方解耦</span>：Decode 端照旧负责分配分页 KV 槽位，并在握手阶段把目标偏移量与进程间通信（IPC）句柄交给 Prefill 端，由 Prefill 端通过零计算单元占用的 `hipMemcpyAsync` 发起 SDMA Push。

这种做法既借由投递写（Posted Write）避开了共享 IOD 读背压，又将数据搬运彻底卸载出 XCD，避免 SPX 下对称预留 CU 污染各芯粒私有的 4 MiB L2 缓存。此外，开启计算通信重叠前也应核算净收益——譬如八卡 RCCL All-to-All 与 GEMM 并发反而比串行慢 6%，此时强行重叠得不偿失。若集合通信中无法避开 CU 驱动的 Pull，则须按带宽延迟积（BDP）拐点主动限流：在 MI300X 上将单对端限制在 12 个线程块以内、七对端限制在每对端 8 个线程块以内，优先保住本地访存通路。

### 对齐硬件边界

选对通路后，还需将逻辑流与任务放置对齐到物理调度域和芯粒边界。为消除跨 XCD 同步放大与队列提交竞争，连接器在启动时先以单线程 `HW_ID` 内核探测 PyTorch 计算流所在的物理 MEC 管道（TP=1 为 Pipe 3，TP=2/4 为 Pipe 0），释放与其撞车的候选流，仅将非计算管道的队列轮询复用给各远端节点，并严格保证每条队列由单宿主线程写入。同步层面则利用流内先进先出（FIFO）顺序，将发往同一对端的 $$L$$ 层 KV 传输合并为请求边界的单个复用事件（禁用计时），使事件屏障减少 48–94 倍，聚合 SDMA 吞吐从 134.4–139.5 GB/s 回升至 328.4 GB/s，同时保持逐比特精度一致。

在跨卡与卡内放置上，编排器启动时探测物理 xGMI 端口奇偶性，将集合通信环路优先映射至全 Odd 链路（如 `{0, 4, 6, 1}`），并为 Pull 流量对齐 Odd 出口；若物理位置受限，则回退至 Push 传输或并发限流。卡内则视模型分片规模而定，当分片适配单颗 XCD 容量时切换至 CPX 模式实现物理缓存隔离，否则保留 SPX 并坚持 SDMA 卸载。


| 设计准则 | 针对根因 | vLLM 落地机制与效果 |
| :--- | :--- | :--- |
| 匹配物理通路 | 共享 IOD 读背压、L2 缓存污染 | 解耦缓冲所有权与传输发起，改用 Prefill 端 SDMA Push；CU Pull 按 BDP 限流（$$\le 12$$ / $$\le 8$$ 线程块） |
| 协同物理调度 | 跨 XCD 同步放大、队列提交崩溃 | `HW_ID` 探测隔离非计算 MEC 管道；$$L$$ 层 KV 合并单事件，屏障减 48–94 倍，SDMA 恢复至 328.4 GB/s |
| 尊重硬件边界 | 端口异构失衡、对称 CU 切分失效 | 启动探测拓扑并绑定全 Odd 环路 `{0, 4, 6, 1}`；小分片切 CPX 物理隔离，大分片留 SPX 配合 SDMA 卸载 |

## 实测收益的边界

将上述芯粒感知机制集成到 vLLM 0.28.1 后，在八卡 MI300X 节点（SPX/NPS1 模式、ROCm 7.2.4、开启 HIP Graphs、关闭前缀缓存）上，针对 30B 至 671B 的四款开源大模型开展了 PD 分离端到端实测。结果呈现出清晰的两极分化：<span class="hl hl-green">中小模型在吞吐与尾延迟上双双跃升，大模型则主要收获尾延迟收敛与运行稳定性</span>。


| 模型规模 | 对比基线 | 吞吐收益 | p95 TPOT 降幅 | 核心收益来源 |
| :--- | :--- | :--- | :--- | :--- |
| 中小模型（如 Qwen3-30B） | 共置部署 / 未改 PD 分离 | 5.08 倍 / 2.11 倍 | 较共置降 16.3 倍 | 消除 IOD 读背压与跨芯粒同步停顿 |
| 大模型（如 Qwen3-235B 至 671B） | 未改 PD 分离（含 TP） | 基本持平 | 降 27.1%–54.2% | 抹平尾延迟并消除 HSA 队列崩溃 |

收益分化源于计算与通信的耗时占比不同。30B 模型的单步 Decode 核函数极短，极易被共享 IOD 读拥塞与跨 XCD 屏障放大拖垮，改用 SDMA Push 并合并事件后，闲置算力随即释放；而 235B 至 671B 模型普遍依赖多卡张量并行，整体吞吐受制于算力与集合通信本身，优化的价值更多体现在压低延迟毛刺，以及避免 94 层模型在 64 条通信流下触发 HSA 队列竞争崩溃。

不过，SPX 模式下的纯软件优化仍存在硬边界。只要保留逻辑单卡视图，软件便无法隔离各 XCD 的 4 MiB 私有 L2 缓存，也难以将硬件屏障收缩到局部芯粒。譬如在 SPX 下强行重叠八卡 RCCL All-to-All 与 GEMM，反而会因缓存争抢比串行执行慢 6%。

工程落地需按负载特征务实取舍。权重超出单颗 XCD 的中大模型，首选保留 SPX，用 SDMA Push 配合管道探测与事件合并承担 KV 传输；若受限于 Pull 语义，则将对端映射至 Odd 端口并压低并发（单对端不超 12 个线程块，七对端每路不超 8 个）。仅当分片能完整落入单颗 38-CU 芯粒时，才宜切入 CPX 换取物理缓存隔离。待未来硬件开放非对称按芯粒 CU 掩码，系统才能<mark class="hl hl-mark">在不拆散逻辑单卡的前提下兼得算力密度与芯粒隔离</mark>。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">芯粒感知调度的落地选型</strong></div>
  <p class="article-callout__body">中大模型宜保留 SPX 并以 SDMA Push 配合管道隔离、事件合并承担通信；仅当模型分片可完整装入单颗 XCD 时，再切换 CPX 换取物理 L2 缓存隔离。</p>
</aside>
