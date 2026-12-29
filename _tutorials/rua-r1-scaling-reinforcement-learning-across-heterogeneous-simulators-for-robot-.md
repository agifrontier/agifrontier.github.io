---
layout: default
title: "RUA-R1：跨异构仿真器纯在线强化学习实现机械臂零样本泛化"
seo_title: "RUA-R1：跨异构仿真器纯在线强化学习实现机械臂零样本泛化"
description: "RUA-R1 基于 Qwen3.8-27B 在七个异构仿真器、十种机械臂构型上开展大规模异步强化学习，展示了物理多样性如何重塑具身泛化的扩展规律。"
arxiv_id: "2612.41437"
paper_published: "2026-12-24"
published_at: "2026-12-28T13:15:14.724897+08:00"
topics:
  - "具身智能"
  - "AI Agent"
tags:
  - "Asynchronous Rollouts"
  - "Cross-Embodiment Generalization"
  - "DAGPO"
  - "Frontier Curriculum"
  - "Heterogeneous Simulators"
  - "Online Reinforcement Learning"
related_tutorials:
  - "worldrua-zero-shot-robot-use-agents-with-a-built-in-world-model"
  - "bayesian-rua-posterior-guided-epistemic-control-across-robot-use-agents"
  - "world-model-for-robot-learning-a-comprehensive-survey"
  - "kimi-k15-scaling-reinforcement-learning-with-llms"
---

<p class="paper-original-title" lang="en">RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents</p>

纯在线强化学习正让视觉语言模型摆脱昂贵的真机示教数据，但局限于单一仿真器往往只能练出依赖固定视角的视觉捷径。RUA-R1 基于 Qwen3.8-27B 在七个异构仿真器、十种机械臂构型上开展大规模异步强化学习，展示了物理多样性如何重塑具身泛化的扩展规律。

> ArXiv 原文：https://arxiv.org/abs/2612.41437v1

## 单一仿真器的捷径

让视觉语言模型（VLM）操控机械臂，常见路线是依赖大量示教轨迹做监督微调（Supervised Fine-Tuning, SFT），但每换一批新任务或新本体，采集与校验数据的代价便水涨船高。无示教的纯在线强化学习（Online RL）绕开了人工示教，由仿真器直接判定任务成败，让机器人操作智能体（Robot-Use Agent, RUA）在反复试错中自行习得策略。顺着这一思路，早期探索普遍聚焦于在单一仿真器内程序化扩充成百上千个任务。

不过，只要交互始终局限于单一仿真器，任务数量再多，背后共享的仍是固定的相机位姿、渲染管线与接触物理模型。策略很容易借此走上视觉捷径（Visual Shortcut）——跳过对三维几何关系的真实理解，<span class="hl hl-red">直接把二维图像坐标映射到桌面落点</span>。继续堆叠训练步数只会反复加固这条捷径，却从未检验过视角或环境变化后映射是否依然成立。一旦面对 LIBERO-PRO 这类物体位置或任务目标发生扰动的分布外（Out-of-Distribution, OOD）场景，单仿真器训练的策略便会露出破绽，成功率较分布内骤降 6.4 个百分点。

要打破这种单域过拟合，就必须把在线 RL 推向跨 7 个仿真器、5 种物理引擎、10 种机械臂构型的 13,890 个异构场景。只是迈出这一步后，三道彼此纠缠的工程阻碍随之浮现：其一是冷启动探索难，27B 量级的开源多模态模型在训练初期难以直接从 RGB 图像推算出精确的三维末端位姿，极易陷入奖励稀疏；其二是长视野信用分配难，仿真器只在回合末给出整体结果，策略既要联合优化主动感知查询与多步物理执行，又要应对组内全成或全败引发的梯度消失以及异步更新带来的策略滞后；其三是 20 倍耗时偏斜，轻量级光栅化桌面任务与带光线追踪、运动规划器的双臂任务之间，中位回合时长相差高达 20 倍，<span class="hl hl-red">快仿真器若不加约束便会迅速淹没梯度更新</span>，令慢仿真器的异构经验形同虚设。

<img src="/images/2612.41437v1/fig_01.webp" alt="RUA-R1 系统总览：协同设计交互底座、DAGPO 优化与异构基础设施，在多仿真器上扩展无示教纯在线强化学习。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*RUA-R1 系统总览：协同设计交互底座、DAGPO 优化与异构基础设施，在多仿真器上扩展无示教纯在线强化学习。*

## 跨本体交互底座

让 27B 参数量的开源视觉语言模型（Vision-Language Model, VLM）跨越八个异构仿真器、五种物理引擎与十一种机械臂构型（4–14 DoF），直接从 2D RGB 图像回归末端位姿极易陷入冷启动奖励稀疏，逐拍推理也会拖慢闭环响应。RUA-Harness 将确定性三维几何计算、坐标对齐与动作分块下沉为原生工具，把模型的思维链留给空间核验与失败恢复；与此同时，各引擎原生的渲染管线、运动规划器失效模式与接触物理全部原样保留，<mark class="hl hl-mark">不以抹平物理多样性为代价换取统一接口</mark>。

### 规范化空间表达

面对各仿真器迥异的世界坐标系与机械臂尺寸，RUA-Harness 在接口边界先统一了本体状态与空间表达。每个平台通过刚体基座变换 $$(R_{\text{base}}, o_{\text{base}})$$ 与工具对齐矩阵 $$R_{\text{tool\_align}}$$，将仿真器原生的末端位姿 $$(p_{\text{world}}, R_{\text{world}})$$ 映射至规范安装基座坐标系（Canonical Mounting-Base Frame）：



{% raw %}$$
p_{\text{can}} = R_{\text{base}}^\top (p_{\text{world}} - o_{\text{base}}), \quad R_{\text{can}} = R_{\text{base}}^\top R_{\text{world}} R_{\text{tool\_align}}
$${% endraw %}



其中 $$+X$$ 朝前、$$+Y$$ 朝左、$$+Z$$ 竖直向上；线性坐标统一以厘米计量，姿态采用固定轴滚转-俯仰-偏航角（弧度制）。单臂场景下 $$o_{\text{base}}$$ 取基座中心，双臂场景则取左右基座中点，使 $$+Y$$ 自然区分左、右工作空间。在此基础上，夹爪工具中心点（Tool Center Point, TCP）统一定义在双指内垫接触质心，消除不同构型的法兰偏置；夹爪开度归一化至 $$[0, 1]$$ 并附带物理指间余量反馈，跨轮次保持指令位姿以防闲置臂在重力下下垂。

为避免依赖真机上无法获取的仿真器真值状态，感知决策空间 $$\mathcal{U}_{\text{perc}}$$ 仅暴露三个基于标定 RGB-D 的只读工具：`view_env` 按需采集多视角图像；`segment` 调用冻结的 SAM 3 生成实例掩码，结合相机内外参与深度图将有效像素反投影为规范三维点云，直接以紧凑 JSON 返回质心、顶面高度、三维尺寸与主轴偏航角，省去向模型上下文注入冗余掩码图的开销；`back_project` 则对指定像素、边框或缓存掩码做按需深度反投影，用于精确测量抓取点与放置余量。

### 分块闭环执行

完成空间对齐后，每轮交互仅输出一次工具调用，在主动感知 $$\mathcal{U}_{\text{perc}}$$ 与分块执行 $$\mathcal{U}_{\text{act}}$$ 之间交替推进：


| 决策空间 | 原生工具 | 物理步进 | 核心职责 |
| :--- | :--- | :--- | :--- |
| 主动感知 $$\mathcal{U}_{\text{perc}}$$ | `view_env`、`segment`、`back_project` | 否 | 采集 RGB-D 并输出 3D 质心、顶面高度与尺寸 JSON |
| 分块执行 $$\mathcal{U}_{\text{act}}$$ | `execute_actions` | 是 | 派发 $$1 \le K \le K_{\max}$$ 步动作块并回传结构化反馈 |

针对“悬停—下降—闭合—抬起”这类连续操作，`execute_actions` 单次派发最多 $$K_{\max}$$ 步 `move_to` 与 `set_gripper` 原子动作（常规操作 $$K_{\max}=4$$，画布绘制任务 RoboPaint 中 $$K_{\max}=16$$），并在执行逻辑上区分运动受阻与抓取接触：若 `move_to` 遇阻或逆运动学求解失败（返回 `partial` 或 `error`），动作块立即中止，将实测位姿、跟踪残差与终止状态打包为结构化执行反馈，供下一轮闭环重规划；若 `set_gripper` 因夹住物体触发 `partial`，后续抬起动作则无缝继续执行，避免在接触瞬间被打断。

<img src="/images/2612.41437v1/fig_03.webp" alt="RUA-R1 方法架构：RUA-Harness 将闭环交互统一为主动 RGB-D 三维感知与多步分块执行，并输出结构化执行反馈。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*RUA-R1 方法架构：RUA-Harness 将闭环交互统一为主动 RGB-D 三维感知与多步分块执行，并输出结构化执行反馈。*

长视野任务中，多视角历史会随轮次线性膨胀并拖慢推理。为此，动态上下文压缩（Dynamic Context Compaction）采用惰性滑动窗口策略：在历史 Token 数未超过预算 $$B_{\text{comp}}$$ 前，上下文严格以前缀追加方式增长以最大化 KV-cache 复用；一旦越界，调度器便锚定任务目标与初始观测 $$(g, o_0)$$、保留末尾窗口，并将压缩前历史封存为独立的强化学习训练链。

这套交互底座显著缓解了冷启动探索难题：在未经任何微调的情况下，仅为 `Qwen3.8-27B` 接入 RUA-Harness，其在 LIBERO 上的<span class="hl hl-green">零样本冷启动成功率便提升超过 8 倍</span>，为后续跨仿真器在线强化学习提供了稳定起点。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">工具下沉与物理保真的平衡</strong></div>
  <p class="article-callout__body">跨本体底座的核心在于解耦几何计算与策略决策：将坐标变换与深度反投影交由确定性工具，把模型算力留给高层空间核验，同时原样保留各引擎物理特性，从源头杜绝跨仿真器泛化失真。</p>
</aside>

## DAGPO 异步优化

统一交互底座打通了多本体接口，但要在异构仿真器上仅靠在线强化学习（online RL）训出单一通用策略，算法层必须同时跨过两道门槛：既要把稀疏的任务成败同时归因给主动感知和物理执行，又要在异步采样滞后与任务难度饱和之间维持稳定的梯度信号。解耦异步组策略优化（Decoupled Asynchronous Group Policy Optimization, DAGPO）正是围绕这两个问题展开设计的。

### 联合信用分配

在双决策空间下，只读的 3D 几何查询（$$\mathcal{U}_{\text{perc}}$$）不会推进物理状态，底层分割模型（SAM 3）也保持冻结，策略却必须学会何时测距、如何据此编排动作块（$$\mathcal{U}_{\text{act}}$$）。DAGPO 让两类调用共享整条轨迹的结果回报：只要一次 `segment` 或 `back_project` 查询帮助后续动作拿到更高任务分或更快从失败中恢复，对应轮次就会分摊到正向优势。

为防止模型在推理中冗长啰嗦，DAGPO 将仿真器原始任务分 $$R_{\text{task}}(\tau_i) \in [0, 1]$$ 与用于优化的塑形回报 $$R_i$$ 分离：单轮输出超过软长度阈值时按峰值超长比例扣分，触及硬上限截断则直接给予负惩罚。不过，组相对优势计算中的零方差过滤严格基于无惩罚的 $$R_{\text{task}}$$，<span class="hl hl-red">避免全组物理失败却因部分轨迹截断而漏出虚假的正向优势</span>；对于偶发的工具格式重试轮次，仅在轨迹优势为负时保留惩罚梯度，正向优势时则将其掩码屏蔽。

更棘手的挑战来自异步多轮采样。长视野轨迹往往跨越多个历史策略快照 $$\pi_{\text{behav}}$$，而演员（actor）每步更新又要遍历多个小批量，离策略（off-policy）滞后很容易引发梯度震荡。DAGPO 在每个更新步开始时，用当前参数做一次前向计算生成近端锚点 $$\pi_{\text{recomp}}$$，从而把动态压缩后的各段前缀链 $$j$$ 上每个 Token 的概率比拆成两项：



{% raw %}$$w_{j,t} = \frac{\pi_{\text{recomp}}(y_{j,t} \mid x_{j,<t})}{\pi_{\text{behav}}(y_{j,t} \mid x_{j,<t})}, \quad r_{j,t}(\theta) = \frac{\pi_{\theta}(y_{j,t} \mid x_{j,<t})}{\pi_{\text{recomp}}(y_{j,t} \mid x_{j,<t})}$${% endraw %}



其中 $$x_{j,<t}$$ 为当前 Token $$y_{j,t}$$ 之前的多模态上下文前缀，$$w_{j,t}$$ 度量采样与更新之间的历史偏移，$$r_{j,t}(\theta)$$ 负责本步内的近端优化。训练时先用双侧信任区间掩码剔除 $$w_{j,t}$$ 越界的极端 Token，再对保留权重做上限截断，配合非对称裁剪目标更新参数。同时，损失函数保留过滤前的有效 Token 数作分母以防梯度膨胀，并按链长比例加权，保证每条逻辑轨迹不论被上下文压缩切分成几段，贡献的总体权重始终一致。

### 前沿课程采样

组相对优化高度依赖组内胜负差异来产生梯度。训练初期，未经监督微调（SFT）的基座模型面对长视野双臂任务几乎全军覆没；训练后期，已掌握的固定任务池又会涌现大量全满分样本。这两种极端都会因组内零方差被过滤掉，白白消耗采样算力。对照实验显示，若仅在固定的五个仿真器池上将均匀采样的 RL 步数翻倍，四基准平均成功率会停滞在 71.4% 的平台期。

为此，DAGPO 采用两阶段异构前沿课程，逐步将算力推向策略能力边界：


| 课程阶段 | 训练步数 | 活跃仿真器范围 | 采样机制 | 核心训练目标 |
| :--- | :--- | :--- | :--- | :--- |
| 第一阶段 | Steps 1–65 | 5 个单臂及连续轨迹仿真器 | 均匀采样 | 建立基座坐标系 3D 定位、分块执行与精炼推理 |
| 第二阶段 | Steps 66–200 | 扩展至全部 7 个仿真器 | 10%–85% 前沿难度采样 | 攻克双臂协作（RoboTwin 2.0）与长视野交互（RoboDojo） |

第二阶段引入的分层前沿难度采样器（Hierarchical Frontier Difficulty Sampler）会按技能桶持续追踪成功率的指数移动平均，<span class="hl hl-blue">将满权重（1.0）集中在成功率处于 10%–85% 的活跃难度前沿</span>，同时调低已掌握技能（高于 85%）的采样权重并冷却持续零分桶。这一组合顺利突破了 71.4% 的固定池饱和平台，在四基准上将平均成功率推高至 80.0%，并将全部在线 RL 算力控制在 11,000 H100 GPU-hours。当然，课程采样只在源头规定了理想的任务配比，面对不同物理引擎高达 20 倍的回合耗时偏斜，如何保证真正进入梯度更新的批次不被快仿真器稀释，还需要底层基础设施来兜底。

## 破解二十倍耗时偏斜

课程采样决定了任务派发意图，但真正主导梯度更新的是零方差过滤后的有效批次分布 $$\tilde{P}_{\text{batch}}$$。七大异构仿真器之间，轻量光栅化任务与光追双臂任务的中位回合耗时相差 20 倍，单进程显存占用也跨数个量级。常规调度下，快池会迅速挤满缓冲区并抢占推理带宽，慢池经零方差过滤后几无有效样本留存，导致梯度被单一快域垄断。基于 RLinf 与 RPent 构建的 RUA-Infra，从显存放置与异步流控两层协同破解了这一偏斜。

在硬件布局上，RUA-Infra 按状态边界采用混合 GPU 放置（Hybrid GPU Placement）。持有常驻场景图的仿真节点与 RL 节点空间解耦，避免跨步重载场景：重负载的 PhysX 5 光追池（RoboLab-120 与 RoboDojo）独占专用 GPU，其余五个轻量池则与 cuRobo 规划器及冻结的 SAM 3 分割服务共享仿真卡，并辅以实时显存准入与进程回收。RL 节点则在统一 GPU 池上分时复用推理采样与策略更新：一旦凑齐有效批次，调度器便暂停在途回合，卸载推理引擎并就地完成参数更新与权重同步，随后在离策略校正下恢复采样。这种暂停-恢复机制的<span class="hl hl-green">切换开销仅占稳态单步时间的 2.1%</span>，既消除了长尾同步屏障，也省去了静态切分推理与训练卡比的调优负担。

在轨迹调度上，RUA-Infra 依靠三道非阻塞流控守住慢池样本配额。先<span class="hl hl-blue">以回合级早释放槽位打破组内长尾空占</span>：单条未触发格式重试的正常回合结束即结算奖励并归还工作槽位，无需苦等同组 $$G$$ 条轨迹全部收尾，空闲槽位跨组凑齐 $$G$$ 个便可启动新组（极少数含重试的轨迹延迟逻辑关闭，以维持组符号门控掩码精确）。再以就绪缓冲区限流刹车压制快池洪峰：为各仿真器 $$e$$ 设定单步有效组配额 $$[G_{\min}^{(e)}, G_{\max}^{(e)}]$$，优先补齐未达下限 $$G_{\min}^{(e)}$$ 的慢池；一旦快池已过滤的就绪组数 $$B_e$$ 触及由系数 $$\kappa_{\text{ready}} > 1$$ 划定的上限：



{% raw %}$$
B_e \ge \left\lceil \kappa_{\text{ready}} G_{\max}^{(e)} \right\rceil
$${% endraw %}



调度器便暂停该池的新增超额派发，将推理带宽让渡给慢池。最后按仿真器配额均衡组批，主动淘汰超出最大策略版本滞后的陈旧轨迹组，确保慢池持续为策略更新贡献有效梯度。


| 协同机制 | 解决的核心瓶颈 | 关键策略与收益 |
| --- | --- | --- |
| 混合 GPU 放置 | 显存争抢与长尾阻塞 | 仿真节点解耦保活；RL 节点分时复用，切换开销仅占单步 2.1% |
| 回合级早释放槽位 | 组内慢回合空占槽位 | 正常回合结束即归还槽位，跨组池化复用仿真并发度 |
| 就绪缓冲区刹车 | 快池抢占推理带宽 | 优先补齐 $$G_{\min}^{(e)}$$，快池达 $$\lceil \kappa_{\text{ready}} G_{\max}^{(e)} \rceil$$ 即暂停派发 |
| 配额均衡组批 | 快域淹没梯度更新 | 淘汰超滞后陈旧组，严格按仿真器配额拼装训练批次 |

## 异构扩展的实证边界

### 多样性驱动的扩展律

当交互底座、异步优化与异构调度全部就位，真正决定这套路线价值的，是跨仿真器经验能否改写物理泛化的扩展曲线。对照实验给出了清晰信号：在相同更新预算下，提高训练仿真器的多样性，可将策略达到 85% 准确率所需的目标域回合数缩减 2.3 倍，并消除单仿真器训练在分布外（Out-of-Distribution, OOD）扰动下的性能退化。具体到 LIBERO-PRO 的零样本评测，RUA-R1 取得 88.3% 的成功率，较 LIBERO 原基准的 89.0% 仅微降 0.7 个百分点。

<img src="/images/2612.41437v1/fig_06.webp" alt="异构仿真器扩展对照实验：左侧比较等效 LIBERO 收敛下不同训练仿真器层级的分布外泛化差距，右侧呈现多基准扩展表现。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*异构仿真器扩展对照实验：左侧比较等效 LIBERO 收敛下不同训练仿真器层级的分布外泛化差距，右侧呈现多基准扩展表现。*


| 模型路线 | 四基准均值 | LIBERO-PRO 零样本 | 七项通用基准均值 | LIBERO-PRO 单回合 Token |
| :--- | :---: | :---: | :---: | :---: |
| Qwen3.8-27B（同接口基座） | 19.9% | 15.0% | 81.82% | 40.8k |
| PEAR-27B（纯 RL 基线） | 48.1% | 67.6% | — | 47.0k |
| Lento 1.0（轨迹 SFT） | 70.3% | 76.7% | 79.23% | — |
| RUA-R1（七仿真器纯 RL） | 80.0% | 88.3% | 81.96% | 10.1k |

横跨 LIBERO、LIBERO-PRO、RoboLab-120 与 RoboTwin 2.0 四项操作基准，RUA-R1 的平均成功率达到 80.0%，比同一交互接口下的基座模型高出 60.1 个百分点。更有工程参考意义的一点在于通用能力的保留：相比依赖示范轨迹做监督微调（SFT）的 Lento 1.0（七项通用多模态、数学与代码基准均值降至 79.23%），纯在线强化学习训练出的 RUA-R1 守住了 81.96% 的均分，略高于基座模型的 81.82%，<mark class="hl hl-mark">没有因为特化操作技能而牺牲原有的推理与编码底子</mark>。

### 零样本真机迁移代价

未经真机示范的策略能否直接越过虚实鸿沟，是检验泛化边界的另一块试金石。在未参与训练的 RoboUniverse 仿真器以及单/双臂 Franka FR3、双臂 ARX X5、单臂 YAM 四类实体机械臂平台上，RUA-R1 均实现了零样本迁移。在配对真机测试中，其任务成功率与闭源前沿模型 GPT-6 Astra 持平；受益于本地推理与多步动作分块，端到端执行耗时从 207.3 秒缩短至 67.5 秒，提速最高达 3.1 倍。同时，主动几何查询与动态上下文压缩也大幅压低了推理开销，在 LIBERO-PRO 上的单回合 Token 消耗较 PEAR 减少 78.5%。

不过，这套高泛化、低延迟的表现建立在三项明确的工程前提之上。其一，<span class="hl hl-red">三维反投影强依赖标定完备的 RGB-D 相机</span>，真机环境中一旦出现深度噪点、透明反光物体或外参漂移，定位误差会直接传导至末端执行。其二，跨本体零样本迁移要求预先完成规范基座坐标系与工具中心点（TCP）标定，譬如真机白板绘字场景仍需单独标定笔尖触板高度与姿态。其三，万卡时级（11,000 H100 GPU-hours）的异构仿真与在线强化学习算力投入，对中小团队而言仍是一道现实门槛。只有当硬件标定体系与多引擎仿真基建具备一定成熟度时，跨仿真器纯在线强化学习的红利才能在真实产线中稳定兑现。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">真机零样本迁移的落地前提</strong></div>
  <p class="article-callout__body">纯在线强化学习虽省去了真机示教采集，但并非零门槛替代方案。产线部署仍需保证 RGB-D 外参标定精度与工具中心点对齐，且反光或透明物体引发的深度噪点会直接放大末端抓取误差。</p>
</aside>
