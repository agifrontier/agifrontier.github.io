---
layout: default
title: "Spatial Intelligence：让智能体扎根物理世界"
seo_title: "Spatial Intelligence：让智能体扎根物理世界"
description: "这篇涵盖五大板块的系统手册，梳理了 Spatial Intelligence 从多维表征、闭环推理到世界模型生成的完整技术版图。过去十年，人工智能的主线一直沿着数据中心范式狂飙突进：更大的参数规模、更庞大的静态语料。"
arxiv_id: "2612.31362"
paper_published: "2026-12-18"
published_at: "2026-12-22T13:15:08.759485+08:00"
topics:
  - "AI Agent"
tags:
  - "AI Agent"
  - "AI论文解读"
related_tutorials:
  - "agentic-ai-a-comprehensive-survey-of-architectures-applications-and-future-direc"
  - "ai-agent-systems-architectures-applications-and-evaluation"
  - "tencent-workbuddy-bench-a-multi-domain-coding-agent-benchmark-with-contamination"
  - "osreward-instituting-standardized-evaluation-for-cross-platform-computer-use-rew"
---

<p class="paper-original-title" lang="en">Spatial Intelligence: Foundations, Architectures, Methodologies, Applications and Challenges</p>

大语言模型在静态文本中展现出惊人的流畅度，却始终受困于脱离物理环境的失重状态。这篇涵盖五大板块的系统手册，梳理了 Spatial Intelligence 从多维表征、闭环推理到世界模型生成的完整技术版图。

> ArXiv 原文：https://arxiv.org/abs/2612.31362v1

## 静态语料的瓶颈

过去十年，人工智能的主线一直沿着数据中心范式狂飙突进：更大的参数规模、更庞大的静态语料，最终催生了语言流畅、具备广泛泛化能力的大语言模型（Large Language Models, LLMs）。不过，这套建立在离线文本上的范式存在天然的“脱地”局限。本质上，<span class="hl hl-red">纯文本大模型仍属于静态的输入输出函数逼近器</span>，它们能用优美的修辞描写桌上的一只茶杯，却既看不见茶杯的三维位置，也无法理解推倒它会引发何种物理后果。仅凭人类写就的文字符号做统计关联，模型触及不到真实世界中的几何约束、因果机制与物理可供性（Affordance）。

近年来，来自视觉认知、神经网络架构与强化学习（Reinforcement Learning, RL）三个领域的代表人物，不约而同地从各自视角对纯文本路线提出了尖锐批判：


| 提出者 | 切入视角 | 对纯文本大模型的核心诊断 | 主张的演进方向 |
| :--- | :--- | :--- | :--- |
| 李飞飞 | 视觉认知 | 只是“黑暗中的文字匠”，博学善言却缺乏物理体验与具身锚定 | 建立连接视觉感知与物理行动的空间智能闭环 |
| Yann LeCun | 预测架构 | 自回归文本补全属于“岔路与死胡同”，无法捕捉外部世界的运行规律 | 转向围绕预测性世界模型构建的动态推理架构 |
| Rich Sutton | 强化学习 | 离线训练后冻结的模型被切断了智能的源泉，只能拟合既有数据相关性 | 从“人类数据时代”迈向在交互中持续学习的“体验时代” |

这三股独立的反思指向了同一场范式转移：上下文的边界正在从“指令上下文”（Context as Instruction）转向“世界上下文”（Context as World）。传统模型只需在封闭的提示词内部完成推理，而面向现实环境的智能体必须作为嵌入时空与社会结构的个体，在多模态感官输入与真实物理反馈之间建立持续耦合。

<img src="/images/2612.31362v1/fig_02.webp" alt="AI 范式、方法论、模态与跨学科演进的交汇路径，共同推动人工智能从纯文本处理迈向世界建模与具身推理。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*AI 范式、方法论、模态与跨学科演进的交汇路径，共同推动人工智能从纯文本处理迈向世界建模与具身推理。*

为了把这种扎根物理世界的能力落到可计算的框架里，空间智能（Spatial Intelligence）被形式化为一个由四类核心算子驱动的动态闭环。它要解决的根本问题是：系统 $$\mathcal{S}$$ 如何在物理或仿真环境 $$\mathcal{E}$$ 中，持续把外部观测转化为内部空间表征，并借此推演未来、指导行动。其算子集合与状态演进可以写作：



{% raw %}$$
\mathcal{F}_{\mathcal{S}} = \left\{ f_{\mathrm{perc}}^{\mathcal{S}},\; f_{\mathrm{reason}}^{\mathcal{S}},\; f_{\mathrm{pred}}^{\mathcal{S}},\; f_{\mathrm{act}}^{\mathcal{S}} \right\}, \qquad \mathcal{R}_{t+1}^{\mathcal{S}} = \Psi_{\mathcal{S}}\!\left(\mathcal{R}_{t}^{\mathcal{S}},\; a_{t}^{\mathcal{S}},\; o_{t+1}\right)
$${% endraw %}



其中，感知算子 $$f_{\mathrm{perc}}^{\mathcal{S}}$$ 负责将原始观测映射为内部空间表征 $$\mathcal{R}_{t}^{\mathcal{S}}$$；推理算子 $$f_{\mathrm{reason}}^{\mathcal{S}}$$ 在当前表征中推导空间关系与物理约束；预测算子 $$f_{\mathrm{pred}}^{\mathcal{S}}$$ 结合候选动作推演未来状态；行动算子 $$f_{\mathrm{act}}^{\mathcal{S}}$$ 则据此输出具体动作 $$a_{t}^{\mathcal{S}}$$。待环境返回新的观测 $$o_{t+1}$$ 后，更新函数 $$\Psi_{\mathcal{S}}$$ 随即刷新内部表征，推动整个认知与交互循环向前运转。要让这套闭环真正转起来，首要难题便是如何对复杂多变的物理空间进行有效编码。

## 编码物理空间

智能体要在物理世界中感知、推理并采取行动，前提是将连续复杂的外部环境 $$\mathcal{E}$$ 转化为可计算的内部表征 $$\mathcal{R}_{\mathcal{S}}$$。这种“先编码、再交互”的底层逻辑决定了空间表征的精度与形态，直接划定了后续认知与决策的能力上限。

### 多维几何表征

同一个物理场景，在不同维度下会呈现出截然不同的数据形态。在二维平面上，图像网格 $$\Omega$$ 中的像素坐标 $$(u,v)$$ 除了记录 RGB 颜色，还可以附加深度值 $$D(u,v)$$、单位表面法线 $$\mathbf{N}(u,v)$$ 以及刻画帧间像素位移的光流（Optical Flow）$$\mathbf{F}(u,v)$$。二维表征采集成本低、与主流视觉网络天然契合，但只要离开单一视角，遮挡和尺度畸变就会显现出来。

<img src="/images/2612.31362v1/fig_06.webp" alt="定义在二维图像网格上的七类视觉几何表征，涵盖图像视频、语义分割、深度、表面法线、边缘与光流等维度。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*定义在二维图像网格上的七类视觉几何表征，涵盖图像视频、语义分割、深度、表面法线、边缘与光流等维度。*

进入三维空间后，表征路线分化为显式结构与连续场两条主线。点云（Point Cloud）$$P=\{p_i\}$$ 与三角网格（Triangle Mesh）$$M=(V,F)$$ 用离散顶点和面片直接勾勒物体轮廓，几何直观且易于编辑，却难以细腻还原复杂光照。为了突破离散采样的局限，有符号距离函数（Signed Distance Function, SDF）用隐式标量场 $$f(\mathbf{x})$$ 的零等值面定义物体表面，并以正负号区分内外；神经辐射场（Neural Radiance Field, NeRF）则进一步用神经网络拟合连续空间的光照与密度分布：



{% raw %}$$
F_{\Theta}: (\mathbf{x}, \mathbf{d}) \mapsto (\sigma, \mathbf{c})
$${% endraw %}



其中 $$\mathbf{x}$$ 和 $$\mathbf{d}$$ 分别为三维查询位置与观察方向，$$\sigma$$ 为体密度，$$\mathbf{c}$$ 为辐射颜色。不过，NeRF 的逐点采样渲染开销偏高。3D 高斯泼溅（3D Gaussian Splatting, 3DGS）由此折中，采用一组带有中心 $$\boldsymbol{\mu}$$、协方差矩阵 $$\boldsymbol{\Sigma}$$、不透明度 $$\alpha_i$$ 和颜色 $$c_i$$ 的三维高斯原语来表达场景，<span class="hl hl-green">在保证视角合成质量的同时大幅提升了实时渲染效率</span>。若进一步引入时间轴构建 4D 动态场景，则可以通过时空位移场 $$\Delta\mathbf{x}(\mathbf{x}, t)$$ 将动态形变映射回规范三维空间，或者直接维护随时间演化的动态高斯集合 $$\mathcal{G}(t)$$。


| 表征维度 | 典型形式与核心符号 | 优势特点 | 主要局限 |
| :--- | :--- | :--- | :--- |
| 2D 平面 | 像素、深度 $$D$$、法线 $$\mathbf{N}$$、光流 $$\mathbf{F}$$ | 采集成本低，适配成熟视觉主干 | 缺乏全局三维结构，易受遮挡影响 |
| 3D 显式 | 点云 $$P$$、三角网格 $$M=(V,F)$$ | 几何拓扑直观，便于物理仿真与编辑 | 稀疏采样易失真，复杂外观表达受限 |
| 3D 场与原语 | SDF $$f(\mathbf{x})$$、NeRF $$F_{\Theta}$$、3DGS $$(\boldsymbol{\mu},\boldsymbol{\Sigma})$$ | 连续高保真重建，支持新视角合成 | NeRF 渲染较慢；3DGS 显存占用偏高 |
| 4D 动态场 | 位移场 $$\Delta\mathbf{x}(\mathbf{x},t)$$、动态高斯 $$\mathcal{G}(t)$$ | 统一刻画几何形变与时序演化 | 长时序、大位移场景的优化与追踪困难 |

### 跨模态语义对齐

纯粹的几何编码只回答了“物体在哪里、长什么样”，却无法说明“它是什么、能做什么”。脱离语义的几何点集对智能体而言只是一堆冰冷的坐标，譬如机械臂即便精确重建了一只水杯的三维曲面，若不理解“杯柄”的功能含义，依然无从规划抓取姿态。

因此，空间编码必须跨越单一视觉维度，将显式几何结构与语言、音频乃至触觉、惯性测量单元（Inertial Measurement Unit, IMU）等非视觉模态映射到统一的表示空间。随着多模态建模从早期的模态隔离走向深度融合，自然语言描述、领域特定语言（Domain-Specific Language, DSL）以及三维声场中的声源定位与环境音事件，都可以作为语义属性锚定到点云、网格或高斯原语之上。这种跨模态对齐跳出了表面特征的机械拼接，<span class="hl hl-blue">让不同感官通道共同指向同一个受物理规律约束的底层世界状态</span>，为后续的感知理解与具身决策奠定语义底座。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">表征选型的工程权衡</strong></div>
  <p class="article-callout__body">空间编码不存在通吃所有任务的银弹：实时交互优先采用高斯原语等显式高效结构，精密几何编辑侧重隐式场或网格，但无论底层形态如何，都必须将非视觉语义锚定到同一物理坐标系。</p>
</aside>

## 空间认知闭环

物理场景完成多维编码后，智能体还需将其转化为交互行为。这一闭环由感知算子 $$f^{\mathcal{S}}_{\mathrm{perc}}$$、推理算子 $$f^{\mathcal{S}}_{\mathrm{reason}}$$ 与行动算子 $$f^{\mathcal{S}}_{\mathrm{act}}$$ 共同驱动。

<img src="/images/2612.31362v1/fig_04.webp" alt="智能体系统与物理环境之间的空间智能闭环：感知将外部观测写入世界中心空间表征，进而驱动推理与交互行动。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*智能体系统与物理环境之间的空间智能闭环：感知将外部观测写入世界中心空间表征，进而驱动推理与交互行动。*

### 三维几何感知

面对连续的传感器数据，感知算子先要回答“有什么”和“在哪里”。目标检测为实体标出边界框、类别与置信度 $$(b_i, c_i, s_i)$$；但二维框缺乏真实尺度，还原三维几何还需多视角约束。譬如多视角立体重建（Multi-View Stereo, MVS）利用双目或多目视差计算像素深度：



{% raw %}$$
Z = \frac{f B}{d}
$${% endraw %}



其中 $$f$$ 为相机焦距，$$B$$ 为相机基线长度，$$d$$ 为同一空间点在两幅图像上的视差。但在未知环境中移动时，相机自身位姿同样待解，此时同步定位与建图（Simultaneous Localization and Mapping, SLAM）成为核心底座，它在行进中联合估计相机到世界的刚体变换 $$\mathbf{T}_t$$ 与环境地图，借助回环优化抑制累积漂移。

仅有几何与位姿仍难支撑高层理解。为了表达实体间的支撑、包含或邻接关系，系统会进一步构建场景图（Scene Graph）$$\mathcal{G}$$，将零散目标组织为“主语—谓语—宾语”三元组；在动态环境中，则叠加三维场景流 $$\mathbf{v}(\mathbf{x})$$ 与目标轨迹 $$\mathcal{T}_k$$，使感知底座兼顾几何精度、拓扑语义与时间连续性。

### 具身规划决策

获得结构化空间状态后，推理与行动算子负责在物理约束下求解可行方案。经典机器人学用三维刚体变换群 $$\mathrm{SE}(3)$$ 刻画空间位姿，在无碰撞构型空间 $$\mathcal{C}_{\mathrm{free}}$$ 内经逆运动学（Inverse Kinematics, IK）求解关节配置 $$\mathbf{q}$$。面对多步骤长程任务，任务与运动规划（Task and Motion Planning, TAMP）<span class="hl hl-blue">把离散符号步骤与连续轨迹约束耦合求解</span>；执行阶段则常依托模型预测控制（Model Predictive Control, MPC），在有限时域内滚动优化控制量并实时纠偏。

不过，<span class="hl hl-red">显式方程在开放非结构化场景中泛化乏力</span>。多模态基础模型成熟后，决策链路开始向端到端与认知增强演进：视觉-语言-动作模型（Vision-Language-Action Model, VLA）直接将观测与语言指令映射为未来 $$H$$ 步动作序列 $$a_{t:t+H}$$；复杂推理借助思维链（Chain-of-Thought, CoT）展开中间步骤 $$\tau=(t_1,\dots,t_L)$$，并挂载外部空间记忆 $$\mathcal{M}_t$$ 检索历史布局；涉及多智能体协作时，还需引入心智理论（Theory of Mind, ToM），推断他者的信念与意图，保障共享空间中的安全配合。


| 决策范式 | 核心机制 | 依赖的空间表征 | 典型适用边界 |
| :--- | :--- | :--- | :--- |
| 几何与运动控制 | $$\mathrm{SE}(3)$$ 变换、IK 与 MPC 滚动优化 | 精确位姿与构型空间 $$\mathcal{C}_{\mathrm{free}}$$ | 结构化环境中的高精度控制 |
| TAMP 混合规划 | 离散符号搜索与连续轨迹联合求解 | 场景图 $$\mathcal{G}$$ 与显式几何地图 | 多步骤、强约束的长程操作 |
| VLA 端到端策略 | 跨模态直接输出动作序列 $$a_{t:t+H}$$ | 隐式视觉-语言对齐特征 | 开放指令下的通用技能泛化 |
| 认知增强决策 | CoT 推理、外部记忆 $$\mathcal{M}_t$$ 与 ToM 推断 | 持久化语义-空间联合记忆 | 长周期探索与多智能体协作 |

## 预测性世界模型

理解物理空间不仅在于看清当下，更在于推演动作引发的未来演变。在生成路径上，二维扩散模型通过预测隐变量 $$\mathbf{z}_t$$ 的噪声 $$\epsilon_\theta$$ 去噪成像，流匹配（Flow Matching）则直接拟合速度场 $$v_\theta$$ 以加速采样。为了将二维先验升维，分数蒸馏采样（Score Distillation Sampling, SDS）借助可微渲染器 $$\mathrm{Render}(\mathbf{r}, \pi)$$ 按相机位姿 $$\pi$$ 投影三维表征 $$\mathbf{r}$$，并利用冻结扩散模型的蒸馏目标 $$\mathcal{L}_{\mathrm{SDS}}$$ 反向优化几何与外观；沿时间轴延展后，便形成刻画动态演变的四维场景序列 $$\mathbf{r}^{1:T}$$。

不过，<span class="hl hl-red">逐像素合成高分辨率画面往往把大量算力耗费在无关纹理上</span>。为了支撑预测算子 $$f^{\mathcal{S}}_{\mathrm{pred}}$$ 的高效推演，隐空间世界模型逐渐成为主流。譬如联合嵌入预测架构（Joint Embedding Predictive Architecture, JEPA）跳过像素级重建，由编码器 $$E_\phi$$ 提取观测特征，再由预测器 $$P_\theta$$ 在嵌入空间推演未来表征，并引入停止梯度算子 $$\operatorname{sg}(\cdot)$$ 避免表征坍缩。形式上，世界模型 $$W_\theta$$ 负责刻画跨时间步的状态转移：



{% raw %}$$S(t+1) = W_{\theta}\big(S(t),\, A(t),\, O(t)\big)$${% endraw %}



其中 $$S(t)$$、$$A(t)$$ 与 $$O(t)$$ 分别对应 $$t$$ 时刻的世界状态、执行动作与环境观测。面对多智能体交互，状态空间还需从物理分量 $$s_t^{\mathrm{phy}}$$ 扩展至心智分量 $$s_t^{\mathrm{ment}}$$，通过追踪他者的隐式心智状态 $$M(t)$$（涵盖信念、意图与愿望），<span class="hl hl-blue">实现物理与心智的联合建模</span>。

针对纯神经表征难以精确编辑的短板，符号化场景程序提供了结构化互补：系统以领域语言 $$\mathcal{L}$$ 编写场景程序 $$\rho$$，再经执行与渲染算子 $$R(\rho)$$ 映射为三维实体。三类路径的工程取舍如下表所示：


| 建模范式 | 核心表征与算子 | 推演与优化机制 | 优势与适用边界 |
| :--- | :--- | :--- | :--- |
| **3D/4D 神经生成** | $$\mathbf{r}, \mathbf{r}^{1:T}$$；$$\mathrm{Render}$$ | 扩散/流匹配与 $$\mathcal{L}_{\mathrm{SDS}}$$ | 视觉逼真，但计算昂贵、物理约束弱 |
| **隐空间世界模型** | $$S(t)$$；$$E_\phi, P_\theta, W_\theta$$ | 隐空间状态预测，配合 $$\operatorname{sg}(\cdot)$$ | 过滤像素冗余，适配规划与心智建模 |
| **符号化场景程序** | $$\rho \in \mathcal{L}$$；$$R(\rho)$$ | 规则约束与程序化执行渲染 | 严格可控可编辑，开放场景泛化受限 |

## 现实部署的边界

走出实验室的仿真环境后，空间智能的落地呈现出跨尺度的行业图谱。小到毫米级的人体解剖结构，大到城市乃至行星尺度的地表系统，不同领域对几何精度、响应延迟与安全冗余的要求迥异。


| 落地场景 | 核心空间任务 | 现实部署的关键约束 |
| :--- | :--- | :--- |
| 具身机器人 | 语义建图、灵巧抓取与长程导航 | 毫秒级闭环控制、物理碰撞安全与多传感器标定 |
| 扩展现实（XR） | 虚实精准注册、低延迟视角渲染 | 端侧算力与功耗受限、眩晕感容忍度极低 |
| 地理信息系统（GIS） | 遥感三维重建、城市轨迹与灾害模拟 | 海量异构坐标对齐、跨时间尺度的长程一致性 |
| 医学 CT/MRI 影像 | 器官三维分割、病灶定位与手术导航 | 极高几何精度要求、标注稀缺与临床可解释性 |
| 建筑信息模型（BIM） | 全生命周期数字孪生、施工进度核验 | 复杂构件拓扑维护、动态施工现场与图纸偏差 |

跨场景的工程落地首先撞上了评测体系的滞后。现有基准大多沿用视觉与生成领域的局部静态指标：目标检测看交并比（Intersection over Union，IoU），新视角合成看峰值信噪比（Peak Signal-to-Noise Ratio，PSNR），视频与动态场生成看弗雷歇视频距离（Fréchet Video Distance，FVD）。这类指标擅长衡量像素重建误差或框体贴合度，却<span class="hl hl-red">难以刻画物理规律的合理性、多视角几何一致性以及闭环任务的最终成败</span>。譬如一段生成视频的 FVD 表现优异，画面仍可能出现物体穿模或违背重力的运动，一旦接入下游规划器便会直接失效。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">警惕静态评测指标的误导</strong></div>
  <p class="article-callout__body">高画质重建分数不等于物理可行性。在将生成式或重建模型接入具身控制前，必须引入闭环任务成功率与物理一致性校验，防止穿模、失重等隐性缺陷在下游规划阶段集中引爆。</p>
</aside>

更棘手的挑战来自持续交互学习的缺口与物理世界的试错代价。主流空间模型仍高度依赖离线静态数据的预训练，部署后权重即被冻结，面对光照突变、传感器漂移或未知物体形变时，难以在交互中在线更新内部世界状态。不过，在真实物理环境中推行在线探索又面临高昂成本：纯文本模型的幻觉最多造成信息偏差，具身机器人或手术导航的一次空间误判却可能引发硬件损毁甚至安全事故。叠加激光雷达（LiDAR）、惯性测量单元（IMU）与视觉流的多源同步开销，以及端侧芯片的算力与功耗红线，空间智能要在现实世界真正站稳脚跟，仍需<mark class="hl hl-mark">在闭环评测、安全在线学习与轻量化实时推理之间建立稳固的工程平衡</mark>。
