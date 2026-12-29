---
layout: default
title: "PAIR：用极性感知路由重构自动驾驶 VLA 的自车交互"
seo_title: "PAIR：用极性感知路由重构自动驾驶 VLA 的自车交互"
description: "在基于视觉-语言-动作（VLA）模型的自动驾驶规划中，单纯依赖隐式注意力融合世界状态与自车运动往往难以区分避让风险与行驶约束。PAIR 通过多时域动态-几何交叉交互与三极性软路由，探索了显式自车交互建模的真实收益与跨场景代价。"
arxiv_id: "2612.40282"
paper_published: "2026-12-24"
published_at: "2026-12-28T13:15:14.724897+08:00"
topics:
  - "具身智能"
tags:
  - "Autonomous Driving"
  - "Ego-Conditioned Interaction Modeling"
  - "Latent-Reasoning VLA"
  - "Multi-Horizon Dynamic-Geometry Interactions"
  - "PAIR"
  - "Planner-Facing Interaction Tokens"
related_tutorials:
  - "world-to-wrist-task-conditioned-future-wrist-modeling-for-fine-grained-robot-man"
  - "aligning-perception-reasoning-modeling-and-interaction-a-survey-on-physical-ai"
  - "g05-one-autoregressive-stream-for-robot-reasoning-and-action"
  - "a-survey-of-reasoning-in-autonomous-driving-systems-open-challenges-and-emerging"
---

<p class="paper-original-title" lang="en">Polarity-Aware Interactive Routing for VLA-Based Autonomous Driving</p>

在基于视觉-语言-动作（VLA）模型的自动驾驶规划中，单纯依赖隐式注意力融合世界状态与自车运动往往难以区分避让风险与行驶约束。PAIR 通过多时域动态-几何交叉交互与三极性软路由，探索了显式自车交互建模的真实收益与跨场景代价。

> ArXiv 原文：https://arxiv.org/abs/2612.40282v1

## 隐式融合的规划盲区

随着多模态大模型向具身决策延伸，视觉-语言-动作模型（Vision-Language-Action, VLA）逐渐成为自动驾驶端到端规划的主流范式。由于显式文本思维链（Chain-of-Thought, CoT）既会带来较高的推理延迟，又容易在跨模态冲突下出现推理漂移，近年来的主流方案开始转向紧凑的潜世界状态（Latent World State），将未来场景动态与三维空间几何压缩为隐层 Token 参与推理。不过，当这些动态、几何潜状态需要与自车信息汇合时，现有架构大多仍将其直接送入语言模型主干，寄希望于 Transformer 的隐式注意力自行完成融合。只要路况脱离简单巡航，这种松散的混合方式就会暴露出明显短板：规划器容易过度依赖历史轨迹惯性或文本先验，决策难以真正锚定在当下的视觉观测与物理约束上。

隐式注意力之所以在驾驶规划中频频失灵，根源在于驾驶任务中的任务相关性（Task Relevance）与视觉显著性（Visual Saliency）存在错位。打个比方，在机械臂抓取等操作任务中，画面里最突出的物体通常就是要靠近的目标，按视觉显著性做 Top-K 筛选或 Token 剪枝往往行之有效。但只要放到道路驾驶里，这一直觉就会反转：画面中高显著性的动态车辆或行人，很多时候是需要主动避让的冲突风险；反观视觉特征平淡的车道线边界与可行驶区域，却是车辆必须持续贴合的稳定几何约束。隐式注意力本质上衡量的是特征间的表层关联，既无法刻画同等显著的线索在未来时域里会演变为顺行兼容、渐进冲突还是逐渐失效，也容易在特征竞争中压制低显著性却关乎合规的几何线索。


| 场景核心要素 | 隐式注意力融合的典型盲区 | 驾驶规划所需的真实语义 |
| :--- | :--- | :--- |
| 高显著性动态目标 | 仅按视觉突出度分配高权重，混淆趋近与避让意图 | 结合自车意图判定其属于需避让冲突还是可忽略背景 |
| 低显著性道路几何 | 在显著性竞争或剪枝中易被削弱，导致越线风险 | 作为持续生效的稳定空间约束，保障可行驶区域合规 |
| 自车运动学状态 | 作为弱提示词混入上下文，缺乏对场景特征的显式调制 | 与动态、几何潜状态耦合，决定同一场景的相对时序语义 |

自车运动学（Ego Kinematics）的感知瓶颈进一步放大了上述盲区。针对视觉基础模型的实证分析（如 EgoDyn-Bench）表明，仅靠纯视觉输入很难可靠推断出物理一致的自车运动学状态。在实际驾驶中，同一个路口来车，在自车高速直行与低速右转两种状态下，对应的规划含义截然不同。自车的速度、加速度与变道意图既不能当作可有可无的辅助文本提示，也不能指望隐式注意力在黑盒中自动对齐。要填补这一规划盲区，就需要引入<span class="hl hl-blue">显式的自车条件化交互机制</span>，让动态与几何潜状态在自车运动学的调制下分化出清晰的规划极性，再交由后端轨迹生成器消费。

<img src="/images/2612.40282v1/fig_01.webp" alt="VLA 整体架构：动态与几何适配器将潜世界状态特征对齐至视觉表征，再经显式交互与自车条件融合输出规划轨迹。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*VLA 整体架构：动态与几何适配器将潜世界状态特征对齐至视觉表征，再经显式交互与自车条件融合输出规划轨迹。*

## 构建极性交互路由

要打破隐式注意力的规划盲区，前提是让模型先拿到结构清晰的场景状态，再显式计算场景与自车之间的交互演化。在整体架构中，VLA 骨干网络接收前视图像、语言提示与自车状态后，先构建两类潜世界状态：动态潜状态 $$\mathbf{H}_{\mathrm{dyn}}$$ 通过动态适配器与冻结的 VLM 视觉特征对齐，负责编码短、中、长期的场景动态；几何潜状态 $$\mathbf{H}_{\mathrm{geo}}$$ 则借助外部教师模型 VGGT 的特征级对齐约束，锚定道路与空间结构。与此同时，当前速度、加速度、驾驶意图及环境上下文被编码为自车向量 $$\mathbf{e}$$。极性感知交互路由（Polarity-Aware Interactive Routing, PAIR）正是以 $$\mathbf{H}_{\mathrm{dyn}}$$、$$\mathbf{H}_{\mathrm{geo}}$$ 和 $$\mathbf{e}$$ 为输入，分两步完成从多时域交互提取到极性路由融合的计算。

### 多时域动态几何交互

驾驶场景中的风险往往随时间推移而改变，单帧快照难以区分“持续伴行”与“逐步逼近”。为此，PAIR 先将动态潜状态 $$\mathbf{H}_{\mathrm{dyn}}$$ 按未来时间跨度切分为短、中、长三个时域组 $$\tau \in \{s, m, l\}$$。在每个时域上，模块以动态 token 为查询（Query），几何 token 为键（Key）和值（Value）执行交叉注意力，得到注意力输出 $$\mathbf{A}_{\tau}$$，再通过残差连接与细化网络生成该时域的动态-几何交互表征：



{% raw %}$$\bar{\mathbf{I}}_{\tau} = \mathbf{H}_{\mathrm{dyn}}^{\tau} + \mathbf{A}_{\tau}, \quad \mathbf{I}_{\tau} = \mathbf{H}_{\mathrm{dyn}}^{\tau} + \mathbf{A}_{\tau} + f_{\mathrm{rel}}(\bar{\mathbf{I}}_{\tau})$${% endraw %}



其中 $$\mathbf{H}_{\mathrm{dyn}}^{\tau}$$ 表示对应时域的动态潜状态，$$f_{\mathrm{rel}}$$ 为残差细化函数。$$\mathbf{I}_{s}$$、$$\mathbf{I}_{m}$$、$$\mathbf{I}_{l}$$ 分别刻画了短、中、长三个未来视界下，动态目标与空间几何的耦合关系。

拿到多时域表征后，PAIR 进一步提取显式的时序演化信号。一方面，模块计算<span class="hl hl-blue">一阶与二阶时序差分特征</span>，包括短到中差分 $$\Delta_{1} = \mathbf{I}_{m} - \mathbf{I}_{s}$$、中到长差分 $$\Delta_{2} = \mathbf{I}_{l} - \mathbf{I}_{m}$$、全局差分 $$\Delta_{g} = \mathbf{I}_{l} - \mathbf{I}_{s}$$，以及反映变化加速趋势的二阶差分 $$\Delta_{c} = \Delta_{2} - \Delta_{1}$$。另一方面，模块同步构造一组标量描述符，分别用自车与交互特征的余弦相似度刻画自车对齐度，用跨时域两两余弦相似度刻画时序一致性，用交互特征的归一化 $$L_2$$ 范数刻画交互幅值。随后，多时域交互与差分特征拼接为趋势输入 $$\mathbf{T}$$ 并映射为高维向量 $$\mathbf{z}_{t} = f_{\mathrm{trend}}(\mathbf{T})$$，标量描述符经独立轻量分支投影为 $$\mathbf{z}_{sc}$$，两者拼接形成共享的路由输入 $$\mathbf{x}_{\mathrm{PAIR}} = [\mathbf{z}_{t}; \mathbf{z}_{sc}]$$。

### 三极性专家软路由

即便视觉显著性相近，不同场景要素在规划中的作用也会随时间走向分化。基于共享表征 $$\mathbf{x}_{\mathrm{PAIR}}$$，PAIR 并行运行三个极性专家网络 $$\mathbf{z}_{p} = f_{p}(\mathbf{x}_{\mathrm{PAIR}})$$（$$p \in \{\mathrm{S}, \mathrm{C}, \mathrm{F}\}$$）和一个软路由门控。门控经 Softmax 输出归一化的路由权重 $$\boldsymbol{\omega} = [\omega_{\mathrm{S}}, \omega_{\mathrm{C}}, \omega_{\mathrm{F}}]$$，将三路专家表征软融合为 $$\mathbf{z}_{\mathrm{mix}} = \omega_{\mathrm{S}}\mathbf{z}_{\mathrm{S}} + \omega_{\mathrm{C}}\mathbf{z}_{\mathrm{C}} + \omega_{\mathrm{F}}\mathbf{z}_{\mathrm{F}}$$。三个极性分支分工如下：

<img src="/images/2612.40282v1/fig_02.webp" alt="PAIR 模块内部流向：多时域动态几何特征提取时序差分后，经三极性专家软路由与自车 FiLM 调制压缩为紧凑交互表征。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*PAIR 模块内部流向：多时域动态几何特征提取时序差分后，经三极性专家软路由与自车 FiLM 调制压缩为紧凑交互表征。*


| 极性分支 | 规划语义定义 | 典型时序演化特征 |
| :--- | :--- | :--- |
| Stable（稳定） | 与自车运动持续兼容的约束与参考 | 跨时域高度一致，与自车对齐度保持稳定 |
| Conflict（冲突） | 与自车当前状态或意图逐步冲突的风险 | 随时间推移对齐度下降，需要避让或减速 |
| Fade（消退） | 对当前规划的影响力逐渐减弱的背景要素 | 交互幅值随预测时域拉长而相对衰减 |

不过，同一段场景交互趋势在不同自车状态下的规划含义并不相同。譬如前车缓慢切入时，自车处于低速跟车还是高速巡航，对应着完全不同的决策紧迫度。因此，PAIR 先对 $$\mathbf{z}_{\mathrm{mix}}$$ 执行残差融合，再以自车编码 $$\mathbf{e}$$ 为条件施加特征级线性调制（Feature-wise Linear Modulation, FiLM）：



{% raw %}$$\tilde{\mathbf{z}} = \operatorname{FiLM}\big(\mathbf{z}_{\mathrm{mix}} + f_{\mathrm{fuse}}(\mathbf{z}_{\mathrm{mix}}),\, \mathbf{e}\big)$${% endraw %}



其中 $$f_{\mathrm{fuse}}$$ 为残差融合块，FiLM 依据 $$\mathbf{e}$$ 动态缩放和平移融合特征，使交互表征真正与自车运动学绑定。最后，模块通过可学习的 token 池化算子，将 $$\tilde{\mathbf{z}}$$ 压缩为固定长度 $$L_{\mathrm{int}}$$ 的紧凑规划交互 token $$\mathbf{H}_{\mathrm{int}}$$，并拼入潜思维链（Latent Chain-of-Thought, Latent CoT）序列 $$\mathbf{H}_{\mathrm{CoT}} = [\mathbf{H}_{\mathrm{dyn}}; \mathbf{H}_{\mathrm{geo}}; \mathbf{H}_{\mathrm{int}}]$$，交付下游轨迹生成器完成规划输出。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">显式极性路由的核心链路</strong></div>
  <p class="article-callout__body">PAIR 不再依赖主干隐式注意力自行对齐，而是先提取多时域动态-几何交互与一二阶差分趋势，再经三极性专家软路由与自车 FiLM 调制，压缩为紧凑交互 Token 供规划器消费。</p>
</aside>

## 锚定分支语义分化

独立初始化的多专家网络天生缺乏语义分工，仅靠轨迹损失驱动极易坍塌为同质映射，难以自发对应 Stable、Conflict 与 Fade。为锚定分支语义，PAIR 在训练期从时序标量特征中自推导极性先验（Polarity Prior）：利用平均自车对齐度 $$\bar{a}$$、跨时域一致性 $$\bar{c}$$、对齐度退化量 $$d_a$$ 以及交互幅值相对衰减 $$d_m$$ 构造三类软极性得分 $$[r_{\mathrm{S}}, r_{\mathrm{C}}, r_{\mathrm{F}}]$$，再经双曲正切与温度系数 $$T_p$$ 映射为分布 $$\mathbf{q} = \operatorname{Softmax}(\tanh([r_{\mathrm{S}}, r_{\mathrm{C}}, r_{\mathrm{F}}]) / T_p)$$。该先验<span class="hl hl-blue">脱离梯度传播，只充当路由语义锚点</span>，避免反向扭曲主干表征。

不过，自推导先验在模糊场景下本身带有不确定性。系统用归一化熵（Normalized Entropy）度量其置信度 $$\kappa = 1 - \mathcal{H}(\mathbf{q}) / \log 3$$，并据此加权对齐路由分布：



{% raw %}$$
\mathcal{L}_{\mathrm{pol}} = \frac{\sum_{i} \kappa_{i} D_{\mathrm{KL}}(\mathbf{q}_{i} \| \boldsymbol{\omega}_{i})}{\sum_{i} \kappa_{i} + \epsilon}
$${% endraw %}



其中 $$\boldsymbol{\omega}_i$$ 为第 $$i$$ 个样本的软路由权重，$$\epsilon$$ 为平滑项。极性清晰的样本 $$\kappa_i$$ 更高，语义监督更强；边界模糊的交互则主要由软路由自主调节。配合分支利用率、专家分离度、路由锐度、弱均衡约束及交互 token 多样性正则，三个分支得以避开路由坍塌并分化出明确角色。

nuScenes 场景分层统计显示，路由分配会随交互与风险强度动态迁移，打破了静态混合的格局。譬如在 Stop-and-Go 场景下，路由权重显著由 Stable 转向 Conflict；仅暴露交互 token 的 PAIR-only 迁移幅度更为剧烈，且在 Risk-Low 到 Risk-High 的切换中呈现同类规律：


| 模型变体 | 对比场景 | Stable 权重变化 | Conflict 权重变化 | Fade 权重变化 |
| :--- | :--- | :---: | :---: | :---: |
| PAIR | Stop-and-Go | $$-0.0223$$ | $$+0.0255$$ | — |
| PAIR-only | Stop-and-Go | $$-0.0913$$ | $$+0.0788$$ | $$+0.0125$$ |

分块遮挡归因（Patch-wise Occlusion Attribution）进一步印证了视觉与空间层面的分化。在 PAIR-only 下，Conflict 与 Fade 的平均遮挡敏感度分别为 Stable 的 $$1.79\times$$ 与 $$1.47\times$$（绝对支持度数值仍较小，主要反映相对敏感度差异）；完整 PAIR 中，Fade 对背景区域略显偏好（$$1.026\times$$），在几何（$$0.959\times$$）与动态区域（$$0.897\times$$）相对稀疏。空间支持图同样表明，Stable 呈现广泛连续响应，Conflict 与 Fade 则聚焦于局部区域。不过，上述语义富集幅度温和，刻画的是依赖自车意图与距离的偏好趋势，同一目标可同时支撑多个分支，<span class="hl hl-red">并不对应机械的一对一语义标签</span>。

<img src="/images/2612.40282v1/fig_04.webp" alt="PAIR（上行）与 PAIR-only（下行）的分块遮挡归因对比，呈现稳定、冲突与衰减分支及路由加权融合的空间敏感度分化。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*PAIR（上行）与 PAIR-only（下行）的分块遮挡归因对比，呈现稳定、冲突与衰减分支及路由加权融合的空间敏感度分化。*

## 场景分层实证表现

开环轨迹误差容易受到自车历史运动学状态的干扰，单看全局均值很难分辨交互模块是否真正起效。因此，评测体系将 nuScenes 验证集的场景分层（scene-stratified）开环测试，与 NAVSIM V2 的跨域伪闭环（pseudo-closed-loop）测试结合起来。所有受控变体均采用相同的三阶段监督微调流程，并基于 10,000 次配对自助法（paired bootstrap）重采样计算 95% 置信区间（nuScenes 采用场景级聚类重采样，NAVSIM V2 采用同一样本的配对 token 级重采样），以排除随机波动的干扰。

### 域内场景分层消融

在 nuScenes 官方验证集上，样本按主驾驶类别（直行、转弯、变道合流、走走停停及复杂场景）、交互强度与风险等级切分，用来隔离不同交互机制的增量贡献。

仅向规划器暴露动态与几何潜世界状态的 `LWS`，虽在走走停停（Stop-and-Go）和高交互分组中改善了碰撞指标，却导致轨迹精度与可行驶区域合规（Drivable-Area Compliance, DAC）大面积退化。加入基础自车条件调制的 `EgoFiLM`，仅在短时轨迹精度与运动平顺性上带来有限收益。一旦补齐显式动态-几何交互与时序趋势建模，哪怕只用参数量匹配的通用多层感知机替代极性路由（即 `Single` 变体），也能在多个场景分组中显著挽回 `LWS` 引起的轨迹与合规退化，代价是运动舒适度有所下降。

在此基础上叠加三极性专家软路由的 `PAIR`，进一步<span class="hl hl-green">在全局 DAC 与多项 Stop-and-Go 轨迹指标上贡献了增量收益</span>。若将规划器输入收紧为仅暴露交互 token $$\mathbf{H}_{\mathrm{int}}$$ 的信息瓶颈（`Single-only` 与 `PAIR-only`），极性分解的效果会进一步凸显：`PAIR-only` 相比 `Single-only` 取得了更广泛的轨迹精度提升，同时在高风险（Risk-High）场景中改善了车辆碰撞率与最小碰撞时间（min-TTC）。不过，与完整潜状态版本相比，两种 `*-only` 变体在换取域内轨迹精度的同时，均伴随加速度与加加速度（jerk）的上升。

### 跨域伪闭环行为偏移

切换到 NAVSIM V2 伪闭环评测后，零样本迁移与轻量级目标域微调两种协议呈现出一致的行为分化。`LWS` 在安全、合规与舒适度上全面下滑，综合得分大幅退化；`EgoFiLM` 广泛收复了这些指标，`Single` 则在零样本条件下进一步推高了总分，并在微调后与 `EgoFiLM` 保持统计持平，印证了显式交互建模的跨域泛化价值。

相比之下，`PAIR` 表现出鲜明的指标权衡。无论零样本还是微调，`PAIR` 相对 `Single` 均显著提升了自车行进效率（Ego Progress），但同时拉低了部分安全与舒适度指标，微调后还出现额外的合规折损，导致综合总分小幅且统计显著地低于 `Single`。`PAIR-only` 相对 `Single-only` 延续了同样的走势，且微调后的分项权衡更加突出；两种 `*-only` 变体相对完整潜状态版本同样进一步推高了 Ego Progress，并削弱了其余规划质量子项。整体来看，交互类变体中由 `Single` 与 `Single-only` 取得最高的 NAVSIM V2 综合得分，极性路由则倾向于驱动更偏重行进效率的规划行为。


| 模型变体 | 核心交互机制 | nuScenes 域内分层表现 | NAVSIM V2 跨域伪闭环表现 |
| :--- | :--- | :--- | :--- |
| `LWS` | 仅暴露潜世界状态 | 局部改善碰撞，轨迹与 DAC 普遍退化 | 安全、合规、舒适度及总分全面下滑 |
| `EgoFiLM` | 轻量自车条件调制 | 短时精度与运动平顺性小幅提升 | 零样本与微调下广泛恢复规划得分 |
| `Single` | 显式动态-几何交互（通用 MLP） | 挽回大部分轨迹与合规退化，舒适度略降 | 零样本总分领先，微调后综合表现最强 |
| `PAIR` | 显式交互 + 三极性软路由 | 增量提升全局 DAC 与 Stop-and-Go 精度 | 持续提升 Ego Progress，总分略低于 `Single` |
| `*-only` | 仅向规划器暴露 $$\mathbf{H}_{\mathrm{int}}$$ | 域内轨迹更准，高风险下 `PAIR-only` 更安全 | 进一步推高 Ego Progress，放大质量权衡 |

## 规划收益的代价边界

架构演进很少存在无代价的全局最优解，极性感知交互路由同样如此。从控制变量实验的整体脉络来看，相对于仅暴露潜世界状态的基线方案，显式建模动态与几何交互已经挽回了大部分轨迹精度与合规退化；在此基础上引入三极性软路由，所带来的增量收益具有鲜明的场景依赖性，主要集中在可行驶区域合规、拥堵启停以及高风险交互分组，在常规巡航或简单直行路况下则难以体现一致优势。更现实的代价落在驾乘体验上：无论是通用显式交互还是极性路由，轨迹跟踪能力的提升<span class="hl hl-red">普遍伴随着加速度与加加速度（Jerk）的抬升</span>，运动平滑度有所折损。此外，若将参照系拉回未引入潜世界状态的纯基线模型，各类潜推理变体在轨迹精度与合规指标上仍存在以部分常规表现换取特定安全收益的权衡，这一结构性差距尚未完全弥合。

另一重值得审慎评估的取舍来自信息瓶颈设计。将完整潜思维链压缩为仅向规划器暴露交互 token $$\mathbf{H}_{\mathrm{int}}$$ 的变体（Single-only 与 PAIR-only），在域内与跨域评测中呈现出截然相反的双面效应。在 nuScenes 域内开环测试中，剥离冗余的原始动态与几何潜状态迫使模型将决策依据高度提纯，不仅普遍改善了短时轨迹精度，PAIR-only 还在高风险场景的车辆碰撞与最小碰撞时间（min-TTC）上取得额外收益；但只要切换至 NAVSIM V2 跨域伪闭环环境，这种强压缩瓶颈便会明显放大激进的通行倾向——自车进度（Ego Progress）持续走高，安全、合规与舒适度却同步承压，导致综合规划总分反而落后于保留完整潜状态的通用交互模型。


| 方案变体 | 规划器输入 | 核心优势区间 | 主要结构性代价 | 工程适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **Single** | $$[\mathbf{H}_{\mathrm{dyn}};\mathbf{H}_{\mathrm{geo}};\mathbf{H}_{\mathrm{int}}]$$ | 跨域伪闭环综合总分最优，各指标均衡 | 相对简单调制略有舒适度下降 | 追求全域稳健与跨域泛化的默认基座 |
| **PAIR** | $$[\mathbf{H}_{\mathrm{dyn}};\mathbf{H}_{\mathrm{geo}};\mathbf{H}_{\mathrm{int}}]$$ | 域内 DAC、拥堵启停与高风险场景有增量，分支可解释 | 加速度与加加速度上升，跨域安全与合规承压 | 强交互城市场景，或需路由归因诊断的研发阶段 |
| **Single-only** | $$\mathbf{H}_{\mathrm{int}}$$ | 域内轨迹精度提升，跨域总分仍具竞争力 | 运动平滑度下降，通行风格趋于激进 | 算力受限、需压缩潜推理序列长度的部署环境 |
| **PAIR-only** | $$\mathbf{H}_{\mathrm{int}}$$ | 域内短时精度与高风险安全指标突出，路由分化最显著 | 舒适度折损最大，跨域微调后进度与安全失衡 | 需强瓶颈约束的高风险专项优化，须配合安全护栏 |

落实到工程选型，通用显式交互与极性感知路由各有其清晰的能力边界。当系统首要目标是跨数据分布的综合稳健性时，<mark class="hl hl-mark">参数对齐的通用交互模块（Single）已经足够扎实</mark>；只有在城市场景充斥密集博弈、且团队希望借助显式分支权重洞察模型决策逻辑时，引入 PAIR 才具备投入产出比，且部署前必须针对通行进度与安全边界重新校准损失权重，并引入平滑约束以对冲瓶颈带来的舒适度损失。需要补充的是，当前所有实证结论均建立在前视单目输入以及开环、伪闭环评测协议之上；在多视角感知与周边交通参与者实时博弈的反应式闭环（Reactive Closed-Loop）仿真中，极性路由偏向激进进度的行为特征是否会演变为系统性风险，仍有待后续闭环测试进一步检验。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">交互模块的工程选型准则</strong></div>
  <p class="article-callout__body">追求跨域综合稳健性时，优先选用通用显式交互模块即可；仅在密集城市博弈且需要路由可解释性时引入 PAIR，并务必重标定进度与安全权重、补充运动平滑约束。</p>
</aside>
