---
layout: default
title: "局域深度 Actor-Critic：有限跳 MARL 有限时间收敛"
seo_title: "局域深度 Actor-Critic：有限跳 MARL 有限时间收敛"
description: "本文基于条件有限跳贝尔曼算子，拆解局域深度神经 Actor-Critic 如何在仅交换邻域标量价值的前提下，建立有限宽、有限样本的全局收敛保证。在无线功率分配、交通信号协同、电网电压调节与边缘计算资源调度等大规模分布式控制系统中，大量智能体往往通过物理链路或通信拓扑相互耦合。"
arxiv_id: "2612.33575"
paper_published: "2026-12-20"
published_at: "2026-12-23T13:15:08.779416+08:00"
topics:
  - "AI Agent"
  - "强化学习"
tags:
  - "Conditional Bellman Operator"
  - "Decentralized Multi-Agent Reinforcement Learning"
  - "Finite-Hop Critics"
  - "Finite-Time Global Convergence"
  - "Gradient Domination"
  - "Localized Deep Neural Actor-Critic"
related_tutorials:
  - "on-the-convergence-rate-of-lora-gradient-descent"
  - "natural-language-actor-critic-scalable-off-policy-learning-in-language-space"
  - "skiller-language-level-reinforcement-learning-for-reusable-skill-extraction-in-s"
  - "mars-optimizing-dual-system-deep-research-via-multi-agent-reinforcement-learning"
---

<p class="paper-original-title" lang="en">Localized Deep Neural Actor-Critic for Decentralized Multi-Agent Reinforcement Learning: Finite-Time Global Convergence Guarantees</p>

在去中心化多智能体强化学习中，全局状态动作空间随智能体数量呈指数膨胀，现有局域化理论多局限于查表或线性批评家，深度方法则普遍依赖全局中心化输入。本文基于条件有限跳贝尔曼算子，拆解局域深度神经 Actor-Critic 如何在仅交换邻域标量价值的前提下，建立有限宽、有限样本的全局收敛保证。

> ArXiv 原文：https://arxiv.org/abs/2612.33575v1

## 全局批评家的尺度困境

在无线功率分配、交通信号协同、电网电压调节与边缘计算资源调度等大规模分布式控制系统中，大量智能体往往通过物理链路或通信拓扑相互耦合。这类系统通常被建模为网络化马尔可夫决策过程（Networked MDP）：每个智能体对应无向图 $$\mathcal{G}=(\mathcal{V},\mathcal{E})$$ 上的一个节点，其单步状态转移仅依赖一跳邻域，局部奖励也只受有限半径内的状态与动作影响。表面上看，系统的交互规则高度局域化；不过，单步的局部耦合会随着时间步跨网传播，经过多步演化后，单个智能体的长期局部动作价值函数（Action-Value Function）$$Q_i^\theta(s,a)$$ 仍可能依赖全网所有节点的联合配置。由于全局状态动作空间 $$\mathcal{S}\times\mathcal{A}$$ 随智能体数量 $$N$$ 呈指数级增长，一旦网络规模扩大，基于全局信息估计价值函数的<span class="hl hl-red">计算与样本开销就会迅速失控</span>。

所幸，局部动力学与局域化策略限制了远程依赖向外扩散的速率。在满足指数衰减性质（Exponential Decay Property, EDP）的条件下，远处智能体对局部动作价值的影响会随图距离呈指数衰减，每个节点之外都存在一个有效视界，视界之外的扰动几乎可以忽略。价值分量与策略梯度方向因此都具备有限跳近似的理论基础。然而，围绕这一结构展开的多智能体强化学习（MARL）研究，在表征能力与输入尺度之间长期存在着一道明显的断层。


| 技术路线 | 批评家输入范围 | 表征形式 | 代表方法 | 核心局限 |
| :--- | :--- | :--- | :--- | :--- |
| 传统局域化方法 | $$\kappa$$ 跳局部邻域 | 固定表征（非学习） | 查表法、状态聚合、线性谱特征 | 表征预先写死，难以适配高维复杂局部状态 |
| 主流深度 MARL | 全局联合状态动作 | 可学习深度神经网络 | MADDPG、QMIX、MAPPO | 依赖中心化全局输入，违背去中心化可扩展初衷 |
| 局域深度神经批评家 | $$\kappa$$ 跳局部邻域 | 可学习深度神经网络 | 私有有限跳 ReLU 批评家 | 需破解非马尔可夫目标定义与有限时间误差传递 |

顺着这两条既有路线看去，传统局域化方法守住了有限跳的输入边界，但分析所依赖的批评家大多停留在查表、状态聚合或线性随机谱特征上，表征在训练前便已固定；反观工程界广泛采用的 MADDPG、QMIX、MAPPO，以及近年给出有限时间理论保证的神经批评家分析，虽然引入了可学习的神经网络，却普遍退回到了读取全局联合状态或平均场近似的设定，恰好丢失了有限跳架构原本想要规避的维度灾难。

由此引出一个直指核心的理论与工程命题：在固定拓扑的多智能体网络上，如果让每个智能体仅以 $$\kappa$$ 跳邻域内的状态与动作作为输入，<span class="hl hl-blue">独立训练一个表征可学习的私有深度神经批评家</span>，并在邻域内只交换标量估值来驱动策略更新，这套去中心化架构能否支撑起严格的有限时间收敛保证？更进一步，理论分析能否在有限网络宽度与有限样本预算下，将空间截断带来的局域化误差、神经网络的近似与优化误差，以及分布式采样误差全部显式拆解出来，同时让单节点的输入维度与通信开销彻底脱离网络总规模 $$N$$？接下来的章节将逐层拆解这一难题的数学解法与算法落地。

## 条件贝尔曼算子

要让有限跳观测支撑起全局策略收敛，必须依次跨越两道数学门槛：先证明远端影响可以安全截断，再为非马尔可夫的局域过程构造可学习的价值目标。

### 空间衰减截断

在网络化马尔可夫决策过程（MDP）中，智能体 $$i$$ 的单步转移仅依赖一跳邻域 $$\mathcal{N}_i$$，奖励 $$r_i$$ 仅涉及 $$r_R$$ 跳邻域，策略执行也采用 $$b$$-局域策略（$$b$$-localized policy），即 $$\pi_{\theta_i}(a_i \mid s_{\mathcal{N}_i^b})$$ 只读取 $$b$$ 跳内状态。不过，交互虽发生在局部，局部奖励动作价值 $$Q_i^\theta(s,a)$$ 仍会随时间推移耦合全局配置。好在信息沿图边逐跳扩散的速度受限，叠加折扣因子 $$\gamma \in (0,1)$$ 的衰减，远端智能体对 $$Q_i^\theta$$ 的影响会随图距离呈指数萎缩，这就是**指数衰减性质**（Exponential Decay Property, EDP）。记 $$y_i^\ell(s,a) \coloneqq (s_{\mathcal{N}_i^\ell}, a_{\mathcal{N}_i^\ell})$$ 为智能体 $$i$$ 周围 $$\ell$$ 跳的状态动作配置，当 $$\ell \ge r_R$$ 时，任意两个在 $$\ell$$ 跳内一致的全局配置 $$(s,a)$$ 与 $$(\tilde{s},\tilde{a})$$ 满足：



{% raw %}$$
\lvert Q_i^\theta(s,a) - Q_i^\theta(\tilde{s},\tilde{a}) \rvert \le c_{\mathrm{EDP}}\rho^{\ell+1}
$${% endraw %}



其中 $$c_{\mathrm{EDP}} > 0$$ 为常数，$$\rho \in (0,1)$$ 为衰减率；在该局域转移与策略结构下，有限传播论证可给出充分条件 $$\rho = \gamma^{1/(1+b)}$$。

取批评家半径 $$\kappa \ge \max\{r_R, b\}$$，在折扣占据分布（discounted occupancy distribution）$$\nu_\theta$$ 下将 $$Q_i^\theta$$ 投影到 $$\kappa$$ 跳观测 $$Y_i^\kappa \coloneqq y_i^\kappa(S,A)$$，可得条件截断价值 $$\widetilde{Q}_{i,\kappa}^\theta(y) \coloneqq \mathbb{E}_{\nu_\theta}[Q_i^\theta(S,A) \mid Y_i^\kappa = y]$$，其与 $$Q_i^\theta$$ 的偏差同样不超过 $$c_{\mathrm{EDP}}\rho^{\kappa+1}$$。在策略梯度中用 $$\widetilde{Q}_{j,\kappa}^\theta$$ 替换各节点的全局价值 $$Q_j^\theta$$ 时，对于 $$\kappa$$ 跳外的节点 $$j \notin \mathcal{N}_i^\kappa$$，无向图的对称性保证了 $$i \notin \mathcal{N}_j^\kappa$$，于是 $$\widetilde{Q}_{j,\kappa}^\theta(Y_j^\kappa)$$ 与动作 $$A_i$$ 条件独立；由得分恒等式 $$\mathbb{E}[\psi_i^\theta(S,A_i) \mid S, A_{-i}] = 0$$，所有 $$\kappa$$ 跳外项在期望意义下自动抵消。全局策略梯度由此截断为仅在 $$\kappa$$ 跳内聚合的局域方向 $$g_\kappa(\theta)$$，其与真实梯度 $$\nabla J(\theta)$$ 的空间截断误差随 $$\rho^{\kappa+1}$$ 指数衰减，并受 $$c_{\mathrm{EDP}}$$ 与策略得分上界 $$L_\psi$$ 控制。

### 非马尔可夫困局

空间截断指明了理想目标 $$\widetilde{Q}_{i,\kappa}^\theta$$，但实际学习时会遇到一个棘手障碍：全局过程是马尔可夫的，限制在 $$\kappa$$ 跳窗口内的局部观测 $$Y_i^\kappa$$ 却一般丧失了马尔可夫性。窗口边界外的状态动作变量会在下一步渗入 $$\mathcal{N}_i^\kappa$$，<span class="hl hl-red">仅凭局域转移核无法建立自洽的贝尔曼方程</span>；即便直接采集局域时序差分（TD）样本训练，诱导出的不动点也未必等于 $$\widetilde{Q}_{i,\kappa}^\theta$$。

<img src="/images/2612.33575v1/fig_05.webp" alt="固定策略下局部动作价值的振荡现象：由于有限跳窗口不满足马尔可夫性，边界外状态渗入会引发相同局部配置下的估值波动。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*固定策略下局部动作价值的振荡现象：由于有限跳窗口不满足马尔可夫性，边界外状态渗入会引发相同局部配置下的估值波动。*

化解这一错位的办法，是在折扣占据分布 $$\nu_\theta$$ 下定义**条件有限跳贝尔曼算子**（conditional finite-hop Bellman operator）$$T_{i,\kappa}^\theta$$。按全局过程采样 $$(S,A) \sim \nu_\theta$$，经真实环境转移生成 $$S^+ \sim P(\cdot \mid S,A)$$ 与 $$A^+ \sim \pi_\theta(\cdot \mid S^+)$$，记后继局域配置为 $$Y_i^{\kappa,+} = y_i^\kappa(S^+, A^+)$$。对任意有界函数 $$f$$，算子定义为：



{% raw %}$$
(T_{i,\kappa}^\theta f)(y) = \mathbb{E}_{\nu_\theta}\bigl[r_i(S,A) + \gamma f(Y_i^{\kappa,+}) \mid Y_i^\kappa = y\bigr]
$${% endraw %}



条件期望<span class="hl hl-blue">将边界外隐变量的渗入效应按占据分布做了加权平均</span>。在边际分布 $$\nu_{i,\kappa,\theta}$$ 诱导的 $$L_\infty(\nu_{i,\kappa,\theta})$$ 空间上，$$T_{i,\kappa}^\theta$$ 是严格的 $$\gamma$$-压缩映射，拥有唯一不动点 $$Q_{i,\kappa}^\theta$$ 且满足 $$\|Q_{i,\kappa}^\theta\|_{L_\infty(\nu_{i,\kappa,\theta})} \le Q_{\max} \coloneqq R_{\max}/(1-\gamma)$$。这一不动点既可由局域 TD 样本直接学习，又在指数衰减与 $$\gamma$$-压缩的共同约束下紧贴真实局部奖励价值 $$Q_i^\theta$$：



{% raw %}$$
\lvert Q_i^\theta(s,a) - Q_{i,\kappa}^\theta(y_i^\kappa(s,a)) \rvert \le \frac{c_{\mathrm{EDP}}\rho^{\kappa+1}}{1-\gamma}
$${% endraw %}



分母 $$1-\gamma$$ 体现了单步截断误差沿折扣视界的累积，而分子 $$\rho^{\kappa+1}$$ 保证扩大跳数半径 $$\kappa$$ 即可使不动点以指数精度逼近真实价值，为局域神经批评家奠定了良定义且可学习的收敛目标。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">为何引入条件贝尔曼算子</strong></div>
  <p class="article-callout__body">有限跳窗口截断会破坏局部马尔可夫性，直接套用标准贝尔曼方程会导致不动点错位。按占据分布对边界外隐变量取条件期望，才使算子恢复严格压缩性并锚定可学习目标。</p>
</aside>

## 局域神经更新机制

条件有限跳贝尔曼算子确立了可学习的局域目标 $$Q_{i,\kappa}^{\theta}$$ 后，接下来的工程问题是如何在去中心化架构中同时落地深度值函数逼近与分布式策略更新。依托能够从初始分布 $$\mu_0$$ 重启的全局耦合模拟器，每个智能体在真实动力学生成的样本中只截取自身所需的局部视野，将整个学习回路拆解为私有的神经 Critic 训练与轻量化的 Actor 邻域聚合两个阶段。

<img src="/images/2612.33575v1/fig_01.webp" alt="局域神经 Actor-Critic 架构：左起依次呈现网络化 MDP 的 κ 跳窗口、批评家读取的局部状态动作及邻域标量价值交互。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*局域神经 Actor-Critic 架构：左起依次呈现网络化 MDP 的 κ 跳窗口、批评家读取的局部状态动作及邻域标量价值交互。*

### 投影神经时序差分

设单个智能体局部状态与动作的编码维度为 $$d_0$$，全网最大的 $$\kappa$$ 跳邻域规模为 $$n_\kappa \coloneqq \max_i \lvert \mathcal{N}_i^\kappa \rvert$$，则 Critic 的统一输入维度为 $$d_\kappa \coloneqq n_\kappa d_0$$。智能体 $$i$$ 将其 $$\kappa$$ 跳状态动作配置 $$Y_i^\kappa$$ 映射为归一化单射编码 $$X_i^\kappa = \xi_i(Y_i^\kappa) \in \mathbb{R}^{d_\kappa}$$（当 $$\lvert \mathcal{N}_i^\kappa \rvert < n_\kappa$$ 时执行补零对齐），输入私有的深度为 $$D$$、宽度为 $$m$$ 的 ReLU 神经网络 $$\widehat{Q}_{i,\kappa,t}(\cdot; W_i)$$ 来逼近当前策略 $$\theta_t$$ 对应的不动点 $$Q_{i,\kappa}^{\theta_t}$$。

在每轮外层迭代 $$t$$ 中，智能体首先重新初始化 Critic 参数，并设定约束域 $$\mathcal{B}_{i,t}(B)$$，要求网络每一层权重与本轮初始值的 Frobenius 距离不超过半径 $$B$$。随后，Critic 通过几何视界采样（Geometric-Horizon Sampling）从折扣占据分布 $$\nu_{\theta_t}$$ 中独立抽取 $$K$$ 组包含当前与真实后继编码的样本元组 $$(X_{i,t,k}^\kappa, X_{i,t,k}^{\kappa,+})$$，执行 $$K$$ 步投影半梯度时序差分（Projected Semi-gradient TD）更新。采用独立样本元组替代传统线性分析中常见的马尔可夫链采样，是为了在理论刻画中将样本步数 $$K$$ 与网络宽度 $$m$$ 对误差的贡献显式分离开来。

在 $$K$$ 步递归过程中，TD 目标始终直接使用未截断的原始网络输出，并将每次步长更新后的权重投影回 $$\mathcal{B}_{i,t}(B)$$ 内。训练结束后，对全部迭代权重执行 Polyak 平均（Polyak Averaging），以降低随机梯度噪声，得到最终交付给 Actor 的参数：



{% raw %}$$
W_{i,t}^{\mathrm{out}} \coloneqq \frac{1}{K} \sum_{k=0}^{K-1} W_{i,t,k}
$${% endraw %}



数值截断（Clipping）仅在平均权重生成后才施加于网络输出端，以此<span class="hl hl-blue">避免截断操作干扰 TD 递归阶段本身的半梯度方向</span>。

### 邻域标量聚合

策略更新阶段在给定 $$\theta_t$$ 的条件下独立于 Critic 训练展开。重启采样链先经过 $$H_{\mathrm{a}}$$ 步预热（Burn-in），再采集 $$M$$ 组用于策略梯度的样本 $$\{(S_{t,\ell}^{\mathrm{a}}, A_{t,\ell}^{\mathrm{a}})\}_{\ell=1}^M$$。针对每个样本，智能体 $$j$$ 利用平均权重 $$W_{j,t}^{\mathrm{out}}$$ 计算出经过截断的 Critic 估计值，并仅将这一标量发送给其 $$\kappa$$ 跳邻域内的节点。

智能体 $$i$$ 汇集邻域 $$\mathcal{N}_i^\kappa$$ 传来的标量估计值，结合自身策略得分 $$\psi_i^{\theta_t}$$，即可在本地构造出经验局域梯度方向 $$h_{i,t}$$，随后以步长 $$\alpha$$ 执行一步块级投影梯度上升：



{% raw %}$$
\theta_{i,t+1} = \Pi_{\Theta_{b,i}}\bigl(\theta_{i,t} + \alpha h_{i,t}\bigr)
$${% endraw %}



其中 $$\Pi_{\Theta_{b,i}}$$ 表示向半径为 $$R_\Theta$$ 的局部参数球所作的欧几里得投影（Euclidean Projection）。由于该更新直接沿未经全网归一化的原始方向 $$h_{i,t}$$ 推进，节点之间<span class="hl hl-green">无需任何全局步长或梯度范数的同步协调</span>；各参数块独立投影的结果在拼接后等价于全局乘积空间 $$\Theta_b$$ 上的投影 $$\Pi_{\Theta_b}$$，从而天然保持策略的 $$b$$-局域结构。


| 架构维度 | 中心化深度 Critic 路线 | 局域神经 Actor-Critic |
| :--- | :--- | :--- |
| **Critic 输入维度** | 全局联合状态动作，随 $$N$$ 线性增长 | $$d_\kappa = n_\kappa d_0$$，仅取决于 $$\kappa$$ 跳邻域 |
| **Actor 通信负载** | 需汇总全网价值或依赖中心节点分发 | 仅在 $$\kappa$$ 跳内交换标量 Critic 估计值 |
| **参数更新协调** | 往往涉及全局归一化或联合参数耦合 | 块级独立投影上升，无需全网协调 |

在一致有界度图族（Uniformly Bounded-Degree Graph Family）上，只要固定跳数半径 $$\kappa$$，最大邻域规模 $$n_\kappa$$ 便存在与网络总规模 $$N$$ 无关的常数上界。这意味着单个智能体的 Critic 输入维度 $$d_\kappa$$ 以及每次策略更新接收的远端价值消息数，均彻底脱离了节点总数 $$N$$。不过这一通信统计仅针对 Critic 标量交换；在采样端为了生成有效的局域 Critic 样本，环境观测仍需覆盖至 $$\kappa + b$$ 跳范围。

## 有限时间收敛界

局域神经更新机制把单节点计算与通信约束在了有限跳邻域内，但多智能体强化学习的理论核心在于：有限宽度、有限步数下学出的不完美价值估计，能否支撑全局策略在有限时间内稳定收敛。整个证明链条分两步推进，先解耦批评家侧的优化与架构误差，再将其逐级传递至行动者侧的全局策略差距。

### 神经批评家误差分解

在每轮外层迭代中，各智能体重新初始化深度 $$D$$、宽度 $$m$$ 的 ReLU 批评家网络，依托独立几何视界采样执行 $$K$$ 步投影半梯度 TD 更新，步长设为 $$\beta \propto K^{-1/2}$$。在至少 $$1-\delta_{\mathrm{net}}$$ 的高概率初始化事件上，若网络输出及其梯度在投影球 $$\mathcal{B}_{i,t}(B)$$ 内与初始化处线性化模型的偏差分别不超过 $$\varepsilon_f(m)$$ 和 $$\varepsilon_\phi(m)$$，则条件有限跳目标 $$Q_{i,\kappa}^{\theta_t}$$ 的 $$L_2$$ 估计误差 $$\varepsilon_{\mathrm{TD}}$$ 满足：



{% raw %}$$\varepsilon_{\mathrm{TD}} \le A_{\mathrm{crit}} K^{-1/4} + \chi_m$${% endraw %}



<mark class="hl hl-mark">这一上界将采样优化与网络结构彻底分离</mark>。第一项是随 TD 样本预算 $$K$$ 衰减的优化误差，常数 $$A_{\mathrm{crit}}$$ 由投影半径 $$B$$、网络深度 $$D$$ 以及投影球上的切线特征和输出上界共同决定；第二项 $$\chi_m$$ 是无法通过单纯增加 $$K$$ 消除的架构底噪，汇集了输出线性化误差 $$\varepsilon_f(m)$$、切线特征线性化误差 $$\varepsilon_\phi(m)$$、宽 $$m$$ 切线函数类对目标价值的近似误差 $$\varepsilon_{\mathrm{app}}(m)$$ 以及初始化失败概率 $$\delta_{\mathrm{net}}$$。借助这一分解，后续分析无须假设批评家已经完全收敛，即可在有限宽与有限样本下量化价值估计精度。

### 全局策略差距上界

转向行动者侧，在策略分数有界与目标函数 $$L_J$$-光滑的前提下，局域化截断、批评家 TD 估计与行动者采样三类偏差可统一归集为梯度方向误差 $$\varepsilon_{\mathrm{AC}}$$。当行动者采用恒定步长 $$\alpha \le 1/L_J$$ 执行分块投影梯度上升时，即使不引入额外几何假设，期望平方投影梯度映射（projected gradient mapping）也能以 $$\mathcal{O}(1/T)$$ 的速率衰减，对应梯度映射范数的 $$\mathcal{O}(1/\sqrt{T})$$ 收敛速率。

若进一步在约束策略域 $$\Theta_b$$ 上满足梯度主导条件（gradient domination），便能将梯度映射界转化为全局回报差距。从 $$\{0,\dots,T-1\}$$ 中独立均匀抽取轮次 $$\tau$$ 时，策略相对最优 $$b$$-局域回报 $$J_b^\star$$ 的期望差距 $$\mathbb{E}[J_b^\star - J(\theta_\tau)]$$ 会以 $$\mathcal{O}(1/\sqrt{T})$$ 的速率逼近如下显式误差底噪：



{% raw %}$$\frac{\sqrt{10}\,\varepsilon_{\mathrm{AC}} + C_{\mathrm{hc}}\sqrt{\varepsilon_{\mathrm{bias}}}}{\sqrt{\mu}}$${% endraw %}



其中 $$\mu$$ 与 $$C_{\mathrm{hc}}$$ 为梯度主导常数，$$\varepsilon_{\mathrm{bias}}$$ 刻画策略类本身的表达局限。拆解该底噪，四类误差来源与对应控制手段清晰可见：


| 误差来源 | 核心依赖项 | 压缩途径与预算阶数 |
| :--- | :--- | :--- |
| 局域化偏差 | 截断衰减 $$\rho^{\kappa+1}$$ 与系数 $$C_{\mathrm{loc},\kappa}$$ | 增大跳数半径 $$\kappa$$（受图密度制约） |
| 批评家估计 | 优化项 $$K^{-1/4}$$ 与架构底噪 $$\chi_m$$ | 扩充 TD 步数 $$K=\mathcal{O}(\epsilon^{-4})$$、加宽网络 $$m$$ |
| 行动者采样 | 批大小 $$M$$ 与预热步数 $$H_{\mathrm{a}}$$ | 增大 $$M=\mathcal{O}(\epsilon^{-2})$$、$$H_{\mathrm{a}}=\mathcal{O}(\log(1/\epsilon))$$ |
| 兼容优势残差 | 策略类固有近似误差 $$\varepsilon_{\mathrm{bias}}$$ | 由 $$b$$-局域策略参数化能力决定，不随采样衰减 |

在单节点分数一致有界时，随着网络规模 $$N$$ 扩大，局域化系数呈 $$C_{\mathrm{loc},\kappa}=\Theta(\sqrt{N})$$，而批评家与采样侧系数呈 $$\Theta(n_\kappa/\sqrt{N})$$。若固定 $$\kappa$$ 与网络架构，要将所有可调优化与采样误差压至 $$\epsilon$$ 以内，外层迭代需满足 $$T=\mathcal{O}(\epsilon^{-2})$$，整套流程的总期望环境转移步数至多为 $$T\bigl(K/(1-\gamma)+M+H_{\mathrm{a}}\bigr)$$，从而<span class="hl hl-green">在有限样本下给出了明确的精度与开销边界</span>。

## 半径权衡的工程边界

理论界给出的误差分解，在有限样本预算下会直接转化为跳数半径 $$\kappa$$ 的双向拉扯。在固定策略下，由于 $$\kappa$$ 跳观测窗口本身不满足马尔可夫性，边界之外的状态变化会持续渗入，导致相同局部配置下的真实局部动作价值出现振荡；增大 $$\kappa$$ 能以 $$\rho^{\kappa+1}$$ 的指数速率压低空间截断偏差，却会同步推高最大邻域规模 $$n_\kappa$$ 与批评家输入维度 $$d_\kappa = n_\kappa d_0$$，进而<span class="hl hl-red">放大神经时序差分的有限样本估计方差</span>。这一权衡在环形 MDP（$$r_R=1, b=0, \gamma=0.9$$，二值局部状态与动作）的等预算对照中尤为直观：在 $$N=8$$ 的精确枚举评测里，局域批评家仅读取 $32$ 维全局编码中的 $12$ 维，相对四次精确梯度重启基准的平均回报差距为 $0.1142$（95% 置信区间 $$[0.032, 0.214]$$），明显低于保留全局输入的局域聚合基线 FI/LA（$0.3472$）与全局聚合基线 FI/FA（$0.5134$）。当规模扩至 $$N=32$$ 与 $$N=64$$ 时，局域方案相对 FI/LA 的配对回报优势进一步拉大至 $0.072$$（$$[0.023, 0.129]$）与 $0.150$$（$$[0.103, 0.197]$），印证了样本预算受限时，盲目扩大输入视野反而会被高维估计噪声拖累。

<img src="/images/2612.33575v1/fig_06.webp" alt="有限样本预算下的跳数半径权衡：扩大邻域半径可指数级压低空间截断偏差，但同步推高局部输入维度与估计方差。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*有限样本预算下的跳数半径权衡：扩大邻域半径可指数级压低空间截断偏差，但同步推高局部输入维度与估计方差。*

在载波侦听多址接入（CSMA，Carrier-Sense Multiple Access）无线随机接入网络中，图拓扑密度对输入维度的制约更为突出。在 $$N=512$$、$$\kappa=1$$ 的设定下，全局输入维度达 $$4N=2048$$，局域方案的输入维度则受制于最大节点度数 $$\Delta_{\mathcal{G}}$$，行动者每批次至多接收 $$M\Delta_{\mathcal{G}}$$ 个邻域标量：


| 网络拓扑（$$N=512, \kappa=1$$） | 局域输入维度 $$d_\kappa$$（全局 $2048$） | 最大度数趋势（$$N=64 \to 512$$） | $$\kappa$$ 选型倾向 |
| :--- | :--- | :--- | :--- |
| 环形网络（Ring） | $12$ | 恒定有界 | 预算充裕时可增至 $$\kappa \ge 2$$ 压低偏差 |
| 二维环面（2D Torus） | $20$ | 恒定有界 | 优先取 $$\kappa=1$$，随样本扩容再上调 |
| EuroRoad 路网 | $44$ | 由 $8$ 增至 $10$ | 严控 $$\kappa=1$$，防邻域膨胀推高方差 |
| US Power 电网 | $60$ | 由 $9$ 增至 $14$ | 紧守 $$\kappa = \max\{r_R, b\}$$ 下界 |

工程落地时，还需正视两项现实前提。其一，批评家所需的独立几何视界样本与行动者的重启采样链，均依赖可从初始分布 $$\mu_0$$ 反复重置的全局耦合模拟器，无法仅靠各邻域独立的局部仿真器生成；其二，尽管行动者更新仅在 $$\kappa$$ 跳内交换标量价值，构建批评家训练样本仍需读取 $$\kappa + b$$ 跳范围内的策略观测。因此，选定 $$\kappa$$ 宜<mark class="hl hl-mark">遵循“下界起步、按度封顶”的原则</mark>：先确保 $$\kappa \ge \max\{r_R, b\}$$ 以覆盖局部奖励与策略分数依赖；面对规则稀疏图且仿真预算充足时，可适度增大 $$\kappa$$ 压缩局域化偏差；面对度数随规模增长的非规则稠密图或紧凑预算，则应将 $$\kappa$$ 锚定在下界附近，优先保障批评家的样本效率与估计稳定性。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">去中心化落地的隐性前提</strong></div>
  <p class="article-callout__body">算法虽将策略通信压缩为邻域标量交换，但训练样本仍依赖可重置的全局耦合模拟器，且采样端观测范围大于批评家半径。在稠密图或紧凑预算下，盲目增大跳数半径反而会恶化估计方差。</p>
</aside>
