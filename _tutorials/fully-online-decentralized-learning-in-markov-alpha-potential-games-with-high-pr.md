---
layout: default
title: "Markov α-Potential Games 完全在线学习：高概率有限时间收敛"
seo_title: "Markov α-Potential Games 完全在线学习：高概率有限时间收敛"
description: "本文介绍一种面向 Markov α-Potential Games 的完全在线去中心化算法，首次同步给出不依赖分布失配系数的高概率有限时间 NE 遗憾界与末次迭代界。"
arxiv_id: "2612.40623"
paper_published: "2026-12-24"
published_at: "2026-12-28T13:15:14.724897+08:00"
topics:
  - "基础模型"
tags:
  - "Bandit feedback"
  - "Discounted Markov games"
  - "Distribution-mismatch-free learning"
  - "Fully online decentralized learning"
  - "High-probability finite-time guarantees"
  - "Last-iterate NE-gap"
related_tutorials:
  - "localized-deep-neural-actor-critic-for-decentralized-multi-agent-reinforcement-l"
  - "annotations-mitigate-post-training-mode-collapse"
  - "stronger-normalization-free-transformers"
  - "behavior-cloning-is-not-all-you-need-the-optimality-of-on-policy-distillation-fo"
---

<p class="paper-original-title" lang="en">Fully Online Decentralized Learning in Markov $\alpha$-Potential Games with High-Probability Nash Regret and Last-Iterate Guarantees</p>

在无通信、不重置的单条连续轨迹中独立学习纳什均衡，长期受困于状态分布漂移与分布失配系数爆炸。本文介绍一种面向 Markov α-Potential Games 的完全在线去中心化算法，首次同步给出不依赖分布失配系数的高概率有限时间 NE 遗憾界与末次迭代界。

> ArXiv 原文：https://arxiv.org/abs/2612.40623v1

## 单轨迹博弈的困局

在无线通信、交通路由与信息物理安全等大规模多智能体系统中，每个决策者都在追求自身长期代价最小，而所有人的联合动作会共同推动环境状态随机演化。纳什均衡（Nash Equilibrium, NE）为这类非合作马尔可夫博弈提供了稳定的基准——在均衡点上，任何单个玩家单方面偏离策略都无法改善自身收益。不过，要把均衡学习落到真实系统，往往要同时面对三项严苛约束：强盗反馈（Bandit Feedback）、无协调去中心化，以及单条连续轨迹运行。玩家既看不到对手动作，也不交换策略或梯度，每步仅能获得一次自身的真实代价样本，且系统从不重置。所有玩家同步试错，使每个个体面对的环境都在持续非平稳演化。

一旦撤掉环境重置与批量采样的保护，单轨迹在线学习会直接撞上三道相互纠缠的瓶颈。首先是随机状态访问（Online State Visitation）：玩家只能在当前访问到的状态上做单样本更新，各状态的更新时机完全异步，无法沿用传统的全局同步迭代框架。其次是占据测度（Occupancy Measure）漂移：局部状态的策略微调会实时改写全局状态转移概率，导致长期状态访问分布不断变形。更棘手的是分布失配系数（Distribution-Mismatch Coefficient）的规模爆炸：常规策略梯度分析需要借该系数来衡量当前策略与目标均衡在状态分布上的偏差，但只要状态空间扩大，这一系数便可能急剧膨胀，使收敛界在工程上失去意义。

现有马尔可夫势博弈研究大多通过放宽其中某项假设来绕开上述难题：


| 既有方案类别 | 信息与采样假设 | 收敛保障与主要局限 |
| :--- | :--- | :--- |
| 精确预言机方案 | 假设可查询精确 $$Q$$ 函数或全表梯度 | 依赖强信息假设，脱离真实单样本强盗反馈 |
| 分回合重置方案 | 需定期重置环境或安排同步探索阶段 | 违背连续运行约束，难以部署于不可中断系统 |
| 渐近在线方案 | 支持单轨迹运行，采用双时间尺度更新 | 仅保证渐近收敛，且隐含遍历性与分布失配常数 |
| 完全在线目标 | 单样本强盗反馈、无协调、单轨迹不重置 | 追求高概率有限时间收敛，且彻底消除分布失配依赖 |

由此可见，现有方法在有限时间理论与完全在线实践之间存在明显断层：能给出非渐近收敛速率的方案大多退回到了分回合重置或精确预言机设定，而能在单条连续轨迹上独立运行的算法又普遍止步于渐近收敛。要补齐这块拼图，就需要结合近似势博弈的结构特征，重新设计局部策略更新几何与连续轨迹上的概率分析工具。

## 近似势博弈建模

在无限时域离散时间设定下，多智能体序贯交互可以形式化为一个折扣马尔可夫博弈（Discounted Markov Game）$$\mathcal{G} = (\mathcal{S}, \{\mathcal{A}_i\}_{i \in [n]}, \{c_i\}_{i \in [n]}, P, \gamma)$$。其中，$$n$$ 名玩家共享有限状态空间 $$\mathcal{S}$$，玩家 $$i$$ 拥有有限动作集 $$\mathcal{A}_i$$，联合动作空间记为 $$\mathcal{A} = \mathcal{A}_1 \times \cdots \times \mathcal{A}_n$$。在时刻 $$t$$，系统处于全局状态 $$s^t$$，玩家 $$i$$ 依据局部信息集 $$\mathcal{H}_i^t = \{s^\ell, a_i^\ell, g_i^\ell(s^\ell, a^\ell) : \ell < t\} \cup \{s^t\}$$ 独立选择动作 $$a_i^t$$，随即获得标量反馈 $$g_i^t(s^t, a^t)$$（在即时成本反馈下即归一化阶段成本 $$c_i(s^t, a^t) \in [0, 1]$$），系统则按转移核 $$P(s^{t+1} \mid s^t, a^t)$$ 跃迁至下一状态。整个过程中，玩家既无法观测对手动作，也不掌握自身成本函数的解析结构。

由于依赖完整历史的通用策略在计算上难以承受，工程与理论分析通常聚焦于仅依赖当前状态的平稳策略（Stationary Policy）$$\pi_i : \mathcal{S} \to \Delta(\mathcal{A}_i)$$。给定初始状态分布 $$\mu \in \Delta(\mathcal{S})$$ 与折扣因子 $$\gamma \in (0, 1)$$，玩家 $$i$$ 试图最小化其折扣累积成本 $$V_i^\pi(\mu) = \mathbb{E}_\pi[\sum_{t=0}^\infty \gamma^t c_i(S^t, A^t) \mid S^0 \sim \mu]$$。衡量策略组合 $$\pi = (\pi_i, \pi_{-i})$$ 偏离均衡程度的标准，是所有玩家单边偏离所能获得的最大成本降幅，即纳什均衡间隙（NE Gap）：$$\operatorname{Gap}(\pi) := \max_{i \in [n]} \sup_{\pi_i' \in \Pi_i} (V_i^\pi(\mu) - V_i^{(\pi_i', \pi_{-i})}(\mu))$$。只要满足 $$\operatorname{Gap}(\pi) \le \epsilon$$，$$\pi$$ 便构成一个平稳 $$\epsilon$$-纳什均衡（$$\epsilon$$-NE）。

有限折扣马尔可夫博弈必然存在平稳纳什均衡，但<span class="hl hl-red">在一般博弈中求解近似平稳均衡属于 PPAD-hard 问题</span>。要在无协调前提下实现可扩展的在线学习，必须借助博弈本身的结构几何。精确马尔可夫势博弈（Exact Markov Potential Game）要求任意玩家单边改变策略带来的价值变化，都与某个全局势函数 $$\Psi$$ 的变化严格相等。不过，现实系统往往存在微弱的利益错配或模型扰动，严格等式很难成立。马尔可夫 $$\alpha$$-势博弈（Markov $$\alpha$$-Potential Game）通过引入一致加性误差 $$\alpha \ge 0$$ 放宽了这一限制：对任意玩家 $$i$$、任意仅在玩家 $$i$$ 处不同的平稳策略组合 $$\pi = (\pi_i, \pi_{-i})$$ 与 $$\pi' = (\pi_i', \pi_{-i})$$，以及任意初始分布 $$\mu$$，均满足



{% raw %}$$
\left\vert{}\big(V_i^{\pi'}(\mu) - V_i^\pi(\mu)\big) - \big(\Psi^{\pi'}(\mu) - \Psi^\pi(\mu)\big)\right\vert{} \le \alpha
$${% endraw %}



当 $$\alpha = 0$$ 时，该定义退化为精确势博弈；当 $$\alpha > 0$$ 时，模型便能自然涵盖马尔可夫拥塞博弈（Markov Congestion Games）与扰动团队博弈（Perturbed Team Games）等典型应用。


| 博弈模型类别 | 势函数约束条件 | 典型覆盖场景 | 去中心化求解可行性 |
| :--- | :--- | :--- | :--- |
| 一般折扣马尔可夫博弈 | 无全局势结构 | 任意非合作序贯博弈 | 近似平稳 NE 为 PPAD-hard |
| 精确马尔可夫势博弈 | 单边价值差与 $$\Psi$$ 严格相等（$$\alpha = 0$$） | 严格合作团队、理想路由 | 可收敛至精确均衡，但建模偏苛刻 |
| 马尔可夫 $$\alpha$$-势博弈 | 单边价值差与 $$\Psi$$ 误差不超过 $$\alpha$$ | 拥塞博弈、扰动团队博弈 | 可在线收敛至误差可控的近似 NE |

与静态重复博弈相比，马尔可夫博弈的另一重耦合在于动作会改写未来状态分布。为了定量刻画单个玩家策略变动对全局环境演化的扰动强度，模型引入单边转移敏感度（Unilateral Transition Sensitivity）$$\delta_P \in [0, 1]$$，定义为所有玩家单边切换动作所引发的下一步状态分布最大全变差距离（Total Variation Distance）：



{% raw %}$$
\delta_P := \max_{i \in [n]} \max_{s \in \mathcal{S}} \max_{a_i, a_i' \in \mathcal{A}_i} \max_{a_{-i} \in \mathcal{A}_{-i}} \big\|P(\cdot \mid s, a_i, a_{-i}) - P(\cdot \mid s, a_i', a_{-i})\big\|_{\mathrm{TV}}
$${% endraw %}



其中 $$\|\cdot\|_{\mathrm{TV}}$$ 表示两个概率分布之间的全变差距离。$$\delta_P$$ 越小，说明系统的状态转移越不容易被个体单方面左右。在仅有即时成本样本的强盗反馈下，单步成本与长期边际优势之间的延续项偏差恰好受 $$\gamma \delta_P / (1 - \gamma)$$ 控制，这使得 $$\delta_P$$ 成为<span class="hl hl-blue">串联环境动态耦合与在线估计精度的关键桥梁</span>。

## 近端优势更新机制

在单条连续轨迹、无协调且仅有强盗反馈的约束下，去中心化学习的首要问题是如何在每次状态转移中仅凭单个样本完成策略迭代。在全局时刻 $$t$$，当环境进入状态 $$S^t = s$$ 时，每个智能体 $$i$$ 先读取该状态的局部访问计数 $$k = N_t(s)$$，按当前存储的局部策略 $$\pi_i^k(s)$$ 独立采样动作 $$A_i^t$$，并接收一个有界标量反馈 $$g_i^t(s, A^t)$$（譬如即时阶段代价 $$c_i(s, A^t)$$）。借助该单样本估计预言机（one-sample estimation oracle），智能体先对样本做重要性加权与中心化处理，构造满足 $$\langle \widehat{A}_i^k(s), \pi_i^k(s) \rangle = 0$$ 且条件偏差受 $$L_{\widehat{A}}$$ 控制的单样本优势估计 $$\widehat{A}_i^k(s)$$，再以权重 $$\omega$$ 递归滑动平均，得到平滑后的代理优势（surrogate advantage）$$r_i^k(s)$$。随后，仅状态 $$s$$ 上的局部策略更新为 $$\pi_i^{k+1}(s)$$，其余未访问状态的策略与估计则维持原状，直至下一次被访问。

<img src="/images/2612.40623v1/fig_01.webp" alt="全局时间轴与状态 s 局部访问计数的异步映射：每次访问触发单样本估计与局部策略更新，访问间隔期间对应状态的参数保持冻结。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*全局时间轴与状态 s 局部访问计数的异步映射：每次访问触发单样本估计与局部策略更新，访问间隔期间对应状态的参数保持冻结。*

### 平方 ℓ1 近端几何

拿到代理优势 $$r_i^k(s)$$ 后，如何将其转化为新策略直接决定了在线学习的收敛速度。早期针对 Markov $$\alpha$$-potential games 的完全在线方案沿用了自然策略梯度（natural policy gradient, NPG）思路，借助 KL 散度投影更新策略。不过，在单轨迹异步更新与非平稳转移并存的环境下，<span class="hl hl-red">KL 几何对策略单步漂移的约束偏弱</span>，导致其高概率纳什均衡遗憾（NE-regret）速率停留在 $$\widetilde{O}(T^{-2/15})$$。

为进一步压低策略变动引发的环境非平稳性，新机制改在截断单纯形（truncated simplex）$$\Delta_{i,\zeta}$$ 上执行平方 $$\ell_1$$ 近端更新（squared-$$\ell_1$$ proximal update）：优化目标由线性优势项 $$\langle p, r_i^k(s) \rangle$$ 与凸近端惩罚项 $$\|p - \pi_i^k(s)\|_1^2$$ 组合而成，并由步长 $$\eta_i^k(s)$$ 权衡二者比重。截断单纯形为所有动作概率维持了均匀正下界，有效限制了重要性权重的方差，为高概率收敛扫清障碍；平方 $$\ell_1$$ 惩罚则直接以 $$\ell_1$$ 范数收紧单步策略移动幅度，使单边策略变化对占据测度与边缘化优势的扰动更易量化。


| 更新机制 | 约束与近端几何 | 策略漂移与权重控制 | 高概率 NE 遗憾界 | 末次迭代 NE 间隙界 |
| :--- | :--- | :--- | :--- | :--- |
| KL 投影 NPG（早期方案） | 概率单纯形 + KL 散度 | 单步漂移控制较弱 | $$\widetilde{O}(T^{-2/15})$$ | 未给出 |
| 平方 $$\ell_1$$ 近端更新 | 截断单纯形 $$\Delta_{i,\zeta}$$ + 平方 $$\ell_1$$ 范数 | 统一正下界控权重，直接约束 $$\ell_1$$ 步幅 | $$\widetilde{O}(T^{-1/5})$$ | $$\widetilde{O}(T^{-1/9})$$ |

借助这一几何切换，配合下文所述的自适应步长，时间平均 NE 遗憾速率由 $$\widetilde{O}(T^{-2/15})$$ 推升至 $$\widetilde{O}(T^{-1/5})$$，同时首次打通了 $$\widetilde{O}(T^{-1/9})$$ 的末次迭代（last-iterate）收敛界，并将不可消除的残差项压缩至更紧的量级。

### 对偶间隙自适应步长

即便有了稳健的近端几何，多智能体同步演化仍面临棘手的稳定性难题：状态访问间隔随机且不均匀，若所有状态一律采用固定步长，接近局部最优的智能体仍会因估计噪声持续摆动，进而拖累其他玩家的边缘化环境。

这一步长设计可从个体面临的边缘化 MDP（marginalized MDP）视角找到抓手。固定其他玩家的策略 $$\pi_{-i}$$ 后，智能体 $$i$$ 的 Bellman 最优性算子（Bellman optimality operator）单次迭代等价于一对原始-对偶线性规划。给定当前可行策略向量 $$\pi_i(s)$$ 与优势得分向量 $$r_i(s)$$，该策略相对于最优响应的次优程度可由如下对偶间隙（duality gap）刻画：



{% raw %}$$\langle \pi_i(s), r_i(s) \rangle - \min_{a_i \in \mathcal{A}_i} r_i(s, a_i)$${% endraw %}



其中，$$\langle \pi_i(s), r_i(s) \rangle$$ 表示当前策略下的期望得分，$$\min_{a_i \in \mathcal{A}_i} r_i(s, a_i)$$ 为单步最优动作对应的最小得分。若能获得精确的边缘化优势 $$\bar{A}_i^\pi(s)$$，其天然满足中心化性质 $$\langle \pi_i(s), \bar{A}_i^\pi(s) \rangle = 0$$，此时对偶间隙在所有状态归零恰好等价于达到最优响应。但在强盗反馈下，经递归平均得到的代理优势 $$r_i^k(s)$$ 往往偏离中心化，即 $$\langle \pi_i(s), r_i(s) \rangle \neq 0$$，因此评估次优性时必须同时保留式中的两项。

将局部步长 $$\eta_i^k(s)$$ 与该对偶间隙挂钩后，更新节奏便具备了自调节能力：当局部策略远离最优响应、对偶间隙较大时，算法保持足够步幅推进势函数改进；一旦策略逼近均衡、对偶间隙收窄，步长随之自动衰减，从而抑制多智能体同步更新中的策略震荡。相较于单纯按访问间隔缩放的延迟加权步长，对偶间隙驱动的规则直接锚定局部最优性条件，仅需调整参数配置，即可在同一算法框架下分别导出时间平均与末次迭代两类高概率收敛界。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">算法加速的双重支点</strong></div>
  <p class="article-callout__body">从 KL 投影转向平方 L1 近端几何收紧了单步策略漂移，配合对偶间隙自适应步长自动压低均衡附近的震荡，是算法突破旧有速率上限的关键组合。</p>
</aside>

## 突破分回合分析框架

在传统的分回合（episodic）分析中，算法通常会在每个回合内冻结策略、遍历采样并同步更新全表参数，因而可以直接套用固定马尔可夫链的混合时间与集中不等式。一旦进入单条连续轨迹、仅更新当前访问状态的完全在线设定，状态访问时刻随机化、状态占据测度持续漂移、多智能体同步演进三重难题彼此交织，原有的回合级证明架构随之失效。为此，有限时间分析必须围绕异步轨迹重新组织概率结构。

### 停时动态追踪构造

破解异步单轨迹耦合的关键，在于将全局连续演化的时间轴拆解为局部可测的更新序列，并通过四项相互衔接的证明工具完成误差闭环：

- **停时局部索引（Stopping-Time Local Indices）**：记全局时间 $$t$$ 之前状态 $$s$$ 的访问次数为 $$N_t(s)$$，第 $$(k+1)$$ 次访问该状态的全局时刻为 $$\tau_k(s)$$。由于事件 $$\{\tau_k(s) \le t\}$$ 完全由截至时刻 $$t$$ 的历史决定，$$\tau_k(s)$$ 构成关于全局信息流 $$\{\mathcal{F}_t\}_{t \ge 0}$$ 的停时（stopping time）。在对应的停时信息流 $$\mathcal{F}_{\tau_k(s)}$$ 条件下，当前策略组合 $$\pi^t$$ 与历史估计均已固定，唯有本步动作与单样本反馈保持随机，从而把全局异步过程还原为各状态上结构清晰的局部鞅差序列。
- **动态优势追踪（Dynamic Advantage Tracking）**：在相邻两次访问的间隔 $$\tau_k(s) < t < \tau_{k+1}(s)$$ 内，状态 $$s$$ 处存储的策略 $$\pi_i^{k+1}(s)$$ 与代理优势 $$r_i^k(s)$$ 均保持冻结，但其他状态 $$x \neq s$$ 上的更新仍在持续改写全局策略 $$\pi^t$$。这意味着真实边际优势 $$\bar{A}_i^k(s)$$ 本身是一个移动目标。分析中结合单边策略变动的敏感度上界，定量控制以权重 $$\omega$$ 递推形成的代理优势 $$r_i^k(s)$$ 追踪 $$\bar{A}_i^k(s)$$ 时产生的非平稳漂移误差。
- **耦合构造（Coupling Argument）**：由于转移核 $$\bar{P}^{\pi^t}$$ 随历史策略实时变化，在线状态轨迹既非时齐，在状态空间上也不再满足常规马尔可夫性，无法直接引用平稳链的到达时间界。借助窗口到达时间上界 $$H_{\mathrm{hit}}$$，证明在任意窗口 $$[t, t+\lfloor 2H_{\mathrm{hit}}\rfloor)$$ 内构造参考齐次链并与真实在线轨迹耦合，从而为任意目标状态在有限时间内被再次访问提供高概率保障。
- **延迟窗口记账（Delayed-Window Charging）**：即便各状态都能定期被访问，全局每一步仍只有单个状态发生更新。延迟窗口记账机制将未访问期间各状态上累积的纳什间隙（Nash gap），按时间窗口分摊并归集到该状态实际触发更新的停时节点上。如此一来，全局势函数的单步下降量便能直接覆盖所有状态的均衡间隙，无需借助占据测度比值做全局加权转换。

### 两类均衡间隙收敛界

依托上述分析框架，同一套完全在线去中心化算法无需改动主干流程，仅调整对偶间隙自适应步长与滑动平均权重等超参数配置，即可在马尔可夫 $$\alpha$$-势博弈中分别建立时间平均与末次迭代两类高概率有限时间收敛保证。下表汇总了该算法与早期完全在线 KL 投影自然策略梯度（KL-projected NPG）方案的核心收敛表现：


| 收敛保证类型 | 对应方法与配置 | 有限时间收敛速率（高概率） | 分布失配系数依赖 | 残差结构 |
| :--- | :--- | :--- | :--- | :--- |
| 时间平均 NE 遗憾（NE-regret） | 平方 $$\ell_1$$ 近端更新（参数配置 A） | $$\widetilde{O}(T^{-1/5})$$ | 无 | 含 $$\alpha$$、$$L_{\widehat{A}}$$、$$\delta_P$$ 三类残差 |
| 末次迭代 NE 间隙（Last-iterate） | 平方 $$\ell_1$$ 近端更新（参数配置 B） | $$\widetilde{O}(T^{-1/9})$$ | 无 | 同类残差，系数略大 |
| 时间平均 NE 遗憾（早期基线） | 完全在线 KL 投影 NPG | $$\widetilde{O}(T^{-2/15})$$ | 无 | 残差项更松 |

从结果形态上看，时间平均界以 $$\widetilde{O}(T^{-1/5})$$ 的速率刻画了全轨迹平均偏离均衡的程度，较早期完全在线 KL 投影方案的 $$\widetilde{O}(T^{-2/15})$$ 迈进了一大步；而末次迭代界则给出了更强的逐点稳定性承诺——<span class="hl hl-green">在轨迹终点时刻的策略组合本身即以高概率逼近近似纳什均衡</span>，代价是收敛速率放缓至 $$\widetilde{O}(T^{-1/9})$$ 且残差常数略有放大。

尤为关键的是，得益于延迟窗口记账与耦合分析的配合，上述两类界均彻底消除了对分布失配系数（distribution-mismatch coefficient）的依赖。在状态空间规模庞大的马尔可夫博弈中，分布失配系数往往随状态数急剧膨胀甚至发散；摆脱这一因子，意味着完全在线去中心化学习在有限时间尺度下真正具备了向高维状态空间扩展的理论基础。

## 多源误差的理论边界

在有限时间收敛界中，随步数 $$T$$ 衰减的统计项只能刻画学习速度，<mark class="hl hl-mark">真正决定算法最终落点的是几项无法随时间消去的残差</mark>。在完全在线的去中心化环境中，博弈结构偏离精确势博弈、单样本估计存在偏差以及个体动作搅动全局转移，三股力量共同构成了均衡间隙的理论下限。


| 残差来源 | 核心成因 | 典型退化与关联边界 |
| :--- | :--- | :--- |
| 势近似误差 $$\alpha$$ | 放宽精确势博弈约束后，单边价值变化与势函数变化之间的加性偏差 | 精确马尔可夫势博弈中 $$\alpha = 0$$，该项完全消失 |
| 估计预言机偏差 $$L_{\widehat{A}}$$ | 单样本优势估计 $$\widehat{A}_i^k(s)$$ 的条件期望与真实边际优势 $$\bar{A}_i^k(s)$$ 的偏差 | 仅用即时成本反馈时，受转移敏感度制约满足 $$L_{\widehat{A}} = \gamma \delta_P / (1 - \gamma)$$ |
| 转移敏感度 $$\delta_P$$ | 单个玩家动作变化对下一状态分布产生的最大总变差（Total Variation）影响 | 状态转移对个体动作越迟钝，该项及即时反馈偏差同步收窄 |

将这三类误差纳入统一框架后，参数配置便面临一层现实权衡。同一套算法在时间平均纳什均衡遗憾上可达到 $$\widetilde{O}(T^{-1/5})$$ 速率，但若改用面向末次迭代（Last-Iterate）的参数设定，收敛速率会放缓至 $$\widetilde{O}(T^{-1/9})$$，且上述残差项的量级也会略微放大。这种代价对应着不同的部署诉求：时间平均界只保证历史轨迹的整体均值接近均衡，落地时往往需要额外协调来抽取策略；末次迭代界则直接约束最终时刻 $$T$$ 的实际策略，免去了多智能体间的同步回溯，更契合需要持续在线运行的系统。

放眼工程选型，这套完全在线框架的优势集中在可扩展性与可靠性两端：复杂度仅随玩家数量 $$n$$ 呈多项式增长，避开了同步探索类去中心化 Q-learning 的指数级膨胀；对逆失败概率的依赖压缩至对数级，且彻底摆脱了易随状态空间爆炸的分布失配系数。不过，这些理论保证仍建立在两项前置边界之上：其一，全局状态 $$s^t$$ 需对所有玩家完全可观测；其二，系统必须满足滚动时间窗内的状态访问保障（期望首达时间上界 $$H_{\mathrm{hit}}$$），否则<span class="hl hl-red">长期未被访问的状态将因缺乏强盗反馈而无法约束均衡间隙</span>。在部分可观测且状态转移相互解耦的场景中，基于滤波稳定性构造有限历史超状态的方案，往往比此类面向强耦合动态的全观测框架更为契合。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">工程落地的两项前置红线</strong></div>
  <p class="article-callout__body">高维可扩展性并非无条件成立：系统必须满足全局状态完全可观测，且具备有界的首达时间保证；若存在长期盲区或部分可观测约束，应转用基于有限历史滤波的解耦方案。</p>
</aside>
