---
layout: default
title: "LLM Agent 混合均衡决策：算清多采样聚合的最小样本预算"
seo_title: "LLM Agent 混合均衡决策：算清多采样聚合的最小样本预算"
description: "LLM：这篇论文用随机集定理给出混合均衡的最小采样预算，并指明不同对手下的最优聚合规则。在数学推理或代码生成这类有唯一标准答案的任务里，测试时多采样配多数投票（Self-Consistency）是一套成熟的提分套路：只要单次输出中正确答案的概率排在首位，多抽几次再投票，准确率就会随样本数水涨船高。"
arxiv_id: "2612.38412"
paper_published: "2026-12-23"
published_at: "2026-12-25T13:15:09.332875+08:00"
topics:
  - "AI Agent"
tags:
  - "AI Agent"
  - "AI论文解读"
related_tutorials:
  - "360-deg-jepa-latent-prediction-is-all-you-need"
  - "procedural-vfx-generation-with-ai-agents"
  - "self-play-meets-skill-evolution-self-evolving-search-agents-that-pose-solve-and-"
  - "an-empirical-study-of-coordination-mode-as-the-first-class-citizen-in-from-scrat"
---

<p class="paper-original-title" lang="en">How Many Samples Does an LLM Agent Need to Play a Mixed Equilibrium?</p>

推理时多采样投票在唯一正解任务中屡试不爽，但进入零和博弈的混合纳什均衡后，盲目堆样本反而会放大模型偏置、推高可剥削度。这篇论文用随机集定理给出混合均衡的最小采样预算，并指明不同对手下的最优聚合规则。

> ArXiv 原文：https://arxiv.org/abs/2612.38412v1

## 投票的陷阱

在数学推理或代码生成这类有唯一标准答案的任务里，测试时多采样配多数投票（Self-Consistency）是一套成熟的提分套路：只要单次输出中正确答案的概率排在首位，多抽几次再投票，准确率就会随样本数水涨船高。不过，把这套逻辑搬进只有混合均衡（Mixed Equilibrium）的两人零和博弈里，局面会彻底反转。譬如在猜硬币（Matching Pennies）或剪刀石头布中，根本不存在“唯一正确的动作”；Agent 只要总是出同一个动作，哪怕这个动作挑得再讲究，都会被对手针对到底。

要看清多采样为何在博弈里失灵，需把两个对象拆开。第一个是<span class="hl hl-blue">单样本策略（Per-Sample Policy）</span>$$\pi \in \Delta(A)$$，由模型、提示词和解码温度在聚合之前固定，刻画单次调用解析出各动作的概率分布；第二个是聚合规则 $$f_n$$，负责将 $$n$$ 次独立采样 $$a_1, \dots, a_n \sim \pi$$ 映射为最终策略。在两人零和博弈中，策略优劣以归一化可剥削度（Exploitability）$$e(x) \in [0, 1]$$ 度量，均衡处为 0，数值越大越容易被对手压制。按对手能否看到具体采样结果，又分为针对平均策略 $$\bar{\sigma}_n = \mathbb{E}[f_n(a_{1:n})]$$ 的事前可剥削度 $$e(\bar{\sigma}_n)$$，以及对单次实现策略取期望的事后可剥削度 $$\mathbb{E}[e(f_n)]$$。记 $$F_1 = \min_a e(\delta_a)$$ 为纯策略下界（Pure Floor），$$F(\operatorname{supp}\pi) = \min_{x\in\Delta(\operatorname{supp}\pi)} e(x)$$ 为 $$\pi$$ 支撑集上的最优下界，五种典型规则在 $$n \to \infty$$ 时的极限表现如下：


| 聚合规则 | 使用收益矩阵 $$U$$ | 输出类型 | 事前可剥削度极限 | 事后可剥削度极限 |
| :--- | :---: | :---: | :---: | :---: |
| Single（单样本） | 否 | 纯策略 | $$e(\pi)$$ | $$\mathbb{E}_{a\sim\pi}[e(\delta_a)]$$ |
| Plurality（多数投票） | 否 | 纯策略 | $$e(\delta_{a^\star})$$ | $$e(\delta_{a^\star})$$ |
| Maximin（极大极小选择器） | 是 | 纯策略 | $$F_1$$ | $$F_1$$ |
| Empirical Frequency（经验频率） | 否 | 混合策略 | $$e(\pi)$$ | $$e(\pi)$$ |
| Restricted Game（受限博弈） | 是 | 混合策略 | $$F(\operatorname{supp}\pi)$$ | $$F(\operatorname{supp}\pi)$$ |

这张表直接点破了多数投票的陷阱。只要 $$\pi$$ 存在唯一众数 $$a^\star$$ 且平票均匀随机打破，多数投票偏离众数的概率会随样本数 $$n$$ 呈指数衰减，其速率由分布前两名的差距决定：



{% raw %}$$\Pr[\text{plurality} \neq a^\star] = \exp\bigl(-n I^\star + o(n)\bigr), \quad I^\star = -\log\Bigl(1 - \bigl(\sqrt{\pi_{(1)}} - \sqrt{\pi_{(2)}}\bigr)^2\Bigr)$${% endraw %}



其中 $$\pi_{(1)} \ge \pi_{(2)}$$ 为 $$\pi$$ 中最大的两个动作概率。样本抽得越多，<span class="hl hl-red">投票越会把模型原本残留的随机性清洗干净</span>，把输出锁死在纯策略众数 $$a^\star$$ 上；只要 $$\pi$$ 本身略带混合，多数投票反而会把可剥削度推向 $$e(\delta_{a^\star})$$（至少不低于 $$F_1$$，在猜硬币中高达 0.5），陷入越投越差的境地。即便引入收益矩阵 $$U$$、在采样池里挑选最安全动作的极大极小选择器（前提是该动作采样概率大于 0），也因只输出单一纯动作而卡死在 $$F_1$$。经验频率虽借外部随机数按样本比例输出混合策略，却原样保留了 $$\pi$$ 的偏差，事前可剥削度恒为 $$e(\pi)$$。五种规则中，唯有受限博弈既利用 $$U$$ 又输出混合策略——它在已采样动作子集 $$S_n$$ 上求解线性规划，只要 $$\operatorname{supp}\pi$$ 覆盖均衡支撑集，极限便能逼近 0。至于有限样本预算下聚合规则究竟能触及哪些策略，还得从随机集的边界算起。

## 可达策略边界

在模型生成候选动作的设定下，Agent 只能执行已采样到的动作。将输出限定在已采样动作子集 $$S_n$$ 的策略空间 $$\Delta(S_n)$$ 内的聚合方式，称为<span class="hl hl-blue">样本受限规则（sample-restricted rule）</span>。无论规则如何利用收益矩阵、采样顺序或外部随机性，其事前平均策略都无法越过单样本分布 $$\pi$$ 划定的边界。

### 随机集的不等式

设 $$n$$ 个样本独立采自 $$\pi$$。对任意动作子集 $$B \subseteq A$$，若 $$n$$ 次采样全部落入 $$B$$（即 $$S_n \subseteq B$$），样本受限规则只能输出 $$B$$ 中的动作。该事件发生的概率为 $$\pi(B)^n$$，其中 $$\pi(B) = \sum_{a \in B}\pi_a$$。因此，任何可达的事前平均策略 $$x$$ 在 $$B$$ 上的概率 $$x(B)$$ 都不能低于这一下界：



{% raw %}$$
x(B) \geq \pi(B)^n, \quad \forall B \subseteq A
$${% endraw %}



由随机集（random set）选择理论可知，这组线性不等式既是必要条件也是充分条件，完整刻画了可达平均策略集 $$R_n(\pi)$$——它恰好是凸博弈（convex game）$$B \mapsto \pi(B)^n$$ 的核心（core）。$$n=1$$ 时 $$R_1(\pi)=\{\pi\}$$，随着 $$n$$ 增大，$$\pi(B)^n$$ 单调下降，可达集逐层扩张（$$R_n(\pi) \subseteq R_{n+1}(\pi)$$）。

不过，这一边界依赖于样本之间的独立性。若采用共享上下文采样，即样本仅在给定上下文策略 $$\theta$$ 时条件独立（且跨上下文均值满足 $$\mathbb{E}[\theta]=\pi$$），全部样本落入 $$B$$ 的概率便变为 $$\mathbb{E}[\theta(B)^n]$$。由琴生不等式（Jensen's inequality）可得 $$\mathbb{E}[\theta(B)^n] \geq \pi(B)^n$$，下界抬高只会缩小可达集。譬如，独立采样面对 70/30 偏置只需 2 个样本就能合成 50/50；但如果模型在 70% 的上下文中恒出正面、其余 30% 恒出反面，那么无论采样多少次，正面概率都至少为 70%，永远无法达到 50/50。

### 最小预算公式

从 $$R_n(\pi)$$ 的不等式出发，可以反推出打出目标混合策略 $$x$$ 所需的最小样本数。取 $$B=\operatorname{supp}(\pi)$$ 与单点集 $$B=\{a\}$$ 可以看出，$$x$$ 能在有限样本内进入可达集，当且仅当它与 $$\pi$$ 的支撑集（support）完全一致，即 $$\operatorname{supp}(x)=\operatorname{supp}(\pi)$$；否则 $$n^\star(x)=\infty$$。在支撑集一致的前提下，对不等式两边取对数并求解 $$n$$，即得最小预算公式：



{% raw %}$$
n^\star(x) = \max_{\substack{B \subseteq A \\ 0 < \pi(B) < 1}} \left\lceil \frac{\ln x(B)}{\ln \pi(B)} \right\rceil
$${% endraw %}



其中，若不存在满足 $$0 < \pi(B) < 1$$ 的子集，则 $$n^\star(x)=1$$。在双动作的匹配硬币（Matching Pennies）中，目标均衡 $$x=(1/2, 1/2)$$ 对应的预算简化为 $$n^\star = \lceil \ln 2 / \ln(1/p) \rceil$$，这里的 $$p$$ 是单样本中较大概率动作的占比。譬如，模型存在 90/10 偏置（$$p=0.9$$）时，至少需要 7 个样本；少于 7 个样本时，任何样本受限规则在平均意义下都打不出 50/50。取 $$B = A \setminus \{a\}$$ 还能得到单个动作的概率上限 $$1-(1-\pi_a)^n$$。当匹配硬币中稀有动作概率 $$t=1-p$$ 很小时，最小预算近似为 $$(\ln 2)/t$$，<mark class="hl hl-mark">稀有动作概率每减半，所需的样本预算便翻倍</mark>。

## 最优聚合规则

算清最小样本预算 $$n^\star$$ 只回答了“采多少”，接下来还要决定“怎么合”。在零和博弈中，<span class="hl hl-blue">最优聚合规则取决于对手的信息可见度</span>：样本可见对手（sample-aware opponent）能直接看到当次采样池 $$S_n$$（譬如推理过程外露或随机种子可复现）；规则可见对手（rule-aware opponent）只知晓模型、提示词与聚合规则，能推算出单样本分布 $$\pi$$，却看不到具体抽样结果。两类对手都无法预知外部随机数生成器最终掷出的具体动作。

### 受限博弈求解

面对样本可见对手，衡量标准是事后可剥削度（ex-post exploitability），即 $$\mathbb{E}[e(f_n(a_{1:n}))]$$。由于候选池已经暴露，只选单一动作必然被针对，最优解是在已采样集合 $$S_n$$ 上直接求解受限博弈（restricted game）：将己方策略限定在 $$\Delta(S_n)$$ 内，保留对手完整动作集 $$A$$，通过线性规划算出子博弈均衡 $$x^\star(S_n)$$，再借外部随机数生成器落子。记子集 $$S$$ 的最小可剥削度为 $$F(S)=\min_{x\in\Delta(S)}e(x)$$，<span class="hl hl-green">该规则对每次采样都取到最小损失</span>，达成样本受限规则的事后下界 $$\mathbb{E}[F(S_n)]$$。不过，在 $$S_n$$ 尚未稳定覆盖全支撑集时，$$x^\star(S_n)$$ 的平均分布仍会偏离全局均衡，面对规则可见对手时反而落后。

### 随机排序机制

面对规则可见对手，评估指标转为基于平均策略 $$\bar{\sigma}_n=\mathbb{E}[f_n(a_{1:n})]$$ 的事前可剥削度（ex-ante exploitability）$$e(\bar{\sigma}_n)$$，其理论下界由可达策略集 $$R_n(\pi)$$ 决定：



{% raw %}$$
G_n(\pi) = \min_{x \in R_n(\pi)} e(x)
$${% endraw %}



当 $$n \ge n^\star$$ 时，$$G_n(\pi)$$ 降至支撑集最优值 $$F(\operatorname{supp}\pi)$$。由于 $$R_n(\pi)$$ 是凸博弈的核心，其极点恰好对应动作集 $$A$$ 的固定优先级排序——每次返回 $$S_n$$ 中排位最靠前的动作。因此，任意可达策略都可由随机排序（random ranking）机制实现：独立于采样过程私下抽取一套动作优先级，再按序选中已采样动作。其原理在于把稀有动作排在前面，用优先命中来抵消 $$\pi$$ 的偏置。实现时不必枚举全部 $$\lvert A \rvert!$$ 种排列，最优混合至多只需 $$\lvert A \rvert$$ 个排序，利用收益矩阵 $$U$$ 迭代求解即可。这一机制必须依赖 $$U$$（忽略收益的规则无法在所有博弈中保证事前可剥削度优于单次采样），且所抽排序须严格保密。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">按对手可见度选聚合规则</strong></div>
  <p class="article-callout__body">样本池外露时应在采样集上求解受限博弈以兜底事后损失；若仅规则公开，则应采用保密的随机排序，利用收益矩阵抵消单样本分布偏置。</p>
</aside>


| 对手信息可见度 | 优化指标 | 最优聚合规则 | 适用边界与约束 |
| :--- | :--- | :--- | :--- |
| 样本可见（看到 $$S_n$$） | 事后可剥削度 $$\mathbb{E}[e(f_n)]$$ | 受限博弈 $$x^\star(S_n)$$ | 需收益矩阵 $$U$$ 与外部随机数；小样本事前有偏 |
| 规则可见（仅知 $$\pi$$） | 事前可剥削度 $$e(\bar{\sigma}_n)$$ | 随机排序（至多 $$\lvert A \rvert$$ 个） | $$n \ge n^\star$$ 精确达均衡；排序须保密，泄露后事后脆弱 |
| 部分泄露（概率 $$\lambda$$） | $$\lambda\mathbb{E}[e]+(1-\lambda)e(\bar{\sigma}_n)$$ | 基于 $$S_n$$ 的线性规划 | 随 $$\lambda$$ 在两类极端规则间平滑折中 |

## 多采样的账单

理论曲线再漂亮，终究要在真实的大模型输出上接受检验。验证独立采样假设是否可靠，最严苛的做法是无拟合预测：仅用独立单次采样估计单样本分布 $$\pi$$，不调整任何参数，直接套用多项式分布公式推演多采样结果。在涵盖六款模型的 36 个历史多数投票单元格中，实测分布全部落入理论预期，无一拒绝独立采样假设（Weighted Duel 最小 $$p=0.08$$，Matching Pennies 最小 $$p=0.14$$）。为排除事后回溯偏差，后续在 GPT-4o-mini 上开展了事前锁定设计与预测区间的预注册实验，每项博弈独立抽取 100 组新样本池。结果 Matching Pennies 与 Weighted Duel 涵盖六种规则、两种预算与两类对手的全部 48 项实测值均精准落入 95% 预测带；新增五动作博弈 Five Duel 中 24 项命中 13 项，纳入单样本估计误差后，其余 11 项偏差亦有 10 项被覆盖。

<img src="/images/2612.38412v1/fig_01.webp" alt="左图为 Weighted Duel 中多数投票选中动作 A 的单样本无拟合预测曲线与实测 95% 置信区间，右图对比事后可剥削度表现。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*左图为 Weighted Duel 中多数投票选中动作 A 的单样本无拟合预测曲线与实测 95% 置信区间，右图对比事后可剥削度表现。*

实测数据验证了理论，也把盲目堆算力的代价摆上了台面：


| 博弈场景 | 测试模型 | 规则与样本数 | 相对算力开销 | 事前可剥削度 |
| :--- | :--- | :--- | :--- | :--- |
| Weighted Duel | Llama-3.3-70B | 单样本（$$n=1$$） | 1 倍（约 740 Token） | 0.078 |
| Weighted Duel | Llama-3.3-70B | 多数投票（$$n=16$$） | 16 倍（约 11,900 Token） | 0.225 |
| Weighted Duel | Llama-3.3-70B | 随机排序（$$n=4$$） | 4 倍（约 3,000 Token） | 0.000（理论均衡） |
| Matching Pennies | GPT-4o-mini | 多数投票 / 随机排序（$$n=15$$） | 15 倍 | 0.500 / 0.008 |

反差颇为刺眼。Weighted Duel 中，Llama-3.3-70B 的 16 样本投票耗费 16 倍 Token，反而将可剥削度从单样本的 0.078 推高至 0.225，脆弱程度翻了一倍有余；<span class="hl hl-green">换用随机排序，仅需 4 个样本即可触及理论均衡</span>。Matching Pennies 的预注册测试同样如此：GPT-4o-mini 在 15 样本预算下，随机排序将正面比例稳在 50.8%，事前可剥削度低至 0.008，而同等开销的受限博弈仍为 0.245，多数投票更是停在 0.500 的纯策略底线。

更隐蔽的错觉藏在评测指标里。拆解历史记录后会发现，实测聚合收益中约有一半其实来自解析率（parse rate）提升。由于单轮评测仅在全部样本都解析失败时才算出错，多采样相当于给格式不稳的模型买了容错保险。剥离这层工程兜底后，<span class="hl hl-red">盲目投票在混合均衡中的策略收益便所剩无几</span>。

## 工程选型边界

算清最优规则与最小预算后，工程落地仍有一条硬边界：任何样本受限规则只能在单样本分布 $$\pi$$ 的支撑集（Support，$$\operatorname{supp}\pi$$）内重新分配概率，<span class="hl hl-red">无法凭空造出模型从未采出的动作</span>。一旦均衡必需动作的概率过低，堆样本会迅速撞上算力天花板。譬如在明示 50/50 均衡的 Matching Pennies 测试（$$T=0.7$$）中，Llama-3.3-70B 经 OpenRouter 独立采样 120 次仅输出 1 次反面（Tails），估算预算高达 $$n^{\star}=83$$ 样本（95% 区间 15 至 3,286）；即便容忍 0.05 的可剥削度，预算仍需 72 样本，8 样本下任何规则打出反面的概率上限仅 6.5%。

<mark class="hl hl-mark">单靠调高采样温度也难以破局</mark>：Qwen2.5-3B 在 Matching Pennies 中将温度从 0.3 升至 1.3（每档 40 次采样），反面次数与温度无显著趋势（$$p=0.80$$）。反过来看，$$n^{\star}$$ 由模型、博弈与提示词共同决定，同一款 70B 模型在 Weighted Duel 中仅需 4 样本即可达标。当稀有动作概率过低或支撑集缺失（如 $$T=0$$ 时 $$\pi$$ 坍缩为单点）时，必须先改写提示词重塑 $$\pi$$，再谈多采样聚合。

综合前文边界，博弈 Agent 推理期扩展可按“先测 $$\pi$$、再选规则”的路径决策：


| 诊断场景 | 推荐工程方案 | 边界与预算要点 |
| :--- | :--- | :--- |
| 存在纯策略最优解 | 多数投票或 Maximin | 须确认 $$\pi$$ 的众数正确，否则越投越差 |
| 混合均衡但 $$\operatorname{supp}\pi$$ 缺失或 $$n^{\star}$$ 过高 | 改写提示词重塑 $$\pi$$ | 勿盲目堆样本或调温，先拉高稀有动作概率 |
| 混合均衡，规则可见对手 | 采样 $$n^{\star}$$ 次 + 随机排序 | 达 $$n^{\star}$$ 即得精确均衡，多采无事前收益 |
| 混合均衡，样本可见对手 | $$S_n$$ 上求解受限博弈 | 随 $$n$$ 增大压低事后可剥削度，止于 $$F(\operatorname{supp}\pi)$$ |

工程上先以少量独立单采样摸清 $$\pi$$ 并算出 $$n^{\star}$$，再决定把预算投向提示词优化还是多采样聚合，方能避免算力空转。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">先测单样本分布再投算力</strong></div>
  <p class="article-callout__body">多采样无法修复支撑集缺失，盲目提高温度也未必奏效。落地前先用少量独立单采样评估稀有动作概率，若预算过高应优先改写提示词重塑分布。</p>
</aside>
