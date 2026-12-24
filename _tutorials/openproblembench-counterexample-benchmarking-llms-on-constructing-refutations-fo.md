---
layout: default
title: "OPB-CE：用反例构造突破前沿数学猜想评测验证瓶颈"
seo_title: "OPB-CE：用反例构造突破前沿数学猜想评测验证瓶颈 | OpenProblemBench"
description: "OpenProblemBench: Counterexample（OPB-CE）抓住反例验证的非对称优势，在真实未解猜想上构建了一套可扩展的前沿评测与微调闭环。"
arxiv_id: "2612.38824"
paper_published: "2026-12-23"
published_at: "2026-12-24T13:15:08.940459+08:00"
topics:
  - "AI评测"
tags:
  - "AI评测"
  - "AI论文解读"
related_tutorials:
  - "worldexam-benchmarking-world-models-from-apparent-appearance-to-inherent-reactiv"
  - "wamology-what-matters-in-world-action-modeling"
  - "osreward-instituting-standardized-evaluation-for-cross-platform-computer-use-rew"
  - "feal-the-first-exam-for-agentic-laboratories"
---

<p class="paper-original-title" lang="en">OpenProblemBench: Counterexample Benchmarking LLMs on Constructing Refutations for Frontier Mathematical Conjectures</p>

当大语言模型开始触碰前沿未解数学猜想，传统的已知答案竞赛题已失去区分度，而开放证明的专家审稿成本又难以承受。OpenProblemBench: Counterexample（OPB-CE）抓住反例验证的非对称优势，在真实未解猜想上构建了一套可扩展的前沿评测与微调闭环。

> ArXiv 原文：https://arxiv.org/abs/2612.38824v1

## 证明之外的验证捷径

大语言模型（LLM）在数学上的进展已越过竞赛题阶段，开始实质性介入未解猜想与千禧年量级难题，譬如证伪埃尔德什（Erdős）平面单位距离猜想，以及对三维纳维-斯托克斯（Navier–Stokes）方程与黎曼猜想发起攻击。传统竞赛题库与已知答案测试集随之趋于饱和，难以拉开前沿模型的真实差距。不过，只要试图将真正的未解难题转化为系统化评测，就会迎面撞上一道“验证墙”。

目前面向开放数学问题的评测主要沿着三条路径推进，但各自受限于不同的核验瓶颈：


| 评测路径 | 代表方案 | 核心核验瓶颈 |
| :--- | :--- | :--- |
| 自然语言证明 | First Proof、IMProofBench | 长推导易隐匿量词漏洞或未证引理，依赖昂贵专家审稿，难以规模化 |
| Lean 4 形式化 | Formal Conjectures 等 | 多数现代数学分支缺乏基础库；如 1,700 万行黎曼猜想库审计定义漂移成本极高 |
| 预设脚本判分 | HorizonMath、ArXivMath | 仅限具备闭式解或可编程校验的窄域计算目标，无法覆盖一般纯数学问题 |

既然正面证明的核验成本居高不下，反例构造（Counterexample Construction）便呈现出<span class="hl hl-blue">显著的验证非对称性</span>。以悬而未决 87 年的三维雅可比猜想（Jacobian Conjecture）为例，深奥的代数几何工具近九十年未能攻克，但只要给出一个显式的三元多项式映射 $$F:\mathbb{C}^3 \to \mathbb{C}^3$$，核验便退化为初等代数运算：展开 $$3\times 3$$ 雅可比行列式确认 $$\det JF \equiv -2 \neq 0$$，再指出两个对应同一像的不同输入即可完成证伪。

OpenProblemBench: Counterexample（OPB-CE）正是借由这种非对称性绕开验证墙，将开放猜想的核验压缩为清晰的三步：先检查候选对象是否给出无歧义的显式定义（Specification），再确认其是否满足猜想的全部前提条件（Admissibility），最后验证它是否明确违背所断言的结论（Violation）。由此，<span class="hl hl-green">跨领域、免人工审稿的开放数学评测得以规模化落地</span>。

## 直面未解猜想

将反例构造落地为系统评测，最直接的办法是把模型推向尚未解决的真实数学猜想，不预设命题真假，只看谁能给出经得起核验的反例。OPB-CE-Open 正是按这一思路构建的双集合评测集：所有题目均采自数学论文与预印本，经文献核查确认在收录时仍未解决，并整理为附带完整定义、背景与唯一反驳目标的自包含 Harbor 任务。其中，菲尔兹奖（Fields Medal）相关集包含 86 道猜想，出自菲尔兹奖得主的论文或其直接延续的问题，覆盖代数、几何、分析、数论等七个领域；随机公开集则从当代数学文献中无偏抽取 100 道未解猜想，用以反映一般学术研究的平均难度。

### 严格子集分层

在单次尝试（single-attempt）设定下，四个基线模型在两个集合上的反例发现数量呈现出清晰的能力梯度：


| 模型 | 菲尔兹奖相关集（86 题） | 随机公开集（100 题） |
| :--- | :--- | :--- |
| GPT-6.1 Sol | 12（14.0%） | 31（31.0%） |
| Qwen 4 Max | 5（5.8%） | 25（25.0%） |
| DeepSeek-V4.1-Flash-1017 | 4（4.7%） | 25（25.0%） |
| GLM-5.3 | 4（4.7%） | 24（24.0%） |

单看总数已能分出高下，拆解到具体题目，分层更为严苛。在菲尔兹奖相关集上，其余三个模型找到的全部反例，无一例外都落入 GPT-6.1 Sol 解出的 12 道题之内，<span class="hl hl-blue">构成严格的真子集</span>；同时有 5 道猜想（包括下文的 ALG-3）仅由 Sol 独立反驳。即便发现数量持平，各模型的擅长方向也存在互补，譬如 DeepSeek-V4.1-Flash-1017 反驳了 GEO-8，而 GLM-5.3 拿下了 ALG-4。

转到随机公开集，四个模型的首轮发现率整体抬升至 24.0%–31.0%，合计覆盖 32 道不同猜想。两个集合之间 4.7%–14.0% 与 24.0%–31.0% 的跨度，也从实证层面印证了菲尔兹奖相关猜想在理论深度与抗反驳韧性上远高于一般文献均值。

### 反例构造机制

反驳前沿猜想往往无法靠枚举特例过关，不仅要构造出非平凡对象，还必须设法<span class="hl hl-blue">一次性否定覆盖无限情形的全称量词</span>。OPB-CE-Open 中的两个典型案例，恰好展现了这两类核心技巧。

第一例是代数题 ALG-3，考察二次模（quadratic module）阿基米德性（archimedeanity）的有理下降问题。给定有理多项式族 $$S=(g_1,\dots,g_s)\subset \mathbb{Q}[x_1,\dots,x_n]$$，若存在正整数 $$N$$ 使 $$N-\sum_{j=1}^n x_j^2$$ 落入由 $$S$$ 与多项式平方和生成的二次模 $$M_F(S)$$ 中，则称其在域 $$F\in\{\mathbb{Q},\mathbb{R}\}$$ 上具阿基米德性。原猜想认为实数域 $$\mathbb{R}$$ 上的阿基米德性总能下降到有理数域 $$\mathbb{Q}$$（允许放大 $$N'$$ 并使用任意高次乘子）。由于常规有理界限会自动下降，构造的关键在于用 $$g_5=1-xy$$ 与 $$g_3=x$$ 将变量 $$y$$ 耦合到 $$x^2=2$$ 上：在 $$\mathbb{R}$$ 上，无理投影子可孤立出 $$+\sqrt{2}$$，使 $$y\le 1/\sqrt{2}$$ 保持紧致；但退回 $$\mathbb{Q}$$ 时，不可分的伽罗瓦共轭（Galois conjugate）$$-\sqrt{2}$$ 会把 $$1-xy$$ 翻转为无界射线，按 $$y$$ 的次数奇偶性交替代入两个嵌入，便一举排除了任意次数的有理证书。

第二例涉及拓扑学中的 $$n$$-交叉数（$$n$$-crossing number）$$c_n(K)$$，即定向纽结 $$K\subset\mathbb{R}^3$$ 在平面投影中，每个交叉点恰有 $$n$$ 条链严格按高度相交时的最少交叉点数。原猜想断言连通和（connected sum）最多使交叉数减 1，即对任意纽结与 $$n\ge 2$$ 均有：



{% raw %}$$
c_n(K_1\#K_2) \ge c_n(K_1) + c_n(K_2) - 1
$${% endraw %}



其中 $$K_1\#K_2$$ 表示两个纽结的连通和。常规局部拼接最多只能省去 1 个交叉点，反例的突破口在于选取互为镜像的五叶结 $$K_{\mp}=\widehat{\sigma_1^{\mp 5}}$$，借助 6 条共享链将两者非局部地交织在两个五重交叉点中，经 22 步赖德迈斯特移动（Reidemeister moves）抵消展开后 20 个交叉点中的 10 个，从而证得上界 $$c_5(K_-\#K_+)\le 2$$。为严格否定原不等式，还需证明单结下界 $$c_5(K_\pm)\ge 2$$：将球面 $$S^2$$ 上的单交叉投影归约为 $$C_5=42$$ 种卡特兰（Catalan）匹配后，对全部 1,440 种情形精确计算考夫曼括号（Kauffman bracket），最终完成了毫无遗漏的逻辑闭环。

<img src="/images/2612.38824v1/fig_03.webp" alt="OPB-CE-Open 两类反例的认证机制：ALG-3 依托实平方和恒等式，另一例以镜像五叶结非局部交织反驳交叉数猜想。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*OPB-CE-Open 两类反例的认证机制：ALG-3 依托实平方和恒等式，另一例以镜像五叶结非局部交织反驳交叉数猜想。*

## 可控训练标尺

OPB-CE-Open 适合直接丈量研究前沿，但在模型迭代训练中，每次都把上百道真假未卜的开放猜想全跑一遍，既耗费算力又难以形成稳定参照。为此，基准从前述已验证的反例中提炼出紧凑的子集 OPB-CE-30，统一封装在 Harbor 评测环境中，覆盖代数、几何、分析、数学物理与数论五大领域，作为可控的训练标尺。


| 难度分层 | 题目数 | 来源与筛选规则 | 评测定位 |
| :--- | :---: | :--- | :--- |
| Hard | 12 | 86 道菲尔兹奖相关猜想中已证伪的全部条目 | 衡量前沿深度推理能力 |
| Medium | 18 | 100 道随机猜想的 33 道已证伪条目（含多轮新增 1 道），剔除 15 道基座模型 4/4 全过的饱和简单题 | 追踪常规反例构造稳定性 |
| 合计 | 30 | 涵盖五大数学领域，每题执行四次独立尝试 | 区分模型梯队与训练增益 |

与单次尝试的开放探索不同，OPB-CE-30 对每道题执行四次独立尝试，同时统计单次平均通过率（Avg@1）与四次尝试覆盖率（Best@4，即至少一次给出有效反例的题目占比）。在这把标尺下，前沿专有系统与其余基线的差距一目了然：GPT-6.1 Sol 取得 89.17% 的 Avg@1 与 96.67% 的 Best@4（30 题解出 29 题，12 道 Hard 题全数攻克），Avg@1 领先其余基线 33 至 44 个百分点。三款开源基线内部同样呈现清晰分化：GLM-5.3 以 55.83% 的 Avg@1 和 8/12 的 Hard 覆盖领跑；Qwen 4 Max 在 Medium 题上发挥稳健（Best@4 达 16/18），在 Hard 题上却骤降至 6/12；DeepSeek-V4.1-Flash-1017 虽然 Medium 稳定性偏低，Hard 覆盖（7/12，总 Best@4 为 70.00%）反而超过了 Qwen 4 Max。

更有启发性的信号藏在单次均值与多轮覆盖的落差里。GLM-5.3、Qwen 4 Max 与 DeepSeek-V4.1-Flash-1017 的总体 Avg@1 落在 45.00%–55.83% 区间，Best@4 却能跃升至 70.00%–76.67%，两者之间隔着 20.83 至 25.00 个百分点的多轮采样潜能空间。究其原因，证伪研究级猜想高度依赖长推导初期选对不变量或构造方向，<span class="hl hl-red">起手路径稍有偏差，后续推理便容易陷入死胡同</span>。如此宽阔的采样落差说明，开源模型在多次探索中其实已经具备搜出反例的潜在能力，<mark class="hl hl-mark">缺的只是将“偶发命中”转化为稳定策略的后训练手段</mark>。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">用采样落差定位后训练空间</strong></div>
  <p class="article-callout__body">当开源模型的单次均值与多轮覆盖拉开逾 20 个百分点时，瓶颈往往不在知识储备，而在长推理起手方向的选择稳定性。这类宽阔落差正是引入拒绝微调或强化学习的理想信号。</p>
</aside>

## 反例轨迹微调

开源模型在多轮采样中显现出的潜能空间，说明其内部已经具备一定的反例搜索能力，只是单次推理很难稳定踏上有效的构造路径。要将这种偶发命中沉淀为可靠能力，一条直接的工程路径是引入拒绝微调（Rejection Fine-Tuning, RFT）。

具体做法是让基座模型 DeepSeek-V4.1-Flash-1017 在评测集之外的其他公开数学猜想上自主搜索反例，并完整记录解题轨迹，涵盖文献检索、猜想归约、候选对象构造以及基于 Python 和 SymPy 的程序化校验。随后对所有轨迹执行严格过滤，仅保留反例通过核验的成功路径用于微调基座模型，最终得到 Gewu-W。由于训练数据全部来自评测集之外的真实开放猜想，整个过程既避免了测试泄露，也省去了人工编写标准答案的成本。

### 跨领域能力迁移

在 OPB-CE-30 的四次独立尝试评测中，Gewu-W 将基座模型的多轮采样潜能转化为了扎实的能力跃升。难题组（Hard）的 Best@4 从 58.33% 提升至 83.33%（+25.00 个百分点，解出 10/12 题），超越了其余所有非旗舰基线，并将与 GPT-6.1 Sol 之间的差距缩小到两道题；中等题组（Medium）的 Avg@1 与 Best@4 也分别增长了 8.33 和 11.11 个百分点，带动总体 Best@4 从 70.00% 升至 86.67%（26/30）。

更难得的是，在训练集中完全不包含竞赛数学题与科学编程样本的前提下，这种增益向域外基准产生了明显迁移：


| 评测基准 | 采样设置 | 核心指标变化（Gewu-W 对比基座） | 关键结果 |
| :--- | :--- | :--- | :--- |
| OPB-CE-30（Hard） | 4 次独立尝试 | Best@4 +25.00 pp | 58.33% 升至 83.33%（10/12） |
| OPB-CE-30（总体） | 4 次独立尝试 | Best@4 +16.67 pp | 70.00% 升至 86.67%（26/30） |
| MathArena APEX 2025 | 4 次独立尝试 | Avg@1 +10.42 pp | Best@4 达到 100.00% |
| SciCode-Verified | 4 次独立尝试 | Avg@1 +5.47 pp，Best@4 -1.56 pp | 单次精度提升，近饱和区略微回落 |
| LongBench v2 | 单次尝试 | 百万 Token 长上下文保持稳定 | 69.53% |

反例构造之所以能成为高质量的后训练信号，在于它迫使模型<span class="hl hl-blue">在抽象结构归约与可执行假设检验之间反复切换</span>——先提炼数学不变量，再用符号代数或穷举代码验证猜想。这类底层推理习惯恰好是竞赛解题与科学计算的共同基石。同时，SciCode-Verified 上 Avg@1 提升 5.47 个百分点、Best@4 却微降 1.56 个百分点的现象，也客观反映出 RFT 在逼近性能上限时的典型权衡：单次推理更加果断精准，但多样本输出的探索多样性会略有收窄。

<img src="/images/2612.38824v1/fig_05.webp" alt="拒绝微调模型 Gewu-W 与基座模型在 OPB-CE-30 及 SciCode-Verified、MathArena APEX 2025 等域外基准上的迁移对比。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*拒绝微调模型 Gewu-W 与基座模型在 OPB-CE-30 及 SciCode-Verified、MathArena APEX 2025 等域外基准上的迁移对比。*

### 探索行为重塑

从 OPB-CE-30 的轨迹遥测数据看，RFT 带来的改变远不止分数上涨，更深层的变化在于模型针对不同难度形成了分化的探索策略。

面对中等难度猜想时，Gewu-W 的收敛明显更为果断，单次尝试的平均挂钟耗时（Wall-Clock Time）下降了 55.7%。这表明微调后的模型能够更快锁定可行的构造方向，迅速闭合验证回路，减少了无效试探与冗余绕路。

遇到菲尔兹奖相关的难题时，模型的表现则截然相反。Gewu-W 没有在受挫后草草放弃，反而将终端命令调用次数提升了 18.2%，检索与查询调用次数增加了 26.2%。它会系统性地设计数值与符号实验——譬如借助 SymPy 反复校核代数恒等式——来筛选候选反例并逐项核实证伪步骤。正是这种<span class="hl hl-green">在中等题上提速、在难题上深挖的自适应行为分化</span>，直接支撑起了难题组 Best@4 高达 25.00 个百分点的跃升。

## 反例范式的边界

常规数学评测习惯为每道题预先锁定标准答案，放到开放科研前沿便难以成立。OPB-CE-Open 绕开了真假预设，转而通过不同模型在同一批未解猜想上的相对发现率拉开能力梯度。只要池中仍有未被反驳的命题，基准便不易迅速饱和；更强的模型每找到一个新反例，都是在保持历史可比性的前提下向外推进边界。不过，未解猜想既可能是真命题，也可能只是超出当前模型的构造能力，因此发现率只能视作真实伪猜想比例的下界。

这一范式能否规模化运转，取决于无参考自动裁判的可靠性。针对 OPB-CE-30 上交付的 228 份提交（111 份来自 GPT-6.1 Sol，117 份来自 GLM-5.3），评测引入四个跨家族推理裁判，围绕反例判定核算两两一致率与科恩卡帕系数（Cohen's $$\kappa$$）。结果显示，前沿推理裁判在跨家族间具备较高的一致性。即便如此，自然语言审核在面对繁复的几何或同调论证时仍有疏漏风险，<span class="hl hl-red">自动通过的结果无法等同于 Lean 4 内核认证，也不能替代专家审稿</span>。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">自动核验的可靠性边界</strong></div>
  <p class="article-callout__body">跨家族推理裁判的高一致率只能降低误判概率，无法消除复杂几何或同调论证中的逻辑盲区。科研场景下应将自动通过视为初筛，最终结论仍须交由 Lean 4 内核或领域专家复核。</p>
</aside>

<img src="/images/2612.38824v1/fig_06.webp" alt="四个跨家族推理裁判在 228 份 OPB-CE-30 提交样本上的反例判定两两一致性，体现无参考自动核验的跨模型稳健性。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*四个跨家族推理裁判在 228 份 OPB-CE-30 提交样本上的反例判定两两一致性，体现无参考自动核验的跨模型稳健性。*

在开放科研评测与模型后训练中，反例构造范式还存在几项明确的边界与取舍：


| 边界维度 | 机制特征 | 适用范围与取舍 |
| --- | --- | --- |
| 算力与覆盖 | 长程多轮采样评估稳定性 | 推理开销较高，OPB-CE-30 在数论及困难级物理、分析上的覆盖仍有待扩展 |
| 文献与原创性 | 允许检索公开文献贴近真实科研 | 衡量端到端反驳与核验能力，独立于数据隔离或历史首创性（如 ALG-4） |
| 表述保真度 | 核验严格绑定题面量词与约定 | 仅对给定表述有效（如 ANA-7 的闭基闭包、GEO-6 的整同调球），不可外推至更强变体 |
| 后训练取舍 | 拒绝微调提升单次探索收敛效率 | 接近上限时会收窄多样本多样性，譬如 SciCode-Verified 上 Avg@1 升 5.47 pp 而 Best@4 降 1.56 pp |

反例构造<mark class="hl hl-mark">在封闭竞赛题与全量形式化之间架起了一座务实的桥梁</mark>，既能辅助研究者收紧假设，也能把人工审稿聚焦到具体对象上。清楚界定自动核验的止步之处，将最终的严格认证交还给形式化工具与数学共同体，才是开放科研评测得以长久立住的根基。
