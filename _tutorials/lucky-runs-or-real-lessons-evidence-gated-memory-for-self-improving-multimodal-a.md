---
layout: default
title: "EGM 证据门控记忆：以复测筛选实现多模态智能体可靠自进化"
seo_title: "EGM 证据门控记忆：以复测筛选实现多模态智能体可靠自进化"
description: "EGM：任务智能体在解题时需要不断进行图像裁剪、调用沙盒 Python 并执行多步推理，期间的 Token 采样、工具延迟与超时都会引入不可忽视的运行随机性。"
arxiv_id: "2612.32088"
paper_published: "2026-12-19"
published_at: "2026-12-23T13:15:08.779416+08:00"
topics:
  - "知识系统"
  - "AI Agent"
tags:
  - "ADAS-MM"
  - "Evidence-Gated Memory (EGM)"
  - "Execution Traces"
  - "Failure Diagnosis"
  - "Learning from Experience"
  - "Multimodal Agents"
related_tutorials:
  - "memchain-learning-interpretable-memory-traces-for-memory-augmented-llm-agents"
  - "tthe-test-time-harness-evolution"
  - "a-survey-on-agentic-multimodal-large-language-models"
  - "automem-a-text-gradient-recursive-self-improvement-framework-for-automated-memor"
---

<p class="paper-original-title" lang="en">Lucky Runs or Real Lessons? Evidence-Gated Memory for Self-Improving Multimodal Agents</p>

同一个 ReAct 智能体在相同 100 道验证题上连跑三次，准确率波动可达 7.7 个百分点。依赖单次验证分数的自进化搜索，究竟是在积累经验，还是在追逐随机噪声？

> ArXiv 原文：https://arxiv.org/abs/2612.32088v1

## 验证分数的陷阱

让多模态智能体实现自我进化，最直观的工程路径是元智能体搜索（Meta Agent Search，如 ADAS-MM）：由元智能体编写任务智能体的代码，在验证集上跑出得分并存入档案库，下一轮再参考历史高分方案继续改写。这套闭环把验证分数当作唯一的反馈信号，听起来合情合理——既然目标是提高答题准确率，挑出验证集上得分最高的候选版本似乎顺理成章。

但只要落到多模态工具调用场景，单次验证分数就会迅速失真。任务智能体在解题时需要不断进行图像裁剪、调用沙盒 Python 并执行多步推理，期间的 Token 采样、工具延迟与超时都会引入不可忽视的运行随机性 $$\varepsilon$$。譬如，在 100 道 TIR-Bench 验证题上，同一个初始 ReAct 智能体连续运行三次，得分分别为 66.6%、63.9% 和 58.9%，极差达到 7.7 个百分点，多达 40 道题的得分在不同轮次间发生了翻转。当随机波动本身就接近 8 个百分点时，一次改动哪怕对真实能力毫无增益，也可能因为碰巧撞上正向噪声而交出亮眼的单次成绩，形成“幸运运行”（Lucky Run）。

<img src="/images/2612.32088v1/fig_01.webp" alt="同一 ReAct 智能体在 100 道 TIR-Bench 验证题上三次运行得分分别为 66.6、63.9 与 58.9，40 题结果出现波动，揭示单次验证分数的随机失真。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*同一 ReAct 智能体在 100 道 TIR-Bench 验证题上三次运行得分分别为 66.6、63.9 与 58.9，40 题结果出现波动，揭示单次验证分数的随机失真。*

在分数驱动的搜索中，这种偶发噪声会进一步演变为系统性偏差。搜索过程往往会评估大量候选智能体，并从中挑出单次验证分最高的一个作为最终产物。候选越多，榜首越容易被携带大幅正向误差 $$\varepsilon$$ 的版本占据，也就是统计学中的“赢家诅咒”（Winner's Curse）。在基于 DeepSeek 底座的 MeasureBench 实验中，包括 ADAS-MM 在内的分数驱动搜索选出的智能体，在验证集上均明显超越初始 ReAct（45.3%–49.0% 对比 42.7%），到了测试集上却集体反跌至 ReAct 之下（40.8%–41.4% 对比 42.8%）。<span class="hl hl-red">验证集上的表面涨分，在真实分布上成了倒退</span>。

除了让选择阶段频繁误判，单一的聚合分数还有另一重盲区：它完全掩盖了失败的成因。还是在前述 100 道 TIR-Bench 验证题上，初始 ReAct 智能体在全部 11 道迷宫题中都耗尽了步数上限。这类成批出现的结构性失败，从 60% 左右的汇总准确率里根本无从察觉，<span class="hl hl-blue">唯有深入执行轨迹（Execution Trace）才能看清症结所在</span>。既分不清真实提升与随机运气，又看不见具体错在何处，仅靠单次验证分数驱动的自进化搜索，注定会在噪声里原地打转。

## 四阶段学习闭环

要衡量一次代码修改 $$m$$ 对当前智能体 $$H$$ 的真实价值，理想标准是它在任务分布 $$\mathcal{D}$$ 上的期望收益 $$\Delta_H(m) > 0$$。实际搜索无法直接观测 $$\Delta_H(m)$$，只能借助有限的验证集进行估计。第 $$r$$ 次验证运行给出的收益估计可分解为：



{% raw %}$$
\widehat{\Delta}^{(r)}_H(m) = \Delta_H(m) + b_{\mathrm{val}}(m) + \varepsilon^{(r)}_m
$${% endraw %}



其中，$$\varepsilon^{(r)}_m$$ 来自采样波动、工具延迟与超时等运行随机性，重复评估 $$K$$ 次取均值可将其缩减为原来的 $$1/\sqrt{K}$$；$$b_{\mathrm{val}}(m)$$ 则是固定验证集与真实分布 $$\mathcal{D}$$ 之间的验证分布偏差，它在同一验证集的每次运行中恒定存在，<span class="hl hl-red">无法靠重复测试消除</span>。

<img src="/images/2612.32088v1/fig_03.webp" alt="初始 ReAct 智能体三次运行中得分发生变化的验证题占比，按任务族与读数类型细分统计，图例标明全部 100 题的总体波动比例。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*初始 ReAct 智能体三次运行中得分发生变化的验证题占比，按任务族与读数类型细分统计，图例标明全部 100 题的总体波动比例。*

顺着误差传导路径，单轮从 $$H_t$$ 演进到 $$H_{t+1}$$ 的经验学习可拆解为四个阶段：**执行（Execution）**在验证集 $$\mathcal{Q}_{\mathrm{val}}$$ 上运行智能体，引入的随机噪声会向后传递；**归因（Attribution）**按既定观测视角解析运行结果，视角一旦丢弃过程细节，后续阶段便无法复原；**总结（Summarization）**由元智能体结合归因结论与记忆 $$M_t$$ 提出候选修改 $$m_t$$；**选择（Selection）**依据验证证据决定将 $$H_t \oplus m_t$$ 纳为 $$H_{t+1}$$，还是维持原状。

将几类代表性自进化方案放入这一闭环，投入重心的差异一目了然：


| 方法 | 归因视角 | 总结阶段记忆组织 | 选择机制 |
| :--- | :--- | :--- | :--- |
| ADAS | 单一验证分数 | 完整打分档案库 | 单次最高分入选 |
| Top-$$k$$ | 单一验证分数 | 仅保留最优 $$k$$ 个智能体 | 单次最高分入选 |
| KDLoop-lite | 单一验证分数 | 档案库叠加提炼教训记忆 | 单次最高分入选 |
| EGM | 带标签轨迹与图像 | 简洁问题板与尝试历史 | 证据门控与双轮复测 |

既有方案几乎把全部心思花在“总结”阶段的记忆组织上，不断改进档案库筛选或教训提炼，却放任归因缺失与单次分数选择的误差逐轮累积。在搜索闭环里，<mark class="hl hl-mark">两类选择失误的代价极不对称</mark>：误拒一次有效修改仅损失单次评估预算，而误收一个真实收益 $$\Delta_H(m) \le 0$$ 却碰巧抽中正向 $$\varepsilon$$ 的候选，则会把隐患写入 $$H_{t+1}$$，令后续每一轮都在受损基座上叠加。EGM 调转了投入重心，让总结阶段保持简洁，转而补齐归因与选择两道短板。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">补齐归因与选择短板</strong></div>
  <p class="article-callout__body">在噪声主导的多模态搜索中，误收劣质改动会污染后续全部迭代。与其把算力耗在复杂的历史档案组织上，不如先用轨迹诊断定位根因，再用复测挡住靠运气过关的候选。</p>
</aside>

## 证据门控记忆

为了把搜索重心拉回归因与选择，证据门控记忆（Evidence-Gated Memory，EGM）舍弃了庞杂的高分档案库，只维护一个持续演进的基础智能体 $$b$$（初始为 ReAct）及其历次验证记录。系统采用双记忆设计：显式记忆（Explicit Memory）包含问题板、尝试历史与指向局部高分归档版本的指针，无论改动成败均如实记录并向元智能体开放；隐式记忆（Implicit Memory）则是基础智能体的实际代码，直接决定后续所有推理与工具调用行为。<span class="hl hl-blue">门控机制只守卫隐式记忆的入口，拦住缺乏充分证据的改动</span>。

### 轨迹归因诊断

每当基础智能体更新，EGM 会按任务族（Task Family）从两条路径重新诊断失败原因。其一是无模型健康检查（Health Check），直接通过规则统计无需调用模型就能识别的结构性故障，譬如输出空答案或推理循环耗尽步数；其二是 MLLM 分析器，它读取该任务族的验证题、原始图像、标准答案与基础智能体的完整执行轨迹，据此输出包含故障成因、对应错题和修改建议的诊断条目。

不过，大模型在回溯长轨迹时容易产生引用幻觉。系统因此在分析器后接了一道程序化的引用过滤器，自动剔除所有基础智能体本已答对的题目。在早期测试中，加入过滤前分析器引用的 212 条问题里，仅有 112 条属于真实错题，可见这道校验不可或缺。健康检查与过滤后的诊断条目共同汇总为按任务族排列的问题板；元智能体结合问题板、过往尝试历史以及特定任务族上的高分归档指针，挑选一两个明确问题作为目标，定向编辑基础代码并声明本次修复瞄准的目标任务族 $$T$$。

### 双轮复测门控

候选代码 $$c$$ 必须通过量化门控才能写入主干。记 $$a_f(x)$$ 为智能体 $$x$$ 单次验证在任务族 $$f$$ 上的累计得分，$$\bar{a}_f(b)$$ 为基础智能体在历次验证中的均值（初始 ReAct 取三次均值），则候选版本在目标与非目标任务族上的净变化分别为 $$\Delta_T = \sum_{f \in T} (a_f(c) - \bar{a}_f(b))$$ 和 $$\Delta_O = \sum_{f \notin T} (a_f(c) - \bar{a}_f(b))$$。门控放行两类改动：要么在目标任务族上取得足够收益且对其他任务族的负面影响可控，要么整体总收益足够显著：



{% raw %}$$
G(\Delta_T, \Delta_O) \iff (\Delta_T \ge \tau_T \land \Delta_O \ge -\lambda) \lor (\Delta_T + \Delta_O \ge \tau_G)
$${% endraw %}



其中 $$\tau_T$$ 为目标任务族的最低净增题数，$$\lambda$$ 为非目标任务族允许的最大退步容忍度，$$\tau_G$$ 为整体最低净增题数。三项阈值依据早期 TIR-Bench 验证运行手工设定为 $$\tau_T=1$$、$$\lambda=2$$、$$\tau_G=2$$，并在后续全部基准与底座模型上保持固定。

为了压缩单次评估的随机噪声，<span class="hl hl-blue">只有初测通过上述条件的候选版本才会触发一次独立采样复测</span>，且两轮均值依然满足门控时，才正式替换基础智能体：



{% raw %}$$
G(\Delta^{(1)}) \land G\!\left(\frac{\Delta^{(1)} + \Delta^{(2)}}{2}\right)
$${% endraw %}



式中 $$\Delta^{(r)} = (\Delta_T, \Delta_O)$$ 表示第 $$r$$ 轮评估的收益对。复测消耗的次数同样计入总评估预算 $$N$$；整个搜索结束时，系统直接返回最后一个被接受的基础智能体，从而回避挑选单次最高分带来的偶然偏差。

## 拆解真实收益

跨任务与跨底座的对照实验在视觉推理基准 TIR-Bench（100 道验证题、883 道测试题）与仪表读数基准 MeasureBench（100 道验证题、1,080 道测试题）上展开。底座分别选用 `deepseek-v4.1-flash` 与 `qwen3.8-flash`，各方法共享 49,152 Token 输出上限与 $$N=10$$ 轮评估预算，每组运行 3 个随机种子。

### 跨基准性能跃升

在四组配置中，EGM 的测试准确率全部居首：较初始 ReAct 提升 4.8 至 10.0 个百分点（均值 6.8），较 ADAS-MM 提升 5.7 至 9.4 个百分点（均值 7.7）。在 DeepSeek 底座上，EGM 在 TIR-Bench 达到 76.9%，较步数翻倍且带兜底回答的 ReAct-12 仍高出 5.9 个百分点，在 MeasureBench 上也高出 4.1 个百分点；切换至 Qwen 底座后，EGM 取得 74.9% 与 46.8% 的测试成绩，而 ADAS-MM 在两项基准上均跌破初始 ReAct。

<img src="/images/2612.32088v1/fig_02.webp" alt="EGM 与 ADAS-MM 在 TIR-Bench 及 MeasureBench 上相对初始 ReAct 的测试准确率增益对比，并呈现复测门控对筛选可靠性的作用。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*EGM 与 ADAS-MM 在 TIR-Bench 及 MeasureBench 上相对初始 ReAct 的测试准确率增益对比，并呈现复测门控对筛选可靠性的作用。*

稳定性上的差距更为悬殊。全部 12 次搜索中，EGM 无一例外超越初始 ReAct，且<span class="hl hl-green">每组最差种子的表现都高于 ADAS-MM 的最佳种子</span>；反观 ADAS-MM 仅有 4/12 胜出，在 DeepSeek 的 MeasureBench 上，包括 Top-$$k$$ 与 KDLoop-lite 在内的三种分数驱动方法全部出现验证集涨分（45.3%–49.0% 对比 ReAct 的 42.7%）、测试集跌破基线（40.8%–41.4% 对比 42.8%）的倒挂。即便将 ADAS-MM 的评估预算扩充至与 EGM 消耗 Token 持平（13 与 17 轮），其在 TIR-Bench 上选出的智能体毫无变化，在 MeasureBench 上的测试成绩反而从 40.8% 滑落至 38.5%。

### 量化赢家诅咒

DeepSeek 底座上的逐项消融，将四阶段闭环的真实贡献排出了先后：


| 消融配置 | 削弱环节 | TIR-Bench 测试变化 | MeasureBench 测试变化 | 关键表现 |
| :--- | :--- | :--- | :--- | :--- |
| 去除分析器 | 归因 | -4.8 点 | -5.3 点 | 仅靠健康检查，均分仍胜过分数驱动方法 |
| 单次门控 | 选择 | -4.2 点 | -3.3 点 | 验证集反涨 0.4/2.0 点，测试集大幅回落 |
| 去除图像 | 归因视角 | -2.1 点 | -2.0 点 | 仅读文本轨迹会丢失视觉定位线索 |
| 去除历史 | 总结 | -2.4 点 | -1.5 点 | 降幅最小，印证历史编排增益有限 |

单次门控“验证涨分、测试掉分”的根源，可通过复测记录直接量化。在 12 次 EGM 搜索中，共有 34 个候选通过首轮门控；将完全相同的代码在同一批验证题上重新运行时，分布偏差 $$b_{\mathrm{val}}$$ 相互抵消，分数波动纯粹反映运行随机性 $$\varepsilon$$。结果显示，其中 22 个候选（64.7%）在复测时成绩下滑，整体均值下降 2.6 个百分点（最大单次降幅达 11.0 点），最终有 7 个候选（20.6%）因两轮均值不达标被拦截。一旦退回单次打分，这 7 个靠运气过关的修改就会写入基础代码库，令后续轮次持续建立在噪声之上。由此可见，<mark class="hl hl-mark">精准的失败归因与双轮复测筛选对真实收益的贡献，远高于对搜索历史的精细组织</mark>。

## 启发式门控的边界

三组手工设定的整数阈值（$$\tau_T = 1$$、$$\lambda = 2$$、$$\tau_G = 2$$）加上一次额外复测，就能让 EGM 在全部基准与底座模型上稳定胜出。这套朴素规则之所以有效，恰恰说明既有自进化系统在经验留存决策上缺乏原则性设计。不过，EGM 本身仍是一种启发式方案，既未对观测收益的不确定性建立统计模型，也无法给出单次代码修改真实价值的严格估计。

在工程落地层面，这套闭环同样伴随明确的前置条件与成本。<span class="hl hl-red">归因模块强依赖带标准答案的验证集</span>，唯有对照真值标签，引用过滤器才能剔除分析器的幻觉诊断；若换成缺乏明确答案的开放任务，归因链路便难以照搬。与此同时，分析器推理与双轮复测会持续消耗额外的评估预算与 Token 配额，且当前实验仅覆盖每组配置 3 个随机种子，在更高搜索预算下的边界效应尚待验证。

更深层的理论局限在于误差来源的不可消除性。独立运行 $$K$$ 次取均值，只能将运行随机噪声 $$\varepsilon$$ 缩放至原来的 $$1/\sqrt{K}$$，却无法撼动验证集与测试分布之间的系统偏移 $$b_{\mathrm{val}}$$。譬如 MeasureBench 的 100 道验证题按四种读数类型各取 25 题，而 1,080 道测试题中有 664 道（61.5%）为表盘读数；重复评估再多轮，也抹不平验证分布与真实分布之间的落差。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">复测难消验证分布偏移</strong></div>
  <p class="article-callout__body">多轮复测只能压缩运行随机性，无法弥补验证集与真实测试分布之间的结构落差。落地前既要确保验证集具备标准答案以过滤诊断幻觉，也需校验其任务配比是否贴近线上分布。</p>
</aside>

此外，<span class="hl hl-red">代码修改通过门控，并不等同于背后的归因教训为真</span>。在某次 TIR-Bench 搜索中，分析器将视觉差异漏检归咎于图像过度模糊，去除模糊操作后的新版本也顺利通过了双轮检验。但原错题究竟是否由模糊引发、该修改的适用边界在哪里，门控机制无从作答——错误的归因可能碰巧导向有效的改动，而一条正确的经验也可能改善了裁剪区域或代码调用等中间决策，却未立刻拉高最终得分。如何借助白盒动作或 Token 概率分布，量化单条教训对中间决策及后续收益的真实贡献，仍是自进化智能体面临的核心开放问题。
