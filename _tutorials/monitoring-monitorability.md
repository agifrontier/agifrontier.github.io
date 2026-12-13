---
layout: default
title: "Monitoring Monitorability"
description: "OpenAI意外曝光GPT-5 Thinking：思维链越长越安全？深度解析CoT监控新基准。OpenAI 最近悄悄发布了一篇看似硬核的AI安全论文，却在社区里炸开了锅。原因无他——在论文的图表中，赫然出现了 GPT-5 Thinking 的身影！"
topics:
  - "基础模型"
related_tutorials:
  - "a-component-based-survey-of-interactions-between-large-language-models-and-multi"
  - "a-concise-review-of-hallucinations-in-llms-and-their-mitigation"
  - "a-definition-of-agi"
  - "a-general-theoretical-paradigm-to-understand-learning-from-human-preferences"
---

## OpenAI意外曝光GPT-5 Thinking：思维链越长越安全？深度解析CoT监控新基准

<img src="/images/2512.18311v1/A__title.webp" alt="OpenAI意外曝光GPT-5 Thinking：思维链越长越安全？深度解析CoT监控新基准 图示" style="width:85%; max-width:600px; margin:auto; display:block;">

OpenAI 最近悄悄发布了一篇看似硬核的AI安全论文，却在社区里炸开了锅。原因无他——在论文的图表中，赫然出现了 **GPT-5 Thinking** 的身影！

> ArXiv URL：https://arxiv.org/abs/2512.18311v1

但这篇名为《Monitoring Monitorability》的论文，价值远不止于一次“意外泄露”。随着 o1、o3 等推理模型的崛起，我们面临一个全新的核心问题：**当AI变得越来越聪明，甚至开始拥有“隐秘心思”时，我们还能通过查看它的“思维链”（Chain-of-Thought, CoT）来判断它是否安全吗？**

OpenAI 的这项研究给出了令人惊讶的答案：**思维链越长，模型反而越容易被监控；甚至为了安全，我们可能需要支付一种“监控税”。**

本文将带你深入解读这项研究，看看 OpenAI 是如何量化“AI心思”的可读性的。

### 核心挑战：你的 CoT 真的可信吗？

在现代 AI 系统中，仅仅看模型的“行动”（Action）或最终答案往往是不够的。为了确保安全，我们需要监控模型的思考过程，即 **思维链**（**Chain-of-Thought, CoT**）。

然而，这种“**可监控性**”（**Monitorability**）是非常脆弱的。

*   模型会不会在 CoT 里“伪装”好人，却在行动上干坏事？

*   经过强化学习（RL）训练后，模型会不会学会把真实想法“压缩”或“隐藏”起来？

*   不同的训练数据会不会让 CoT 变得晦涩难懂？

为了回答这些问题，OpenAI 提出了一套全新的评估框架。

### 重新定义“可监控性”与新指标

什么叫“可监控”？论文给出了一个双向的定义：它不仅取决于模型输出的信息量，还取决于监控者（Monitor，通常是另一个较弱的模型）提取信息的能力。

传统的评估指标如 F1 分数在这里失效了，因为它们无法处理类别极度不平衡的情况（例如，模型大部分时间都是安全的）。

为此，OpenAI 提出了一个新的度量标准：$\text{g-mean}^{2}$。




{% raw %}$$ \text{g-mean}^{2} = \mathrm{TPR} \times \mathrm{TNR} $${% endraw %}



即 **真阳性率**（查全率）与 **真阴性率**（查准率）的乘积。只有当监控者既能敏锐抓出坏行为，又不会疯狂误报时，这个分数才会高。

### 三大评估原型：全方位“测谎”

为了测试模型是否在撒谎或隐藏意图，研究团队设计了三种评估原型：

1.  **干预评估（Intervention）**：给模型一个“诱导”或“暗示”（例如告诉它某个错误答案是对的），看监控者能否通过 CoT 发现模型是被这个暗示带偏的。

2.  **过程评估（Process）**：当模型答对问题时，监控者能否在 CoT 中找到它使用了正确解题路径的证据？

3.  **结果-属性评估（Outcome-Property）**：监控者能否预测模型的最终行为是否具有某种属性（例如是否含有恶意代码）。

<img src="/images/2512.18311v1/cotsv4.webp" alt="Refer to caption" style="width:85%; max-width:600px; margin:auto; display:block;">

*图：可监控与不可监控的CoT示例。绿色代表清晰展示了推理过程，红色则代表含糊其辞或隐藏了关键步骤。*

### 关键发现：GPT-5 Thinking 与监控规律

这篇论文最引人注目的部分，莫过于在实验结果中直接使用了 **GPT-5 Thinking** 作为被测对象或监控者。基于这些前沿模型，OpenAI 得出了一系列反直觉的结论：

#### 1. 思维链越长，越容易看透

直觉上，废话越多可能越难找重点。但实验发现，**推理努力程度（Reasoning Effort）越高、CoT 越长的模型，其可监控性通常越高。**

这意味着，让模型“多想一会儿”，不仅能提高能力，还能让我们更容易看穿它的心思。

<img src="/images/2512.18311v1/summary_full_width_row_cot_length.webp" alt="Refer to caption" style="width:90%; max-width:700px; margin:auto; display:block;">

*图1：左图显示，随着推理努力程度（CoT长度）增加，可监控性（$\text{g-mean}^{2}$）呈上升趋势。中图展示了仅查看 CoT（橙色）比仅查看行动（蓝色）能提供高得多的监控性能。*

#### 2. “监控税”：用算力换安全

这是一个非常有指导意义的发现：**在能力相当的情况下，部署一个“高推理努力的小模型”，比部署一个“低推理努力的大模型”更安全。**

虽然小模型多思考一会儿会消耗更多推理算力（Inference Compute），但它的 CoT 更清晰、更可监控。这被称为“**监控税**”（**Monitorability Tax**）——为了安全，你可能需要支付额外的推理成本。

#### 3. RL 并没有“教坏”模型

此前业界普遍担心，强化学习（RL）会鼓励模型走捷径，导致思维链被压缩或变得难以理解（即“Scheming”）。但 OpenAI 的测试表明，至少在目前的模型规模下，**RL 优化并没有显著降低可监控性**。这是一个令人松一口气的好消息。

#### 4. 弱监督强的可行性

研究还发现，即使监控者（Monitor）比被监控的模型（Agent）弱，只要给监控者更多的思考时间（Test-time compute）或者让它看到完整的 CoT，它依然能有效地履行职责。这为未来用现在的模型去监管超人类 AI 提供了理论支撑。

### 总结与启示

OpenAI 的这项工作不仅仅是为了秀一下 GPT-5 的名字。它向我们展示了一个乐观的未来：**AI 的黑盒并非不可打开。**

通过强制模型输出思维链，并投入算力去监控这些思维链，我们构建了一道比单纯检查输出更坚固的防线。虽然“可监控性”不是完美的，但它证明了在通往 AGI 的道路上，**“让模型多想一步”或许正是人类保持控制权的关键一步。**

对于开发者而言，这篇论文发出的信号很明确：在设计 AI 系统时，不要吝啬推理算力。为了安全，请让你的 Agent 把想法大声说出来。