---
layout: default
title: "Web World Models"
description: "Web World Model：用普通代码构建“物理法则”，让LLM只负责“想象”。如果说传统的Web应用像是在逛博物馆（只能看固定的展品），而完全生成的AI世界像是在做梦（光怪陆离但容易失控），那么今天介绍的这项研究，就是试图在“现实”与“梦境”之间搭建一座桥梁。"
topics:
  - "基础模型"
related_tutorials:
  - "webweaver-structuring-web-scale-evidence-with-dynamic-outlines-for-open-ended-de"
  - "digital-twin-ai-opportunities-and-challenges-from-large-language-models-to-world"
  - "swe-bench-can-language-models-resolve-real-world-github-issues"
  - "toolllm-facilitating-large-language-models-to-master-16000-real-world-apis"
---

## Web World Model：用普通代码构建“物理法则”，让LLM只负责“想象”

<img src="/images/2512.23676v1/A__title.webp" alt="Web World Model：用普通代码构建“物理法则”，让LLM只负责“想象” 图示" style="width:90%; max-width:700px; margin:auto; display:block;">

**如果说传统的Web应用像是在逛博物馆（只能看固定的展品），而完全生成的AI世界像是在做梦（光怪陆离但容易失控），那么今天介绍的这项研究，就是试图在“现实”与“梦境”之间搭建一座桥梁。**

> ArXiv URL：https://arxiv.org/abs/2512.23676v1

我们是否需要一个既有无限可能，又像现实世界一样逻辑严密的数字宇宙？普林斯顿大学等机构的研究者们给出了肯定的答案，并提出了一种全新的架构——**Web World Model (WWM)**。

这项研究不仅仅是一个新概念，它更像是一套“数字造物主”的实用指南。它告诉我们：**不要把所有任务都扔给大模型，让代码回归逻辑，让模型回归想象。**

### 什么是 Web World Model？

在当前的AI应用开发中，我们往往面临两难选择：

*   **传统Web框架**：稳定、可控，但内容是死的，受限于数据库里存了什么。

*   **全生成式世界模型**：虽然能生成无限的内容，但很难控制。你可能前一秒还在和NPC交易，后一秒这个NPC就忘记了你是谁，甚至连物理定律都变了。

**Web World Model (WWM)** 提出了一种聪明的“中间路线”。它的核心思想非常简单但深刻：**将世界的“物理法则”与“想象力”解耦。**

*   **物理层 ($S^{\phi}$)**：由普通的Web代码（如TypeScript）编写。它负责处理那些必须严谨的逻辑，比如库存管理、坐标移动、金币扣除。这部分是确定性的，不会出错。

*   **想象层 ($S^{\psi}$)**：由大语言模型（LLM）驱动。它负责生成那些需要创造力的内容，比如星球的描述、NPC的对话、任务的剧情。

这种架构就像是把游戏引擎（处理碰撞、数据）和美术编剧（负责画面、故事）分开了，只不过这里的“美术编剧”是一个实时工作的AI。

### 四大核心设计原则

研究团队通过构建多个Demo，总结出了构建WWM的四大心法，这对当前的AI Agent开发者极具参考价值：

#### 1. 关注点分离（Separation of Concerns）

不要让LLM去算加减法或维护状态！公式很简单：




{% raw %}$$ S^{\phi}_{t+1}=f_{\texttt{code}}(S^{\phi}_{t},a_{t}) $${% endraw %}






{% raw %}$$ S^{\psi}_{t+1}\sim\pi_{\theta}(\cdot\mid S^{\phi}_{t+1}) $${% endraw %}



代码负责状态转移（比如你向北走了一步，坐标变了），模型负责渲染新状态下的感官体验（比如你看到了什么风景）。

#### 2. 类型化接口（Typed Interfaces）

这是让不可控的LLM变得可控的关键。WWM不使用黑盒般的向量嵌入，而是强制LLM输出符合特定**JSON Schema**的数据。

例如，定义一个星球必须包含 $${biome: string; hazard: string;}$$。LLM必须在这个框架内填空。这不仅避免了幻觉（比如模型编造了一个不存在的字段），还让生成的数据可以直接被代码调用。

#### 3. 确定性生成实现无限世界（Infinite Worlds via Deterministic Hashing）

如何不存数据库却拥有无限的地图？答案是**哈希（Hash）**。

当用户到达坐标 $x$ 时，系统不查库，而是计算 $h(x)$ 作为种子（Seed）。只要种子不变，LLM生成的星球描述就永远一样。这意味着你可以离开一个星球，三天后再回来，它依然是原来的样子——实现了**零存储成本的物体恒常性**。

#### 4. 优雅降级（Graceful Degradation）

LLM很慢，也很贵。WWM设计了一个“保真度滑块”。

*   **高保真**：LLM实时生成定制内容。

*   **中保真**：读取缓存。

*   **低保真**：如果API挂了，系统自动回退到代码内置的预设模板。

因为核心逻辑（物理层）在代码里，所以即使AI挂了，应用依然能跑，只是少了一些花哨的描述。

### 令人惊叹的实战案例

为了证明这套理论行得通，作者们开发了一系列脑洞大开的应用：

**1. 无限旅行图鉴 (Infinite Travel Atlas)**

这是一个基于真实地理的“地球”。当你点击地图上的任意坐标（比如内罗毕附近），系统会根据经纬度生成种子，LLM随即生成一份详细的旅行指南。无论你点哪里，都能生成逻辑自洽的内容，而且不需要庞大的后端数据库。

<img src="/images/2512.23676v1/x2.webp" alt="Infinite Travel Atlas" style="width:90%; max-width:700px; margin:auto; display:block;">

**2. 银河探索 (Galaxy Travel Atlas)**

如果说地球是基于现实，这个Demo则是纯虚构的。代码定义了星系的结构，而LLM负责填充每个星球的文明、任务和传说。

**3. AI炼金术 (AI Alchemy)**

这是一个类似“沙盒”的游戏。传统的游戏里，水+火=蒸汽是写死的。但在这里，你可以创造任何新元素，LLM会实时判断新元素与其他元素的反应规则，并将其转化为代码逻辑执行。

<img src="/images/2512.23676v1/Alchemy.webp" alt="AI Alchemy" style="width:85%; max-width:600px; margin:auto; display:block;">

**4. 杀戮尖塔风格卡牌 (AI Spire)**

在这款游戏中，当你赢得战斗，你可以许愿：“我想要一张能造成大量燃烧伤害并冻结敌人的卡”。LLM会解析你的自然语言，生成一张符合游戏数值平衡的卡牌数据，代码层随即将其加入你的牌组。

### 总结与启示

Web World Model 给我们最大的启示在于：**Web本身就是一个极佳的世界模型基底。**

我们不需要抛弃现有的Web技术栈去追求纯粹的端到端大模型。相反，利用TypeScript的类型系统、HTTP的流式传输、Serverless的无缝扩展，再配合LLM的想象力，我们就能以极低的成本，构建出既可控又无限的开放世界。

这或许就是下一代互联网应用——或者说“元宇宙”——最务实的构建方式。