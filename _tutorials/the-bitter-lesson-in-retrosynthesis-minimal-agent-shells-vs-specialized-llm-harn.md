---
layout: default
title: "逆合成的苦涩教训：极简外壳 Freehand 击败专用化学框架"
seo_title: "逆合成的苦涩教训：极简外壳 Freehand 击败专用化学框架"
description: "这项研究在百个全新类药分子与百个已知化合物上，用仅配基础工具的极简外壳 Freehand 正面对决 AOT、RetroGraft 及经典搜索，验证了“苦涩教训”在科学规划中的延续。"
arxiv_id: "2612.38860"
paper_published: "2026-12-23"
published_at: "2027-01-02T13:15:07.585220+08:00"
topics:
  - "AI Agent"
tags:
  - "AOT*"
  - "Forward reaction validation"
  - "Freehand"
  - "Freehand+MLP"
  - "LLM agents"
  - "Minimal agent shells"
related_tutorials:
  - "flex-continuous-agent-evolution-via-forward-learning-from-experience"
  - "the-bitter-lesson-of-tool-calling"
  - "ooo-spec-out-of-order-semantic-speculation-for-fast-tool-calling"
  - "a-bitter-lesson-for-data-filtering"
---

<p class="paper-original-title" lang="en">The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses</p>

在缺乏快速本地可行性裁判的逆合成规划中，为大模型套上复杂的领域脚手架曾是默认范式。这项研究在百个全新类药分子与百个已知化合物上，用仅配基础工具的极简外壳 Freehand 正面对决 AOT*、RetroGraft 及经典搜索，验证了“苦涩教训”在科学规划中的延续。

> ArXiv 原文：https://arxiv.org/abs/2612.38860v2

## 脚手架迷思

在有机合成领域，逆合成规划（Retrosynthesis Planning）是一项典型的倒推难题：给定一个目标分子的结构，规划器需要一步步拆解化学键，直到所有叶子节点都落入可购买的商业原料目录。将大语言模型引入这一任务时，行业内长期通行一个直觉判断——不受约束的模型很容易产生化学幻觉，譬如编造市面根本买不到的起始物料，或是拼凑出在烧瓶中无法发生的虚构反应。基于这一前提，近年来的化学规划 Agent 普遍在模型外层套上了厚重的领域脚手架（Domain Scaffolding）。其中最具代表性的两类架构，一类以与或树搜索（AND-OR Tree Search，AOT*）为代表，将大模型嵌入显式的外部搜索树中，由外围控制器逐一调度单步反应扩展；另一类则以 RetroGraft 为代表，先生成完整路线草案，再调用包含 27 万条 USPTO 反应模板、路线检索（RAG）与反应数据库的专用控制器，对不合规的片段实施局部修补。此外，演化种群、多模型路由与结构化图记忆等复杂编排也层出不穷，目的都是把大模型的生成空间死死锁在合法的化学规则之内。

不过，在软件工程与操作系统基准测试中，技术演进却走出了截然相反的轨迹。这正是人工智能领域著名的“苦涩教训（Bitter Lesson）”的写照：依赖人类手工编码的领域规则，短期内固然能兜底，但长期来看终会被能够随算力扩展的通用方法超越。代码领域的实践已经表明，一个仅向模型提供沙盒命令行循环的极简代理外壳（Minimal Agent Shell），在弱模型上往往跑不过重型专用框架，但只要底座模型的能力跨过门槛，极简外壳反而能反超精心打磨的复杂编排。

这一规律能否平移到化学逆合成领域，却一直是个悬而未决的问题，因为两个领域的本地反馈环境存在本质差异。软件工程沙盒天然具备<span class="hl hl-blue">快速且精确的本地裁判</span>（Local Oracle）：代码写完，跑一遍单元测试，毫秒之间就能拿到确凿的通过或报错信号，模型可以据此反复试错、自我修正。化学合成恰恰缺少这样的即时裁判。在本地计算环境中，程序同样可以在几毫秒内验证分子的 SMILES 语法是否合法，并比对原料是否在商业库存清单里；但一条多步反应序列在烧瓶中究竟能否顺利进行、分子上其他官能团会不会相互干扰引发副反应，却无法靠本地脚本一锤定音，最终只能依赖湿实验验证，或借助外部的可行性评估模型来把关。

正是这种“<span class="hl hl-red">本地只验语法与库存、难验反应成败</span>”的先天局限，构成了重型化学脚手架得以立足的核心假设。然而，当新一代推理模型的化学先验知识与规划能力大幅跃升后，这一假设是否依然牢固？如果撤掉外部搜索树与数十万条手工模板，只给模型留一个极简的通用代码沙盒，它究竟会因失去护栏而滑向幻觉，还是会在逆合成领域再次兑现“苦涩教训”？要回答这个问题，首先需要把这种极简外壳拆开看清它的真实构造。

## 解剖极简外壳

要验证重型化学脚手架究竟是必需品还是多余的束缚，最直接的做法是把外部控制逻辑全部剥离，只留给大模型最基础的执行环境。Freehand 原本是一个面向软件工程的极简代码代理外壳，核心不过是一个沙盒化的命令行循环。将其移植到逆合成任务时，形成了两种极为克制的配置：Freehand-Pure 与 Freehand+MLP。

在 Freehand-Pure 中，模型运行于完全断网的独立容器内，系统提示词原封不动地沿用代码代理的默认设定，不附带任何化学规划技巧或领域指令，仅通过一段简短的任务说明要求模型按优劣顺序输出最多 10 条合成路线。容器内只开放三样基础工具：Python 解释器、化学信息学工具库 RDKit，以及针对 255,436 种 URSA 商业原料（以规范异构 SMILES 存储）的只读库存查询。Freehand+MLP 则在此基础上仅增加了一个命令行单步预测器——源自 AiZynthFinder、基于美国专利商标局（USPTO）反应数据训练的多层感知机（Multilayer Perceptron, MLP）。模型随时可以把某个中间体丢给它以获取候选前体，但每一步如何拆解、哪条分支值得深入，<span class="hl hl-blue">路线决策权依然完全交由模型自主掌控</span>，外层不介入搜索，也不做模板修补。

既然本地缺乏即时校验反应可行性的裁判，评估协议就必须把好最后一道关。测试围绕两套互补的基准展开：主基准 URSA-expert-2026 收录了 100 个从未被合成过的类药新分子，不存在任何公开合成路线；另一套则包含 100 个已知化合物（79 个临床候选药物与 21 个农用化学品），且与主基准及原料目录均无交集。所有规划器在生成路线期间都处于严格的盲测状态，无法调用任何外部评估接口；待路线全部提交后，再由 URSA 1.3.1 与 ChemCensor 1.4.0 依托 USPTO-full 反应先例库，逐层执行三级打分，并辅以独立正向预测器（Forward Predictor）交叉核验。

<img src="/images/2612.38860v2/fig_01.webp" alt="专用化学框架（AOT*、RetroGraft）与极简代码外壳 Freehand 的架构对比，以及统一的后置可行性评估流程。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*专用化学框架（AOT*、RetroGraft）与极简代码外壳 Freehand 的架构对比，以及统一的后置可行性评估流程。*


| 评估层级 | 校验工具 / 模型 | 核心判定标准 | 对应关键指标 |
| :--- | :--- | :--- | :--- |
| **Solv-0（库存关）** | URSA 1.3.1 | 路线结构合法，且所有起始原料均在 255,436 种库存目录内 | Solv-0@1 |
| **Solv-1（先例关）** | ChemCensor 1.4.0 | 满足 Solv-0，且每一步的反应中心在 USPTO-full 中有文献先例 | Solv-1@1 |
| **Solv-2（兼容关）** | ChemCensor 1.4.0 | 满足 Solv-1，且分子上其余官能团与该步反应条件相互兼容 | Solv-2@1 / @10 |
| **正向验证（交叉关）** | RetroChimera-forward / ReactionT5v2-forward | 给定路线每步的反应物，预期产物均落入正向模型预测的前五位 | Fwd@5 |

在这套协议下，首条推荐路线的三级通过率（Solv-2@1）被定为主指标，用以衡量规划器“一眼挑中可行路线”的能力，前十条路线的覆盖率（Solv-2@10）则反映其整体探索上限。与此同时，引入分别基于 Pistachio 与 Open Reaction Database 训练的两套独立正向预测器，相当于在 ChemCensor 之外再请两位背景不同的“审稿人”把关，确保最终胜出的路线质量经得起不同评价体系的检验。

## 苦涩教训的兑现

极简外壳能否反超专用框架，取决于基座模型是否跨过能力分水岭。在较弱的 GPT-6-Luna 上，所有方案在 100 个全新类药靶点（URSA-expert-2026）上的 Solv-2@1 均只有 0% 至 4%，专用框架仍凭外部规则维持着 73% 至 96% 的原料合规率（Solv-0@1），远高于裸外壳的 21% 至 26%。不过，一旦切换至 GPT-6.1 Sol、GPT-6.3 Astra 与 Gemini 4 Neon，极简外壳借助本地库存查询即可达成 100% 原料合规，格局随之反转。

### 击穿专用框架

在中等推理强度下的全新靶点测试中，Freehand 两个变体的 Solv-2@1 领先树搜索框架 AOT* 16 至 29 个百分点（其中 Sol 上 Freehand+MLP 达 33% 对比 AOT* 的 4%，Astra 为 24% 对比 7%），<span class="hl hl-green">估算 API 成本却仅为后者的四分之一左右</span>。面对模板修补框架 RetroGraft，Freehand+MLP 在全新靶点上同样不落下风（Sol 33% 对比 20%，Neon 31% 对比 22%，Astra 24% 对比 23%）；换到 100 个已知化合物上，领先优势进一步拉大至 16 至 18 个百分点（Sol 39% 对比 23%，Astra 38% 对比 20%）。

<img src="/images/2612.38860v2/fig_02.webp" alt="在 URSA-expert-2026（N=100）上，极简外壳随基座模型增强呈现显著扩展效应，在 Sol 与 Astra 上凭 Solv-2@1 反超专用框架。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*在 URSA-expert-2026（N=100）上，极简外壳随基座模型增强呈现显著扩展效应，在 Sol 与 Astra 上凭 Solv-2@1 反超专用框架。*

原生 RetroGraft 寻得单条路线便会停机，单靶点花费低于极简外壳。即便将其放宽至最多十轮重启以追平 Freehand+MLP 的总预算，RetroGraft 的 Solv-2@10 升至 33% 至 37% 后，Freehand-Pure 与 Freehand+MLP 仍分别多覆盖 2 至 7 个及 7 至 11 个全新靶点。

### 逼近经典搜索

更严苛的参照物是零 API 成本的本地经典规划器。在单张 RTX 4090 上运行三个随机种子取均值，RetroChimera-Retro* 在全新靶点上达到 26.0% 的 Solv-2@1 与 44.7% 的 Solv-2@10（在 100 个已知化合物上则为 30.7% 与 44.7%）。


| 规划器（URSA-expert-2026） | 模型 / 硬件 | Solv-2@1 | Solv-2@10 | 预算与测试条件 |
| :--- | :--- | :---: | :---: | :--- |
| AOT* | Sol / Astra | 4% / 7% | — | 中等强度，API 成本约 Freehand 的 4 倍 |
| RetroGraft（原生 / 重启） | Sol / Astra / Neon | 20% / 23% / 22% | 34% / 33% / 37% | 最多重启 10 轮至总预算持平 |
| Freehand+MLP（中 → 高） | Astra | 24% → 32% | 44% → 54% | 推理强度由中档调至高档 |
| RetroChimera-Retro* | 单卡 RTX 4090 | 26.0% | 44.7% | 零 API 成本，3 种子均值 |

中等推理强度下，强模型配合 Freehand+MLP 的代表表现（Sol 的 33% @1、Astra 的 44% @10 与 Neon 的 48% @10）已与这一经典搜索上限持平；而将 Astra Freehand+MLP 的推理强度调至高档后，其 Solv-2@1 与 Solv-2@10 进一步跃升至 32% 和 54%。<mark class="hl hl-mark">通用外壳直接承接了推理算力的扩展红利</mark>，苦涩教训由此在逆合成领域兑现。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">能力分水岭与框架反转</strong></div>
  <p class="article-callout__body">领域脚手架的价值高度依赖基座模型水平：弱模型时代它能用外部规则守住原料合规底线；但当模型跨过能力门槛，刚性编排反而限制探索，极简外壳可直接承接推理算力扩展红利。</p>
</aside>

## 专用框架为何失灵

极简外壳在强模型上反超专用框架，根源藏在规划过程的中间草稿里。将所有中间提案回放并重新打分，同时用 RDKit 对首条结构有效路线做审计，可以看到 AOT* 与 RetroGraft 恰恰掉进了两个相反的陷阱：<mark class="hl hl-mark">前者管得太死，频繁误杀合格路线；后者放得太松，靠局部打补丁把路线越修越偏</mark>。

### 树搜索的误杀

AOT* 的核心逻辑是逐反应匹配 USPTO 模板；一旦模型提出的反应找不到精确模板，框架就会调用相似模板强行改写。在有机合成中，单步改写极易破坏下游中间体的衔接。

在 100 个全新靶点（URSA-expert-2026）的回放统计中，这套机制的副作用随模型能力增强而放大。在 Luna、Sol 和 Astra 上，AOT* 将不合格初稿挽救（rescue）为合格路线的次数均只有 2 次；但将本可通过 ChemCensor 的路线丢弃（discard）并替换为失败路线的次数，却从 Luna 的 0 次一路升至 Sol 的 5 次、Astra 的 10 次。强模型原本能构思出合理的断键方案，却因超出模板库覆盖范围而被搜索树否决。与此同时，反复的模板匹配与回溯严重拖慢了规划速度，三个模型分别有 27、19 和 13 个靶点触及 20 分钟硬超时。

### 局部修补的代价

RetroGraft 的失灵走向了另一端。在弱模型上，模板嫁接确实兜住了底（Luna 的 4 次成功全靠修补，Sol、Astra、Neon 上修补分别贡献了 8/20、6/23 和 3/22 次成功），且仅在 Astra 上误杀过 2 条合格路线。不过，面对不可购买的叶节点时，RetroGraft 习惯于在末端局部嫁接额外子树，跳过全局断键重设计。

在 Sol、Astra 和 Neon 的首条结构有效路线上，这种局部修补使 RetroGraft 的平均长度达到 7.3 至 7.7 步，比两种 Freehand 变体（5.4 至 6.1 步）多出 1.6 至 2.0 步；步数拉长既放大了实验室累积收率损耗，也增加了单步违规的风险。嫁接模板时偶尔丢失手性标记（chiral tags），还拉低了共享四面体手性中心（tetrahedral stereocenters）的保留率：在 Sol 与 Astra 上，两种 Freehand 维持在 98.9% 至 100.0%，RetroGraft 则滑落至 96.6% 与 94.9%（Neon 上三者均在 99.5% 以上）。

更具隐患的是 RetroGraft 的内置校验器。将其单独运行在 Sol、Astra 和 Neon 上两种 Freehand 提交的 566 条首条路线上时，它放行了全部 165 条通过 ChemCensor 的路线，却也放行了 401 条未通过路线中的 355 条（89%）。校验门槛过于宽松，导致有缺陷的草稿早早过关并终止了后续修补。


| 规划方案 | 干预机制 | 中间草稿审计（Astra） | 结构审计与校验隐患 | 正向恢复率 Fwd@5（Astra） |
| :--- | :--- | :--- | :--- | :--- |
| AOT* | 逐反应模板匹配与改写 | 挽救 2 例，误杀 10 例，13 例超时 | 改写易破坏下游步骤衔接 | 21%（RetroChimera） |
| RetroGraft | 末端局部嫁接与内置校验 | 修补 6/23 例，误杀 2 例 | 均长 7.3–7.7 步；手性保留 94.9%–96.6%；校验器误放行 89% | 53%（RetroChimera） |
| Freehand+MLP | 无外部框架，全局自主断键 | 无模板改写与外部误杀 | 均长 5.4–6.1 步（含 Pure）；Sol/Astra 手性保留 98.9%–100.0% | 74%（RetroChimera）/ 43%（ReactionT5v2） |

为了排除单一打分器的偏好，中等推理强度下的 100 条首条路线还接受了两个独立正向反应预测器的检验（指标为每步预期产物均进入 Top-5 预测的比例 Fwd@5）。在基于 Pistachio 训练的 RetroChimera-forward（Hard190 真实文献路线基准为 52.6%）上，Astra Freehand+MLP 达到 74%，领先 RetroGraft（53%）与 AOT*（21%）。由于该预测器与经典规划器 RetroChimera-Retro*（同为 74%）共享训练集，进一步采用基于开放反应数据库（Open Reaction Database）的中立预测器 ReactionT5v2-forward（Hard190 基准为 28.9%）交叉复核后，Astra Freehand+MLP 仍以 43% 领先两类专用框架及 RetroChimera-Retro*（29%），<span class="hl hl-green">证实极简外壳的路线质量优势并不依赖 ChemCensor</span>。

<img src="/images/2612.38860v2/fig_04.webp" alt="URSA-expert-2026 中间搜索回放与独立正向验证：呈现 AOT* 与 RetroGraft 中间提案的后置打分差异及独立正向预测表现。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*URSA-expert-2026 中间搜索回放与独立正向验证：呈现 AOT* 与 RetroGraft 中间提案的后置打分差异及独立正向预测表现。*

## 极简外壳的边界

撤掉刚性的搜索树与模板控制器后，强模型确实甩开了专用框架的束缚。不过，极简外壳并未凭空补齐化学规划缺失的本地验证闭环，原本被重型脚手架掩盖的底层短板随之暴露出来。

### 无裁判的三大瓶颈

按 ChemCensor 的三级标准拆解 URSA-expert-2026 上的首条路线结果，极简外壳的失效高度集中在三个环节。

首先是官能团不兼容（functional-group incompatibility）。在所有通过原料库存校验却最终失败的 Freehand 首条路线中，有 56% 至 67% 的路线其实每一步都能在文献里找到对应的反应中心先例，最后却折戟于 Solv-2 检查——分子上其他位置的活性基团会干扰目标反应，甚至引发副反应。模型能用 RDKit 确认分子式合法、用本地库存确认原料可买，却<span class="hl hl-red">很难单靠参数记忆穷尽复杂分子中的化学选择性冲突</span>。

其次是缺乏本地反应裁判引发的排序落差。在断网沙盒里，只要一条路线能顺利回溯到市售原料，在模型眼中便与其他候选路线无异，这使“找到合格路线”与“把合格路线排在首位”彻底脱节。中等推理强度下，Astra Freehand+MLP 在前十条路线中覆盖了 44% 的新靶点，但仅在其中 54.5%（24/44）的靶点上将合格路线排在第一位，明显低于 Sol Freehand+MLP 的 80.5%（33/41）。当然，Astra 平均每个靶点提交了 6.2 条候选路线，而 Sol 只有 2.4 条，候选池扩大与模型自身排序偏好的影响交织在一起；即便将 Astra 调至高推理强度，其前十覆盖率升至 54%，首条命中率也只有 32%，仍有 22 个靶点纯粹输在排序上。

最后是缺少外部停止规则带来的高 Token 方差。把探索节奏完全交给模型后，输出偏冗长的模型容易在反复试错中耗尽预算。在 Neon Freehand+MLP 的测试中，有 52 个靶点触及了 2.50 美元的费用上限，其中 30 个靶点直到预算归零仍未写出任何路线文件，直接记为失败；反观预算内正常结束的 48 个靶点，首条路线通过率高达 54.2%（26/48）。

### 算力成本的权衡

在真实研发管线中，规划器的选型绕不开成本与覆盖率的平衡。将本地经典搜索、专用框架与不同推理强度的极简外壳放在同一张表里对照，各自的适用边界一目了然（均基于 URSA-expert-2026 测试集，API 成本不含本地 CPU/GPU 算力开销）：


| 规划方案 | 新靶点表现（Solv-2） | 估算单靶点 API 成本 | 典型工程定位 |
| --- | --- | --- | --- |
| RetroChimera-Retro*（本地） | 26.0% @1 / 44.7% @10 | 0 美元（需 RTX 4090 等本地算力） | 大批量初筛、零 API 预算场景 |
| 原生 RetroGraft（强模型） | 20%–23% @1（单路线） | 低于 Freehand，单次花费最低 | 快速生成单条基线路线 |
| Astra Freehand+MLP（低强度） | 38% @10 | 0.153 美元 | 预算受限下的新分子探索 |
| Astra Freehand+MLP（高强度） | 32% @1 / 54% @10 | 0.805 美元 | 高价值难合成分子深度攻坚 |

这条成本收益曲线传递出务实的工程信号：将 Astra Freehand+MLP 从低强度拉升至高强度，Solv-2@10 覆盖率能从 38% 跃升至 54%，但单靶点 API 花费也随之上涨了五倍多。在工程落地时，与其把所有分子一概交给高价大模型，不如采用分层策略——先用零 API 成本的本地经典搜索完成常规批量初筛，再把经典搜索搞不定的高价值新分子交给极简外壳做深度探索，同时在外壳外围<span class="hl hl-green">补上轻量的超时保底落盘机制与独立的路线重排模块</span>。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">分层路由与外围兜底建议</strong></div>
  <p class="article-callout__body">工程落地不必全量调用高价大模型：先用零 API 成本的本地经典搜索完成批量初筛，仅将难解高价值分子交由极简外壳深挖，并外挂超时保底落盘与独立重排模块以消除排序与预算损耗。</p>
</aside>

退一步看，上述所有打分都建立在计算可行性评估之上，尚未经过湿实验（wet-lab）的烧瓶检验。极简外壳已经证明，只要底层模型足够强，删繁就简反而能跑赢精雕细琢的领域脚手架；而如何把计算空间里多找出来的这批高潜路线，低成本地筛选并转化为实验室里真正跑得通的合成工艺，将是下一阶段需要正面回答的问题。
