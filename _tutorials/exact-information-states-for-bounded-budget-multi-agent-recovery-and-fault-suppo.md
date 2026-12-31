---
layout: default
title: "Quot_F 投影反链：界定多智能体异步撤销归因的极小信息状态"
seo_title: "Quot_F 投影反链：界定多智能体异步撤销归因的极小信息状态"
description: "Quot_F：本文拆解论文提出的联盟分层投影反链 QuotF、轻量标量商空间及其无限视野复杂度边界。多智能体系统向多个 Agent 并行授予库存、资金限额等独占资源权限时，异步撤销（asynchronous revocation）往往无法在全网瞬间生效。"
arxiv_id: "2612.40230"
paper_published: "2026-12-24"
published_at: "2026-12-31T13:15:08.054736+08:00"
topics:
  - "AI Agent"
tags:
  - "Asynchronous revocation"
  - "Bounded-budget multi-agent recovery"
  - "EXPTIME and 2EXPTIME complexity"
  - "Exact information states"
  - "Fault-support attribution"
  - "Pareto antichains"
related_tutorials:
  - "infoflow-a-framework-for-multi-layer-transformer-analysis"
  - "an-information-theoretic-perspective-on-agentic-system-design"
  - "orchbench-evaluating-multi-agent-orchestration-plans-in-isolation-via-determinis"
  - "budget-aware-tool-use-enables-effective-agent-scaling"
---

<p class="paper-original-title" lang="en">Exact Information States for Bounded-Budget Multi-Agent Recovery and Fault-Support Attribution</p>

多智能体共享独占资源在异步撤销后仍可能执行有限次陈旧操作，如何在最坏情况恢复与事后故障支持度归因之间避免信念状态组合爆炸，成为核心难题。本文拆解论文提出的联盟分层投影反链 Quot_F、轻量标量商空间及其无限视野复杂度边界。

> ArXiv 原文：https://arxiv.org/abs/2612.40230v1

## 帕累托压缩的盲区

多智能体系统向多个 Agent 并行授予库存、资金限额等独占资源权限时，异步撤销（asynchronous revocation）往往无法在全网瞬间生效。受限于副本延迟与在途循环，第 $$i$$ 个 Agent 在撤销后仍可能执行至多 $$K_i \in \mathbb{N}_0$$ 次陈旧操作。为了在最坏调度下完成有限视野恢复（finite-horizon recovery）并支持事后故障归因，集中式协调器需要追踪信念状态（belief state）$$B \subseteq S \times U_K$$，其中 $$S$$ 为隐藏状态集，$$U_K = \prod_{j=1}^m \{0, \dots, K_j\}$$ 为累计故障计数空间。直接维护完整信念集的空间规模高达 $$\vert{}S\vert{}\prod_{j=1}^m (K_j+1)$$，随着 Agent 数量与预算增长，状态爆炸难以避免。

### 日志分离失真

在压缩信念状态之前，观测日志的关联粒度已经框定了恢复能力的上限。工程中，公开观测常由授权回执 $$r$$ 与对手方效应读数 $$e$$ 两部分组成。一旦系统将两类日志分离记录、丢弃单次请求的对齐关系，每条转移切片上的合法观测集就会退化为边缘投影的笛卡尔积，形成最紧的矩形包络（rectangular envelope）：



{% raw %}$$
J^+(s, a) = \bigcup_{(t, c)} \{t\} \times \bigl(\pi_r(J(s, a)\vert{}_{t, c}) \times \pi_e(J(s, a)\vert{}_{t, c})\bigr) \times \{c\}
$${% endraw %}



其中 $$J(s, a)\vert{}_{t, c}$$ 表示给定状态 $$s$$、动作 $$a$$、后继状态 $$t$$ 与代价向量 $$c$$ 时的原始联合观测对，$$\pi_r$$ 与 $$\pi_e$$ 分别为回执与效应的投影。在满足活性假设（progress assumption，即每个状态动作对至少存在一条零代价转移以杜绝混合死锁）的条件下，矩形包络中的必胜策略必然在原始契约中成立，即 $$W_h^{J^+}(B) \implies W_h^J(B)$$。不过，丢失关联信息可能直接摧毁可解性：即便在 $$m=2$$、预算 $$K=(0,0)$$ 的极简场景下，原始联合日志仅需 $$h=2$$ 步即可恢复，分离后的 $$J^+$$ 却会令探测动作在不同状态上输出相同观测，导致协调器在任意有限视野 $$h \ge 0$$ 内彻底丧失必胜策略。

### 支配向量截断

即便日志完整对齐，仍需压缩每个状态下的故障向量集合 $$B_s$$。按分量偏序 $$\preceq$$ 仅保留下帕累托反链（lower Pareto antichain）$$M_\emptyset(B_s) = \mathrm{Min}_\preceq(B_s)$$，即构成 Level-0 压缩。在活性假设下，$$M_\emptyset$$ <span class="hl hl-blue">与信念更新算子精确交换</span>，足以无损判定有限视野恢复 $$W_h$$、必然故障 $$\mathrm{Def}_i$$ 与零故障可能 $$Z$$。在 $$m \ge 2$$ 时，相比其他常见简化方案，Level-0 在恢复任务上具备明确优势：


| 状态压缩策略 | 恢复判定 $$W_h$$ 性质 | 故障归因（$$Q_I / E_I / \mathrm{Uniq}_i$$） | 失效原因 |
| :--- | :--- | :--- | :--- |
| 完整信念集 Full | 精确 | 精确 | 空间按 $$\vert{}S\vert{}\prod(K_j+1)$$ 膨胀 |
| Level-0 反链 $$M_\emptyset$$ | 精确 | 失效 | 截断被支配的非零故障向量 |
| 纯子集约简（单代表） | 不健全（误报必胜） | 失效 | 丢弃高危分支，缩小后验集合 |
| 标量预算池化 $$\sum K_i$$ | 不完备（漏报必胜） | 失效 | 放大剩余预算，放行非法冲突转移 |

问题在于，当查询扩展至可能故障 $$Q_I$$、精确支持 $$E_I$$ 或唯一归因 $$\mathrm{Uniq}_i$$ 时，Level-0 的盲区便会暴露：丢弃被支配向量后，协调器无法区分“未发生故障”与“高故障向量被更小向量遮蔽”。直觉上，同时保留下前沿与分量上界 $$(\mathrm{Min}_\preceq(B_s), \max(B_s))$$ 似乎能弥补这一缺口，但<span class="hl hl-red">该启发式在单步预算截断后即告失效</span>。譬如在 $$m=2$$、$$K=(1,1)$$ 时，信念 $$B_1 = \{(s,(0,0)), (s,(1,0)), (s,(0,1))\}$$ 与 $$B_2 = \{(s,(0,0)), (s,(1,1))\}$$ 拥有完全相同的下前沿 $$\{(0,0)\}$$ 与分量最大值 $$(1,1)$$。经历一条代价为 $$(0,1)$$ 的转移后，预算上限截断了 $$(1,1)+(0,1)$$，两者后验分别变为 $$\{(t,(0,1)), (t,(1,1))\}$$ 与 $$\{(t,(0,1))\}$$。仅一步之隔，可能故障 $$Q_{\{1\}}$$ 便在两者上出现真假分歧，唯一归因 $$\mathrm{Uniq}_2$$ 也随之由假翻真。要在预算截断下同时支撑恢复与归因，必须构造比极值摘要更精细的商空间。

## 联盟投影反链

既然全局下帕累托前沿会丢失被支配的非零故障向量，要在全量信念与单层反链之间兼顾恢复与归因，就需要按查询需求分层保留状态。针对任意向下封闭（downward-closed）的联盟族 $$F \subseteq 2^{[m]}$$（满足 $$\emptyset \in F$$ 且 $$J \subseteq I \in F \implies J \in F$$），联盟投影反链商（coalition-stratified projected antichain quotient）$$\operatorname{Quot}_F$$ 的做法是：对每个目标联盟 $$I \in F$$，先滤出满足 $$u_i \ge 1$$（$$i \in I$$）的向量子集 $$B_{s,I}$$，再<span class="hl hl-blue">向非联盟坐标投影并取下帕累托前沿</span>，从而压平联盟内部的冗余计数：



{% raw %}$$
M_I(B_s) = \operatorname{Min}_{\preceq_{-I}}\!\left(\{u_{-I} : u \in B_{s,I}\}\right) \subseteq \prod_{j \notin I}\{0, \dots, K_j\}
$${% endraw %}



其中 $$u_{-I}$$ 为剔除 $$I$$ 中坐标后的剩余子向量，$$\preceq_{-I}$$ 为对应分量偏序。将每个活跃状态 $$s \in \pi_S(B)$$ 与前沿族 $$\{M_I(B_s)\}_{I \in F}$$ 组合，即得商表示 $$\operatorname{Quot}_F(B)$$；特别地，取 $$F_k = \{I \subseteq [m] : \lvert I \rvert \le k\}$$ 称为 Level-$$k$$ 商空间。

<img src="/images/2612.40230v1/fig_01.webp" alt="有界预算下精确信息状态的整体理论框架，刻画多智能体异步撤销场景中基于联盟投影反链的极小商表示与归因层级结构。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*有界预算下精确信息状态的整体理论框架，刻画多智能体异步撤销场景中基于联盟投影反链的极小商表示与归因层级结构。*

### 零正代价拆分

在多维预算约束下，可行性条件 $$u + c \preceq K$$ 本身向下封闭，经典帕累托代数足以支撑 Level 0 的闭环推演；不过，联盟查询要求 $$u_i \ge 1$$（$$i \in I$$），这一正性过滤破坏了向下封闭性，后续正代价转移会选择性截断被支配向量，导致无法仅靠 $$M_I(B_s)$$ 独立推演。

为破解这一障碍，精确交换算子 $$\operatorname{Post}^F_{a,o}$$ 在处理每条转移 $$(t, o, c) \in J(s, a)$$ 与目标联盟 $$I \in F$$ 时，按转移代价将 $$I$$ 拆分为零代价子集 $$I_0 = \{i \in I : c_i = 0\}$$ 与正代价子集 $$I_1 = \{i \in I : c_i \ge 1\}$$。因 $$F$$ 向下封闭，$$I_0 \in F$$ 必然成立，可直接复用旧前沿 $$M_{I_0}(B_s)$$：$$I_0$$ 上代价为零，要求旧向量已满足 $$u_i \ge 1$$；$$I_1$$ 上代价为正，新向量天然满足 $$(u+c)_i \ge 1$$。算子遍历每个 $$p \in M_{I_0}(B_s)$$，先在所有 $$j \notin I_0$$ 上检验 $$p_j + c_j \le K_j$$（必须在投影剔除 $$I_1$$ 之前完成，以防遗漏 $$I_1$$ 的预算溢出），再投影到 $$I$$ 之外得到 $$(p_j + c_j)_{j \notin I}$$，汇总后取下帕累托前沿即得 $$M_I(B'_t)$$。这一交换等式 $$\operatorname{Quot}_F(\operatorname{Post}_{a,o}(B)) = \operatorname{Post}^F_{a,o}(\operatorname{Quot}_F(B))$$ 甚至无需活性假设即无条件成立，并在任意交互序列后精确保持 $$W_h$$、$$\operatorname{Def}_i$$、$$Z$$，以及所有 $$I \in F$$ 的 $$Q_I$$（等价于存在状态使 $$M_I(B_s) \ne \emptyset$$）与 $$E_I$$（等价于存在状态使 $$0_{-I} \in M_I(B_s)$$）。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">零正代价拆分是闭环关键</strong></div>
  <p class="article-callout__body">正性过滤破坏了经典帕累托代数的向下封闭性，单靠当前联盟前沿无法闭合推演；借助联盟族的向下封闭性，按零代价子集回溯旧前沿并前置预算校验，才打通了精确交换律。</p>
</aside>

### 一步极小层级

在满足活性假设的全部契约族 $$\mathcal{K}_{\text{prog}}$$（$$\lvert O \rvert \ge 2$$ 且 $$c \in U_K$$）下，$$\operatorname{Quot}_F$$ 不含任何冗余信息：对支集位于非终结状态 $$S \setminus (G \cup F)$$ 的两信念 $$B_1, B_2$$，二者在所有契约与未来序列上对 $$\{Q_I\}_{I \in F}$$（含 $$Q_\emptyset$$）取值恒等，当且仅当 $$\operatorname{Quot}_F(B_1) = \operatorname{Quot}_F(B_2)$$，从而确立了<mark class="hl hl-mark">跨契约通用的一步 Myhill–Nerode 极小性</mark>。只要两者在某 $$(s^*, I^*)$$ 的前沿上存在未被支配的差异向量 $$p$$，构造单动作契约并令 $$c_i = 0$$（$$i \in I^*$$）、$$c_j = K_j - p_j$$（$$j \notin I^*$$），一步即可分离；若代价受限于 $$\{0,1\}^m$$ 且允许多动作，将 $$c$$ 拆为逐次累加的单位步，至多只需 $$\max(1, \max_j K_j)$$ 步即可分离。限定非终结起始信念同样关键——一旦落入 $$G \cup F$$，计数冻结为零代价自环，譬如 $$K_1 = 2$$ 时 $$\{(g, 1)\}$$ 与 $$\{(g, 2)\}$$ 虽 $$M_\emptyset$$ 不同，但在未来所有查询上永远不可区分。

随着 $$k$$ 递增，Level-$$k$$ 商空间的真实层数由有效预算维度 $$r = \lvert \{i \in [m] : K_i \ge 1\} \rvert$$ 决定。在非空状态域上（非终结情形需 $$S \setminus (G \cup F) \ne \emptyset$$），对任意 $$0 \le k < r$$，均可借助 $$k+1$$ 个活跃坐标构造出在 $$F_k$$ 下等价、在 $$F_{k+1}$$ 下分离的信念对，故 $$\operatorname{Quot}_{F_k}$$ 严格粗于 $$\operatorname{Quot}_{F_{k+1}}$$；而当 $$k \ge r$$ 时，规模超过 $$r$$ 的联盟必含非活跃坐标（$$K_i = 0$$），对应前沿恒空，所有更高层级尽数重合，构成严格的 $$r+1$$ 层谱系。

## 单点归因的标量商

在联盟投影层级中，Level 1（$$\mathrm{Quot}_{\mathcal{F}_1}$$）对有限视野恢复 $$W_h$$ 加上边际可能故障 $$\{Q_{\{i\}}\}$$ 具有一步通用极小性；由于单智能体精确支持 $$E_{\{i\}}$$ 与唯一归因 $$\mathrm{Uniq}_i$$ 都能从 Level 1 导出，它自然足以支撑这两类单点归因。不过，一旦业务只需 $$W_h$$ 搭配 $$\{E_{\{i\}}\}$$ 或 $$\{\mathrm{Uniq}_i\}$$，继续为每个状态维护 $$(m-1)$$ 维的投影反链便存在明显冗余。譬如，对任意非零预算 $$K$$，单状态信念 $$B_1 = \{(s, \mathbf{0})\}$$ 与 $$B_2 = \{(s, \mathbf{0}), (s, K)\}$$ 共享相同的 Level 0 前沿 $$M_\emptyset = \{\mathbf{0}\}$$（因此 $$W_h$$ 完全一致），却在 Level 1 上因 $$M_{\{i\}}$$ 分别为 $$\emptyset$$ 与 $$\{K_{-\{i\}}\}$$ 而被强行切分。但只要考察后续任意累积代价为 $$C$$ 的路径就会发现：若 $$C \neq \mathbf{0}$$，向量 $$K$$ 会因超出预算立刻被淘汰，两信念合二为一；若 $$C = \mathbf{0}$$，$$\mathbf{0}$$ 在两者中同时存活，直接排除了 $$\mathrm{Uniq}_i$$，且只要有效预算维度 $$r = \lvert \{i : K_i \ge 1\} \rvert \ge 2$$，$$K$$ 的支持度便至少包含两名智能体，同样无法触发 $$E_{\{i\}}$$。可见，在非终结起始信念上，Level 1 对 $$W_h + \{\mathrm{Uniq}_i\}$$（$$r \ge 1$$ 时）与 $$W_h + \{E_{\{i\}}\}$$（$$r \ge 2$$ 时）都过于精细。

要消去这层冗余，<span class="hl hl-green">无需在 Level 0 之上叠加高维反链</span>，每个状态仅需附加 $$O(m)$$ 个标量，即可构造出精确可交换（即使脱离活性假设亦成立）且在非终结起始信念（$$G \neq \emptyset$$）上一步通用极小的标量商空间（Scalar Quotient）：

- **单点精确支持商 $$\mathrm{Quot}^{\mathrm{ex1}}$$**：针对 $$W_h + \{E_{\{i\}}\}$$，在 $$M_\emptyset(B_s)$$ 之外为每名智能体仅增 $1$ 比特指示位 $$e_{s,i}(B_s) = \mathbf{1}[\exists u \in B_s,\ \mathrm{supp}(u) = \{i\}] \in \{0, 1\}$$，每状态共增 $$m$$ 比特。其转移更新之所以精确闭合，在于后继向量 $$u + c$$ 满足 $$\mathrm{supp}(u+c) = \{i\}$$ 仅有两条路径：要么 $$c = \mathbf{0}$$ 且原状态已满足 $$e_{s,i} = 1$$，要么 $$\mathrm{supp}(c) = \{i\}$$ 且 $$u$$ 在非 $$i$$ 坐标全为零并满足 $$u_i + c_i \le K_i$$，而后者完全由 $$M_\emptyset(B_s)$$ 决定。
- **唯一归因商 $$\mathrm{Quot}^{\mathrm{uniq}}$$**：针对 $$W_h + \{\mathrm{Uniq}_i\}$$，关键在于判断后续仅消耗智能体 $$i$$ 预算的测试路径，能否把所有包含其他智能体故障的偏轴向量（off-axis vectors）全部截断淘汰。为此，先定义原始偏轴阈值（off-axis threshold），记录所有存在 $$j \neq i$$ 发生故障的向量中第 $$i$$ 维的最小值：



{% raw %}$$
\alpha_{s,i}(B_s) = \min\big(\{u_i : u \in B_s,\ \exists j \neq i,\ u_j \ge 1\} \cup \{K_i + 1\}\big)
$${% endraw %}



再按是否包含零向量对其做上界截断，得到每状态附加的 $$m$$ 个有界整数 $$\tilde{\alpha}_{s,i}(B_s)$$：当 $$K_i = 0$$ 时取 $0$；当 $$K_i \ge 1$$ 且 $$\mathbf{0} \in B_s$$ 时取 $$\min(\alpha_{s,i}(B_s), K_i)$$；其余情况取 $$\alpha_{s,i}(B_s)$$。一旦 $$\mathbf{0} \in B_s$$，零代价转移便无法触发 $$\mathrm{Uniq}_i$$，而任何正代价 $$c_i \ge 1$$ 都会同时淘汰 $$u_i = K_i$$ 与 $$K_i + 1$$，将两者折叠为 $$K_i$$ 既保持了精确交换律，又去除了不可区分的等价类。

这两类标量商均位于 Level 0 与 Level 1 之间，它们在商空间格（Lattice）中的精细度次序完全由有效预算维度 $$r$$ 决定（记 $$X \preceq Y$$ 表示 $$Y$$ 决定 $$X$$，即 $$Y$$ 更精细）：


| 有效维度 $$r$$ | 商空间格结构位置 | 核心含义 |
| :--- | :--- | :--- |
| $$r = 0$$ | $$\mathrm{Quot}_{\mathcal{F}_0} = \mathrm{Quot}^{\mathrm{ex1}} = \mathrm{Quot}^{\mathrm{uniq}} = \mathrm{Quot}_{\mathcal{F}_1}$$ | 全员零预算，四类商空间完全重合 |
| $$r = 1$$ | $$\mathrm{Quot}_{\mathcal{F}_0} = \mathrm{Quot}^{\mathrm{uniq}} \prec \mathrm{Quot}^{\mathrm{ex1}} = \mathrm{Quot}_{\mathcal{F}_1}$$ | $$\mathrm{Quot}^{\mathrm{ex1}}$$ 退化为 Level 1，唯一归因仅需 Level 0 |
| $$r = 2$$ | $$\mathrm{Quot}_{\mathcal{F}_0} \prec \mathrm{Quot}^{\mathrm{ex1}} \prec \mathrm{Quot}^{\mathrm{uniq}} \prec \mathrm{Quot}_{\mathcal{F}_1}$$ | $$\mathrm{Quot}^{\mathrm{uniq}}$$ 严格细于 $$\mathrm{Quot}^{\mathrm{ex1}}$$，两者严格居中 |
| $$r \ge 3$$ | $$\mathrm{Quot}^{\mathrm{ex1}}$$ 与 $$\mathrm{Quot}^{\mathrm{uniq}}$$ 不可比（均严格居中） | 两类单点归因的信息需求分道扬镳，互不蕴含 |

其中 $$r = 2$$ 与 $$r \ge 3$$ 的分野颇有意思。当活跃智能体仅有 $$i, j$$ 两人时，针对 $$j$$ 的偏轴向量只要满足 $$u_j = 0$$，其支持度便恰好为 $$\{i\}$$，于是 $$\tilde{\alpha}_{s,j} = 0$$ 等价于 $$e_{s,i} = 1$$，$$\mathrm{Quot}^{\mathrm{uniq}}$$ 得以完整涵盖 $$\mathrm{Quot}^{\mathrm{ex1}}$$。一旦 $$r \ge 3$$，多名对手方的单位故障向量会共同将 $$\tilde{\alpha}_{s,i}$$ 压至 $0$，从而掩盖特定智能体是否存在精确单点支持，<span class="hl hl-red">两类标量商便失去了包含关系</span>。

## 无限视野复杂度相变

前两节在证明 $$\text{Quot}_{\mathcal{F}}$$ 与两种标量商的极小性时，都是针对每对存在差异的信念单独构造测试契约。不过从工程视角看，有两个更直接的问题需要回答：这种状态空间的下界是否仅存在于极端定制的环境中，以及在无限视野（Unbounded-Horizon）下判定必胜策略的存在性究竟需要付出多大的计算代价？

### 固定契约强制分离

答案并不乐观：即便把测试环境收紧为单个固定契约 $$C_{\text{univ}}$$，上述商空间的等价类划分依然无法继续合并。只要目标状态集 $$G$$ 非空，记状态总数 $$N=\lvert S \rvert$$、非终结状态数 $$d=\lvert S\setminus(G\cup F) \rvert$$、有效预算维度 $$r=\lvert \{j: K_j\ge 1\} \rvert$$，就能构造出一个满足活性假设（Progress）的紧凑契约。它至多包含 $$m+d \le m+\lvert S \rvert$$ 个动作与 $2$ 种观测 $$\{o_0, o^*\}$$，所有转移代价落在 $$\{0,1\}^m \cap U_K$$ 内，显式转移总数仅为 $$\vert{}S\vert{}(m+d)+d(r+1)$$ 条。

其中动作集分为两类：针对每个智能体的递增动作在观测 $$o^*$$ 下为非终结状态累加单位代价 $$e_j$$（对 $$K_j=0$$ 的维度则只保留零代价基准边），状态隔离动作则在 $$o^*$$ 下单独保留目标状态 $$s^*$$，并将其他非终结状态在 $$o_0$$ 下导向目标集 $$G$$。通过有限次串联递增动作再接一次隔离动作，就能在非终结信念上精确复现单步分离所需的全部后像。这意味着即便面对单一固定契约，$$\text{Quot}_{\mathcal{F}}$$、$$\text{Quot}^{\text{ex1}}$$ 与 $$\text{Quot}^{\text{uniq}}$$ 对应的 Myhill–Nerode 等价类也已是不可压缩的极小表示。

### 活性假设诱导坍缩

进一步考察无限视野下的策略存在性判定，即给定契约、预算 $$K$$ 与显式初始信念 $$B_0$$，判断协调器能否在有限但无预设上界的步数内进入目标信念集。按目标要求不同，问题分为纯恢复 $$\text{Rec}_\infty$$、带单点精确支持的恢复 $$\text{RecEx1}_\infty$$ 以及带唯一归因的恢复 $$\text{RecUniq}_\infty$$。在分析其计算复杂度时，执行语义的差异至关重要：活性假设要求每对状态与动作至少存在一条零代价转移，从而杜绝个体路径死锁；而一般契约仅要求聚合使能（Aggregate Enabling），允许超预算的个体分支直接从信念中剪除。


| 判定问题与执行语义 | $$m=1$$（二进制）或固定 $$m$$（一元） | $$m=2$$（二进制，含 $$\{0,1\}^2$$ 代价）或可变 $$m$$（$$K=1^m$$） |
| :--- | :--- | :--- |
| $$\text{Rec}_\infty$$、$$\text{RecEx1}_\infty$$（活性假设） | EXPTIME-完备 | 2EXPTIME-完备 |
| $$\text{RecUniq}_\infty$$（聚合使能） | EXPTIME-完备 | 2EXPTIME-完备 |
| $$\text{RecUniq}_\infty$$（活性假设） | EXPTIME-完备 | 坍缩回 EXPTIME-完备（含可变 $$m$$ 与二进制 $$K$$） |

在活性假设下的 $$\text{Rec}_\infty$$、$$\text{RecEx1}_\infty$$ 以及聚合使能下的 $$\text{RecUniq}_\infty$$ 中，复杂度呈现出明显的相变：单智能体二进制编码或固定 $$m$$ 一元编码时问题为 EXPTIME-完备；但只要放开两个二进制编码的预算维度（即便转移代价仅取 $$\{0,1\}^2$$），或者允许 $$m$$ 可变且取单位上限 $$K=1^m$$，两个单调预算坐标或多维单位上限就足以在显式状态契约中强制校验指数级地址，<span class="hl hl-red">复杂度随之跃升为 2EXPTIME-完备</span>。

不过，但只要将活性假设直接施加在 $$\text{RecUniq}_\infty$$ 上，复杂度反而会全线回落。症结在于支持度保持障碍（Support-Preservation Obstruction）：在活性假设下，无论协调器采取何种策略，初始信念 $$B_0$$ 中的每个状态-代价对 $$(s_0, u_0)$$ 在每一步都存在零代价出边，因此必然存在一条与策略相容的观测分支，使代价向量 $$u_0$$ 在任意有限步后依然留存在信念中。与前文沿单条实际轨迹做归因求值不同，策略存在性要求跨所有可行分支强制达成唯一归因；只要 $$B_0$$ 中包含任意满足 $$\lvert \text{supp}(u_0) \rvert \neq 1$$ 的向量（譬如零向量），就绝无可能获胜。这种结构性障碍大幅收窄了可胜的初始信念空间，使 $$\text{RecUniq}_\infty$$ 即便在可变 $$m$$ 与二进制编码 $$K$$ 下，也彻底坍缩回 EXPTIME-完备。

## 归因架构的选型边界

把极小信息状态落到工程存储与运行开销上，压缩收益并非只停留在渐近符号里。在所有满足 $$m \ge 2$$ 且平均预算 $$\bar{K} \ge 1$$ 的配置下，标量商 $$\text{Quot}^{\text{ex1}}$$ 与 $$\text{Quot}^{\text{uniq}}$$ 的单状态向量等价条目数均严格低于完整信念集与 Level 1。即便观察 Level 1 本身，各投影反链的宽度上界也未必能够同时触达——譬如在预算 $$K=(3,2)$$ 下，Level 1 实际可达的最大宽度为 $15$，低于按各分量累加得到的理论宽度和 $16$。另一方面，预注册的均匀采样合成基准给出了更直观的业务基线：若系统直接采用最轻量的 Level 0，其在单点精确支持 $$E_{\{i\}}$$ 上的召回缺口为 $$5.2\%\text{--}6.9\%$$（低于 $$10\%$$ 的预设阈值），而真正触发唯一归因 $$\text{Uniq}_i$$ 的场景仅占全部样本的 $$1.3\%\text{--}1.7\%$$。

因此，工程选型应当严格按下游查询语言对号入座，<span class="hl hl-green">避免为低频归因需求支付高维反链维护成本</span>：


| 业务查询与决策目标 | 推荐信息状态 | 每状态附加开销（相对 Level 0） | 典型工程场景 |
| :--- | :--- | :--- | :--- |
| 最坏情况恢复 $$W_h$$、必然故障 $$\text{Def}_i$$ 与零故障 $$Z$$ | Level 0 ($$\text{Quot}_{\mathcal{F}_0}$$) | 无（仅存下帕累托前沿 $$M_\emptyset$$） | 常规资源回滚、可容忍小幅 $$E_{\{i\}}$$ 漏报的轻量监控 |
| 恢复 + 单点精确支持 $$\{E_{\{i\}}\}$$ | $$\text{Quot}^{\text{ex1}}$$ | $$m$$ 比特标志位 | 相同观测下触发单智能体精确审计派发 |
| 恢复 + 唯一单点归因 $$\{\text{Uniq}_i\}$$ | $$\text{Quot}^{\text{uniq}}$$ | $$m$$ 个有界整数阈值 | 仅在归因唯一成立时执行精准撤销 |
| 恢复 + 多体联盟查询 $$\{Q_I, E_I\}_{I \in \mathcal{F}}$$ | $$\text{Quot}_{\mathcal{F}}$$（Level 1 至 Level $$r$$） | 按联盟族 $$\mathcal{F}$$ 维护投影反链 | 协同故障排查、多智能体组合越界判定 |

在照表选型之前，还需明确这套模型的三条适用边界。其一，框架中的归因仅刻画存活信念集中累计故障计数支持度的集合论兼容性或一致性，并不等价于反事实因果（Counterfactual Causation）或规范责任；譬如智能体 1 发出一次陈旧探测，随后对手方发生毫不相干的独立故障，即便撤掉该探测结果不变，存活执行的支持度仍可能只剩智能体 1。其二，整体建模假定由单一集中式协调器对抗非确定性环境，尚未覆盖去中心化多协调器之间的策略综合。其三，现有的确定性校验、精准撤销与单点审计基准均基于纯合成离散事件仿真，未接入真实大模型智能体的运行时链路。厘清这三点前提，才能把商空间压缩准确用在异步撤销与事后审计的恰当位置。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">切勿将支持度归因等同因果</strong></div>
  <p class="article-callout__body">商空间追踪的是存活信念集中故障计数的集合论兼容性，而非反事实因果或规范责任。落地前需按实际查询语言选用标量商或分级反链，避免为低频单点归因承担高维状态开销。</p>
</aside>
