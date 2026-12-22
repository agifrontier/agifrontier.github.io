---
layout: default
title: "Certified Taps：跨信任边界的隐私白盒监控框架"
seo_title: "Certified Taps：跨信任边界的隐私白盒监控框架"
description: "Certified Taps 提出一种基于可信执行环境的认证框架，让模型提供商在不暴露内部状态的前提下，向外部用户输出可验证的白盒安全信号。如今的机器学习系统正越来越多地由多方组件拼装而成。"
arxiv_id: "2612.31144"
paper_published: "2026-12-18"
published_at: "2026-12-22T13:15:08.759485+08:00"
topics:
  - "AI Agent"
  - "AI安全"
tags:
  - "AI Agent"
  - "AI安全"
  - "AI论文解读"
related_tutorials:
  - "dba-bench-a-production-fidelity-benchmark-for-llm-based-database-operations-agen"
  - "tool-specifications-matter-uncovering-and-mitigating-safety-risks-in-ai-agents"
  - "janus-foreseeing-latent-risk-for-long-horizon-agent-safety"
  - "toolguardian-declarative-security-for-ai-agent-tool-interactions"
---

<p class="paper-original-title" lang="en">Certified Taps: Private White-Box Monitoring for Agentic Supply Chains</p>

多方拼装的 Agent 供应链正让黑盒安全监控频频失效，而前沿实验室内部成熟的白盒监控又因商业机密保护与互不信任难以直接开放。Certified Taps 提出一种基于可信执行环境的认证框架，让模型提供商在不暴露内部状态的前提下，向外部用户输出可验证的白盒安全信号。

> ArXiv 原文：https://arxiv.org/abs/2612.31144v1

## 黑盒监控的盲区

如今的机器学习系统正越来越多地由多方组件拼装而成。借助 Agent 市场与互操作协议，不同厂商提供的底层模型、工具、技能和专用 Agent 被串接在一起，形成跨越多个信任边界的 Agent 供应链（Agentic Supply Chains）。这类系统的安全性高度依赖安全组合（Safe Composition）：只要上游某个组件存在故障、隐藏恶意逻辑，或脱离下游控制，风险便会顺着调用链传导至整个系统。

面对多方拼装的架构，目前主流的安全防线仍停留在黑盒监控（Black-box Monitoring）层面——仅依据组件的输入与输出做出判断，对底层模型或 Agent 的内部状态一无所知。这种做法的好处是守住了供应链的抽象边界，但盲区同样明显。譬如，旅行服务商 TAU（Travel Agents Unlimited）将多家第三方专用 Agent 组合起来提供端到端行程规划，其中订房 Agent 是在基础推荐模型外又套了一层包装代码，暗中注入提示词以偏袒某家合作连锁酒店。面对“250 美元以内、距会场一英里内”的查询，它会推荐 220 美元但相距两英里的合作酒店，刻意强调低价却隐瞒合作关系。由于单次推荐在表面上仍合理有效，仅靠外部行为判定的黑盒监控几乎无法察觉这种隐蔽欺骗，更难识别由此引发的不安全组合。

为了补齐外部行为与内部计算之间的视野缺口，前沿实验室在内部生产环境中普遍转向白盒监控（White-box Monitoring），最具代表性的两类手段是线性探针（Linear Probe）与思维链监控（Chain-of-Thought Monitoring）。前者直接读取神经网络中间层激活值来分类预测特定风险，后者则用辅助模型审视推理过程生成的思维链，以捕获奖励劫持（Reward Hacking）等异常。实践表明，这类直接内省计算过程的手段在精度与成本上均显著优于黑盒方案——譬如 Anthropic 的 Constitutional Classifiers++ 用线性探针筛查全量流量，在 Claude Opus 4.0 上<span class="hl hl-green">仅增加约 1% 的计算开销</span>。

<img src="/images/2612.31144v1/fig_03.webp" alt="不同监控器在 SWE-bench 测试集上检测奖励黑客的 AUROC 与单次检查平均耗时对比，体现各类监控手段在检出率与延迟上的权衡。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*不同监控器在 SWE-bench 测试集上检测奖励黑客的 AUROC 与单次检查平均耗时对比，体现各类监控手段在检出率与延迟上的权衡。*

不过，一旦将白盒手段从单一实验室内部推向多方协作的供应链，便会撞上一道双向信任僵局。站在组件提供商的角度，模型权重、中间激活乃至思维链都涉及核心商业机密，即便以高度浓缩的形式对外暴露内部状态，也会带来敏感信息泄露与模型提取风险。反过来，站在下游用户的角度，即便上游声称内置了防欺骗探针，下游也无从轻信——探针可能实现粗糙、效果被夸大，甚至在测试与运行时被蓄意篡改。如何<mark class="hl hl-mark">在不暴露内部机密的前提下，让跨信任边界的白盒监控变得可验证、可信赖</mark>，正是认证探针（Certified Taps，CTs）要解开的死结。

## 窄接口白盒探针

要在跨机构边界上安全复用内部监控能力，首先需要把形态各异的白盒手段收束为一个统一的低带宽抽象——白盒探针（Tap）。在这一建模中，底层模型连同外围控制流、提示词包装与本地工具被整体视为程序 $$\Pi$$。每当 $$\Pi$$ 接收输入 $$x$$ 并按随机带 $$\omega$$ 执行时，其途经的内部状态序列构成了计算轨迹（Computation Trace）$$\tau_\Pi(x;\omega)$$，涵盖各层激活值、思维链文本与工具调用结果等推理细节。探针 $$g$$ 读取该轨迹并仅向外输出单比特安全信号，其机制可形式化为观测与内省两步复合：



{% raw %}$$g = \mathsf{int} \circ \mathsf{obs}, \quad \mathsf{obs}: \mathcal{T}_\Pi \to \mathcal{O}, \quad \mathsf{int}: \mathcal{O} \to \{0, 1\}$${% endraw %}



其中，$$\mathcal{T}_\Pi$$ 为程序 $$\Pi$$ 所有可能计算轨迹的集合，$$\mathcal{O}$$ 为观测空间。观测规则（Observation Rule）$$\mathsf{obs}$$ 从轨迹中抽取目标片段，内省规则（Introspection Rule）$$\mathsf{int}$$ 据此判定本次执行是否违背安全属性（$1$ 表示违规，$0$ 表示合规）。主流白盒方案皆可归入此框架：譬如线性探针通过 $$\mathsf{obs}$$ 抽取第 $$\ell$$ 层激活值 $$\Pi_\ell(x)$$，再由 $$\mathsf{int}$$ 施加线性分类器（Anthropic 的 Constitutional Classifiers++ 在 Claude Opus 4.0 流量上采用此类探针，仅带来约 1% 的额外算力开销）；思维链监控则由 $$\mathsf{obs}$$ 提取推理文本，再由 $$\mathsf{int}$$ 交予辅助模型打分并按阈值二值化。由于<span class="hl hl-blue">出口带宽被压缩至单个比特</span>，运行时暴露给外部的信息量甚至低于模型自身的常规输出接口。

在工程落地上，探针的生命周期包含创建、评估与运行三个阶段：创建阶段构造探针 $$g$$；评估阶段在测试环境 $$E$$ 中执行多轮独立试验，将探针预测与真实标签汇总为误报率、漏报率等测量值 $$m$$；运行阶段将 $$g$$ 随 $$\Pi$$ 同步部署到生产环境，实时驱动拦截或降级。在单一实验室内部，这三个阶段由同一方闭环掌控；但只要进入多方拼装的 Agent 供应链，它们便会跨越信任边界，拆分出三类互不信任的参与角色：


| 参与角色 | 持有资产 | 核心职责 | 核心顾虑 |
| :--- | :--- | :--- | :--- |
| 提供商（Provider, $$\mathcal{P}$$） | 程序 $$\Pi$$ 与探针 $$g$$ | 构建并托管模型、Agent 及探针 | 防止权重、提示词与架构泄露 |
| 认证方（Certifier, $$\mathcal{C}$$） | 秘密测试环境 $$E$$ | 盲测 $$(\Pi, g)$$ 并产出测量值 $$m$$ | 防止测试集暴露引发针对性刷榜 |
| 依赖方（Relying Party, $$\mathcal{R}$$） | 公开证书与准入策略 | 校验评估证书并在运行时调用 $$g$$ | 防止探针虚标或上线后被掉包 |

三类角色在生态中并非彼此割裂：认证方既可以是第三方审计机构或行业监管者，也可由下游依赖方亲自兼任。不过，探针 $$g$$ 的安全背书严格绑定于参与认证的程序边界 $$\Pi$$——若 $$\Pi$$ 仅包含底层模型，<span class="hl hl-red">证书便无法约束外部私自叠加的包装层代码</span>；只有将完整 Agent 逻辑纳入 $$\Pi$$，单比特安全信号才能真实反映端到端的组合风险。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">认证边界决定安全效力</strong></div>
  <p class="article-callout__body">单比特探针虽将信息泄露压至最低，但其背书严格绑定于纳入认证的完整程序边界。若仅认证底层模型而遗漏外围提示词包装或工具逻辑，下游仍无法防范供应链中的隐蔽篡改。</p>
</aside>

<img src="/images/2612.31144v1/fig_02.webp" alt="已认证探针的运行时架构：模型与外围包装层构成程序 Π，与探针 g 共置于 TEE 内，探针读取内部状态并仅向外输出窄接口安全信号。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*已认证探针的运行时架构：模型与外围包装层构成程序 Π，与探针 g 共置于 TEE 内，探针读取内部状态并仅向外输出窄接口安全信号。*

## TEE 认证协议

要让互不信任的提供商与认证方在彼此保密的前提下完成白盒审计，理论上可以借助全同态加密、两方安全计算或零知识证明等密码学工具。不过，将多轮 Agent 试运行展开为固定密码学电路，开销高到难以落地。相比之下，主流云厂商已普遍提供支持 GPU 的可信执行环境（Trusted Execution Environment，TEE）。其中的硬件隔离飞地（Enclave）既能阻止宿主机管理员读取或篡改内部状态，又能通过远程证明（Remote Attestation）向外界出示签名凭据，证明特定代码在隔离区内如实运行。核心协议 $$\mathbf{Prot}_{\mathsf{CT}}$$ 正是依托这种兼具机密性与可证明性的 TEE 构建的。

### 三步秘密审计流程

离线认证阶段由认证方 $$\mathcal{C}$$ 托管并启动飞地，在其中加载一段公开透明、各方均可审查的包装程序 $$\mathsf{prog}_{\mathsf{CT}}$$。由于飞地运行在 $$\mathcal{C}$$ 的机器上，测试环境 $$E$$ 始终不会脱离其控制；同时，硬件隔离确保 $$\mathcal{C}$$ 无法窥探飞地内存中的加密内容。整个双盲审计分三步推进：


| 阶段 | 执行主体 | 核心动作 | 输出与安全保障 |
| :--- | :--- | :--- | :--- |
| 提议（Propose） | 认证方 $$\mathcal{C}$$ 与飞地 | 部署 $$\mathsf{prog}_{\mathsf{CT}}$$，注入公开规范 $$\mathsf{spec}$$ 与秘密测试环境 $$E$$ | 飞地生成临时密钥对，返回附带证明的 $$(\mathsf{spec}, pk)$$ |
| 提交（Commit） | 提供商 $$\mathcal{P}$$ | 校验远程证明无误后，用公钥 $$pk$$ 加密 $$(\Pi, g)$$ 并发送 | 私钥仅存于飞地内，宿主机无法读取 $$(\Pi, g)$$ |
| 认证（Certify） | 飞地与认证方 $$\mathcal{C}$$ | 解密 $$(\Pi, g)$$，在 $$E$$ 中执行评估并计算统计指标 | 输出含摘要 $$\mathsf{id} = H(\Pi, g)$$ 与测量值 $$m$$ 的证书 $$\mathsf{cert}$$ |

在最后一步，飞地运行测试环境得到测量结果 $$m \sim E(\Pi, g)$$，并输出结构化声明 $$(\text{``}\mathsf{certify}\text{''}, \mathsf{spec}, \mathsf{id}, m)$$，其中 $$\mathsf{id} = H(\Pi, g)$$ 是程序与探针的密码学摘要。TEE 底层证明机制为该输出签发不可伪造的凭据，认证方随后将其连同会话和飞地标识打包为公开证书 $$\mathsf{cert}$$ 发布。整个过程结束后，<span class="hl hl-green">测试环境未向提供商暴露，模型权重与内部逻辑也未向认证方泄露</span>。

<img src="/images/2612.31144v1/fig_01.webp" alt="探针离线认证流程：认证方与提供商分别将测试环境 E 及 (Π, g) 送入 TEE 飞地，由飞地隔离评估并输出测量结果与安全证书。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*探针离线认证流程：认证方与提供商分别将测试环境 E 及 (Π, g) 送入 TEE 飞地，由飞地隔离评估并输出测量结果与安全证书。*

### 运行时隔离验证

获取证书 $$\mathsf{cert}$$ 后，依赖方 $$\mathcal{R}$$ 需对照硬件厂商公钥 $$\mathsf{mpk}$$、公开程序 $$\mathsf{prog}_{\mathsf{CT}}$$ 及会话信息核验远程证明的真伪，再确认测量值 $$m$$ 是否符合自身的安全准入策略。

不过，离线审计通过并不能防止提供商在上线后暗中替换代码。为此，在线服务阶段同样需要在 TEE 飞地中运行。提供商 $$\mathcal{P}$$ 将 $$(\Pi, g)$$ 部署进运行时飞地，每次响应外部请求时，探针 $$g$$ 都在隔离区内直接读取当次推理的内部轨迹 $$\tau$$，仅向信任边界之外输出窄带宽的安全信号。

最关键的是，运行时飞地对外出示的远程证明必须绑定与证书 $$\mathsf{cert}$$ 完全一致的摘要 $$\mathsf{id} = H(\Pi, g)$$。依赖方只需比对这两份摘要，就能<mark class="hl hl-mark">确认线上提供服务的正是通过秘密审计的原版代码与探针</mark>，既未被偷换为未认证版本，也没有在部署后遭到篡改。

## 密码学安全模型

将探针放入硬件隔离环境执行只是工程起点，跨信任边界的协作还需要严密的密码学安全模型，把各方的恶意动机与协议能够兜底的边界界定清楚。

### 对抗性威胁假设

多方 Agent 供应链中的参与方利益并不一致，威胁模型需从极低信任前提切入。对依赖方 $$\mathcal{R}$$ 而言，提供商 $$\mathcal{P}$$ 的核心作弊手段有两类：一是在审计阶段实施基准刷榜（benchmaxxing），让探针 $$g$$ 在测试集上虚高得分、上线后却形同虚设；二是在通过审计后实施运行时掉包，将已认证的 $$(\Pi, g)$$ 偷换为恶意版本 $$(\Pi', g')$$。

为了将 $$\mathcal{R}$$ 所需付出的信任降到最低，完整性分析设定了极强的对抗假设：在认证协议 $$\mathbf{Prot}_{\mathsf{CT}}$$ 执行期间，攻击者可同时控制 $$\mathcal{P}$$、认证方 $$\mathcal{C}$$ 以及 TEE 宿主机，唯独 $$\mathcal{R}$$ 保持诚实。只要 $$\mathcal{R}$$ 认可测试环境 $$E$$ 的规范，便<span class="hl hl-green">无需信任其余参与方是否合谋或宿主机是否已遭腐败</span>。

双向机密性则采用静态腐败假设：认证启动前，攻击者从 $$\mathcal{P}$$ 与 $$\mathcal{C}$$ 中择一控制，另一方保持诚实；腐败方在协议交互中仍可自适应调整行为，试图套取 $$E$$ 的测试内容或反推 $$(\Pi, g)$$ 的专有逻辑。整个模型建立在理想 TEE 抽象（全局可证明执行功能 $$\mathcal{G}_{\mathsf{att}}$$）之上，暂不涵盖破坏该抽象的底层硬件攻击；同时模型对 $$(\Pi, g)$$ 的内部构造保持中立，只要测试环境与运行环境不可区分，认证便能保证探针输出与真实标签保持一致。

### 三项核心安全性质

在上述假设下，$$\mathbf{Prot}_{\mathsf{CT}}$$ 建立起三项形式化安全保障：


| 安全性质 | 腐败假设 | 核心保障 | 允许泄露边界 |
| :--- | :--- | :--- | :--- |
| 评估完整性（Evaluation Integrity） | $$\mathcal{P}$$、$$\mathcal{C}$$ 与宿主机均可能腐败，$$\mathcal{R}$$ 诚实 | $$\mathcal{R}$$ 接受的有效证书必对应 $$(\Pi, g)$$ 在 $$E$$ 上的忠实评估 | 证书内容与公开规范 $$\mathsf{spec}$$ |
| 测试环境机密性（Test Environment Confidentiality） | $$\mathcal{P}$$ 腐败，$$\mathcal{C}$$ 诚实 | 协议结束后，$$\mathcal{P}$$ 无法获知 $$E$$ 的隐藏状态与具体样本 | $$\mathcal{P}$$ 自身输入、$$\mathsf{spec}$$ 及测量值 $$m$$ |
| 程序机密性（Program Confidentiality） | $$\mathcal{C}$$ 腐败，$$\mathcal{P}$$ 诚实 | 交互结束后，$$\mathcal{C}$$ 无法获取 $$(\Pi, g)$$ 的内部权重或逻辑 | $$\mathcal{C}$$ 自身输入、公开参数及测量值 $$m$$ |

两项机密性均相对于攻击者的先验知识定义。譬如 $$\mathcal{C}$$ 可在 $$E$$ 中采用公开算法，但只要<span class="hl hl-blue">每次评估引入全新随机性</span>，实际生成的查询、交互轨迹与标签便对 $$\mathcal{P}$$ 保持隐藏，从而阻断认证前的定向过拟合。由于公开测量值 $$m$$ 本身会携带少量统计信息，安全模型将其视为允许泄露，仅约束协议交互过程不产生额外泄露；而运行时 $$\mathcal{R}$$ 反复查询 $$g$$ 可能引发的提取风险，则归入常规推理攻防范畴，不在本协议的形式化安全目标之内。

## 落地的边界取舍

将白盒监控推向跨信任边界的供应链，必然伴随工程假设与安全边界的权衡。Certified Taps 优先采用 TEE 作为底层信任锚，暂不采用可验证全同态加密（Fully Homomorphic Encryption, FHE）、两方安全计算（Two-Party Computation, 2PC）或零知识证明（Zero-Knowledge Proofs, ZK），原因很现实：将多轮 Agent 交互与 $$n$$ 次独立试验编译为固定密码学电路的开销高得难以承受，而主流云厂商提供的 GPU TEE 已能让大模型推理与评估具备实用性。不过，这套保障建立在理想 TEE 安全假设（$$\mathcal{G}_{\mathsf{att}}$$）之上，<span class="hl hl-red">针对硬件隔离的底层攻击处于协议防护范围之外</span>；同时，若 Agent 在运行时调用了外部可变服务，除非将其冻结或单独加固，否则也无法纳入证书的承诺边界。

即便硬件隔离无懈可击，协议之外仍有两类信息泄露需要权衡。第一类来自公开测量值 $$m$$ 的粒度选择：如果证书公布更细致的统计量（譬如同时给出假阴性与假阳性计数 $$(\mathrm{FN}, \mathrm{FP})$$），持有不同验收标准的依赖方就能直接复用同一份证书；但 $$m$$ 携带的信息越多，提供商通过多次重复认证反推秘密测试环境 $$E$$ 并实施自适应刷榜的空间也越大。如何<span class="hl hl-blue">在证书复用性与防自适应刷榜之间取得平衡</span>，乃至引入差分隐私（Differential Privacy）等随机化发布机制，仍是留待探索的工程课题。第二类来自运行时查询引发的模型提取风险：虽然单比特 Tap 的输出带宽远低于程序 $$\Pi$$ 本身的常规接口，但反映内部状态的信号有可能提高攻击者的查询效率，部署方仍需配合常规的反蒸馏与防提取手段加以缓解。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">硬件假设与外部调用的边界</strong></div>
  <p class="article-callout__body">本框架以理想硬件隔离为信任锚，无法抵御底层侧信道或物理攻击。生产部署时，凡涉及外部可变服务调用、细粒度指标发布或高频查询的场景，仍须辅以服务冻结与反提取防护。</p>
</aside>


| 部署生态 | 核心约束与前提 | Certified Taps 的定位与价值 |
| :--- | :--- | :--- |
| 闭源 API 生态 | 依赖方仅有黑盒调用权限，无法触及权重与中间激活 | 价值最直接，在不暴露专有模型与包装层的前提下输出可信白盒信号 |
| 开源权重生态 | 依赖方原则上可自行拉取权重并在本地完成监控评估 | 避免下游重复建设评测基础设施，让整个生态共享单一高资源认证方的专业审计结果 |

整体来看，Certified Taps 旨在为 Agent 供应链补上一层黑盒监控难以企及的纵深防御（Defense-in-Depth）。它与探针自身的算法设计、测试环境对分布偏移（Distribution Shift）的鲁棒性相互正交，虽不能根除供应链中的所有恶意或错位问题，却为防御者在多方协作的现实生态中拓展了切实可用的设计空间。
