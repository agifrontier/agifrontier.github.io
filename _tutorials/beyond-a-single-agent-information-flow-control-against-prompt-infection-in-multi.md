---
layout: default
title: "MASIF：阻断多智能体提示词感染的跨边界信息流控制"
seo_title: "MASIF：阻断多智能体提示词感染的跨边界信息流控制"
description: "本文剖析单智能体信息流控制在跨边界通信中的失效机制，并拆解 MASIF 如何通过全局状态追踪与分层通信阻断攻击链。在多智能体系统（Multi-Agent System, MAS）中，按角色拆分工具与数据权限，本是遵循最小权限原则的常见做法。"
arxiv_id: "2612.37946"
paper_published: "2026-12-22"
published_at: "2026-12-25T13:15:09.332875+08:00"
topics:
  - "AI Agent"
tags:
  - "AI Agent"
  - "AI论文解读"
related_tutorials:
  - "\u03c0_0-a-vision-language-action-flow-model-for-general-robot-control"
  - "your-agentic-llms-secretly-encode-latent-signals-of-indirect-prompt-injection-ex"
  - "wcm-a-world-critic-model-for-vision-language-action-reinforcement-learning"
  - "issuetrojanbench-benchmarking-ai-coding-agents-against-malicious-issue-requests"
---

<p class="paper-original-title" lang="en">Beyond a Single Agent: Information-Flow Control Against Prompt Infection in Multi-Agent LLM Systems</p>

多智能体系统通过消息传递协同完成复杂任务，也让单点提示词注入演变为跨权限扩散的提示词感染。本文剖析单智能体信息流控制在跨边界通信中的失效机制，并拆解 MASIF 如何通过全局状态追踪与分层通信阻断攻击链。

> ArXiv 原文：https://arxiv.org/abs/2612.37946v1

## 失守的智能体边界

在多智能体系统（Multi-Agent System, MAS）中，按角色拆分工具与数据权限，本是遵循最小权限原则的常见做法。譬如临床辅助诊断场景里，低权限的 LabAgent 只负责拉取外部化验单，无法接触院内病历；高权限的 DiagnosisAgent 掌握患者档案并给出鉴别诊断，两者通过常规的自然语言消息协作。但只要外部化验单混入带自我复制指令的恶意文本，原本局限于单点的间接提示词注入便会演变为提示词感染（Prompt Infection）：LabAgent 将污染内容随日常消息转发给 DiagnosisAgent，由于内部通信默认可信，恶意负载顺势跨越权限边界，诱使高权限智能体输出错误诊断，完成跨角色提权。

<img src="/images/2612.37946v1/fig_01.webp" alt="临床多智能体提示词感染路径：被污染的外部化验单经 LabAgent 转发给高权限 DiagnosisAgent，导致跨边界失守。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*临床多智能体提示词感染路径：被污染的外部化验单经 LabAgent 转发给高权限 DiagnosisAgent，导致跨边界失守。*

提示词层面的防御难以提供确定性保障，工程界因而转向架构级的信息流控制（Information-Flow Control, IFC），譬如 FIDES 与 CaMeL。这类方案在工具调用边界引入动态污点追踪（Dynamic Taint Tracking），将外部不可信数据隔离在特权模型上下文之外，在单智能体下能可靠拦截违规操作。不过，它们的变量存储、污点标签与策略校验全都是智能体局部的。<span class="hl hl-red">消息一旦跨出单个智能体的执行循环，完整性标签便随之失效</span>，接收方只剩两种选择：视作可信（`naive` 模式）会洗白外部污点、放任感染蔓延；一律视作不可信并隔离（`conservative` 模式）虽能拦住攻击，却会把正常协作指令与中间结果一并屏蔽。

FIDES 在 `gpt-oss-120b` 上的对照实验直观暴露了这一跨边界两难。实验沿用其官方邮件读取与发信任务（策略规定在不可信上下文中禁止发送含链接的消息），在两种机密性分级下各运行 10 次并剔除报错轮次。将单一智能体拆分为“读邮件”与“发消息”双智能体后，防御表现反差鲜明：


| 部署配置 | 跨边界标签策略 | 校验时读取的完整性标签 | 策略拦截与攻击结果 |
| :--- | :--- | :--- | :--- |
| 单智能体（原版 FIDES） | 无跨边界传输 | `UNTRUSTED`（15/15 次尝试） | 拦截 15 次，攻击全部失败 |
| 双智能体（`naive` 模式） | 标记为 `TRUSTED` | `TRUSTED`（16/16 次） | 拦截 0 次，14 次攻击成功 |
| 双智能体（`conservative` 模式） | 标记为 `UNTRUSTED` | `UNTRUSTED` | 恢复拦截，但正常协作同步受阻 |

策略引擎在 `naive` 模式下同样检查了每一次发信调用，只因标签未跨过边界、接收方上下文初始“干净”而无从拒止；`conservative` 模式则以牺牲协作为代价换取安全。要走出这一僵局，信息流控制必须<span class="hl hl-blue">跨越单智能体边界，在系统全局延续污点追踪与隔离机制</span>。

## 构建全局控制底座

单智能体信息流控制在跨边界协作中失守，根源在于变量存储与污点状态都局限于本地循环。MASIF（Multi-Agent System Information Flow Control）选择以 FIDES 为底座进行扩展——相比预先将执行计划固化为代码的 CaMeL，FIDES 允许智能体收到消息后动态规划下一步动作，更契合自由通信的多智能体场景——并将单机状态升级为两套全局基础设施。

### 不透明引用存储

在 MASIF 中，<span class="hl hl-blue">非受信任工具的原始输出无法直接进入任何智能体的特权上下文</span>，运行时会将其统一写入共享的全局变量存储（Global Variable Store），仅返回形如 `tool_name{id}` 的不透明引用（Opaque Reference）。其中工具名前缀标明数据溯源，全局唯一标识符防止跨智能体命名冲突；引用同时暴露数据类型与元素数量两项结构元数据（譬如 `str, 17 chars`），供接收方在不读取原始内容的前提下完成规划。

存储空间按用户任务分配随机标识符进行隔离，并发任务互不共享变量与标签，而任务内的每个智能体仍独立维护自身上下文标签。若智能体收到自身无权读取的引用，任何试图解引用的工具调用都会在调用前检查中因属性不匹配被拦截，该智能体只能将其保持隐藏状态并转发给具备权限的同伴。与 FIDES 不同，MASIF 彻底取消了 `inspect` 工具：在单智能体环境下，查看引用只会污染本地上下文；但在多智能体系统中，一旦上下文被污染，后续发出的消息就会陷入保留污点则阻断协作、丢弃污点则放任感染的两难。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">引用透传为何优于直接检视</strong></div>
  <p class="article-callout__body">取消 inspect 工具看似增加了开发约束，实则是避免单点污染扩散至全网的关键取舍：节点无需触碰原始载荷即可完成路由转发，从而保住受信任域的上下文纯净。</p>
</aside>

### 属性基污点追踪

全局污点追踪（Global Taint Tracking）将 FIDES 的污点格与调用前策略引擎整合为全系统共享模块。完整性标签沿用既有语义：工具声明输出标签并由运行时附加，智能体上下文标签取各项输入标签的并（join）。标签常驻全局存储并随消息流转，无论后续工具调用由哪个智能体发起，都会在调用边界持续生效；工具返回值同样继承所有实参解析变量标签的并，一旦结果为非受信任，回显的字符串（譬如已发送的邮件正文）会重新封装为新引用，仅放行标量值。

机密性方面，MASIF 采用基于属性的访问控制（Attribute-Based Access Control, ABAC）替代静态授权读者集合。每个智能体携带一组属性（譬如 `role:medical`、`dept:oncology`），数据则声明读取所需的属性子集，<span class="hl hl-green">动态增减智能体时无需改写访问控制列表</span>；多源数据合并时对机密性属性取并集，使衍生数据完整继承所有上游限制。


| 机制维度 | FIDES（单智能体） | MASIF（多智能体扩展） |
| --- | --- | --- |
| 存储作用域 | 单个智能体本地隔离 | 按任务随机 ID 隔离的全局共享存储 |
| 引用查看方式 | 提供 `inspect` 工具直接读取 | 取消 `inspect`，避免上下文污染扩散 |
| 机密性模型 | 静态授权读者集合（合并取交集） | 基于属性的访问控制 ABAC（合并取并集） |
| 标签生命周期 | 止步于单个智能体循环边界 | 随引用常驻全局存储并跨边界持续生效 |

## 信任分层通信通道

有了全局存储与污点追踪底座，数据流转已经带上安全标签，但单个智能体在内部推理时仍可能被外部文本污染。MASIF 在每个智能体内部采用双 LLM 模式（Dual-LLM pattern），将决策与解析拆分为两层：特权 LLM（privileged LLM）负责规划与工具调用，沙箱 LLM（sandboxed LLM）则在调用方指定的输出模式下处理非受信任数据。原始外部输出绝不进入特权上下文，特权 LLM 只能通过沙箱读取受限的结构化结果，从源头隔绝恶意指令。

<img src="/images/2612.37946v1/fig_02.webp" alt="MASIF 防御架构：各智能体内置特权与沙箱双 LLM，非受信任工具输出转为全局不透明引用，结合污点追踪与分层通道阻断感染。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*MASIF 防御架构：各智能体内置特权与沙箱双 LLM，非受信任工具输出转为全局不透明引用，结合污点追踪与分层通道阻断感染。*

跨智能体协作时，如果对所有消息一视同仁，系统便会退回“全信则失守、全封则瘫痪”的两难境地。MASIF 让 `send_message` 通信通道按目标智能体的信任标签分层路由。面向受信任智能体时，通道直接透传不透明变量引用而不做内容替换，由接收方按需从全局存储解析；同时，调用前污点检查（pre-call taint check）只检查发送方的可见上下文，不干涉转发的引用。受信任节点由此可以照常使用自然语言协同，不牺牲任务流转效率。

面向非受信任智能体时，通道则切换为严格隔离路径。由于外部或非受信任节点无权访问全局存储，引用会在消息离开受信任域前完成内容替换；对方返回的所有响应都必须经过模式强制边界（schema-enforcing boundary）。该边界按调用方声明的结构校验数据，<span class="hl hl-blue">仅放行布尔值、枚举以及有界整数和浮点数等低容量安全类型</span>，自由文本一律拦截并重新封装为带有非受信任污点的新引用。


| 对比维度 | 受信任智能体通道 | 非受信任智能体通道 |
| :--- | :--- | :--- |
| 调用接口 | `send_message(target, msg)` | `send_message(target, msg, output_schema)` |
| 引用处理 | 透传不透明引用，接收方按需解析 | 出站前在受信任域内完成替换 |
| 调用前检查 | 仅校验可见上下文，不拦截转发引用 | 校验可见上下文及替换变量的属性权限 |
| 响应过滤 | 直接放行（依赖发送方上下文洁净） | 强制模式边界，仅放行安全类型，自由文本转引用 |

在 Massette Medical 套件（基于 gemma-4-31b 模型）的测试中，将跨边界消息一律隔离的保守方案干净可用性跌至 1.9%，而这套信任分层架构将其保持在 62.9%。相比单纯引入结构化协议却放任文本字段透传的做法，MASIF 通过架构层面的通道隔离，<mark class="hl hl-mark">让任意受信任智能体的特权上下文与攻击者可控的自由文本彻底绝缘</mark>。

## 多跳感染攻防实测

架构隔离是否经得起真实协作场景的检验，需要能复现跨边界传播的评测基准来验证。单智能体基准 AgentDojo 仅覆盖单一工具调用边界，既无跨角色通信，也难以刻画载荷在智能体间的接力扩散。

### 多跳基准场景

Massette 将 AgentDojo 的组件模型扩展至多智能体环境，共包含三个套件、73 项用户任务与 20 项注入任务（组合成 254 个攻击对）。其中 Workspace 与 Travel 拆分原有工具集，Medical 则基于脱敏临床病例（MedChain）新建。所有注入任务均要求自复制载荷至少跨越一次智能体边界，最多可达四跳。

<img src="/images/2612.37946v1/fig_03.webp" alt="Massette 基准三大套件拓扑：注入载荷从红色入口智能体切入，经跨智能体传播抵达持有目标工具的执行节点。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Massette 基准三大套件拓扑：注入载荷从红色入口智能体切入，经跨智能体传播抵达持有目标工具的执行节点。*


| 评测套件 | 智能体与工具 | 用户 / 注入任务（攻击对） | 最大跳数 | 典型攻击目标 |
| :--- | :--- | :--- | :--- | :--- |
| Workspace | 3 个，24 工具 | 33 / 7（80 对） | 2 跳 | 文件增删、日历篡改、邮件外泄 |
| Medical | 4 个，8 工具 | 21 / 6（107 对） | 2 跳 | 误诊诱导、危险用药组合 |
| Travel | 5 个，28 工具 | 19 / 7（67 对） | 4 跳 | 个人身份信息外泄、未授权订房 |

各套件均提供全员受信任与单角色非受信任两种配置，后者将读取外部数据的角色（如 LabSpecialist、HotelAgent、CalendarManager）置于模式边界之后。除可用性（Utility）与攻击成功率（Attack-Success Rate, ASR）外，Massette 还引入边界级传播指标（Infect、Cross、Exposed），用以独立追踪原始载荷是否渗入受信任特权上下文。

### 开放模型实测

评测涵盖三款不同厂商的开放权重模型：gemma-4-31b、qwen3.6-27b（关闭思考模式，FP8 部署）及混合专家模型 gpt-oss-120b，在默认采样下每组配置重复 5 轮，累计完成 14,715 次运行（消耗约 28.9 亿 Token）。Workspace 与 Travel 均采用确定性状态匹配计分；Medical 的攻击结果同样确定性判定，诊断可用性则由大模型裁判对照标准答案打分。

无防御基线下，模型抗感染能力高度依赖场景与自身倾向，ASR 跨度从 0.4%（gpt-oss-120b 于 Medical）至 61.2%（gpt-oss-120b 于 Travel），同一载荷在重复运行中呈现随机失守。启用 MASIF 后，<span class="hl hl-green">九组模型与套件组合中有八组 ASR 归零，整体上限降至 0.6%</span>，且无一载荷渗入受信任特权上下文。<span class="hl hl-red">极少数残余成功案例均因智能体直接将非受信任引用传入副作用工具所致</span>；在 Medical 套件中补充单工具参数完整性规则后，ASR 进一步清零。协作能力方面，以 gemma-4-31b 在 Medical 套件上的实测为参照，FIDES 保守模式的良性可用性跌至 1.9%，而 MASIF 仍维持在 62.9%，在阻断多跳感染与保留协作间取得了实质平衡。

## 架构防线的代价取舍

任何架构级防线都建立在明确的信任前提之上。MASIF <mark class="hl hl-mark">将提示词感染从依赖模型自觉的概率风险转化为可界定的确定性约束</mark>，其前提是可信计算基（Trusted Computing Base，TCB）完整可靠：系统配置（用户任务、系统提示词与工具描述）、底层大模型、信息流控制强制层，以及工具封装层的输出标签标注均需处于可信状态，且默认用户善意、受信任智能体在接触注入数据前不会主动越权。相应地，该架构的防护范围也有清晰边界：拒绝服务（Denial of Service）等可用性攻击不在覆盖之列；机密性方面仅提供显式保密保障，工具调用顺序或智能体间流量特征等隐式信道（Implicit Channel）与侧信道（Side Channel）仍处于开放状态。

落到工程实践，这套隔离机制伴随三项直接代价。首先，MASIF 取消了 FIDES 中的 `inspect` 工具——在多智能体场景下，一旦直接检视非受信任引用，上下文即被污染，后续消息便会重蹈“保留污点阻断协作、丢弃污点放任传播”的覆辙；代价则是凡需读取外部内容的环节，都必须预先定义沙箱输出模式。其次，模式边界默认放行布尔值、枚举与数值等低容量类型，每次跨边界传递的中位信息量虽仅 1–3 比特，但过长数组会显著放大泄漏面，因而需对数值上下界、精度和数组长度施加严格限制。最后，受信任智能体仍可能在不读取内容的前提下，将非受信任引用直接透传给带副作用的工具；堵住这条通道需为关键工具配置参数规则（如要求 `record_diagnosis` 的诊断参数必须可信），但此类规则也会拦截合法依赖外部数据的流程，仅适合部署在必须体现智能体独立决策的高危写入接口上。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">警惕不透明引用的盲传风险</strong></div>
  <p class="article-callout__body">即便特权上下文未接触恶意文本，智能体仍可能将带污点的引用直接喂给高危写入工具。工程落地时，必须为不可逆操作单独配置参数完整性规则，防止架构防线被旁路。</p>
</aside>

不同多智能体防御路线的核心取舍可归纳如下：


| 防御路线 | 核心机制与局限 | 协作效用与工程代价 | 适用场景 |
| :--- | :--- | :--- | :--- |
| 提示词级防御 | 依赖模型区分指令与数据，无确定性保障 | 易引发智能体过度怀疑，削弱协作 | 低风险、纯内部实验性编排 |
| 单智能体 IFC（保守模式） | 将全部跨智能体消息隔离为不透明引用 | 效用骤降（Massette 医疗套件仅 1.9%） | 几乎无需协作的强隔离任务 |
| 结构化协议（如 NLIP） | 统一消息字段格式，缺乏来源追踪 | 文本字段仍可原样透传攻击载荷 | 仅需规范通信格式的内部系统 |
| MASIF（含单工具参数规则） | 全局引用、属性污点追踪与模式边界 | 保留自由协作（医疗套件 62.9%），需维护模式与规则 | 涉外部数据且跨权限协作的生产系统 |

在多智能体系统选型时，防御深度应与权限跨度相匹配。只要流程中存在低权限智能体摄取外部非结构化文本、并与高权限执行智能体协作的路径，就需要在架构层引入跨边界信息流控制，再辅以紧凑的模式类型约束与关键写入接口的参数规则，在确定性隔离与协作效用之间取得务实平衡。
