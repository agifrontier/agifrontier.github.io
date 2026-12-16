---
layout: default
title: "CAMEL 架构解析：面向扩展定律的多智能体演化底座"
seo_title: "CAMEL 架构解析：面向扩展定律的多智能体演化底座 | CAMEL Framework"
description: "开源项目 CAMEL 围绕四项核心原则构建模块化基础设施，试图为探索智能体扩展定律提供统一的工程底座。大语言模型在单轮问答和代码生成上逐渐成熟后，工程界很自然地转向了多智能体系统（Multi-Agent System）。"
arxiv_id: "2612.18082"
paper_published: "2026-12-11"
published_at: "2026-12-16T13:15:08.830475+08:00"
topics:
  - "AI Agent"
tags:
  - "Agent Scaling Laws"
  - "CAMEL"
  - "Code-as-Prompt"
  - "Evolvability"
  - "Modular Agent Components"
  - "Multi-Agent Systems"
related_tutorials:
  - "relative-scaling-laws-for-llms"
  - "ai-agent-systems-architectures-applications-and-evaluation"
  - "uncovering-scaling-laws-for-large-language-models-via-inverse-problems"
  - "towards-a-science-of-scaling-agent-systems"
---

<p class="paper-original-title" lang="en">CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications</p>

多智能体系统的能力边界正从单一模型的参数规模，延伸至智能体数量、环境丰富度及持续演化三个维度。开源项目 CAMEL 围绕四项核心原则构建模块化基础设施，试图为探索智能体扩展定律提供统一的工程底座。

> ArXiv 原文：https://arxiv.org/abs/2612.18082v1

## 智能体扩展的瓶颈

大语言模型在单轮问答和代码生成上逐渐成熟后，工程界很自然地转向了多智能体系统（Multi-Agent System）。依靠角色分工、多视角校验与工具调用，多个智能体协同往往能解决单个模型难以应对的长程复杂任务。不过，当诉求从“跑通一个演示流程”转向“构建大规模、可自演化的智能体系统”时，现有工具链的架构瓶颈便凸显了出来。

当前主流的多智能体框架大多围绕推理期（Inference-time）的固定流水线设计。譬如，LangGraph 侧重用状态机显式编排控制流，AutoGen 擅长多智能体间的结构化对话协作，LlamaIndex 主攻检索增强场景，Smol Agent 则主打轻量级的执行循环。这些方案在智能体数量有限、步骤边界清晰的场景里开发效率很高；但只要面对运行时动态调度，或是需要统筹更大规模的智能体群体，它们就显得力不从心——既缺乏原生的动态任务分配机制，也缺少支撑大规模并发通信与资源管理的底层抽象。

而在持续学习这一侧，社区虽然发展出 AReaL、Seer 等面向智能体的强化学习（Reinforcement Learning, RL）框架，支持通过多轮交互微调模型，但它们普遍将推演采样（Rollout）直接耦合在训练循环内部。这种紧耦合设计在纯文本推理或简单数学题上尚可运转，一旦引入复杂的外部工具依赖、网页交互或容器化沙盒执行，<span class="hl hl-red">耗时的环境交互就会直接阻塞训练流水线</span>，导致算力成本和工程复杂度急剧攀升。


| 框架类别 | 代表项目 | 核心侧重 | 规模化与演化瓶颈 |
| :--- | :--- | :--- | :--- |
| 编排与对话框架 | LangGraph、AutoGen | 状态机控制流、多角色对话 | 偏重推理期固定流水线，缺乏运行时动态调度与大规模协作机制 |
| 检索与轻量框架 | LlamaIndex、Smol Agent | 检索增强、轻量执行循环 | 面向小规模确定性链路，缺少多智能体资源管理与数据回流能力 |
| 耦合式 RL 框架 | AReaL、Seer | 多轮推理强化学习微调 | Rollout 耦合于训练循环，遇复杂工具依赖与容器沙盒时开销剧增 |

跳出推理流水线与训练脚本相互割裂的现状，CAMEL 的设计动机很明确：搭建一套专门用于探索智能体扩展定律（Scaling Laws of Agents）的研究与工程底座。经典的大模型扩展定律围绕参数规模与训练数据展开，而在智能体层面，<mark class="hl hl-mark">系统能力的跃升取决于三个维度的协同扩展</mark>——其一是**智能体规模**，通过扩大协作群体的数量，让群体智能在分工与交互中自然涌现；其二是**环境多样性**，将智能体的活动场域从传统的数学和代码题，拓宽到通用计算机操作、深度检索等真实数字环境；其三是**持续演化**，借助与训练框架解耦的异步推演、合成数据生成以及环境反馈闭环，使智能体在长期交互中不断迭代自身状态与策略。基于这三项判断，CAMEL 重新梳理了从单智能体抽象到多智能体协作的整套架构。

<img src="/images/2612.18082v1/fig_04.webp" alt="CAMEL 强化学习环境与外部训练框架的解耦架构，将环境交互推演从模型训练循环中剥离，以支撑复杂工具调用与持续演化。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*CAMEL 强化学习环境与外部训练框架的解耦架构，将环境交互推演从模型训练循环中剥离，以支撑复杂工具调用与持续演化。*

## 单智能体抽象

要支撑多智能体系统的规模化演化，前提是把单个智能体抽象得足够解耦。在 CAMEL 中，单智能体以 `ChatAgent` 为核心，围绕模型推理、上下文记忆与工具执行三大支柱构建，其底层贯穿了四项设计原则。

### 四项设计原则

传统智能体脚本常将提示词、模型接口与业务逻辑硬编码在一起，一旦更换模型或拉长任务周期，维护成本便会陡增。CAMEL 从架构层面确立了四项核心原则，将智能体视为可长期运行、持续调优的软件实体：


| 设计原则 | 英文原名 | 核心机制与架构落点 |
| :--- | :--- | :--- |
| 可演化 | Evolvability | 依托环境交互与合成数据，经监督微调或强化学习持续更新能力 |
| 可扩展 | Scalability | 面向百万级规模设计，保障高并发下的协同通信与资源调度效率 |
| 状态化 | Statefulness | 将上下文视为状态转移过程，以动态记忆替代无状态对话拼接 |
| 代码即提示词 | Code-as-prompt | 用代码结构、类型注解与注释充当隐式提示词，兼顾人机可读性 |

在这些原则约束下，`ChatAgent` <span class="hl hl-blue">将推理循环与底层依赖彻底解耦</span>。模型层通过 `BaseModelBackend` 屏蔽不同厂商的流式语义、工具调用格式与 Pydantic 结构化输出差异，同时集中处理 Token 计数、重试及 Langfuse 观测；开发者经由统一入口 `ModelFactory.create`，即可无缝切换 OpenAI、Anthropic、Gemini 以及 Ollama、vLLM 本地部署在内的 40 余种模型。工具层以 `FunctionTool` 封装可调用函数，即便省略手动定义，框架也能依据函数签名、类型注解与文档字符串自动推导 Pydantic 工具模式并经 `jsonschema` 校验；执行时将模型返回的调用解析为 `ToolCallRequest` 按名分发（内部工具本地执行并写回记忆，外部工具交回宿主），多个工具还可通过 `BaseToolkit` 打包复用。

### 状态化上下文管理

理顺模型与工具的解耦后，单智能体在长程交互中仍面临另一重障碍：冗余对话与偏题输出会迅速<span class="hl hl-red">挤占有限的上下文窗口，引发推理退化</span>。CAMEL 借助可组合的记忆模块与上下文工程来抑制这一问题。

底层存储采用积木式组装：`VectorDBBlock` 提供统一接口对接 Neo4j、Chroma、Qdrant 等后端，支持对历史交互进行语义检索；面对 Token 上限时，`ScoreBasedContextCreator` 依据相关性评分算法动态筛选高价值片段。这些基础模块可自由组装为面向语义检索的 `VectorDBMemory`，或支持跨会话持久化的 `LongtermAgentMemory`。

在此基础上，框架引入两项上下文优化手段。其一是上下文摘要（Context Summarization），在对话膨胀时主动提炼可复用的关键事实，剔除噪音并保留任务主线；其二是 `WorkflowMemoryManager` 维护的工作流记忆，将重复性任务的解题策略——涵盖角色名、任务描述、执行步骤及所用工具——按角色归档为 Markdown 文件供后续复用。最终，记忆检索、工具注入、模型推理与状态写回全部收口于 `ChatAgent` 的 `step`/`astep` 迭代接口，为上层多智能体协同打下标准化的执行底座。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">解耦与记忆是演化的前提</strong></div>
  <p class="article-callout__body">单智能体抽象并非简单的接口封装，而是通过屏蔽模型差异、压降上下文噪声与沉淀工作流经验，把脆弱的提示词脚本转化为可长期观测、可跨会话复用的标准化执行单元。</p>
</aside>

## Workforce 引擎

单个 `ChatAgent` 虽然具备完整的推理与工具调用能力，但面对目标模糊、路径无法提前穷举的复杂任务时，单智能体的上下文容量与视角往往捉襟见肘。传统框架多依赖静态控制流，一旦运行期出现意外分支便难以自我修复。CAMEL 为此引入了协作引擎 Workforce，将多智能体编排抽象为初始化、工作单元注册与任务处理三个阶段，并通过同步的 `process_task` 与异步的 `process_task_async` 接口屏蔽底层交互细节。

任务启动后，Workforce 围绕<span class="hl hl-blue">树状任务图（Tree-Structured Task Graph）</span>与异步通信通道（Asynchronous Communication Channel）运转。内置的 `TaskAgent` 负责将原始需求层级拆解为子任务，`Coordinator` 则依据能力描述将子任务匹配并派发给合适的工作单元。工作单元支持两种形态：可借助智能体池复用的单智能体，以及由用户与助手两个 `ChatAgent` 构成的角色扮演单元（Role-Playing Unit），后者尤其适合辩论、头脑风暴等需要多视角碰撞的任务。各单元通过监听异步通道领取任务、发布结果，并可按需开启共享记忆同步状态。

<img src="/images/2612.18082v1/fig_01.webp" alt="Workforce 多智能体协作架构，通过树状任务拆解、异步通信通道与调度协调机制，实现子任务的动态派发与容错接管。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*Workforce 多智能体协作架构，通过树状任务拆解、异步通信通道与调度协调机制，实现子任务的动态派发与容错接管。*


| 核心角色 / 单元 | 主要职责 | 运行期动态机制 |
| :--- | :--- | :--- |
| `TaskAgent` | 层级任务拆解 | 子任务失败时触发递归拆分，动态扩展任务树 |
| `Coordinator` | 能力匹配与调度 | 按专长派发子任务，故障时重新指派 |
| 工作单元 | 执行具体子任务 | 监听异步通道读写结果，支持单智能体池复用 |
| 新工作单元模板 | 兜底扩容与容错 | 失败超出阈值后，动态实例化新智能体接管 |

区别于静态流水线遇错即停的做法，Workforce 将容错机制直接嵌入调度循环。子任务受挫时，系统会依次尝试重试、重新规划或转派给其他工作单元，必要时由 `TaskAgent` 递归细化；若累计失败次数越过预设阈值，引擎便依据内置模板<span class="hl hl-green">动态实例化新智能体接管任务，维持整体执行的鲁棒性</span>。随着叶子节点陆续完成，各子任务的输出沿任务树自底向上渐进聚合，最终汇总为完整结果交付用户，同时保留详尽的执行日志以便追踪。

## 接入真实环境

单智能体抽象与 Workforce 编排解决了推理和调度问题，不过智能体要真正落地现实任务，还需要稳定可靠的外部工具协议、受控执行沙盒以及多模态环境感知能力。CAMEL 在基础组件层为此补齐了从协议互通到环境交互的完整链路。

### 双向 MCP 集成

模型上下文协议（Model Context Protocol, MCP）以客户端-服务端架构统一了 AI 应用访问外部工具的方式。CAMEL 对其采取了双向集成策略，同时承担协议的消费端与服务端角色。

在消费端，开发者只需在 JSON 配置的 `mcpServers` 字段中列出目标服务，`MCPToolkit` 便会自动建立连接、拉取工具模式，并将远程接口映射为原生工具，智能体在单步迭代中即可直接调用，无需编写胶水代码。面对运行期工具缺口，`PulseMCPSearchToolkit` 支持从在线注册表检索服务，`MCPAgent` 则可跨多个注册表查询并返回可安装选项与配置指引，实现工具的动态发现。

在服务端，任意 CAMEL 工具包都能通过 `toolkit.mcp.run(mode)` 启动为标准 MCP 服务。更进一步，由于部分工具包内部本身包含智能体推理逻辑，CAMEL 提出了 Agent-as-MCP 机制，<span class="hl hl-blue">能够将完整的角色扮演或推理智能体直接导出为 MCP 服务</span>。这样一来，Claude Desktop 等外部宿主只需通过标准 JSON-RPC 协议，即可把一个具备多步规划能力的智能体当作普通工具来调用。

### 多模态执行工具链

面对代码执行、网页操作与异构信息获取三类典型场景，CAMEL 分别提供了针对性的基础组件。

在代码执行层面，多态代码执行工具包通过统一解释器接口对外暴露 `execute_code` 与 `execute_command` 两个核心方法（自动封装为 `FunctionTool` 且可导出为 MCP 工具），底层覆盖 6 种隔离级别各异的沙盒后端，支持在本地与云端运行时之间无缝切换：


| 隔离层级 | 后端实现 | 支持语言与安全边界 |
| :--- | :--- | :--- |
| 进程内 | `internal_python` | Python；基于抽象语法树（AST）的静态安全校验 |
| 本地进程 | `subprocess` | Python、Bash、R；操作系统级进程隔离 |
| 容器与内核 | `docker`、`jupyter` | 前者额外支持 Node.js/JS 容器隔离，后者提供交互式内核 |
| 云端沙盒 | `e2b`、`microsandbox` | 远程托管隔离环境，适配高风险代码执行 |

为防止智能体越权操作，工具包还内置了可配置的导入白名单（限制可用模块）与 `action_space` 动作空间约束，将可调用函数严格收口在预定义集合内。

在网页交互层面，`HybridBrowserToolkit` 采用 Python 与 TypeScript 混合架构并通过 WebSocket 通信：Python 侧保留简洁的智能体开发体验，TypeScript 侧则直接在浏览器内访问文档对象模型（Document Object Model, DOM）并执行页面脚本，省去跨进程序列化开销。该工具包共提供 23 个专用工具，并融合文本与视觉双模态感知：文本侧的 `browser_get_snapshot` 基于 Playwright 的 `_snapshotForAI()` 接口，自动计算动态元素的快照差分（Snapshot Diff）并支持视口过滤，大幅压缩 Token 消耗；视觉侧的 `browser_get_som_screenshot` 通过单次脚本注入完成标记集合（Set-of-Mark, SoM）标注与遮挡检测，规避了传统协议下的坐标偏移问题。针对动态页面节点易失效的难题，工具包会在每次交互前后对比快照结构，自动恢复陈旧的元素引用。

<img src="/images/2612.18082v1/fig_02.webp" alt="CAMEL 浏览器自动化架构，采用混合双端协同与通信链路直接操控页面 DOM，为智能体提供稳定的网页环境感知与交互能力。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*CAMEL 浏览器自动化架构，采用混合双端协同与通信链路直接操控页面 DOM，为智能体提供稳定的网页环境感知与交互能力。*

在环境感知与知识接入层面，`camel.loaders` 内置 10 余种加载器以覆盖 20 多种文件与网页格式，集成 MistralReader（OCR）、MarkItDownLoader、UnstructuredIO 以及 Firecrawl、Crawl4AI 等采集工具，将非结构化输入统一转为模型可读文本。下游由模型无关的 `camel.embeddings`（兼容商业 API 与本地 SentenceTransformers）与 `camel.retrievers` 承接，通过 `AutoRetriever` 灵活组合 `HybridRetriever`（以倒数排名融合 Reciprocal Rank Fusion, RRF 结合稠密向量检索与 BM25 关键词匹配）及 `CohereRerankRetriever` 重排组件，为智能体构建稳定的外部知识通道。

## 架构选型考量

评判一套多智能体框架的工程价值，最终要落到真实负载与研发闭环上。围绕跨领域能力验证，CAMEL 已在信息检索（如 PopQA）、工具调用（APIBank）、网页浏览（BrowseComp、GAIA）以及软件工程、机器人、医疗等 30 余项基准与应用中完成实证。比起常规的推理期编排，它更具辨识度的价值落在数据与演化闭环：生态项目 Loong 依托多智能体协作与弱验证器（Weak Verifier）批量合成长思维链数据，为可验证奖励的强化学习提供训练语料；而 Gym 风格的 `SingleStepEnv`、`MultiStepEnv` 及独立环境管理服务，将多轮 rollout 推理从 AReaL、rLLM、Verl、Slime 等强化学习框架中剥离，把复杂工具依赖与容器执行卸载到独立工作节点，<span class="hl hl-green">在不改动训练算法的前提下缓解了训练期瓶颈</span>。

不过，这套面向全生命周期的完备设计同样伴随显性的工程代价。在调度层面，Workforce 的异步通信通道、递归拆分与动态扩容机制虽提升了长程任务的容错率，却<span class="hl hl-red">降低了执行路径的确定性，状态追踪与异常复现远比静态流水线棘手</span>。在基础设施层面，隔离与感知的运维成本也很实在：`DockerRuntime` 需在容器内注入 FastAPI 服务通过 HTTP RPC 维护工具状态，`LLMGuardRuntime` 会为高危调用叠加额外的风控推理延迟；`HybridBrowserToolkit` 则要求同时维护 Python 与 TypeScript 双栈及 WebSocket 链路。面对边界简单的任务，搭起整套底座显然过重。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">警惕异步调度与运维溢价</strong></div>
  <p class="article-callout__body">动态拆分与自愈能力以牺牲路径确定性为代价，叠加容器 RPC、风控延迟与双栈浏览器链路，排障门槛显著抬高。若任务边界清晰、无需持续 RL 演化，切忌过度引入重型底座。</p>
</aside>

因此，架构选型应紧扣任务的确定性与演化诉求，对号入座：


| 典型应用场景 | 优先选型参考 | 核心考量与 CAMEL 的适用边界 |
| :--- | :--- | :--- |
| 轻量执行循环与快速原型 | Smol Agent | 抽象极简、启动成本低；若仅需单智能体常规工具调用，CAMEL 的状态管理与沙盒体系偏重 |
| 检索增强与知识库问答 | LlamaIndex | 索引与检索管线成熟；仅当涉及多角色校验重试或知识图谱混合推理时，才值得引入 CAMEL |
| 确定性控制流与固定对话编排 | LangGraph / AutoGen | 显式状态图与结构化对话便于审计复现；适合路径固定、无需运行时动态派发与扩容的流水线 |
| 真实环境交互与大规模演化实验 | CAMEL | 原生打通 Workforce 动态调度、双向 MCP、多级沙盒与解耦式 RL rollout，适合 GUI 自动化（OWL）、百万级群体模拟（OASIS）及数据合成闭环 |

当团队的核心诉求停留在构建稳定可控的推理流水线时，轻量化或显式控制流框架更具性价比；只有当业务真正迈向复杂环境交互、动态多智能体协作乃至“数据合成—强化学习”持续演化阶段，CAMEL 在架构深度与部署复杂度上的前期投入才算物有所值。
