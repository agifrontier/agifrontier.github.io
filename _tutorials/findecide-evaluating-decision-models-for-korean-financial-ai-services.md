---
layout: default
title: "FinDecide：韩国金融决策模型低延迟替代大模型的实证边界"
seo_title: "FinDecide：韩国金融决策模型低延迟替代大模型的实证边界"
description: "KakaoBank 金融科技实验室推出的 FinDecide 覆盖 12 个数据集与 20 款决策模型，在文本、图像与音频任务中系统量化了它与大模型的真实差距。"
arxiv_id: "2612.40210"
paper_published: "2026-12-24"
published_at: "2026-12-30T13:15:08.870022+08:00"
topics:
  - "行业应用"
tags:
  - "Decision models"
  - "FinDecide"
  - "Korean financial AI"
  - "Korean financial knowledge"
  - "LLMs"
  - "Multimodal evaluation"
related_tutorials:
  - "mm-vet-evaluating-large-multimodal-models-for-integrated-capabilities"
  - "a-multitask-multilingual-multimodal-evaluation-of-chatgpt-on-reasoning-hallucina"
  - "memarbiter-decision-time-memory-arbitration-for-long-horizon-llm-agents"
  - "zero-mem-zero-token-memory-operations-for-llm-agents"
---

<p class="paper-original-title" lang="en">FinDecide: Evaluating Decision Models for Korean Financial AI Services</p>

直接返回结构化选项与概率分布的决策模型正以低延迟优势切入金融 AI 场景，但其真实能力边界长期缺乏系统验证。KakaoBank 金融科技实验室推出的 FinDecide 覆盖 12 个数据集与 20 款决策模型，在文本、图像与音频任务中系统量化了它与大模型的真实差距。

> ArXiv 原文：https://arxiv.org/abs/2612.40210v1

## 自由文本的延迟代价

在金融 AI 服务的实际链路中，大量高频环节本质上是封闭集合的判定问题，譬如拦截短信钓鱼（Smishing）与有害提问、校验 RAG 检索文档是否充分，或复核金融计算过程有无错漏。工程上习惯用生成式大语言模型（LLM）统一承接这些任务，但在高并发线上环境中很快会遭遇两重阻力。一方面，<span class="hl hl-red">逐 Token 生成自由文本会带来可观的延迟代价</span>，一旦为了追求精度而开启推理模式，单次耗时往往会拉长数倍乃至数十倍；另一方面，模型输出容易出现格式漂移，哪怕提示词反复约束，仍可能夹杂冗余解释，迫使系统在下游额外挂载解析规则，甚至再调用一次 LLM 来抽取最终选项。

2026 年 9 月，TypeSafe AI 推出首个系统一模型（System One Model）Jev，为这一效率瓶颈提供了新解法。这类模型也被称为决策模型（Decision Model），绕开开放式文本解码，<span class="hl hl-blue">直接基于预设选项返回结构化判定结果与概率分布</span>。由于大幅压缩了生成耗时并消除了格式解析负担，Upstage、Together AI、Bespoke Labs、Fastino Labs 及 Microsoft、OpenAI、Google 等厂商迅速跟进，并将其能力拓展至图像与音频等多模态领域。在证据核验、风险评估与智能体工具路由等任务中，只要输入证据充分，决策模型便具备替代大模型的效率优势；不过，省略显式推演也伴随着固有短板，譬如难以应对复杂中间推理、所有选项均不成立时容易误选，以及倾向于依赖选项名称本身而非其严格定义。

尽管决策模型迭代迅猛，其在韩国金融业务中的适用边界仍缺乏系统实证。本土银行业务涉及大量韩语金融术语、多轮制度文档检索与本地化反欺诈场景，通用英文基准上的表现无法直接外推。开源、闭源乃至韩语专用决策模型究竟在哪些金融判定任务上能以更低延迟比肩前沿 LLM，又在哪些环节存在明显短板，需要依托贴近真实银行业务负载的数据集展开全面检验。

<img src="/images/2612.40210v1/fig_01.webp" alt="FinDecide 文本任务上的准确率与推理延迟权衡分布，对比各决策模型与大语言模型在精度及响应速度上的整体定位。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*FinDecide 文本任务上的准确率与推理延迟权衡分布，对比各决策模型与大语言模型在精度及响应速度上的整体定位。*

## 重构金融决策任务

仅靠通用分类题难以摸清决策模型在韩国金融业务中的真实能力，评测需要覆盖从合规风控到知识问答的完整链路。FinDecide 基准整合了 12 个数据集、21 项实验配置，其中 8 个来自 KakaoBank 金融科技实验室（Financial Tech Lab，FTL）自研数据，4 个取自公开韩语基准，按安全、可靠性、多模态泛化与金融理解四大维度展开。


| 评测维度 | 数据集与来源 | 核心决策任务 |
| --- | --- | --- |
| 安全 | KorSmishing、ExpGuardTest、FinHarmBench（FTL）；KoEVD、KOCOH（外部） | 短信钓鱼（smishing）、专业术语有害提问与回复、金融合规风险、伦理违规及语境仇恨言论 |
| 可靠性 | BankMathBench、K-FinHallu、KoBankIR（FTL） | 数值求解检错与定位、多轮 RAG 幻觉检测与分类、检索相关性及信息充分性判断 |
| 多模态泛化 | FENCE、DualEvasion（FTL） | 图文有害提问检测、财报电话会文本回避（归入文本评测）与语音置信度分类 |
| 金融理解 | KFinEval、Banking77-ko（外部） | 韩国金融时事五选一、77 类在线银行客户意图识别 |

这批数据大多沿用原始标注，但原本面向数值推理的 BankMathBench 与面向检索的 KoBankIR 经过了决策化改造。银行利息计算与产品对比场景极度依赖事后核验，BankMathBench 通过篡改原解的最终答案、替换为错误的推理过程或双项皆改，衍生出“错误检测”（判断过程或答案有误）与“错误定位”（区分全对、仅答案对、仅过程对或全错）两项任务。KoBankIR 则服务于 RAG 链路的前置把关：相关性判断借随机配对无关文档构造负样本；信息充分性判断针对多文档查询删去 1 至 2 篇相关文档（至少保留 1 篇），考察模型能否识破证据缺口。

为确保 20 款决策模型与对比大模型公平同场，评测在题型与耗时上做了严格对齐。决策模型常见真假判断（noul）、多选（choice）与评分（score）三种题型，且发挥随题型波动，因此所有任务（含二分类）<span class="hl hl-blue">统一采用零样本（zero-shot）下的 choice 题型</span>。由于预实验显示开启推理会使耗时增加数倍至数十倍，支持该开关的模型一律关闭推理（Mistral 5 Nano 设为最低档），大模型输出上限为 1,024 个 Token。开源模型在四张 NVIDIA GeForce RTX 5090 GPU 上本地实测，闭源模型经 API 调用，单条平均延迟（latency）包含网络开销。若大模型输出偏离格式，则由辅助模型提取选项，安全任务中的拒答计为“不安全”，最终以准确率与宏平均 F1（macro-F1）共同衡量效果。

## 文本评测分化

### 逼近前沿大模型

直觉上，把自由文本生成压缩为有限选项的概率输出，模型能力难免折损。但在 13 项韩语金融文本任务的零样本评测中（开源模型部署于四卡 NVIDIA GeForce RTX 5090 本地运行，闭源模型经 API 调用），头部开源决策模型的均分已经贴近前沿大模型。表现最优的 strands-decider-31B 与 KnowLine-31B 均拿下 84.8% 的平均准确率，距闭源榜首 Claude Opus 5（85.8%）仅差 1 个百分点；在类别不均衡场景下更见真章的宏平均 F1（macro-F1）走势一致，strands-decider-31B 录得 82.2%，紧咬 Claude Opus 5 的 84.1%，本地推理延迟却低得多。


| 模型 / 对比项 | 类别 | 13 项文本均值 | 关键特征 |
| :--- | :--- | :--- | :--- |
| Claude Opus 5 | 闭源前沿 LLM | 准确率 85.8% / macro-F1 84.1% | 综合上限最高，API 延迟较高 |
| strands-decider-31B | 开源决策模型 | 准确率 84.8% / macro-F1 82.2% | 逼近闭源均值，本地延迟显著更低 |
| KnowLine-31B | 开源决策模型 | 准确率 84.8% | 与前者并列均分第一，但仅领跑 1 项任务 |
| pplx-decider 对 clef | 同底座微调（Qwen3.8-27B） | 较基座 +7.5pp 对 +0.6pp | 决策微调增益悬殊，取决于数据与任务契合度 |

相较各自基座 LLM，开源决策模型<span class="hl hl-green">普遍带来 0.6 至 8.9 个百分点的准确率增益，延迟则持平或更低</span>。不过，换上决策输出形式并不等于稳赚不赔。同样基于 Qwen3.8-27B 微调，pplx-decider 向上拉升 7.5 个百分点，clef 却只多出 0.6 个百分点。这种悬殊落差表明，微调数据配比与目标任务的匹配程度，比参数规模更能左右最终收益。

### 知识密集型短板

均分接近很容易掩盖任务维度的剧烈分化。在 13 项文本任务中逐一对比最优决策模型与最优 LLM，双方战绩为 5 胜 1 平 7 负，单项分差横跨 -3.1 至 +6.7 个百分点。没有任何一款决策模型能通吃全局，即便是均分并列第一的 strands-decider-31B 与 KnowLine-31B，各自也仅在 1 项任务中拿到头名。

<img src="/images/2612.40210v1/fig_02.webp" alt="各文本任务上最优决策模型与最优大语言模型的准确率分差对比，正值代表决策模型占优，直观反映任务维度的能力分化。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*各文本任务上最优决策模型与最优大语言模型的准确率分差对比，正值代表决策模型占优，直观反映任务维度的能力分化。*

顺着胜负分布往下看，能力边界相当清晰。只要输入上下文已经备齐判断依据，决策模型往往游刃有余。除了 Banking77-ko 这类常规意图分类，在 BankMathBench 数值解题纠错与 KoBankIR 检索信息充分性判定上，决策模型同样压过 LLM——<mark class="hl hl-mark">答案可借由核对已有证据直接推导时，省去自由推理链并不会拖累精度</mark>。

一旦脱离证据自洽的舒适区，短板便会暴露。在考察韩国金融时事的 KFinEval 上，绝大多数决策模型明显落后于闭源 LLM，仅有 Gemini Decision 2 能够追平。而在 K-FinHallu 多轮 RAG 幻觉检测中，输入长度中位数跃升至约 4,700 个 Token（其余任务普遍不足 650 个 Token），决策模型与 LLM 的准确率同步承压。当任务高度依赖模型内化的领域知识，或需跨越超长上下文做多轮整合时，决策模型的结构化优势便会明显收敛。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">决策模型的文本能力边界</strong></div>
  <p class="article-callout__body">决策模型擅长证据自洽的闭卷核验，此时省去推理链并不损精度；但面对依赖内化知识或超长多轮上下文的任务，其优势会迅速收窄，且收益高度取决于微调数据匹配度而非单纯堆参数。</p>
</aside>

## 多模态优势收敛

决策模型在纯文本任务中展现出的低延迟与高精度平衡，一旦延伸到图像和音频等多模态金融场景，实际优势便明显收敛。

### 图文跨语种落差

在涵盖 500 条韩英双语样本的金融图文安全基准 FENCE 上，闭源阵营的差距依然很小：Gemini Decision 2 达到 98.2% 的准确率，逼近最优大模型 Claude Opus 5 的 99.2%。但下沉到开源部署时，局面发生反转。速度最快的开源决策模型 hdatf-Decision-ko 仅录得 87.2% 的准确率和 0.139 秒单条延迟，两项指标均落后于同为开源的通用视觉语言模型（Vision-Language Model, VLM）Gemma-4-12B-it（91.4%、0.124 秒）。整体来看，开源决策模型在图文任务上<span class="hl hl-red">不仅精度不及 Gemma-4 系列，也未能建立起稳定的延迟优势</span>。

跨语种对比进一步放大了图文场景的短板。在纯文本任务中，语种切换带来的波动相当克制：ExpGuardTest 上决策模型的韩语均值仅比英语低 2.6 个百分点，BankMathBench 两项任务的差异更在 1 个百分点以内，整体差距不足 3 个百分点；且韩语专用决策模型在韩语金融任务上并未表现出稳定优势。可换到 FENCE 图文场景后，所有参评模型（包括韩语专用模型）的英语表现均优于韩语，<span class="hl hl-red">决策模型的韩语平均准确率较英语骤降 8.3 个百分点</span>，大模型更是暴跌 11.6 个百分点。这意味着多模态决策模型落地前，必须在目标语种上做独立验收，不能直接套用英文基准结论。

### 语音置信度瓶颈

音频模态的实用化门槛更为突出。DualEvasion 音频任务基于 505 组财报电话会问答录音，要求模型从高管语调中判断其自信程度。实测中，全部参评决策模型与音频大模型的准确率均未跨过 78.6% 的多数类基线，评测只能转而按 macro-F1 排序。在这一指标下，音频决策模型 Decibel 以 60.7% 拔得头筹，略高于最优音频大模型 GPT-Audio 的 58.5%，另一款决策模型 clef-omni 也以 58.1% 紧随其后。


| 任务（模态） | 对比模型（大模型 / 决策模型） | 核心指标 | 单条延迟 |
| --- | --- | --- | --- |
| FENCE 闭源（图像） | Claude Opus 5 / Gemini Decision 2 | 准确率 99.2% / 98.2% | API 调用 |
| FENCE 开源（图像） | Gemma-4-12B-it / hdatf-Decision-ko | 准确率 91.4% / 87.2% | 0.124s / 0.139s |
| DualEvasion（音频） | GPT-Audio / Decibel | macro-F1 58.5% / 60.7% | 未同口径测速 |

不过，GPT-Audio 等部分音频大模型成绩引自既有评测，缺乏本地同口径的延迟对照；加之图像与音频模态目前各自仅覆盖单个数据集，决策模型在多模态金融业务中的真实可用边界，仍有待在更丰富的图文单据与客服语音场景中继续验证。

## 生产选型边界

### 对决专项护栏模型

在金融 AI 系统中，安全过滤长期由轻量的护栏模型（Guardrail Model）承担。在 5 项覆盖金融与通用风险的输入安全评测中，决策模型、前沿 LLM 与护栏模型的头部均值几乎持平，但延迟与细分能力分化明显：


| 模型类别 | 代表模型 | 5 项安全均值 | 平均延迟 | KOCOH 准确率 | 典型误判倾向 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 决策模型 | torchcast-31B | 84.6% | 0.117s | 86.5% | 极少误拦安全输入，漏检 30%–50% 风险 |
| 前沿 LLM | Claude Opus 5 | 84.5% | 0.725s | 92.2% | 复杂语境最稳健，端到端耗时最高 |
| 护栏模型 | genguard-1.0-light | 84.4% | 0.045s | 75.3% | 风险漏检更少，但对安全输入误杀偏多 |

受惠于更小的参数规模，genguard-1.0-light 的单条耗时低至 0.045 秒，即便附加任务专属策略，平均准确率波动也不足 0.5 个百分点。具体到任务层面，护栏模型在 FinHarmBench（96.7%）与有害回复检测（类最优 96.5% 对决策模型最优 93.7%）上优势突出，但面对依赖语境的 KOCOH 仇恨言论仅得 75.3%。两者的容错边界正好互补：<mark class="hl hl-mark">决策模型更适合覆盖多元语境风险，护栏模型则长于高吞吐专项拦截</mark>。

<img src="/images/2612.40210v1/fig_03.webp" alt="五项输入安全评测中决策模型、大语言模型与护栏模型的对比，左侧为平均准确率与延迟权衡，右侧呈现各类模型在单项任务上的最优表现。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*五项输入安全评测中决策模型、大语言模型与护栏模型的对比，左侧为平均准确率与延迟权衡，右侧呈现各类模型在单项任务上的最优表现。*

### 金融场景分层选型

综合全维度实测，单一架构难以通吃金融业务的全部判定场景，工程落地更适合按任务特征分层选型：

- **新任务与常规低延迟判定**：针对意图分类、检索评估、数值纠错等证据充分的文本任务，决策模型零样本即逼近前沿 LLM 且原生输出结构化选项，适合作为低延迟起步方案。
- **高吞吐专项安全拦截**：金融违规提问与有害回复过滤优先交由护栏模型处理，以极低延迟换取更高的风险召回率。
- **知识密集与高精度长上下文**：涉及韩国本土金融知识、数千 Token 级多轮幻觉审查及跨语种图文任务时，仍需依赖前沿 LLM 或定向微调补齐短板。

若进一步利用决策模型输出的概率值做置信度分流，还需在目标任务上单独核验预期校准误差（Expected Calibration Error, ECE）。实测表明<span class="hl hl-red">高准确率并不自动保证校准可靠</span>（譬如 KoEVD 平均 ECE 高达 0.189），唯有校准过关后，概率阈值才能稳妥接入生产链路。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">分层落地与上线校准建议</strong></div>
  <p class="article-callout__body">生产环境宜按负载特征分层编排：高频专项拦截交由轻量护栏模型，多元语境核验引入决策模型，复杂推演保留给大模型。若要基于输出概率做自动分流，上线前务必在目标任务上独立核验校准误差。</p>
</aside>
