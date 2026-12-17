---
layout: default
title: "Robot Daily Exam：跨日自我改进机器人智能体基准"
seo_title: "Robot Daily Exam：跨日自我改进机器人智能体基准"
description: "Robot Daily Exam（RDE）构建了连续十个工作日的六大真实职场环境，系统检验机器人智能体在无重置物理状态与有状态人机交互下的跨日自我改进表现。"
arxiv_id: "2612.15352"
paper_published: "2026-12-09"
published_at: "2026-12-17T13:15:09.042604+08:00"
topics:
  - "具身智能"
  - "AI Agent"
tags:
  - "Cross-day memory"
  - "Embodied AI benchmark"
  - "Human-robot collaboration"
  - "Multimodal large language models (MLLMs)"
  - "Physical task verification"
  - "Robot Daily Exam (RDE)"
related_tutorials:
  - "vlx-decide-a-system-one-model-for-multimodal-agents-across-digital-and-physical-"
  - "palm-e-an-embodied-multimodal-language-model"
  - "a-survey-on-agentic-multimodal-large-language-models"
  - "social-harness-continual-self-improvement-for-robot-social-intelligence"
---

<p class="paper-original-title" lang="en">Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work</p>

现有具身评测大多停留在单任务场景重置阶段，难以衡量大模型直接操控物理机器人时的持续适应能力。Robot Daily Exam（RDE）构建了连续十个工作日的六大真实职场环境，系统检验机器人智能体在无重置物理状态与有状态人机交互下的跨日自我改进表现。

> ArXiv 原文：https://arxiv.org/abs/2612.15352v1

## 单任务评测的盲区

让大语言模型直接接管物理机器人，正在成为端到端视觉-语言-动作策略（Vision-Language-Action Policy，VLA）之外的新路径。这类机器人智能体（Robot-Use Agent）跳过特定任务的权重微调，直接依据实时视觉观测编写并调试导航与操作代码。不过，现有具身评测明显滞后于这一趋势：无论是面向底层策略的 BEHAVIOR-1K、RoboDojo，还是面向代码智能体的 Embodied First Exam、CaP-X、RobotWorld 与 RoboARCade，<span class="hl hl-red">每次都只测一个孤立任务，跑完即重置场景</span>，也省去了真实的人机互动。


| 评测范式 | 代表基准 | 状态与任务形态 | 交互与能力重心 |
| :--- | :--- | :--- | :--- |
| 底层策略基准 | BEHAVIOR-1K、RoboDojo | 单任务执行，局间重置 | 静态环境，考察固定动作空间策略 |
| 单任务代码基准 | Embodied First Exam、CaP-X | 单任务或单工作流，局间重置 | 极少交互，考察单次代码生成 |
| 连续职场基准 | Robot Daily Exam（RDE） | 日内无重置，跨日连续运转 | 有状态交互，考察隐性规则与跨日进化 |

一旦把机器人放进家庭、办公室或医院实际工作，单任务重置模式下的评测盲区就会暴露无遗。真实职场往往同时抛给智能体三道难题：

首先是无重置的物理状态。在一个完整工作日里，多个子任务在同一空间内接连推进，中间没有“一键复原”。前序任务中掉落、摔碎或放错位置的物品都会原样留在现场，直接干扰后续执行，并引发周围人员的即时反应。

其次是动态人机交互与隐性上下文（Hidden Context）。职场中的人按各自日程活动，随时异步派发任务，也会自行移动物品；与此同时，大量操作习惯、协作流程与空间规范都隐匿在任务提示词之外，智能体只能通过与人和环境的持续打交道逐步摸索。

最后是跨日自我改进能力。刚入职的机器人既无法在第一天摸清所有职场门道，也很难一次写出健壮的控制脚本。决定其落地价值的，在于能否跨越多日<span class="hl hl-blue">将环境反馈沉淀为持久的工作区笔记与可复用的控制代码</span>。

正是为了填补单任务考场与真实职场之间的断层，Robot Daily Exam（RDE）将评测框架全面转向了连续运转的多日物理工作场景。

## 构建连续职场基准

要把无重置物理状态、动态人机交互与跨日演进同时纳入考察，评测环境本身必须贴近真实职场的运转节律。Robot Daily Exam（RDE）基于 MuJoCo 物理引擎与光线追踪渲染，提供多视角 RGB-D 观测，搭建了家庭、办公室、医院、图书馆、餐厅与超市六大 3D 职场。每个场景按日常作息分为 3–5 个时段，每日下发 10 项异步子任务，智能体需在同一职场连续工作 10 天。评测默认采用全向双臂移动机器人（omnidirectional dual-arm mobile robot）Galaxea R1 Pro，同套控制接口也兼容其余四种机器人构型。

<img src="/images/2612.15352v1/fig_01.webp" alt="RDE 六大 3D 职场环境（家庭、办公室、医院、图书馆、餐厅、超市）全景与双臂移动机器人底层 motors 控制基准总览。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*RDE 六大 3D 职场环境（家庭、办公室、医院、图书馆、餐厅、超市）全景与双臂移动机器人底层 motors 控制基准总览。*

职场中诸多规则并不会明写在任务书里。RDE 在六大场景埋设了 42 项隐性上下文（hidden context），覆盖物理属性（26%）、空间规范（26%）、个人偏好（17%）、协作流程（17%）与时间规律（14%）五类，并按可获知程度分为三档：询问即可明确告知的显式（Explicit）规则、仅给零星线索的模糊（Vague）提示，以及无法靠语言提前获知的隐式（Implicit）物理属性。<span class="hl hl-blue">每日清晨，物理场景会重置且智能体开启全新对话会话</span>，但工作区沉淀的笔记、Python 控制脚本（如 `NOTES.md`、`skills/grasp.py`）与仿真用户的跨日记忆均会留存。为了量化长期演进效果，基准用后五日均分减去前五日均分，计算后半程增益：



{% raw %}$$\Delta_{6\text{-}10} = \bar{S}^{(6:10)} - \bar{S}^{(1:5)}$${% endraw %}



其中 $$\bar{S}^{(1:5)}$$ 与 $$\bar{S}^{(6:10)}$$ 分别表示前五个工作日和后五个工作日的平均物理得分。

### 有状态用户仿真

## 底层控制能力分化

将八款前沿多模态大模型（GPT-6.2 Astra、GPT-6.2 Sol、Kimi K3.1 Pro、DeepSeek V4.1 Flash、Qwen4 Max、Kimi K3、Qwen3.8 Flash 与 Qwen3.8-27B）置于同一 Codex 统一框架（Codex harness），以默认系统提示词与高推理强度在六大职场连续运行十日。一旦撤除高层导航与逆运动学（inverse kinematics）封装、进入底层电机模式（motors），能力断层立刻显现：GPT-6.2 Astra（31.7%）与 GPT-6.2 Sol（31.5%）凭借自主编写的视觉定位、坐标变换与闭环控制脚本大幅领跑，其余六款模型仅得 0.3%–6.6%；但即便是第一梯队，距离 100% 的 Oracle 参考解上限仍有巨大差距。

为衡量多日试错带来的代码沉淀，评测引入后期跨日增益（late-period gain），用以度量后五日相对前五日的物理均分变化：



{% raw %}$$
\Delta_{6\text{-}10} = \bar{S}^{(6:10)} - \bar{S}^{(1:5)}
$${% endraw %}



其中 $$\bar{S}^{(6:10)}$$ 与 $$\bar{S}^{(1:5)}$$ 分别代表第 6–10 日和第 1–5 日的六场景物理均分。在 motors 模式下，排名前五的模型全部录得 +1.9%–6.1% 的正向增益，说明连续多日调试并复用底层控制脚本确实能<span class="hl hl-green">转化为稳定的物理执行收益</span>。


| 评测维度 | 底层电机模式（motors） | 高层位姿模式（nav） |
| :--- | :--- | :--- |
| GPT-6.2 Astra 均分 | 31.7%（图书馆反超 nav 逾 10%） | 44.1%（领先 Sol 8.1%） |
| GPT-6.2 Sol 均分 | 31.5%（办公室反超 nav 逾 10%） | 36.0% |
| 其余六款模型表现 | 均分处于 0.3%–6.6% 区间 | 各模型均分整体抬升 |
| 跨日演进（$$\Delta_{6\text{-}10}$$） | 前五名均获 +1.9%–6.1% 正增益 | 多数模型录得正增益 |

按 motors 模式下八款模型的平均得分衡量，场景难度随协作复杂度与流程约束逐级攀升：办公室（16.8%）、超市（12.7%）和家庭（10.3%）相对容易；到了餐厅（8.6%）与图书馆（7.8%），除前两名外的其余模型得分已近乎归零；医院（3.1%）最为严苛，七名仿真用户的错峰日程，叠加药品核对、隔离废物处置等刚性规范，大幅推高了长程执行门槛。第一梯队内部亦呈现互补态势：Astra 在医院、图书馆与餐厅占优，Sol 则在家庭、办公室与超市领先。

引入基础导航与末端位姿控制的 nav 模式虽整体抬高了所有模型的均分，但双模式对照却暴露出两处反差。其一，Astra 在 nav 下对 Sol 保持着 8.1% 的领先优势，到了 motors 下却几乎抹平为 0.2%，反映出高层接口编排与底层闭环控制的能力分化；其二，<span class="hl hl-red">高层抽象在狭窄空间反而容易受限</span>——Astra 在图书馆、Sol 在办公室的 motors 得分均反超 nav 逾 10%，因为自定义精细电机脚本能绕过固定网格导航与直线逆运动学在密集书架和局促工位处的刚性瓶颈。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">控制抽象的双刃剑</strong></div>
  <p class="article-callout__body">高层导航封装虽降低了通用门槛，却在狭窄工位与密集书架处形成刚性瓶颈；下放到底层电机控制后，唯有具备扎实闭环编码能力的模型才能将多日试错转化为正向物理收益。</p>
</aside>

<img src="/images/2612.15352v1/fig_04.webp" alt="八款模型在 nav 与 motors 双控制模式下的跨日得分演进，对比前五日与后五日的六场景物理均分变化。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*八款模型在 nav 与 motors 双控制模式下的跨日得分演进，对比前五日与后五日的六场景物理均分变化。*

## 工作区记忆演进

头部模型在连续十个工作日里普遍录得正向增益，但这种跨日进化究竟靠什么驱动？在餐厅与超市的 `nav` 模式下，针对 GPT-6.2 Astra 与 DeepSeek V4.1 Flash 的两组消融实验，揭示了工作区文件与试错交互的真实作用。

### 跨日脚本沉淀

每个工作日清晨，物理场景与对话历史都会重置，唯一跨日留存的是工作区里的经验笔记与控制脚本（如 `NOTES.md`、`skills/grasp.py`）。将默认保留工作区（`w/ memory`）与每晚清空（`w/o memory`）对照后发现，<span class="hl hl-green">保留记忆对两个梯队均有稳定收益，且对弱模型拉动更显著</span>：在餐厅与超市的十日均值上，GPT-6.2 Astra 提升 2.7%，DeepSeek V4.1 Flash 则提升 13.2%。强模型即便每日重头编写代码，仍能凭临场推理兜底；弱模型一旦失去调试好的脚本与避坑记录，便会在同一环节反复受挫，跨日沉淀的可执行资产直接决定了其长期表现。

<img src="/images/2612.15352v1/fig_05.webp" alt="餐厅与超市 nav 模式下的跨日记忆消融对比，保留工作区记忆在两款模型上均稳定优于每晚清空设定。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*餐厅与超市 nav 模式下的跨日记忆消融对比，保留工作区记忆在两款模型上均稳定优于每晚清空设定。*

### 隐性规则反超

按直觉，把所有可口述的职场规则提前写进初始提示词（`Disclosed context`），省去摸索弯路，理应压制默认的隐性上下文（`Hidden context`）。不过，十日得分曲线却出现了反直觉的交叉。


| 消融实验维度（餐厅与超市 `nav` 均值） | 对比基准 | GPT-6.2 Astra | DeepSeek V4.1 Flash |
| :--- | :--- | :---: | :---: |
| 保留跨日工作区（`w/ memory`） | 每日清空（`w/o memory`） | +2.7% | +13.2% |
| 隐性上下文首日（Day 1） | 提前披露（`Disclosed`） | -13.6% | -9.1% |
| 隐性上下文后五日（Days 6–10） | 提前披露（`Disclosed`） | +9.1% | +17.3% |

首日缺乏经验时，提前披露确有冷启动优势，隐性模式在两款模型上分别落后 13.6% 与 9.1%；但进入第 6 至 10 日后，隐性模式分别反超 9.1% 与 17.3%，连带将十日总均分也拉高到提前披露之上。

回溯日志可见两重机理。其一，试错交互倒逼出更厚实的经验资产。隐性模式下，早期失误会触发仿真用户的针对性反馈，促使智能体排查根因、整理笔记并抽象复用脚本；全组对照中，其沉淀的工作区文件达到提前披露的 1.4 至 1.8 倍，支撑起后五日持续爬坡，而提前披露组往往在中后期停滞甚至回退。其二，冗长静态提示会削弱物理执行鲁棒性。一次性灌入全部规则既拉长上下文，也诱使模型依赖静态文本而疏于打磨控制脚本——GPT-6.2 Astra 在提前披露模式下，两场景的抓取掉落次数均高于隐性模式。多日具身作业中，<mark class="hl hl-mark">靠试错与情境反馈驱动的渐进式脚本迭代，比开局静态灌输规则更可靠</mark>。

## 解耦物理验证边界

在人机协同场景里，让有状态用户仿真器顺带评估机器人表现听起来顺理成章。从跨模型统计看，这种做法也颇具迷惑性：八个参评模型的仿真器平均完成率与物理验证器高度一致，皮尔逊相关系数（Pearson correlation）达 $$r = 0.998$$，斯皮尔曼秩相关系数（Spearman rank correlation）为 $$\rho = 0.976$$，足以复现梯队排序。但落到逐日表现上，平均绝对误差达到 6.2%，且存在系统性高估，在完成任务更多的 `nav` 模式下尤为突出。

更棘手的是，<span class="hl hl-red">模型越强，高估幅度反而越大</span>——GPT-6.2 Astra 与 GPT-6.2 Sol 的正向偏差高达 $$+11.8\%$$。原因在于两者的观测边界不同：用户仿真器只有局部三维视野，高度依赖机器人的口头汇报来确认签收；强模型表达流畅、主流程利落，即便视野盲区留有倾倒物件、错误支撑面或遗漏的细粒度约束，也容易拿到口头通过，而物理验证器直接核验全局物理状态，不受话术干扰。因此，对话反馈只适合充当当日纠错与跨日反思的学习信号，<mark class="hl hl-mark">必须与官方物理验证严格解耦</mark>。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">警惕强模型的口头过关幻觉</strong></div>
  <p class="article-callout__body">基于局部视野的用户仿真器极易被强模型流畅的话术与主流程表现迷惑，进而掩盖视野盲区里的物理失误；评测体系必须将对话反馈限定为学习信号，并由全局物理验证器独立裁决。</p>
</aside>

落地选型中，物理执行稳定性同样直接左右推理开销。`motors` 模式的日均控制步数接近 `nav` 模式的 5 倍；除头部两款模型外，其余六款在 `motors` 下的单次抓取掉落率均超过 0.33，频繁的微调重试大幅拉高了 Token 消耗。结合物理完成率与 API 调用成本，不同梯队模型勾勒出清晰的性能成本帕累托前沿（Pareto frontier）：


| 选型定位 | 代表模型 | 性能与成本特征 | 适配控制抽象与场景 |
| :--- | :--- | :--- | :--- |
| 性能上限 | GPT-6.2 Astra | `motors`（31.7%）与 `nav`（44.1%）双第一，日均成本最高 | 追求极限完成率的复杂多约束场景 |
| 均衡主力 | GPT-6.2 Sol | `motors` 达 31.5% 逼近榜首，日均成本不足 Astra 一半 | 底层闭环控制性价比首选，兼顾狭窄空间 |
| 低成本基线 | DeepSeek V4.1 Flash | 日均与单任务成本双低，锚定低成本前沿 | 预算受限场景，搭配 `nav` 与跨日记忆 |

反观 Kimi K3 与 Qwen3.8-27B，因消耗大量 Token 却鲜有任务过关，单任务成本达 DeepSeek V4.1 Flash 的数十至上百倍，已远离前沿区间。工程实践中，若底层运动栈成熟，优先采用 `nav` 模式能显著压低步数与试错开销；仅当场景存在狭窄工位或密集货架等硬约束，且选用具备扎实闭环编码与稳健抓取能力的头部模型时，下放至 `motors` 模式才具备正向收益。
