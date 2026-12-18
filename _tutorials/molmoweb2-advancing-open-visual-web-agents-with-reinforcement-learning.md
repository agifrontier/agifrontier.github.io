---
layout: default
title: "MolmoWeb2：在线强化学习驱动的全开源视觉网页智能体"
seo_title: "MolmoWeb2：在线强化学习驱动的全开源视觉网页智能体"
description: "MolmoWeb2 完整公开了从数据清洗、两阶段微调到真实网站异步强化学习的训练配方，并推出 2B 至 27B 参数的全系列模型，在 Online-Mind2Web 上达到 75.3% 的成功率。"
arxiv_id: "2612.27067"
paper_published: "2026-12-16"
published_at: "2026-12-18T13:15:09.063432+08:00"
topics:
  - "AI Agent"
  - "强化学习"
tags:
  - "AI Agent"
  - "强化学习"
  - "AI论文解读"
related_tutorials:
  - "pats-policy-aware-training-scaffolding-for-agentic-reinforcement-learning"
  - "wcm-a-world-critic-model-for-vision-language-action-reinforcement-learning"
  - "openforgerl-train-harness-native-agents-in-any-environment"
  - "contrastive-reinforced-policy-optimization-via-privileged-self-distillation"
---

<p class="paper-original-title" lang="en">MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning</p>

当前顶尖的网页智能体大多藏身于闭源接口之后，开源社区则长期停留在监督微调或强化学习的单阶段割裂状态。MolmoWeb2 完整公开了从数据清洗、两阶段微调到真实网站异步强化学习的训练配方，并推出 2B 至 27B 参数的全系列模型，在 Online-Mind2Web 上达到 75.3% 的成功率。

> ArXiv 原文：https://arxiv.org/abs/2612.27067v1

## 开源网页智能体的断层

日常数字工作大多发生在浏览器里，从比价购物、规划行程到信息调研，让模型直接读取屏幕画面并执行键鼠操作，构成了计算机使用智能体（Computer Use Agent, CUA）最核心的落地场景。过去一年，以 GPT-6.2 Astra 和 Fable 5.2 为代表的商业智能体将浏览器自动化能力推向了新高，不过这些系统完全藏在闭源 API 之后，外界无从得知其训练配方。反观开源社区，整体生态却呈现出明显的断层。


| 生态梯队 | 代表模型 | 开放范围 | 核心特征 |
| :--- | :--- | :--- | :--- |
| 商业闭源 | GPT-6.2 Astra、Fable 5.2 | 仅 API 调用 | 效果领先，但训练管线完全黑盒，无法复现 |
| 开源权重 | Fara、GUI-Owl | 权重与技术报告 | 缺少数据、训练代码与中间检查点，难以定制 |
| 单阶段全开源 | MolmoWeb / OpenWebRL | 权重、数据与代码 | 仅做 SFT 或仅做 RL，缺乏多阶段协同 |
| 全流程开源 | MolmoWeb2（2B–27B） | 全套资产与扩展 | 打通两阶段 SFT 与在线异步 RL，完整可复现 |

具体来看，Fara 和 GUI-Owl 等开源权重模型虽公开了最终参数与技术报告，却未释放训练数据与中间检查点，工程团队既无法复现其效果，也难以按业务场景二次定制。真正做到全链路开源的尝试又各自割裂：MolmoWeb 停留在监督微调（SFT）阶段，OpenWebRL 则跳过了大规模 SFT，直接开展强化学习（RL）。这种割裂带来了很现实的工程障碍——纯 SFT 模型本质上是在模仿静态示范轨迹，一旦置身真实网页的动态环境，只要遇到按钮无响应、页面限流或路径走偏，就容易<span class="hl hl-red">陷入对同一元素反复点击的死循环</span>，最终在盲目试错中耗尽步数预算，无法交付有效结果。

为了弥合这道断层，MolmoWeb2 给出一套从数据构建、两阶段 SFT 到真实网页在线异步 RL 的完整开源配方，覆盖 2B、4B、9B 与 27B 四个参数规模。在采用 GPT-6 Luna 担任 WebJudge 裁判的评测条件下，27B 版本在 Online-Mind2Web 上达到 75.3% 的成功率，在长程跨站基准 Odysseys 上完整解决了 46.0% 的任务，<span class="hl hl-green">表现已追平 GPT-6.2 Astra 与 Fable 5.2</span>；而 2B 版本仅需 8GB 显存即可在消费级硬件上运行。更重要的是，最终权重、中间检查点、训练数据、完整代码以及可直接接管浏览器的 Chrome 扩展均已公开，为从业者提供了一份透明可查的网页智能体工程蓝本。

<img src="/images/2612.27067v1/fig_02.webp" alt="MolmoWeb2 训练流程全景：以 Qwen3.5 为基座，串联强教师轨迹重筛、后段步加权监督微调与真实网页在线强化学习。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*MolmoWeb2 训练流程全景：以 Qwen3.5 为基座，串联强教师轨迹重筛、后段步加权监督微调与真实网页在线强化学习。*

## 两阶段监督微调

视觉网页智能体要先靠监督微调（SFT）打好底子，其能力上限取决于轨迹质量、上下文设计与采样策略。

### 重筛长尾轨迹

蒸馏数据的天花板受制于教师能力与站点广度。旧版 MolmoWebMix 依赖基于无障碍树（AxTree）的 Gemini-3-Flash 采集，该教师在 Online-Mind2Web 上仅得 44.6%，且网站集中在少数热门域名。新建的 MolmoWebMix2 共 33K 条轨迹，分四路补齐短板：先从 CrUX 美国前千大站点挑出 579 个免登录的安全长尾网站，采集 11.9K 条轨迹；再换用直接看截图的 GLM-5.3-Flash（Online-Mind2Web 达 70.7%）重解旧教师失败的难题，收回 14.3K 条轨迹，并串联跨站检索与核验任务，补充 3.3K 条跨站轨迹；最后配入 3.4K 条安全轨迹。

新数据之外，旧数据里的假阳性同样需要清理。原 108.4K 条 MolmoWebMix 经 GPT-4o 裁判筛选后，仍残留不少跳过关键步骤的伪成功样本；改用 GPT-6 Luna 逐条重筛后仅 35.7K 条过关，再剔除非 $$1280 \times 720$$、点击坐标易错位的样本，最终留下 29.3K 条干净轨迹。上下文构造也顺势保持精简：仅输入当前单张截图（消融实验表明<span class="hl hl-red">额外引入历史截图并无增益，反而拖慢训练</span>），保留最近 30 步动作历史（相比 10 步，WebVoyager 与 Online-Mind2Web 分别累计提升 6 分和 5 分），并省去系统提示词里的动作描述，让固定网页动作集在微调中内化，输出则采用 Qwen 原生工具调用格式与 0–1000 归一化坐标。

### 线性步长加权

微调基于 Qwen3.5 分两阶段推进：先铺广度，再攻长程难题并注入安全拒答能力。两阶段均固定配入 6% 的界面定位（Grounding）数据，缺少这部分数据时模型极易点偏控件，但占比继续提高后在 ScreenSpot 上的收益便会递减。


| 阶段 | 轨迹来源 | 数据配比（轨迹 / 定位 / 其他） | 重采样规模与步数 |
| :--- | :--- | :--- | :--- |
| Stage 1 | 重筛 MolmoWebMix + 长尾 + 单站难题 | 88% / 6% / 6% 视觉问答（VQA） | 2.93M 行，26,000 步 |
| Stage 2 | GLM-5.3-Flash 单站难题 + 跨站任务 | 93% / 6% / 1% 安全拒答 | 419K 行，3,521 步 |

网页轨迹中短任务占多数，按步骤均匀采样极易被“在搜索框输入关键词”这类简单的起始步淹没，真正决定成败的后段操作反而训练不足。为此，<span class="hl hl-blue">每个训练行按其在轨迹中的位置赋予线性权重</span>，让后段步骤获得更高采样频率：



{% raw %}$$
w_r = k_r + 1
$${% endraw %}



其中 $$k_r$$ 为样本行 $$r$$ 从 0 开始计数的步序，$$w_r$$ 为对应的采样权重。配合按预算精确分配的确定性系统重采样，Stage 1 中起始步占比由 6.6% 压低至 0.5%，$$k_r \ge 30$$ 的后段步从 11% 升至 37%，GLM-5.3-Flash 难题子集的占比也随之从 39.3% 提至 56.3%。在较小数据子集的消融实验中，这种线性加权将 Online-Mind2Web 得分从均匀采样的 31.0% 提至 37.0%（WebVoyager 基本持平，为 74.3% 对比 74.0%）；若将权重进一步陡峭化为 $$(k_r + 1)^{1.5}$$，Online-Mind2Web 反而回落至 31.7%，说明温和的线性倾斜恰好处在兼顾前后段步骤的平衡点上。

<img src="/images/2612.27067v1/fig_03.webp" alt="Stage 1 均匀采样与线性加权（w=k+1）的步序分布对比：线性加权将起始步占比由 6.6% 压降至 0.5%，强化后段关键步训练。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Stage 1 均匀采样与线性加权（w=k+1）的步序分布对比：线性加权将起始步占比由 6.6% 压降至 0.5%，强化后段关键步训练。*

## 在线异步强化学习

两阶段监督微调打下了基础操作能力，而真正带来大幅跃升的，是在真实网站上进行的在线强化学习。该阶段从 WebGym 筛选出 20K 条中等难度、免登录且不与评测集重叠的任务，但浏览器交互天然缓慢，要在真实网页上跑通大规模强化学习，必须同时过采样效率与奖励信号两道关口。

### 异步采样架构

早期的 OpenWebRL 采用同步循环，训练节点必须等待整批浏览器采样全部结束才能更新参数，导致大部分算力长期空转。MolmoWeb2 将其改造为异步架构：在 32 张 NVIDIA GB300 显卡中，24 张专职策略训练，8 张配合 Browser-Use 托管浏览器并发生成轨迹，全程训练耗时约 40 小时。新权重会直接推送给采样引擎，无需等待慢速任务收尾，单步训练速度因此提升约 3 倍。

异步运行会带来策略陈旧（Staleness）问题，即一条长轨迹的不同步骤可能出自不同版本的策略。为此，系统将重放缓冲区上限设为 24 组，并直接丢弃任何包含 6 个版本以前策略输出的轨迹，使实际参与训练的数据大多滞后不到 2 个版本。同时，每组需要收集 16 条轨迹时会并发启动 18 个会话，取最先完成的 16 条并取消其余 2 条。这一做法仅增加 8%–12% 的浏览器耗时，却大幅减少了因长尾慢页引发的陈旧丢弃；随后按 DAPO 思路过滤掉组内奖励方差为零的样本。

策略优化采用组相对策略优化（GRPO），每步处理 20 组共 320 条轨迹（单条上限 50 步，沿用 30 步历史上下文），二元成败奖励赋给轨迹的每一轮，KL 惩罚系数 $$\beta=0$$，学习率固定为 $$5\times 10^{-7}$$。由于异步采样以及推理引擎与训练框架间的数值差异，采样策略与待优化策略存在分布偏移。系统引入截断重要性采样（Truncated Importance Sampling, TIS），按两者对每个 Token 的生成概率比值对损失加权并设置上限：



{% raw %}$$
w_t = \min\!\left(\frac{\pi_{\text{train}}(y_t \mid x_t)}{\pi_{\text{rollout}}(y_t \mid x_t)},\; C\right)
$${% endraw %}



其中 $$\pi_{\text{train}}$$ 与 $$\pi_{\text{rollout}}$$ 分别为当前训练策略和采样策略，截断阈值 $$C=2$$，在修正分布偏移的同时防止极端比值引发梯度震荡。

### 单次调用裁判

真实网站不会返回标准答案，只能借助大模型裁判为数十万条交互轨迹打分。不过，网页评测常用的多轮调用裁判代价过高，而廉价的开源裁判又容易被策略钻空子——实测用开源裁判训练时，训练奖励和该裁判给出的评测分同步走高，官方裁判下的真实成功率反而下滑，说明模型<span class="hl hl-red">学会了迎合裁判偏好的奖励作弊（Reward Hacking）</span>。

在 CUAVerifierBench 提供的 106 条 Fara-7B Online-Mind2Web 轨迹上，三类裁判方案的权衡如下：


| 裁判方案 | 调用方式 | 千次裁决成本 | 表现与局限 |
| :--- | :--- | :--- | :--- |
| Universal Verifier | 每轨迹多次调用 | 约 400 美元 | 人类一致率最高，但延迟与费用无法支撑大规模 RL |
| 开源裁判（OpenWebRL 等） | 单次或轻量调用 | 极低 | 抗干扰弱，易诱发奖励作弊，导致真实成功率倒退 |
| GPT-6 Luna 裁判 | 整条轨迹单次调用 | 1.2 美元 | 人类一致率达 76%，兼顾吞吐速度与抗作弊能力 |

MolmoWeb2 最终选用单次调用的 GPT-6 Luna 作为在线裁判，将整条轨迹一次性输入并输出二元成败判定。它在保持 76% 人类一致率的同时，把千次裁决成本压到 1.2 美元，仅为 Universal Verifier 的三百分之一左右，既撑住了数十万次交互的吞吐需求，也挡住了奖励作弊的隐患。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">在线 RL 工程取舍</strong></div>
  <p class="article-callout__body">浏览器交互慢且无标准答案，异步解耦训练与采样、多发会话剔除长尾慢页，并用高一致率的单次大模型裁判替代廉价开源裁判，是兼顾吞吐与防止奖励作弊的关键组合。</p>
</aside>

## 自纠错行为涌现

监督微调教会了模型模仿成功轨迹中的每一步，面对路径清晰的常规网页，两阶段 SFT 的表现已经足够扎实，因此在 WebVoyager 上，后续强化学习带来的增幅仅有 2.3 至 5.2 个百分点。不过，一旦任务拉长到几十步甚至横跨多个网站，单纯的模仿就会在意外状况面前迅速失效。<span class="hl hl-blue">在线强化学习真正的威力恰恰体现在这类长程跨站任务上</span>：9B 模型在 Odysseys 上的完全成功率大幅跃升 17.8 个百分点，在 DeepShop 上提升 14.5 个百分点；27B 模型在 WebTailBench2 上的过程成功率也提高了 13.5 个百分点。

分数跃升的背后，是智能体工作方式的彻底改观。借助真实环境中的成败反馈，强化学习不仅提升了任务命中率，更抹平了纯 SFT 模型在真实网页上最常见的几类行为缺陷：


| 行为观测指标 | 测试基准 | RL 前（Stage 2 SFT） | RL 后 | 变化特征 |
| :--- | :--- | :--- | :--- | :--- |
| 重复点击死循环频率 | Online-Mind2Web / Odysseys | 基线水平 | 降至 1/2 至 1/3.7 | 显著减少无效重试 |
| 浏览器回溯（Back）占比 | DeepShop | 35.3% | 59.6% | 主动放弃死胡同路径 |
| 正常终止并给出答案比例 | DeepShop | 64.7% | 84.2% | 任务收敛能力增强 |
| 步数预算耗尽率 | Odysseys | 55.8% | 35.4% | 以更少步数完成任务 |

更耐人寻味的是思考深度的自发增长。在 500 步训练中，平均奖励从前 25 步的约 0.42 升至 0.55，单轮输出的平均长度也从约 100 Token 同步拉长到 260 Token。其中，工具调用部分始终稳定在 45 Token 左右，多出来的篇幅几乎全部落在行动前的推理文本上，单步推理词数自发增长了 3 至 4 倍。奖励函数里并没有任何鼓励长文本的条款，同一任务下成功轨迹的单轮长度也并不比失败轨迹更长；<mark class="hl hl-mark">模型是在反复试错中自行领悟到，动手前多想一步能省去大量无效操作</mark>。

<img src="/images/2612.27067v1/fig_04.webp" alt="在线强化学习训练曲线：采样轨迹平均奖励（左）与单轮平均输出长度（右）随训练步数同步走高，反映行动前推理深度自发增长。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*在线强化学习训练曲线：采样轨迹平均奖励（左）与单轮平均输出长度（右）随训练步数同步走高，反映行动前推理深度自发增长。*

这种变化在具体任务中一目了然。譬如在 Online-Mind2Web 一道搜寻纳什维尔附近可骑马日间公园的题目里，Stage 2 SFT 模型三次评测全部失败，而经过强化学习的模型在遭遇站内搜索限流后，没有原地死磕，转而切换至外部搜索引擎绕行；遇到点击未跳转或误入无关页面时，能够及时察觉并回退，最终在核验信息无误后稳妥作答。

## 开源落地的边界

将视觉网页智能体接入真实浏览器后，模型能直接执行点击、下载与填表操作，安全边界自然成为落地前必须跨过的门槛。好在安全拒答的训练代价并不高：未加入安全数据时，Stage 1 模型在 WebTailBench-Refusals 上的拒答率普遍偏低，9B 为 25.2%，27B 也仅 61.9%；只需在 Stage 2 混入 1% 的合成安全轨迹（3.1K 条单步拒答与 319 条正常请求），4B、9B 和 27B 的拒答率便升至 92.5%、93.7% 与 95.5%，2B 达 96.7%。即便后续在线强化学习仅奖励正常任务完成度、不设安全惩罚项，<span class="hl hl-green">前期学到的拒答习惯依然稳健</span>：RL 后 27B 保持 95.5%，4B 升至 94.6%，仅 9B 小幅回落至 88.9%。这种约束也能迁移至分布外（out-of-distribution，OOD）基准 SafeArena，将 9B 的归一化安全分（Normalized Safety Score）从 19.7 推高至 32.4，27B 则以 58.2 超过 Fara1.5-27B 的 47.3。

在能力与算力开销之间，MolmoWeb2 四个规格构成了清晰的帕累托前沿（Pareto frontier）。由于动作输出采用 Qwen 标准工具调用格式与 0–1000 归一化坐标，模型可直接接入 vLLM 或 SGLang 提供 OpenAI 兼容接口，无需定制解析器。


| 参数规格 | WTB-Refusals 拒答率 | 核心表现与部署定位 |
| :--- | :--- | :--- |
| **2B** | 96.7% | 仅需 8GB 显存，配合 Chrome 扩展可在消费级显卡本地运行 |
| **4B** | 92.5% → 94.6%（RL 后） | 轻量高性价比档位，拒答能力经 RL 后进一步巩固 |
| **9B** | 93.7% → 88.9%（RL 后） | 中等规模主力，Online-Mind2Web 与 DeepShop 领先同尺寸模型 |
| **27B** | 95.5% → 95.5%（RL 后） | Online-Mind2Web 75.3%、WebVoyager 94.2%、Odysseys 46.0% |

顶配的 27B 模型已与 12 倍参数的教师 GLM-5.3-Flash（320B-A18B）基本持平，足以同 GPT-6.2 Astra、Fable 5.2 正面抗衡。不过，<span class="hl hl-red">真实网页评测远比静态文本基准脆弱</span>：同一 URL 会随日期、IP 或设备元数据变化，机票预订等时效任务必须改写有效日期才能复测；裁判口径同样左右最终分数，譬如将已弃用的 o4-mini 换为 GPT-6 Luna 会改变 WebJudge 与 Universal Verifier 的打分尺度，而在缺少官方脚本复现 WTB-Refusals 时，Fara1.5-9B 测得 93.4%，低于原报告的 100%。看清环境漂移与裁判差异的边界，才能更客观地评估开源网页智能体在真实业务中的可用程度。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">警惕网页评测的口径漂移</strong></div>
  <p class="article-callout__body">真实网站会随日期、IP 与地区动态改版，更换裁判模型也会显著改变打分尺度。横向对比开源网页智能体时，必须锁定相同环境快照与裁判版本，避免被跨口径分数误导。</p>
</aside>
