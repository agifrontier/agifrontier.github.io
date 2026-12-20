---
layout: default
title: "FoldBlock：用单流折叠视图破解块扩散模型的块边界诅咒"
seo_title: "FoldBlock：用单流折叠视图破解块扩散模型的块边界诅咒"
description: "本文拆解这一“块边界诅咒”背后的三重训练障碍，以及零推理开销的单流折叠微调方法 FoldBlock。自回归语言模型长期受困于反转诅咒（Reversal Curse）：学过“A 是 B”之后，模型能顺利由 A 推导出 B，却很难反过来由 B 召回 A。"
arxiv_id: "2612.13531"
paper_published: "2026-12-08"
published_at: "2026-12-20T13:15:07.925449+08:00"
topics:
  - "多模态&视觉"
tags:
  - "Block Boundary Curse"
  - "Block Diffusion Language Models"
  - "Block-Causal Training"
  - "FoldBlock"
  - "KV Caching"
  - "Reversal Curse"
related_tutorials:
  - "the-curse-and-blessing-of-mean-bias-in-fp4-quantized-llm-training"
  - "memory-efficient-audio-synthesis-with-decoupled-temporal-depth-diffusion-transfo"
  - "treegrpo-tree-advantage-grpo-for-online-rl-post-training-of-diffusion-models"
  - "diffusion-language-models-are-super-data-learners"
---

<p class="paper-original-title" lang="en">The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse</p>

块扩散语言模型凭借块内双向、块间自回归的架构获得了前缀 KV Cache 与变长生成能力，却在跨越 32-token 块边界的事实上重新带回了反转诅咒。本文拆解这一“块边界诅咒”背后的三重训练障碍，以及零推理开销的单流折叠微调方法 FoldBlock。

> ArXiv 原文：https://arxiv.org/abs/2612.13531v1

## 块边界诅咒

自回归语言模型长期受困于反转诅咒（Reversal Curse）：学过“A 是 B”之后，模型能顺利由 A 推导出 B，却很难反过来由 B 召回 A。全序列掩码扩散模型凭借全局双向注意力基本避开了这种不对称，但也付出了失去前缀 KV Cache 与变长生成能力的代价。为了兼顾双向建模与推理效率，块扩散（Block Diffusion）架构应运而生——Fast-dLLM v2、SDAR-8B 和 LLaDA2.0-mini 等主流模型均将序列切分为 32-token 的固定块，<span class="hl hl-blue">块内采用双向去噪，块间则恢复从左到右的自回归依赖</span>。

不过，真实文档里的实体名称与其属性很少能挤进同一个 32-token 窗口。譬如一段人物传记，姓名往往落在第 0 块，毕业院校和雇主却在数十个 token 之后。只要事实跨越了块边界，反转诅咒就会卷土重来，这种现象称为块边界诅咒（Block Boundary Curse）。在单句受控实验中，针对“姓名是描述”格式的事实，仅靠插入中性填充词把描述推入下一个块，三款模型的反向准确率便从同块内的 68–82% 断崖式跌至跨块后的最高 0.8%，正向准确率则维持在 63–90%。这一失效在多句文档任务中同样普遍：在由 Biography（含 3 种文档规模）、LongBio、SynthLang 和 SW-Work 构成的 6 个基准上，标准微调的反向召回率仅落在 0–9% 区间；其中 Fast-dLLM v2 在 Biography 上的反向召回为 5.3%，几乎与它的自回归父模型 Qwen2.5-7B（4.4%）持平。

调整解码顺序、联合解码相邻两块，或改为逐 token 定稿，都无法改变上述结果，说明瓶颈不在解码器，直接根因藏在块因果（block-causal）训练目标里。将长度为 $$n$$ 的序列 $$x$$ 划分为 $$K$$ 个等长块 $$(x^0, \dots, x^{K-1})$$ 后，块扩散模型按块间自回归方式分解联合概率：



{% raw %}$$
p_\theta(x) = \prod_{k=0}^{K-1} p_\theta(x^k \mid x^{<k})
$${% endraw %}



其中 $$x^k$$ 表示第 $$k$$ 个块，$$x^{<k}$$ 表示其之前的全部干净块。训练时，第 $$k$$ 块的去噪损失只依赖本块带噪输入 $$x_t^k$$ 与前序干净块 $$x^{<k}$$。一旦实体 $$A$$ 位于第 $$j$$ 块、线索 $$B$$ 位于更靠后的第 $$k$$ 块（$$k > j$$），目标函数中就不存在任何一项用 $$B$$ 去预测被掩码的 $$A$$，模型只拟合了 $$p(B \mid A)$$ 而从未学习 $$p(A \mid B)$$。

如果在同一轮训练中将事实拆成两组，仅为其中一组补加“用后文预测前文”的反向损失，三款模型在两组上的表现立刻分道扬镳：


| 块扩散模型 | 架构与读出方式（块长 $$b=32$$） | 补加反向损失组准确率 | 未补加对照组准确率 |
| :--- | :--- | :---: | :---: |
| Fast-dLLM v2 | 7B 稠密（Qwen2.5-7B 转换），shift-1 读出 | 85.7% | 6.2% |
| SDAR-8B | 8B 稠密（Qwen3 骨干），原位读出 | 71.4% | 0% |
| LLaDA2.0-mini | 16B 总参 / 1.4B 激活稀疏 MoE，原位读出 | 92.9% | 0% |

获益组反向准确率恢复至 71–93%，未获益组仍停留在 0–6%。<mark class="hl hl-mark">跨块反向损失的缺失，正是块扩散模型在文档尺度上退化为单向记忆的直接诱因</mark>。

<img src="/images/2612.13531v1/fig_02.webp" alt="同轮训练中补加跨块反向损失的对照实验，仅获益组恢复高反向准确率，印证反向损失缺失是块边界诅咒的直接诱因。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*同轮训练中补加跨块反向损失的对照实验，仅获益组恢复高反向准确率，印证反向损失缺失是块边界诅咒的直接诱因。*

## 修复方案的陷阱

既然跨块反向损失的缺失是直接诱因，顺着自回归模型的经验，主流修复思路无非两条：重排语序，把后文线索挪到实体之前；或修改注意力掩码，让前文块直接关注后文块。不过，这两种手段照搬到块扩散微调里，各自都会踩中隐蔽的陷阱。

### 残片补全捷径

以句子置换训练（Sentence-Level Permutation Training，SPT）和中间填充（Fill-in-the-Middle，FIM）为代表的重排方案，确实借由语序调整补上了反向损失。但它们沿用了块扩散原生的随机噪声策略，目标实体块通常只被掩盖一部分，仍留有若干可见 token。

只要目标块露出边角，模型就会走捷径。在 20 人的 Biography 开发子集上，将线索置于部分掩码的名字块之前微调 SDAR-8B，模型在训练格式填空时能补全 19/20 个名字，面对反向提问却只答对 3/20。进一步测试显示，只要给出名字首 token，无论搭配本人线索、不给线索还是换上他人线索，它都能补全 15/20、17/20 和 16/20 个名字。这类似于教师强制训练中的“聪明的汉斯”效应（Clever Hans cheat）：<span class="hl hl-red">模型靠局部残片拼出答案，根本未建立线索到实体的关联</span>。若将整个目标块全量掩码、不留可见残片，反向答对数便会从 3/20 升至 11/20。

### 双流实体回声

另一类方案（如 BICO 与未来块注意力，future-block attention）保持语序不变，转而放宽掩码，让靠前的噪声块 $$j$$ 关注靠后的干净块 $$k$$（$$k > j$$）。这种改动忽视了块扩散特有的 $$2n$$ 长度双流（two-stream）训练结构。

为了单次前向算完去噪损失，块扩散会把干净序列 $$x$$ 与噪声序列 $$\tilde{x}$$ 拼接输入。在干净流内部，块因果注意力让后文干净块 $$k$$ 早已读过前文干净块 $$j$$；一旦放开噪声块 $$j$$ 关注干净块 $$k$$，便闭合出两跳泄漏通路 $$j \to k \to \text{noisy } j$$。从第 2 层起，待预测的干净目标 $$x^j$$ 会经由后文干净块持续回传至噪声块隐状态 $$h_j^{(d)}$$（$$d \ge 2$$）。

Multi-3 基准（40 道反向题）的激活修补（activation patching）实验证实了这一“实体回声”。采用未来块注意力训练的 SDAR-8B 与 Fast-dLLM v2，测试期反向召回仅 1.7% 和 6.7%；可一旦换用假名提示，并将顶层三分之一网络层中仅对应末尾 `Answer:` 片段的激活值修补进推理过程，两款模型便分别以 35.0% 和 88.3% 的词召回率输出该假名，而无回声的块置换对照组仅为 0.0% 和 11.7%。可见模型在<span class="hl hl-red">训练时依赖的是干净流折返的实体回声</span>，到了测试期干净目标不复存在，反向召回也就随之崩塌。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">双流与局部掩码的隐蔽陷阱</strong></div>
  <p class="article-callout__body">照搬自回归重排或放宽未来块注意力，会在块扩散微调中诱发残片补全与干净流实体回声。模型看似在训练期学会了反向预测，实则全靠快捷通路作弊，推理期必然崩塌。</p>
</aside>

<img src="/images/2612.13531v1/fig_06.webp" alt="Multi-3 顶层三分之一网络层的激活修补结果，对比仅修补线索与仅修补末尾 Answer 片段的差异，证实双流实体回声路径。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Multi-3 顶层三分之一网络层的激活修补结果，对比仅修补线索与仅修补末尾 Answer 片段的差异，证实双流实体回声路径。*

## 单流折叠微调

要同时绕开反向损失缺失、残片补全捷径与双流实体回声三重障碍，又不动模型结构、原生块因果掩码和前缀 KV Cache，最克制的做法是只改训练视图。FoldBlock 在与标准微调相同的每实体 240 个视图预算下，将样本对半拆分：一半保留原文档，沿用标准前向损失 $$\mathcal{L}_{\mathrm{fwd}}$$ 维持“由实体推属性”的能力；另一半构造成<span class="hl hl-blue">无干净副本的单流折叠反向视图</span>，计算反向损失 $$\mathcal{L}_{\mathrm{rev}}$$，在 LoRA 参数上联合优化 $$\mathcal{L} = \frac{1}{2}\mathcal{L}_{\mathrm{fwd}} + \frac{1}{2}\mathcal{L}_{\mathrm{rev}}$$。

### 构造单流反向前缀

构造反向视图时，先在提示词 $$c$$ 之后的正文中按块网格切出长度为 $$b$$ 的目标块 $$A$$：以 $0.75$ 的概率选取 block 0，其余情况在非末尾块中均匀采样，并丢弃 $$A$$ 之前的文本。随后将 $$A$$ 之后的文本拆成线索句，只要仍有其他线索可用，便跳过原样包含实体名或标题的句子；剩余线索以 $0.65$ 的概率独立子采样（可用时至少留两条）并随机打乱，拼成前置线索 $$B_{\mathrm{sub}}$$。

模型接收的是单流序列 $$[c; B_{\mathrm{sub}}; A]$$，彻底舍弃了干净流副本。记 $$A$$ 位于 $$[p_{\mathrm{start}}, p_{\mathrm{end}})$$，其前的干净前缀 $$[0, p_{\mathrm{start}})$$ 不计损失、保持块因果注意力且无法回看 $$A$$；$$A$$ 内部双向交互并可读取前缀，直接贴合测试期“干净前缀加单个噪声块”的解码输入。<mark class="hl hl-mark">去掉干净副本不仅堵死了多跳实体回声，还顺带消除了双流重排的跨网格泄漏</mark>——在双流模式下，一旦 $$p_{\mathrm{start}}$$ 未对齐 32-token 网格，噪声尾部便能读到 $$A$$ 的干净头部。

<img src="/images/2612.13531v1/fig_03.webp" alt="FoldBlock 训练与推理流程：混合原文档前向视图与无干净副本的单流折叠反向视图，微调后完整保留原生块扩散推理架构。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*FoldBlock 训练与推理流程：混合原文档前向视图与无干净副本的单流折叠反向视图，微调后完整保留原生块扩散推理架构。*


| 维度 | 双流重排视图 | FoldBlock 单流折叠视图 |
| :--- | :--- | :--- |
| 输入形态 | 干净流 + 噪声流（长度 $$2n$$） | 干净前缀 + 单噪声块 $$[c; B_{\mathrm{sub}}; A]$$ |
| 泄漏风险 | 存在多跳回声与跨网格泄漏 | 无干净副本，彻底切断回声与网格泄漏 |
| 训练开销 | 序列翻倍，显存与算力开销高 | 峰值显存降 63%，训练提速 1.8–2.04× |

### 强化目标块掩码

单流前缀堵住了外部抄近路，但目标块 $$A$$ 若沿用原生轻度随机噪声，模型仍会靠残留的可见 token 补全实体名。为了迫使模型真正依据前置线索 $$B_{\mathrm{sub}}$$ 召回目标，FoldBlock 对 $$A$$ 引入了两路重度掩码。

其中一半反向视图将 $$A$$ 全部替换为 `[M]`（掩码率 $$r=1$$），直接对齐块解码全掩码起步的初始状态，这对多词标题等长目标尤为关键；另一半则按 $$r \sim \mathrm{Beta}(3,1)$$ 采样掩码率，对 $$A$$ 内每个 token 独立掩码且保证掩码集合 $$\lvert M_r \rvert \ge 1$$。单看 $$\mathrm{Beta}(3,1)$$ 分支，长度为 $$m$$ 的实体片段被全遮的概率为 $$\frac{3}{m+3}$$（4–6 个 token 时为 33%–43%），叠合全掩码分支后有效压缩了残片补全空间。

反向损失计算 $$A$$ 中所有被掩码位置 $$M_r$$ 的平均交叉熵，衡量模型仅凭线索与重度加噪目标块还原原 token 的能力：



{% raw %}$$
\mathcal{L}_{\mathrm{rev}} = -\frac{1}{\lvert M_r \rvert}\sum_{i \in M_r} \log p_\theta(A_i \mid c, B_{\mathrm{sub}}, A_r)
$${% endraw %}



其中 $$A_r$$ 表示在 $$M_r$$ 位置替换为 `[M]` 后的目标块。由于 $$A$$ 中每个监督位置均持有 `[M]`，采用移位预测（shift-1 readout）的 Fast-dLLM v2 在 $$p_{\mathrm{start}}-1$$ 处预测 $$A$$ 的首个 token，整条读出链路同样不会提前窥见未掩码的目标内容。

## 多基准召回实测

在 Fast-dLLM v2、SDAR-8B 与 LLaDA2.0-mini 三个骨干模型及 6 个基准（Biography Single/Multi-3/Multi-5、LongBio、SynthLang、SW-Work）上，所有方法均按每实体 240 视图（每基准 40 实体）执行 LoRA 微调，并由官方 $$b=32$$ 贪心块解码器评估 ROUGE-1 词召回率。主随机种子下，FoldBlock 将总体反向召回从标准微调的 0.8–5.3% 跃升至 55.7–63.1%，在全部 18 个模型–基准单元中领先所有原生掩码基线。


| 微调方法 | 总体反向召回 | 正向与核心表现 |
| :--- | :--- | :--- |
| Standard FT | 0.8–5.3% | 跨块反向近乎失效，正向作基准 |
| Block 64 / FIM / 词级反转 | 3–21% | 仍受残片捷径或块边界制约 |
| 后缀前置（SPM） | 8–32% | 正反向同步抬升，反向仍偏低 |
| 句子重排（SPT） | 15–41% | 正向多涨 11–13 点，长文档与 MoE 骤降 |
| **FoldBlock** | **55.7–63.1%** | 正向变动 -0.7 至 +5.3 点，正反向均值居首 |

在 LongBio、SynthLang 及稀疏混合专家（MoE）模型 LLaDA2.0-mini 上，这一优势进一步拉大：最强基线 SPT 在 LLaDA2.0-mini 的两项基准上分别跌至 5.0% 和 3.8%，FoldBlock 则达到 79.2% 和 57.7%；即便线索距人名相隔两个块（SDAR-8B LongBio），召回仍达 93.3%。与此同时，FoldBlock 总体正向召回仅相对标准微调变动 -0.7 至 +5.3 点，凭反向大幅净增拿下三模型最高正反向均值。

为排除模型靠死记排版作答的可能，线索替换检验将问题线索换为另一实体的属性。结果显示，三模型以 65.8–75.0% 的召回率转向新线索主人，留在原实体的仅 0.0–0.8%（无线索时 0.0–2.5%）；在单条线索（35.8–75.0%）和跨块属性互查（60.0–95.0%）下同样稳居前列。

消融实验在 Fast-dLLM v2 Multi-3（完整版反向 80.0%）与 SDAR-8B LongBio（91.7%）上验证了各组件作用：撤掉前向视图后，正向召回分别跌至 14.3% 和 7.7%；单关线索子采样使反向降至 67.5% 和 47.5%，接近同时停用子采样与打乱的 65.8% 和 44.2%，表明<span class="hl hl-blue">子采样的贡献大于打乱</span>；改回 $$U(0,1)$$ 均匀掩码则使反向回落至 73.3% 和 55.0%，印证了重度掩码的必要性。

## 工程落地的代价

从部署视角看，FoldBlock 的工程侵入性极低。<span class="hl hl-green">改动完全停留在训练视图阶段，合并 LoRA 权重后既不增加参数</span>，也完整保留了原生的块因果掩码（block-causal mask）、官方 $$b=32$$ 块解码器与前缀 KV Cache。实测开关前缀 KV Cache 时，SDAR-8B 在 80 道测试题中得分完全一致，Fast-dLLM v2 也有 77/80 保持不变。通用能力同样维持稳定：两款稠密模型在 GSM8K 与 SciQ 上均落在标准微调的 3 个百分点以内或略高；SDAR-8B 在开放式 RACE-H 上虽因输出偏向长文本而下滑，但在限定 A/B/C/D 解码下仍以 86.0% 略高于基座的 85.5%。

不过，这种收益伴随明确的方向性取舍。相比 SPT、FIM 等重排基线（最强者 SPT 可将正向召回额外推高 11–13 个百分点），FoldBlock 的正向表现始终贴近标准微调，在 SDAR-8B LongBio 上甚至从 60.1% 略降至 55.0%。它实质上是用局部正向增量，换取了原生掩码方案中最高的前反向综合均值。此外，方法在超参数敏感性与实证边界上也留有明显约束：


| 敏感项 / 边界 | 现行设定 | 调整后的实测变化与局限 |
| :--- | :--- | :--- |
| 目标块采样 | 75% 概率取 block 0 | 改为均匀采样后，SDAR-8B LongBio 反向召回从 91.7% 跌至 69.2%，前向跌至 40.8% |
| 全掩码比例 | 50% 反向视图全掩码 | 取消后 Biography 等均值升 2.3–6.9 点，但 SDAR-8B LongBio 降 6.7 点，SW-Work 长标题反向降 6.9 与 10.5 点 |
| 实证范围 | 40 实体闭卷 LoRA 注入 | 单格 95% 置信区间宽约 $$\pm 10$$ 点，半数主单元为单种子；线索过滤了实体原名复现句，SW-Work 近义属性仍难解 |

可以看到，偏向 block 0 的采样默认了实体位于文档开头，全掩码比例则在短人名与长标题之间存在明显张力。若要将这类单流折叠思路迁移至更大规模的知识注入，或实体散落在中后段的非典型语料中，采样偏置与掩码配比都需要随数据分布重新标定。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">迁移到非典型语料的标定建议</strong></div>
  <p class="article-callout__body">FoldBlock 零推理开销且兼容前缀 KV Cache，但其默认采样偏向文档首块。若业务文档的核心实体常位于中后段或目标跨度偏长，需按数据分布重调首块偏置与全掩码配比。</p>
</aside>
