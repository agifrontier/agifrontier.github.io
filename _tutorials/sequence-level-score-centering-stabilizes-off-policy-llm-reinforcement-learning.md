---
layout: default
title: "SeqSC：以可选停时消除序列级大模型强化学习的策略梯度漂移"
seo_title: "SeqSC：以可选停时消除序列级大模型强化学习的策略梯度漂移"
description: "当主流算法转向序列级重要性加权以摆脱 MoE 路由重放开销时，传统的词元级分数中心化随之失效，SeqSC 通过引入可选停时机制给出了精确的无漂移解法。大模型强化学习后训练通常将推理采样与梯度更新拆分在两个引擎中运行。"
arxiv_id: "2612.02448"
paper_published: "2026-12-01"
published_at: "2026-12-20T13:15:07.925449+08:00"
topics:
  - "强化学习"
tags:
  - "GSPO"
  - "Importance Ratios"
  - "MoE"
  - "Off-Policy LLM Reinforcement Learning"
  - "Optional Stopping"
  - "Seq-TIS"
related_tutorials:
  - "deconstructing-off-policy-ratios-entropy-scaled-trust-regions-for-asynchronous-r"
  - "data-efficient-rlvr-via-off-policy-influence-guidance"
  - "semi-privileged-critics-for-real-world-rl"
  - "reinforcement-learning"
---

<p class="paper-original-title" lang="en">Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning</p>

在大语言模型强化学习后训练中，推理采样引擎与训练引擎的数值差异会引发策略梯度漂移。当主流算法转向序列级重要性加权以摆脱 MoE 路由重放开销时，传统的词元级分数中心化随之失效，SeqSC 通过引入可选停时机制给出了精确的无漂移解法。

> ArXiv 原文：https://arxiv.org/abs/2612.02448v1

## 失效的词元中心化

大模型强化学习后训练通常将推理采样与梯度更新拆分在两个引擎中运行。权重量化、低精度 KV 缓存、混合专家模型（MoE）路由分歧以及异步策略陈旧，都会令采样分布 $$q$$ 偏离训练策略 $$p_\theta$$。同策略下，得分函数（score function）$$s_t(v) = \nabla_\theta \log p_t(v)$$ 在前缀 $$y_{<t}$$ 处的期望恒为零；一旦发生训练-推理失配，采样器下的期望得分 $$\bar{s}_t = \sum_v q_t(v) s_t(v) = -\nabla_\theta \mathcal{H}(q_t, p_t)$$ 便不再为零。这种与奖励无关的策略梯度漂移（drift）会持续将 $$p_\theta$$ 拉向或推离 $$q$$，即便采用组内优势中心化，给定部分前缀后的条件期望 $$\mathbb{E}_q[A \mid y_{<t}]$$ 依然非零，无法将其抵消。在词元级方法中，得分中心化（Score Centering, SC）只需每步减去 $$\bar{s}_t$$ 即可精确消除漂移。

不过，GSPO、TOPR 与 Seq-TIS 等主流序列级方法改用序列重要性比率 $$r(y) = \prod_{t=1}^T r_t(y_t)$$ 构造单一有界权重 $$w(y)$$ 赋给整条响应，从而免去 MoE 路由重放开销。若直接套用词元级 SC（令中心化项 $$c_t = w(y)\bar{s}_t$$），就相当于将 $$w(y)$$ 视为与当前词元无关的常数。实际上，第 $$t$$ 步选中候选词元 $$v$$ 会直接改写 $$r(y)$$，进而改变其在所有未来续写上的期望最终权重 $$W_t(v) = \mathbb{E}_q[w(y) \mid y_{<t}, y_t = v]$$。由于 $$W_t(y_t)$$ 与 $$s_t(y_t)$$ 存在协方差，<span class="hl hl-red">常数优势下仍会残留显著的协方差漂移</span>。在 Qwen3-0.6B 轻度权重噪声（$$\sigma = 0.01$$）下，GSPO+SC 与 TOPR+SC 的训练崩溃率分别高达 73% 和 20%，而精确词元级 SC 则全程无崩溃。

要彻底消除序列级漂移，每步必须减去各候选词元的期望加权得分：



{% raw %}$$
c_t = \sum_{v} q_t(v)\, W_t(v)\, s_t(v)
$${% endraw %}



其中 $$q_t(v)$$ 为采样器条件概率，$$W_t(v)$$ 为选定候选词元 $$v$$ 后的期望最终权重。若不对序列比率设限，由于每步词元比率在采样器下均值为一（$$\mathbb{E}_{q_u}[r_u] = 1$$），前缀比率天然构成鞅（martingale），未来续写的期望乘积恰好为 1，直接得出闭式解 $$W_t(v) = r(y_{<t})r_t(v)$$。但现有方法都在整条序列生成完毕后再做截断或掩码，最终权重是否越界取决于尚未生成的后续词元 $$y_{>t} \sim q$$；对于未被采样的候选词元 $$v \neq y_t$$，这些续写无从获知。<mark class="hl hl-mark">事后截断由此破坏了鞅性质，导致前缀期望权重无法闭式求解</mark>，成为序列级得分中心化落地的核心瓶颈。

<img src="/images/2612.02448v1/fig_02.webp" alt="词元级 SC 仅能消除 REINFORCE 与 TIS 等词元加权漂移，在序列重要性比率与事后截断边界下无法完成前缀中心化。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*词元级 SC 仅能消除 REINFORCE 与 TIS 等词元加权漂移，在序列重要性比率与事后截断边界下无法完成前缀中心化。*

## 可选停时机制

既然事后截断会破坏序列比率的鞅（martingale）性质，消除漂移的突破口便在于改变施加边界的时机。序列级分数中心化（Sequence-Level Score Centering，SeqSC）将生成结束后的事后截断，替换为沿前缀从左向右推进的可选停时（optional stopping）：<span class="hl hl-blue">一边维护均值为一的运行比率，一边在首次越界时锁定状态</span>，从而在每个前缀处直接给出闭式期望权重。

### 均值为一的运行比率

不同序列级强化学习算法对序列重要性比率施加的指数尺度 $$a \ge 0$$ 各不相同：TOPR 与 Seq-TIS 直接使用非归一化比率（$$a = 1$$）；GSPO 需要做长度归一化，但前缀位置 $$t$$ 处尚不知最终长度 $$T$$，因此改用固定最大长度 $$L$$ 对应的尺度 $$a = 1/L$$；词元级方法则对应 $$a = 0$$。

当 $$a = 1$$ 时，单步重要性比率在采样分布下天然满足 $$\mathbb{E}_{q_t}[r_t] = 1$$，其连乘积直接构成鞅。但只要 $$0 < a < 1$$，由幂函数凹性可知每步条件均值 $$\mu_t = \mathbb{E}_{q_t}[r_t^a] \le 1$$，直接连乘会使期望持续衰减。为了在任意尺度 $$a \ge 0$$ 下都保持鞅性质，只需将每步因子除以条件均值 $$\mu_t$$，从 $$M_0 = 1$$ 出发递推构造运行比率：



{% raw %}$$f_t(v) = \frac{r_t(v)^a}{\mu_t}, \qquad M_t = \prod_{u=1}^{t} f_u(y_u)$${% endraw %}



其中 $$r_t(v) = p_t(v)/q_t(v)$$ 为候选词元 $$v$$ 的单步比率，$$\mu_t = \mathbb{E}_{q_t}[r_t^a]$$ 为当前前缀下的条件期望。由于每一步都满足 $$\mathbb{E}_{q_t}[f_t] = 1$$，运行比率 $$M_t$$ 在采样器 $$q$$ 下构成均值恒为 $1$ 的鞅；在 $$a = 1/L$$ 的几何平均场景下，除以 $$\mu_t \le 1$$ <span class="hl hl-green">还能抵消训练与推理失配带来的负向 KL 偏移，避免负优势样本被成片误杀</span>。

### 停时边界的闭式推导

有了运行鞅 $$M_t$$，便可将边界约束前移至前缀扫描阶段。设 $$\mathcal{B}_t$$ 为由当前前缀 $$y_{<t}$$ 与优势符号决定的合法区间，停时位置定义为运行比率首次越界的时刻：



{% raw %}$$\tau = \inf\{t \ge 1 : M_t \notin \mathcal{B}_t\}$${% endraw %}



若整条序列始终未越界，则记 $$\tau = T + 1$$，停时锁定值为 $$M_{\mathrm{stop}} = M_{\min(\tau, T)}$$。根据 Doob 可选停时定理（Doob's optional stopping theorem），在前缀确定的停时 $$\tau$$ 处终止一个鞅，其条件期望保持不变，即对任意 $$t < \tau$$ 恒有 $$\mathbb{E}_q[M_{\mathrm{stop}} \mid y_{\le t}] = M_t$$。

这意味着在尚未停时（$$t \le \tau$$）的每一步，只要选中候选词元 $$v$$，运行比率便更新为 $$M_{t-1}f_t(v)$$，后续所有未采样分支的期望权重无需展开模拟即可直接写出闭式解。对应主流算法的两种越界处理方式，实际权重 $$w_t$$ 与候选期望权重 $$W_t(v)$$ 如下表所示：


| 边界规则 | 实际权重 $$w_t$$ | 停时前期望权重 $$W_t(v)$$（$$t \le \tau$$） | 停时后中心化项 $$c_t$$（$$t > \tau$$） |
| :--- | :--- | :--- | :--- |
| 停时掩码（Stop-and-Mask） | $$t < \tau$$ 取 $$M_{\mathrm{stop}}$$；$$t \ge \tau$$ 取 $0$ | $$M_{t-1}f_t(v) \in \mathcal{B}_t$$ 时取该值，否则取 $0$ | $0$ |
| 停时截断（Stop-and-Clip） | 全程取 $$M_{\mathrm{stop}}$$ | 恒为 $$M_{t-1}f_t(v)$$ | $$M_\tau \bar{s}_t$$ |

停时掩码在 $$t = \tau$$ 处有一个容易忽略的细节：尽管实际采样到的 $$y_\tau$$ 触发越界导致 $$w_\tau = 0$$，但在采样前，所有落在 $$\mathcal{B}_\tau$$ 内的候选词元仍拥有正的期望权重，因此该步依然需要减去中心化项 $$c_\tau = \sum_v q_t(v) W_t(v) s_t(v)$$。停时截断则让 $$\tau$$ 之后的词元继续以固定权重 $$M_\tau$$ 参与更新，此时退化为按 $$M_\tau$$ 缩放的标准词元级中心化 $$M_\tau \bar{s}_t$$。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">停时触发步的中心化陷阱</strong></div>
  <p class="article-callout__body">采用停时掩码时，即便当前采样词元越界导致该步实际权重归零，采样前仍存在合法候选词元；若误省去该步的中心化项，将重新引入策略梯度漂移。</p>
</aside>

<img src="/images/2612.02448v1/fig_03.webp" alt="可选停时将序列边界转化为闭式候选期望权重：以 GSPO+SeqSC 的停时掩码为例，过程在 τ 处终止并将越界候选权重置零。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*可选停时将序列边界转化为闭式候选期望权重：以 GSPO+SeqSC 的停时掩码为例，过程在 τ 处终止并将越界候选权重置零。*

将上述闭式权重代入策略梯度估计器 $$\hat{g}_{\mathrm{SeqSC}} = A \sum_{t=1}^T (w_t s_t(y_t) - c_t)$$，定理 1 给出了精确零漂移保证：固定优势 $$A$$ 的符号，只要尺度 $$a \ge 0$$ 与边界 $$\mathcal{B}_t$$ 仅依赖前缀 $$y_{<t}$$ 且 $$T \le L$$，两种边界规则在每个前缀处均严格满足 $$c_t = \mathbb{E}_q[w_t s_t(y_t) \mid y_{<t}]$$。因此，无论策略 $$p_\theta$$、采样器 $$q$$ 以及失配来源如何，对任意同号常值优势 $$A$$ 恒有 $$\mathbb{E}_{y \sim q}[\hat{g}_{\mathrm{SeqSC}}] = 0$$。

这一框架同时也统一了词元级与序列级中心化。只要 $$1 \in \mathcal{B}_t$$，令 $$a = 0$$ 便有 $$M_t \equiv 1$$ 与 $$w_t = W_t(v) = 1$$，直接还原为无权词元级 SC；若在 $$w_t$$ 上额外乘以仅依赖前缀的词元级因子 $$g_t(y_t)$$（譬如单步截断比率 $$\min(r_t(v), 2)$$），只需在 $$c_t$$ 中将 $$W_t(v)$$ 替换为 $$W_t(v)g_t(v)$$，即可在保持精确零漂移的同时还原出带权词元级 SC。

## 映射主流序列算法

有了均值为一的运行比率与可选停时框架，主流序列级强化学习方法只需各自填入对应的比率尺度 $$a$$、停时区间 $$\mathcal{B}_t$$ 以及越界规则，即可直接映射为精确去偏的 SeqSC 版本。


| 算法变体 | 比率尺度 $$a$$ | 停时区间与边界规则 | 关键适配机制 |
| :--- | :--- | :--- | :--- |
| GSPO+SeqSC | $1/L$（长度归一化） | 单侧悲观区间（$$A\ge 0$$ 检查 $$h=1.0004$$，$$A<0$$ 检查 $$\ell=0.9997$$）；停时掩码 | 前缀对数方差展宽（$$z=1$$），默认 $$g_t\equiv 1$$ |
| TOPR+SeqSC | $$A<0$$ 取 $1$$，$$A\ge 0$ 取 $0$ | 负优势样本截断于 $$c=1$$，正优势不加权；停时截断 | 单步因子上限与均值补偿；稠密模型叠加词元级 TIS |
| Seq-TIS+SeqSC | $1$（非归一化） | 全样本截断于 $$c=2$$；停时截断 | 单步因子上限与均值补偿；全模型叠加词元级 TIS |

### 停时掩码类适配

GSPO+SeqSC 沿用长度归一化尺度 $$a=1/L$$ 与 PPO 风格的单侧悲观区间（正优势校验上界 $$h=1.0004$$，负优势校验下界 $$\ell=0.9997$$），并在越界时执行停时掩码。不过，直接将整句级别的极窄区间套用到短前缀上会引发新问题：序列前段的词元数量较少，运行比率围绕 $1$ 的自然波动远大于完整回复，<span class="hl hl-red">稍有起伏便会触发过早停时，导致大量有效前缀被截断</span>。

为此，GSPO+SeqSC 在对数空间中按剩余对数比率方差的一个标准差（$$z=1$$）动态展宽前缀区间，使 $$\mathcal{B}_t$$ 随着生成推进平滑收窄至目标边界。在 Qwen3-0.6B 承受 $$\sigma=0.05$$ 权重噪声的测试中，这一展宽策略将最终训练准确率从无展宽（$$z=0$$）时的 $$48\%$$ 提升至 $$65\%$$。这套单一配置（$$g_t\equiv 1, z=1$$）无需针对模型规模或失配类型反复调参，即可通用覆盖全部实验场景。

### 停时截断类适配

TOPR+SeqSC 与 Seq-TIS+SeqSC 均基于非归一化比率（$$a=1$$）并采用停时截断规则，区别在于 TOPR 仅将负优势样本截断于 $$c=1$$ 且对正优势样本退化为无权中心化（$$a=0$$），而 Seq-TIS 对全部样本统一截断于 $$c=2$$。在停时截断下，步长 $$\tau$$ 之后的词元仍以停时值 $$M_{\mathrm{stop}}$$ 参与更新。若在 $$\tau$$ 处恰好出现单个高比率词元，就可能把 $$M_t$$ 瞬间拉高至远超阈值 $$c$$ 的位置，使后续梯度权重失控。

解决之道在于<span class="hl hl-blue">单步截断与均值补偿</span>：每步先将步进因子限制在 $$c/M_{t-1}$$ 以内，再把被截去的期望质量作为仅依赖前缀的平移量补回因子中，从而在锁死单步越界幅度的同时严格维持 $$\mathbb{E}_{q_t}[f_t]=1$$ 的鞅性质。此外，面对策略陈旧带来的单步大幅偏移，这两类方法还可直接叠加词元级 TIS 截断 $$g_t(v)=\min(r_t(v), 2)$$——只需在中心化项 $$c_t$$ 中将期望权重替换为 $$W_t(v)g_t(v)$$，便能在不破坏零漂移保证的前提下约束单步变动。同样的前缀停时构造，也能直接推广至 DeepSeek-V3.2 的负样本对数比率过滤等任意前缀序列筛选机制。

## 轻量化改造损失函数

从纸面推导走向分布式集群，强化学习算法的落地成本往往取决于它对推理引擎的侵入程度。如果为了实现可选停时，就必须在解码阶段实时比对策略比率并提前截断生成，或者为了消除专家路由分歧而引入路由重放（Routing Replay），推理吞吐量和显存开销都会大幅恶化。好在 SeqSC 的工程改造完全绕开了推理端：采样引擎照常跑完完整序列，既不做提前终止解码，也不需要 MoE 路由重放，只需顺手记录每步概率最高的 top-$$k$$（默认 $$k=128$$）个候选词元概率——这与词元级 SC 的日志格式完全一致。训练端的前向传播同样保持原样，<span class="hl hl-blue">所有改动都收敛在标量损失函数的内部</span>。

将一次标准的强化学习训练步拆解为五个环节，可以清晰界定 GSPO、GSPO+SC 与 GSPO+SeqSC 的代码改动边界（$$\operatorname{sg}[\cdot]$$ 表示停止梯度）：


| 训练环节 | 标准 GSPO | GSPO + SC | GSPO + SeqSC（仅改损失） |
| :--- | :--- | :--- | :--- |
| 1. 推理采样 | 完整解码，无路由重放 | 同左，额外记录 top-$$k$$ 概率 | 与 SC 完全一致（$$k=128$$） |
| 2. 训练前向 | 并行前向计算词元概率 | 同左 | 同左 |
| 3. 比率构造 | 计算整条序列几何平均比率 | 同左 | 前缀扫描构造运行鞅 $$M_t$$ |
| 4. 边界约束 | 生成后对整条序列事后掩码 | 同左 | 首次越界处触发可选停时 $$\tau$$ |
| 5. 标量损失 | 仅保留加权后的策略梯度项 | 减去 $$\operatorname{sg}[w_t]\sum_v q_t(v)\log p_t(v)$$ | 减去 $$\sum_v q_t(v)\operatorname{sg}[W_t(v)]\log p_t(v)$$ |

只需将后三步的比率尺度切换为 $$a=1$$ 并改用停时截断，这套损失函数就能直接复用至 TOPR+SeqSC 与 Seq-TIS+SeqSC，无需改动外围训练框架。

真正制约训练端开销的，是条件均值 $$\mu_t$$ 与中心化项 $$c_t$$ 对整张词表 $$V$$ 的求和运算。在词表动辄突破十万量级的大模型上，既不可能让推理引擎回传全词表概率，也不划算在损失里逐词元做全量归约。工程上的解法是对未记录的长尾分布做重缩放近似（Tail Rescaling）：设采样器与训练端在 top-$$k$$ 之外的剩余概率质量分别为 $$\bar{q}_t$$ 和 $$\bar{p}_t$$，利用两者的比值



{% raw %}$$
\beta_t = \frac{\bar{q}_t}{\bar{p}_t}
$${% endraw %}



对训练端未记录的尾部概率质量 $$\bar{p}_t$$ 进行重缩放，从而将所有长尾词元合并估算其对 $$\mu_t$$ 与中心化求和的贡献。

经过这层近似，每个词元上计算 $$\mu_t$$ 与中心化项的复杂度直接压缩至 $$O(k)$$ 次向量运算。相比训练端前向传播本身避不开的 $$O(V)$$ 级 log-softmax 开销，这部分算力几乎可以忽略。消融验证表明，截断规模仅需取到 $$k=32$$，近似结果就能逼近全词表精确中心化；在实际采用 $$k=128$$ 的配置下，Qwen3-30B-A3B 的单步训练耗时增幅被控制在 GSPO+SC 的 1% 以内，几乎以零额外单步成本完成了无漂移升级。

## 失配场景的实证边界

理论上的零漂移仍需在真实失配中接受检验。在 Qwen3-0.6B 至 8B（Countdown 任务）以及不开启路由重放的 Qwen3-30B-A3B（INTELLECT-2 数学子集）上，涵盖高斯权重噪声、低比特量化（稠密模型采用 int8，30B 模型采用 FP8/INT8 权重激活搭配 FP4/INT4 KV 缓存）及每 64 步刷新采样器的策略陈旧等 15 种配置表明：接入 SeqSC 后，三类序列级算法在 4B 至 30B 全部规模及所有 5 种量化采样器上均实现零崩溃，彻底扭转了无中心化基线在量化下 67%–78% 的崩溃局面。即便面对强失配下容易因事后比率跌破 0.02 而停滞的 Seq-TIS，可选停时也将批平均权重维持在 1.00–1.01 之间，保持了有效更新。


| 序列级算法 | 基线均值 | +词元级 SC | +SeqSC（较 SC 提升） | 30B MoE 均分（SC→SeqSC） | 全场景崩溃率（SC→SeqSC） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Seq-TIS** | 60.0% | 57.3% | **71.9%**（+14.6） | 46.5% → **53.2%** | 3.1% → 3.1%（解除停滞） |
| **GSPO** | 24.5% | 60.1% | **72.8%**（+12.7） | 49.5% → **54.8%** | 9.3% → **0.7%** |
| **TOPR** | 30.6% | 66.8% | **73.4%**（+6.6） | 52.5% → **54.6%** | 2.8% → **2.1%** |

从 15 种配置的留出集 bf16 评测中位准确率均分看，TOPR+SeqSC 以 73.4% 居首；Seq-TIS 叠加词元级 SC 后反而因残留协方差漂移跌去 2.7 个百分点，改用 SeqSC 后一举跃升 14.6 个百分点。在无路由重放的 Qwen3-30B-A3B 上，GSPO+SeqSC 取得 54.8% 的最高均分，在更苛刻的 INT4 KV 量化下领先词元级 SC 达 8.2 个百分点（53.1% 对 44.9%）；其关键在于均值归一抵消了失配 KL 带来的负向偏移，在 30B FP4 KV 下将负样本词元掩码率从 99%–100% 压低至 14%，让模型继续从错误样本中学习。叠加不足 1% 的单步耗时增幅，GSPO+SeqSC 与 TOPR+SeqSC 分别仅用 49%–55% 和 45%–58% 的步数即追平词元级 SC 的最终训练精度，<mark class="hl hl-mark">将达到同等精度所需步数大致减半</mark>。

<img src="/images/2612.02448v1/fig_05.webp" alt="Seq-TIS、GSPO 与 TOPR 等序列级 RL 方法的评测准确率曲线：接入 SeqSC 后训练过程更稳定，评测准确率领先。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Seq-TIS、GSPO 与 TOPR 等序列级 RL 方法的评测准确率曲线：接入 SeqSC 后训练过程更稳定，评测准确率领先。*

由此可划定不同失配场景的工程选型边界：词元级加权沿用标准 SC 即可，序列级加权则应切换为 SeqSC。在无路由重放的大规模 MoE 或 4 比特 KV 缓存等强量化场景下，优先选用单一固定配置即可通吃各尺寸的 GSPO+SeqSC；在稠密模型及常规混合失配中，TOPR+SeqSC 综合均分最高且在全部量化与陈旧场景下保持零崩溃；若面临 64 步高陈旧异步采样（此时无权重词元级 SC 崩溃率高达 35%），将 SeqSC 组合单步词元级 TIS 截断可同时约束单步偏移与漂移，但 30B MoE 上的 TOPR+SeqSC 宜省去该截断，以免均分由 54.6% 略降至 52.2%。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">失配场景的算法选型建议</strong></div>
  <p class="article-callout__body">大规模无路由重放 MoE 或 4 比特 KV 强量化优先选单一配置的 GSPO+SeqSC；常规稠密模型与混合失配首选 TOPR+SeqSC，高陈旧异步采样再叠加单步 TIS 截断。</p>
</aside>
