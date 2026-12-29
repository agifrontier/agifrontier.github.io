---
layout: default
title: "Score Spacing 如何逆转视觉 Token 剪枝胜负"
seo_title: "Score Spacing 如何逆转视觉 Token 剪枝胜负"
description: "Score：本文剖析《Beyond Ranking》一文的核心发现：在不改变任何排名的前提下，仅调整分数间距就足以大幅替换留存 Token，甚至直接逆转 DPP 与 MMR 两类主流选择规则的胜负。"
arxiv_id: "2612.40712"
paper_published: "2026-12-24"
published_at: "2026-12-29T13:15:10.647565+08:00"
topics:
  - "多模态&视觉"
  - "模型优化"
tags:
  - "Determinantal point processes (DPP)"
  - "Maximal marginal relevance (MMR)"
  - "Min-Max scaling"
  - "Rank-based score mapping"
  - "Rank-preserving transformations"
  - "Relevance-diversity selection"
related_tutorials:
  - "beyond-relevance-centric-retrieval-rubric-oriented-document-set-selection-and-ra"
  - "rewarddance-reward-scaling-in-visual-generation"
  - "visual-language-hypothesis"
  - "not-worth-another-token-marginal-value-estimation-for-efficient-deep-research-ag"
---

<p class="paper-original-title" lang="en">Beyond Ranking: How Score Spacing Shapes Visual Token Pruning</p>

多模态大模型的视觉 Token 剪枝常在相关性与多样性间权衡，但现有研究往往只关注重要性排序，而将分数缩放视为无关紧要的默认预处理。本文剖析《Beyond Ranking》一文的核心发现：在不改变任何排名的前提下，仅调整分数间距就足以大幅替换留存 Token，甚至直接逆转 DPP 与 MMR 两类主流选择规则的胜负。

> ArXiv 原文：https://arxiv.org/abs/2612.40712v2

## 被忽略的分数间距

多模态大语言模型通常会将单张图像编码为数百乃至上千个视觉 Token，直接推高了推理阶段的显存占用与计算开销。为了压缩这部分冗余，视觉 Token 剪枝（Visual Token Pruning）逐渐成为常见的加速手段。早期的剪枝策略大多依赖单一标准：按注意力得分截取前 $$k$$ 个的 Top-$$k$$ 方法只看重 Token 排序，纯多样性筛选则完全忽略重要性分数。不过，单靠排序容易保留大量集中在同一局部的相似图块，单靠多样性又可能漏掉问题指向的关键区域。因此，近年的主流方案转向兼顾重要性与视觉多样性的子集选择规则，其中最具代表性的是行列式点过程（Determinantal Point Processes, DPP）、最大边际相关性（Maximal Marginal Relevance, MMR）以及视觉覆盖率（Visual Coverage）类方法。

一旦规则开始在重要性与多样性之间做权衡，局面便与单纯的 Top-$$k$$ 截然不同。在 Top-$$k$$ 剪枝下，只要排序不变，原始注意力分数的具体数值分布毫无影响；但只要引入多样性补偿，排名靠后的 Token 就有机会凭独特的视觉内容胜出，前提是它的视觉互补收益能够盖过分数落后的幅度。这意味着，左右留存结果的除了 Token 排序，还有<span class="hl hl-blue">分数之间的间距（Score Spacing）</span>。然而在过往的工程实现与评测中，如何把原始注意力权重映射到 $$[0,1]$$ 区间常被视作默认预处理细节：多数方案习惯直接套用最小-最大缩放（Min-Max Scaling），另一些方案则为自家规则定制幂次或指数映射，鲜少有人追问间距本身对规则胜负的影响。

事实上，哪怕一个名次都不动，<mark class="hl hl-mark">仅仅改变分数间距就足以让经典规则的决策彻底翻盘</mark>。譬如在 ChartQA 的一道图表问答中（询问 2019/20 赛季 Calgary Flames 的收入，标准答案为 120），使用 Qwen2.5-VL-7B 在第 2 层将 580 个视觉 Token 剪枝至 72 个。采用保留原始间隔比例的 Min-Max 缩放时，DPP 留下了包含“120”的关键图块，模型答出 120；同条件下的 MMR 却剪掉了该图块，导致模型误答为 138。但只要把 Min-Max 替换为完全保序的中秩映射（Midrank）——在无并列时按排名赋予等距分数——两者的留存决策与最终答案便同步翻转：DPP 转为丢弃“120”图块并答错，MMR 反而将其留住并正确答出 120。

<img src="/images/2612.40712v2/fig_01.webp" alt="ChartQA 示例中，Qwen2.5-VL-7B 第 2 层保留 72/580 视觉 Token，排序不变仅调分数间距即改变留存图块。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*ChartQA 示例中，Qwen2.5-VL-7B 第 2 层保留 72/580 视觉 Token，排序不变仅调分数间距即改变留存图块。*

在视觉特征、注意力排序、剪枝预算与解码方式完全一致的前提下，仅仅把不均匀的分数间隔拉平，就让 DPP 与 MMR 走向了相反的方向。要解释这一反直觉的现象，需要从真实注意力分数的分布形态，以及两类规则各自的数学判据拆解开来。

## 理解间距缩放机制

同样是保持排名不变的分数重映射，为何会把 DPP 和 MMR 推向截然相反的方向？答案藏在视觉注意力的分布形态与两类规则的数学判据之中。

### 注意力的长尾衰减

在基于注意力的剪枝流程里，每个视觉 Token 的原始重要性 $$a_i$$ 通常取问题 Token 对其注意力的均值。将单张图像的原始分数按降序排列为 $$a_{[1]} \ge \dots \ge a_{[N]}$$ 后，<span class="hl hl-blue">多模态大模型普遍呈现出剧烈的长尾分布</span>：头部少数 Token 占据极高权重，分数在排名靠前处陡然跌落，中后段则密密麻麻地挤在零值附近。

对 5 个主流模型在 3 个视觉问答基准上的原始注意力分布做幂律拟合（power-law fit，$$a_{[m]} \propto m^{-\beta}$$），平均衰减指数 $$\hat{\beta}$$ 落在 $0.86$ 至 $1.70$ 之间，双对数坐标下的平均决定系数 $$R^2$$ 达到 $0.833$ 至 $0.941$。这一分布形态直接决定了不同缩放方式对分数间距的塑形效果：

- **Min-Max 缩放**：原样保留原始分数的相对间距。在幂律衰减下，后半段排名（$$m \ge N/2$$）的分数随 Token 总数 $$N$$ 增大而迅速趋近于零。此时任意两个尾部 Token 的绝对差值极小，但其中一个仍可能是另一个的数倍，相对比值依然悬殊。
- **Midrank 映射**：仅依据排名赋值（并列排名取平均秩）。在无并列时，排名第 $$m$$ 的 Token 分数为 $$r_{[m]}^{\mathrm{MR}} = (N - m)/(N - 1)$$，相邻两名的间距恒为均值 $$1/(N-1)$$。这种做法把原本挤在零附近的尾部分数均匀拉散，同时压缩了头部过大的跨度。

### 两类判据反向偏移

假设已选集合 $$A$$ 固定，候选 Token $$i$$ 的相关性高于 $$j$$，但视觉独特性不如 $$j$$。此时两类规则对“是否优先保留 $$i$$”的权衡方式截然不同。

贪心 DPP 为每个 Token 构造质量加权特征 $$q_i \mathbf{f}_i$$（其中 $$q_i = \max(r_i, \varepsilon)$$，$$\varepsilon = 10^{-6}$$ 用于防止零值），每步最大化张成体积的增益 $$q_i d_{i\mid A}$$，其中残差（residual）$$d_{i\mid A} \in [0, 1]$$ 是特征向量 $$\mathbf{f}_i$$ 到已选子空间的垂直距离。MMR 则以多样性权重 $$\alpha \in (0, 1)$$（默认 $0.5$）惩罚候选 Token 与已选集合的最大余弦相似度 $$s_{i\mid A} = \max_{u \in A} G_{iu}$$。在正残差条件下，两类规则严格偏好 $$i$$ 胜过 $$j$$ 的判据分别为：



{% raw %}$$
\text{DPP: } \frac{q_i}{q_j} > \frac{d_{j\mid A}}{d_{i\mid A}}, \qquad \text{MMR: } r_i - r_j > \frac{\alpha}{1-\alpha}\left(s_{i\mid A} - s_{j\mid A}\right)
$${% endraw %}



可以看到，DPP 衡量相关性优势看的是**分数比值** $$q_i / q_j$$，MMR 看的则是**分数差值** $$r_i - r_j$$。依据 Proposition 1 的理论推导，当原始分数满足理想幂律 $$a_{[m]} = C_N m^{-\beta}$$（$$N \ge 4$$，$$\beta > 0$$）时，未截断的 Min-Max 分数 $$r_{[m]}^{\mathrm{MM}}$$ 与 Midrank 分数之间存在严格不等关系：对任意 $$1 \le m < n < N$$，恒有 $$r_{[m]}^{\mathrm{MM}} / r_{[n]}^{\mathrm{MM}} > (N-m)/(N-n) = r_{[m]}^{\mathrm{MR}} / r_{[n]}^{\mathrm{MR}}$$；而只要落入后半段（$$m \ge N/2$$），就恒有 $$r_{[m]}^{\mathrm{MM}} - r_{[n]}^{\mathrm{MM}} < (n-m)/(N-1) = r_{[m]}^{\mathrm{MR}} - r_{[n]}^{\mathrm{MR}}$$。


| 维度 | DPP | MMR |
| --- | --- | --- |
| 相关性优势判据 | 分数比值 $$q_i / q_j$$ | 分数差值 $$r_i - r_j$$ |
| 切换至 Midrank 的数值变化 | 任意对 $$(m, n)$$ 的比值缩小 | 尾部区间（$$m \ge N/2$$）的差值拉大 |
| 决策权衡偏移方向 | 削弱高分优势，推向**视觉多样性** | 强化高分优势，推向**注意力相关性** |

同一组保序映射，就这样<span class="hl hl-blue">借助比值与差值的数学分歧</span>，在固定视觉特征和排名顺序的前提下，把 DPP 推离了高注意力区域，同时把 MMR 拉回了相关性主导的轨道。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">比值与差值的反向偏移</strong></div>
  <p class="article-callout__body">注意力长尾分布下，Midrank 拉平分数间距会同时压低头部的分数比值、拉大尾部的分数差值。这正是同一保序映射让 DPP 转向多样性、MMR 回归相关性的根本原因。</p>
</aside>

## 追踪留存集合翻转

明确比值与差值会因同一缩放产生反向偏移后，紧接着要看这种偏移如何在具体的贪心步骤里改写留存结果。

### 首次分歧边界

用一组包含 4 个视觉 Token 的极简算例即可看清机制。设它们的 Min-Max 分数为 $$(1, 0.12, 0.02, 0)$$，对应的 Midrank 分数为 $$(1, 2/3, 1/3, 0)$$。首步两类规则均选中最高分的 Token 1；余下候选与 Token 1 的余弦相似度依次为 $$(0.98, 0.80, 1)$$。剔除完全冗余的 Token 4 后，第二步化为“更相关的 Token 2”与“更具差异的 Token 3”之间的竞争。DPP 在分数比值平方 $$(q_2/q_3)^2$$ 超过特征残差比值平方 $$d_{3\mid A}^2/d_{2\mid A}^2 = (1-0.80^2)/(1-0.98^2) \approx 9.09$$ 时选择 Token 2：Min-Max 下该值为 36，切至 Midrank 后跌至 4，决策遂由 2 翻为 3。MMR（$$\alpha=0.5$$）则在分差 $$r_2 - r_3$$ 超过相似度差值 $$0.98 - 0.80 = 0.18$$ 时选择 Token 2：Min-Max 下分差仅 0.10，切至 Midrank 后升至 $1/3$，决策恰好由 3 翻为 2。

将这一直觉推广到任意严格凸衰减（相邻分差随排名严格递减）的分数序列，只需盯住两套映射首次选出不同 Token 的“首次分歧”步骤。此时已选集合 $$A$$ 尚完全一致，所有候选的残差与相似度惩罚不变，能纯粹隔离分数间距的作用。为刻画 Midrank 相对 Min-Max 收窄或拉大分差的临界点，可定义两种映射在排名 $$m$$ 处的差值 $$g(m) = r_{[m]}^{\mathrm{MM}} - r_{[m]}^{\mathrm{MR}}$$，并取其最后的极小值点作为转折排名：



{% raw %}$$
m^* = \max \arg\min_{m} g(m)
$${% endraw %}



其中 $$r_{[m]}^{\mathrm{MM}}$$ 与 $$r_{[m]}^{\mathrm{MR}}$$ 分别表示第 $$m$$ 名的 Min-Max 与 Midrank 分数。在 $$m^*$$ 之前，原相邻分差大于均值 $$1/(N-1)$$，Midrank 会收窄间距；越过 $$m^*$$ 之后，Midrank 则拉大间距（前述 4-Token 算例中 $$m^* = 2$$）。设 Min-Max 与 Midrank 在首次分歧时分别选中 $$i^*$$ 与 $$j^*$$，其排名为 $$m_{i^*}$$ 与 $$m_{j^*}$$，则两类规则呈现截然不同的边界规律：DPP 在 Midrank 下恒转向排名更低、残差更大的候选（$$m_{j^*} > m_{i^*}$$ 且 $$d_{j^*\mid A} > d_{i^*\mid A}$$）；MMR 的转向则取决于原选择相对 $$m^*$$ 的位置——若 $$m_{i^*} < m^*$$，Midrank 同样转向更低排名、更低相似度的 Token，若 $$m_{i^*} > m^*$$ 则两个不等式双双反转，改选更高排名的相关候选。

这一理论边界在真实注意力分布上高度稳健。以 Qwen2.5-VL-7B 第 2 层为例，在 ChartQA（2,500 条）、DocVQA（5,349 条）与 VQAv2（4,000 条）共计 11,849 条样本、12.5% 留存预算（25% 预算沿用同一贪心前缀，首次分歧完全相同）的追踪中，DPP 的首次分歧方向 100% 符合预测，且 91.7% 发生在第 2 步、95.5% 的分歧双方均位于前 5% 排名；MMR 符合 11,848 条，唯一例外源于局部非凸使 Midrank 在 $$m^*=25$$ 时提前拉大了第 14 至 19 名的分差。

### 重塑留存集合

首次分歧一旦出现，后续贪心步骤面对的已选集合 $$A$$ 便分道扬镳，残差与相似度惩罚随之改写，触发级联效应。以留存集合 $$S$$ 与前 $$k$$ 高分集合 $$T$$ 的 Jaccard 重合度（$$\lvert S \cap T \rvert/\lvert S \cup T \rvert$$）衡量留存结果偏向相关性还是多样性，两类规则在后续步骤中走出两条截然不同的轨迹。

<span class="hl hl-red">DPP 的初始偏移会被后续步骤持续放大</span>。单步分歧最多只丢弃 1 个 Top-k Token，但在 Qwen2.5-VL-7B 的全部样本上，最终丢弃量均超过 1 个，在 12.5% 与 25% 预算下中位跌落分别达到 21 个与 25 个 Token。MMR 则呈现先抑后扬的走势：在 79.80% 的样本上，因 Min-Max 原选位于 $$m^*$$ 之前，Midrank 在首次分歧时先选了更低排名的 Token（但双方大多仍在 Top-k 内）；不过随着集合进入尾部区间，Midrank 在后续步骤中有 72.55%（12.5% 预算）和 75.00%（25% 预算）的中位步数改选了更高注意力分数的 Token，最终分别在 97.93% 与 99.98% 的这类样本上实现重合度反超。


| 追踪维度 | DPP（依赖分数比值） | MMR（依赖分数差值） |
| :--- | :--- | :--- |
| 首次分歧符合率（Qwen2.5-VL，11,849 样本） | 100%（恒转向低排名、大残差） | 99.99%（11,848 条，依 $$m^*$$ 分向） |
| 后续贪心步骤级联走势 | 偏移放大，中位多弃 21/25 个 Top-k Token | 先抑后扬，超 72% 后续步改选高分 Token |
| Top-k Jaccard 重合度变化（5 模型×2 预算） | 全面下降，交出领先位置 | 全面上升，在全部 10 组配置中反超领先 |
| 留存集合平均替换率（25% / 12.5% 预算） | 15–29% | 50–54% |

将视野扩展至全部 5 个模型与 25%、12.5% 两档预算，集合重塑的幅度远超直觉。即便保持原始排名纹丝不动，仅将 Min-Max 切换为 Midrank，DPP 平均就有 15–29% 的留存 Token 被替换，<span class="hl hl-red">MMR 的平均替换率更是高达 50–54%</span>。与此同时，Top-k Jaccard 重合度的领先者在全部 10 组模型与预算配置中完成了彻底翻转：Min-Max 下始终由 DPP 领先，切换至 Midrank 后则一律变为 MMR 领先。即便下沉到单样本粒度，在全部 10 组配置中也有 95.92% 的样本稳定出现 DPP 重合度下降且 MMR 上升的现象，其中 58.15% 直接发生领先者反转。这说明，分数间距足以在底层大幅改写最终送入大模型解码的视觉 Token 集合。

<img src="/images/2612.40712v2/fig_02.webp" alt="切换至 Midrank 后，留存集合与 Top-k 的平均 Jaccard 重合度中，DPP 一致下降而 MMR 上升，领先者发生翻转。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*切换至 Midrank 后，留存集合与 Top-k 的平均 Jaccard 重合度中，DPP 一致下降而 MMR 上升，领先者发生翻转。*

## 下游性能双向逆转

留存集合的大幅替换最终要接受下游任务的检验。为了剥离特征提取与解码策略的干扰，评测覆盖五个多模态大模型——Qwen2.5-VL-7B、Qwen3-VL-8B、InternVL3.5-8B、LLaVA-NeXT-8B 与 Qwen4-35B-A3B-FP8（前四者在零基第 2 层剪枝，混合架构的 Qwen4 在首个稀疏注意力层即第 3 层剪枝），在 25% 与 12.5% 两档保留预算下，令四种规则与映射组合共享完全相同的视觉特征、注意力分数、提示词与贪心解码。主指标取三项核心基准的等权均值：ChartQA 测试集（2,500 题，5% 容差宽松准确率）、DocVQA 验证集（5,349 题，平均归一化编辑距离相似度 ANLS，Average Normalized Levenshtein Similarity）以及 VQAv2 的 2,000 组成对样本联合准确率（同问异图且答案不同，两题均答对才计分，用于检验剪枝后的视觉分辨力），置信区间由 10,000 次配对自助重采样（Paired Bootstrap）给出。

要衡量分数间距对两种规则相对强弱的拨动幅度，可以先用 $$\Delta_c$$ 表示在映射 $$c$$ 下 DPP 与 MMR 的平均分差（$$\Delta_c$$ 变号即意味着领先者易主），再通过二者的差值定义规则与映射的交互项：



{% raw %}$$I = \Delta_{\mathrm{MR}} - \Delta_{\mathrm{MM}}$${% endraw %}



其中 $$I > 0$$ 表示切换至 Midrank 后天平向 DPP 倾斜，$$I < 0$$ 则向 MMR 倾斜。在全部 10 组“模型—预算”设置中，<span class="hl hl-red">有 8 组的分差跨过零点，出现下游性能排名逆转</span>；经 Bonferroni 校正（99.5% 置信区间不含零）后，7 组的差距变化达到统计显著；另有 3 组设置的分差 95% 置信区间直接落在零点两侧，且双向皆有发生。具体到单组设置，排名逆转与交互项显著性也并不绑定：

<img src="/images/2612.40712v2/fig_03.webp" alt="Min–Max 与 Midrank 下 DPP 减 MMR 的性能分差（百分点），星号标出经 Bonferroni 校正显著的偏移项。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Min–Max 与 Midrank 下 DPP 减 MMR 的性能分差（百分点），星号标出经 Bonferroni 校正显著的偏移项。*


| 模型与保留预算 | 切换至 Midrank 后的走势 | 对应现象 |
| :--- | :--- | :--- |
| Qwen3-VL-8B（25%） | MMR 性能下降，DPP 顺势反超 | 偏向 DPP 的排名逆转 |
| LLaVA-NeXT-8B（25%） | 两种规则均受益，MMR 增幅更大并反超 DPP | 偏向 MMR 的排名逆转 |
| Qwen2.5-VL-7B（25%） | 领先规则易主，但交互项 $$I$$ 未达显著 | 排名逆转而差距变化不显著 |
| LLaVA-NeXT-8B（12.5%） | DPP 显著拉大领先优势，未发生易主 | 差距变化显著而排名未逆转 |

耐人寻味的是，前文已经看到 Midrank 总是把 DPP 推向多样性、把 MMR 拉向 Top-k 相关性，为何下游性能却会在两个方向上同时发生逆转？答案藏在<span class="hl hl-blue">模型与预算各自对两类信号的偏好</span>里。将纯多样性的 DivPrune 与纯注意力的 Top-k 作为参照基线可以发现，在全部 10 组设置中，只要 DivPrune 强于 Top-k，交互项就恒满足 $$I > 0$$（利好更偏向多样性的 DPP）；只要 Top-k 领先 DivPrune，就恒满足 $$I < 0$$（利好更贴近注意力的 MMR），无一例外。这意味着，哪怕 Token 排序、视觉特征与剪枝预算分毫不差，选择规则在榜单上的胜负依然高度受制于背后的分数间距。

## 分数映射选型边界

前文的结论来自 Min–Max 与 Midrank 的二元对照，但这很容易引出几个现实追问：胜负逆转究竟源于间距变化，还是因为 Midrank 丢弃了原始幅值？这一现象在覆盖率规则、更多任务、不同剪枝深度或调优超参数后是否依然成立？以 Qwen2.5-VL-7B 的 12.5% 留存率为主要基线展开的泛化验证，划出了分数间距生效与失效的清晰边界。


| 验证维度 | 测试设置 | 核心观察与量化边界 |
| :--- | :--- | :--- |
| 纯排名幂次映射 | $$(r_i^{\mathrm{MR}})^p$$，$$p \in \{0.5, 1, 2\}$$ | 保持排名完全一致；$$p=0.5$$ 时 MMR 显著领先，$$p=2$$ 时 DPP 显著领先，差距净偏移 2.57 个百分点（95% CI $$[1.65, 3.49]$$） |
| 视觉覆盖率规则 | 引入 SCOPE，对比 DPP 与 MMR | 切换至 Midrank 提升 DPP 与 MMR 却拉低 SCOPE；SCOPE 虽仍居首，但其相对 DPP/MMR 的领先幅度由 8.70/7.92 个百分点骤降至 1.40/1.76，缩水超四分之三 |
| 跨任务基准 | TextVQA、AI2D、POPE | 同一模型与预算下，Midrank 几乎抹平 AI2D 差距，却在 TextVQA 上令 MMR 反超 DPP、在 POPE 上令 DPP 反超 MMR（双侧 95% CI 均跨零） |
| 超参、层深与打分器 | 调节 MMR 权重 $$\alpha$$、更换剪枝层与打分器 | $$\alpha$$ 仅均匀缩放差值，9 组权重下无法复现间距变换的峰值；逆转在 Qwen2.5-VL 多层及 Qwen3-VL DeepStack 附近持续存在；FastV 第 1 层复现逆转，HAWK 第 0 层头加权分数几乎无感 |

进一步拉通 5 个模型与 3 个核心基准统计平均绝对性能变化，<mark class="hl hl-mark">分数间距的权重甚至高过选择规则本身</mark>。固定规则切换映射（Min–Max 与 Midrank 互换）带来的下游平均绝对波动，在两档预算的每一个基准上都大于固定映射切换规则（DPP 与 MMR 互换）：总体差值在 25% 留存率下达到 0.86 个百分点（95% CI $$[0.60, 1.05]$$），在 12.5% 留存率下扩大至 1.80 个百分点（95% CI $$[1.46, 2.13]$$）。与此同时，跨模型、跨规则通吃的单一映射并不存在。Midrank 既会拖累 SCOPE，也会在 Qwen3-VL 的 25% 预算下削弱 MMR，而在该设置中 MMR 搭配 Min–Max 反而拿到了四组配置的最高分。

这一量级差异暴露出剪枝评测中常见的两类偏差。如果把所有对比方法统一绑定在 Min–Max 这类隐式默认映射上，评测结果既可能翻转胜负，也可能把某条规则的优势放大数倍；反过来，若新方法自带截断、幂次、指数或排名等定制映射，却让基线沿用 Min–Max，就会把缩放带来的收益错当成选择规则的创新。

落实到工程选型与方法评测，分数间距应当作为显式设计维度，与重要性打分器、子集选择规则并列考量。对比多条选择规则时，宜在固定输入、预算与规则参数的条件下，用同一组映射（譬如 Min–Max 与 Midrank）交叉检验结论是否稳健；若方案引入定制映射，须单独做消融并将基线置于同一映射下对照。在具体业务部署中，则应<span class="hl hl-green">依据验证集为各条规则独立选定适配的分数映射</span>，再在独立测试集上核算最终收益。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">评测与部署的防偏指南</strong></div>
  <p class="article-callout__body">不存在跨模型通吃的单一映射。对比剪枝规则时须在多套映射下交叉验证，避免把缩放收益误判为规则创新；线上部署应按验证集为每条规则独立选定适配映射。</p>
</aside>
