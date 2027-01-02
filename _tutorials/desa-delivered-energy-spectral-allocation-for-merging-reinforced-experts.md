---
layout: default
title: "DESA：以显式谱能量分配合并强化学习领域专家"
seo_title: "DESA：以显式谱能量分配合并强化学习领域专家"
description: "本文解析 DESA 如何在共享正交谱框架内显式重分配交付能量，在不增加推理开销的前提下显著提升跨领域恢复率。在后训练实践中，为了规避多目标奖励冲突。"
arxiv_id: "2612.39741"
paper_published: "2026-12-23"
published_at: "2027-01-02T13:15:07.585220+08:00"
topics:
  - "强化学习"
tags:
  - "Budget equalization"
  - "DESA"
  - "Delivered-energy allocation"
  - "Model merging"
  - "RLVR"
  - "Retention floors"
related_tutorials:
  - "a-multiobjective-reinforcement-learning-framework-for-microgrid-energy-managemen"
  - "evaluating-parameter-efficient-methods-for-rlvr"
  - "\u03b4l-normalization-rethink-loss-aggregation-in-rlvr"
  - "iso-an-rlvr-native-optimization-stack"
---

<p class="paper-original-title" lang="en">DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts</p>

面向可验证奖励强化学习（RLVR）产出的多领域专家，传统基于监督微调假设的模型合并方法常因表观稀疏与能量异质而失效。本文解析 DESA 如何在共享正交谱框架内显式重分配交付能量，在不增加推理开销的前提下显著提升跨领域恢复率。

> ArXiv 原文：https://arxiv.org/abs/2612.39741v2

## 失灵的旧合并范式

在后训练实践中，为了规避多目标奖励冲突，常见做法是对同一基座模型 $$\bm{\theta}_0$$ 按领域分别执行可验证奖励强化学习（Reinforcement Learning with Verifiable Rewards, RLVR），再通过模型合并将多位领域专家融为一体。过去围绕监督微调（Supervised Fine-Tuning, SFT）建立的合并范式——无论是坐标级稀疏裁剪，还是基于奇异值分解的谱合并——在面对 RLVR 任务向量（Task Vector，$$\bm{\delta}_i = \bm{\theta}_i - \bm{\theta}_0$$）时却接连失灵。症结在于，RLVR 留下的权重更新结构与 SFT 截然不同。

### 表观稀疏陷阱

以 TIES、DARE 为代表的坐标级稀疏合并方法，依赖逐参数幅值排序或跨专家符号投票来筛选有效更新，前提是任务向量在坐标层面包含稳定且可区分的信号。但在 RLVR 场景下，这一前提迅速瓦解。受 KL 散度锚定约束，RLVR 对预训练权重的改动极为克制：在基于 Qwen2.5-7B-Instruct 构建的五领域语言专家池（涵盖表格推理、工具使用、具身控制、医疗与数学）中，RLVR 任务向量的 Frobenius 范数平均仅占基座模型范数的 0.1268%，而同基座的 SFT 检查点位移占比高达 27.86%，两者相差超过两个数量级。

如此微小的位移落入 bf16 低精度表示时，大量参数因低于数值分辨率而被直接截断归零，平均归零率高达 72.48%。这种由低精度量化引发的现象被称为表观稀疏（Apparent Sparsity），与真正的局部子网络稀疏不同。仅剩 27.52% 的非零坐标使幅值排序失去区分度；与此同时，任意两位专家间的参数符号一致率仅为 0.5077，与随机分布无异，任务向量间的余弦相似度更低至 0.0018，近乎正交。<span class="hl hl-red">幅值与符号两类坐标线索双双枯竭</span>，令稀疏化启发规则无从下手。

### 供给主导失衡

既然坐标级信号不再可靠，转向低秩主方向聚合能量的谱合并（如 TSV）似乎顺理成章。不过，RLVR 更新的绝对幅度虽小，各领域专家之间的更新尺度却极不均衡。在同一五领域专家池中，任务向量的 Frobenius 范数极差达到 2.65 倍，换算为供给能量（$$E_i = \|\bm{\delta}_i\|_F^2$$）后，专家间落差扩大至 7.02 倍。

<img src="/images/2612.39741v2/fig_01.webp" alt="RLVR 任务向量在 bf16 精度下呈现高归零率的表观稀疏特征，同时不同领域专家间的更新能量尺度存在显著异质性。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*RLVR 任务向量在 bf16 精度下呈现高归零率的表观稀疏特征，同时不同领域专家间的更新能量尺度存在显著异质性。*


| RLVR 任务向量特征 | 五领域语言专家池实测数据 | 受影响范式 | 失效机制 |
| :--- | :--- | :--- | :--- |
| 表观稀疏 | 位移占基座 0.1268%（SFT 为 27.86%），bf16 归零率 72.48% | 坐标级幅值裁剪 | 大量坐标截断为零，幅值排序失真 |
| 近正交几何 | 符号一致率 0.5077，余弦相似度 0.0018 | 坐标级符号投票 | 符号冲突仲裁退化为随机猜测 |
| 更新能量异质性 | 专家间供给能量相差 7.02 倍，TSV 交付份额差 8.8 倍 | 隐式谱合并（如 TSV） | 供给主导分配导致弱势领域严重失衡 |

现有谱方法通常只关注每个专家应保留哪些奇异方向，在共享正交基中直接沿用原始保留奇异值重建合并更新。这种设计无意间形成了<span class="hl hl-blue">供给主导分配</span>（Supply-Determined Allocation）：更新幅度大的专家天然占据更高的交付能量（Delivered Energy）份额，更新克制的专家则被大幅压缩。实测表明，TSV 下的交付份额极度悬殊，工具使用专家仅分得 4.51%，具身控制专家却独占 39.62%，落差高达 8.8 倍。交付份额的剧烈倾斜直接传导至下游表现，使低份额领域的合并恢复率大幅落后，构成旧范式在 RLVR 合并中的另一重硬伤。

## 重构谱预算视角

标准谱合并（如 TSV）的初衷很直观：为每个专家挑出承载主要更新的奇异方向，再拼入共享正交基中重建权重。不过，一旦落到数学上，挑选方向本身就在锁死合并预算。将合并更新拆为各专家贡献之和 $$\bm{\Delta}_m = \sum_i \bm{c}_i$$，以 Frobenius 范数平方 $$\|\bm{c}_i\|_F^2$$ 度量进入合并模型的交付能量（Delivered Energy）。在共享正交框架 $$\tilde{\bm{U}}$$、$$\tilde{\bm{V}}$$（满足 $$\tilde{\bm{U}}^\top \tilde{\bm{U}} = \bm{I}$$ 与 $$\tilde{\bm{V}}\tilde{\bm{V}}^\top = \bm{I}$$）下，专家 $$i$$ 的贡献为 $$\bm{c}_i = \tilde{\bm{U}}_{:, B_i}\mathrm{diag}(\bm{s}_{B_i})\tilde{\bm{V}}_{B_i, :}$$。由于正交变换严格保持 Frobenius 范数不变，交付能量恒等于其保留谱能量（Retained Spectral Energy），交付份额也随之固定：



{% raw %}$$
\|\bm{c}_i\|_F^2 = \sum_{a \in B_i} s_a^2 = e_i = E_i\,\mathrm{ef}_k(i), \qquad \mathrm{share}_i^{\mathrm{TSV}} = \frac{e_i}{\sum_j e_j} = \alpha_i = \frac{E_i\,\mathrm{ef}_k(i)}{\sum_j E_j\,\mathrm{ef}_k(j)}
$${% endraw %}



其中，$$B_i$$ 索引专家 $$i$$ 保留的前 $$k$$ 个奇异方向，$$s_a$$ 为对应奇异值，$$e_i$$ 为保留谱能量，$$E_i = \|\bm{\delta}_i\|_F^2$$ 为原始供给能量，$$\mathrm{ef}_k(i)$$ 是前 $$k$$ 个方向的能量占比。可见，份额 $$\alpha_i$$ 被供给能量与谱集中度直接定死，并无调节余地。

在固定专家池的受控份额扫描实验中，逐一调节各专家的交付份额，并观测对应领域的恢复率（Recovery，即合并模型相对基座的增益占单专家增益的比例），结果显示交付份额主导着各领域的恢复表现，两者高度同向变动。但<span class="hl hl-blue">不同任务的边际收益存在显著差异</span>：当能力仍远低于专家上限时，追加预算能换来持续增益，譬如表格推理在实验覆盖的全部预算区间内都在稳步递增；反之，一旦能力临近饱和，额外能量的拉动便微乎其微，譬如具身控制即便被大幅削减份额，恢复率也相当耐受。

由此，<mark class="hl hl-mark">专家合并的重心从“留哪些方向”转向了“给多少能量”</mark>，自然重构为谱空间里的预算分配问题。在共享正交框架既定时，把份额堆给临近饱和的专家是白白浪费，压缩高敏感任务的供给则会直接拖垮恢复率。只有脱离原始供给的惯性，依据各任务的边际收益显式重分配交付能量，才能在保住优势领域底线的同时，将富余预算精准倾斜给缺能量的弱势专家。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">从方向筛选到谱预算分配</strong></div>
  <p class="article-callout__body">正交框架保范数的特性意味着奇异值直接锁定交付能量。合并 RLVR 专家的关键不在挑出哪些方向，而在按任务边际收益重分配有限的谱预算。</p>
</aside>

## DESA 受限谱分配

将专家合并重构为谱空间预算分配问题后，交付能量谱分配（Delivered-Energy Spectral Allocation, DESA）沿用了标准谱合并的共享几何基底，只改写其中的能量分配环节。对每个权重张量，先对各专家的任务向量 $$\bm{\delta}_i$$ 执行秩为 $$k$$ 的截断奇异值分解（truncated SVD），再将左右奇异矩阵与奇异值分别拼接为 $$\bm{U}$$、$$\bm{V}$$ 与 $$\bm{s}$$。由于独立分解出的方向互不正交，算法先计算左右格拉姆矩阵 $$\bm{G}_u = \bm{U}^\top \bm{U}$$ 与 $$\bm{G}_v = \bm{V}\bm{V}^\top$$，再借助极分解（polar decomposition）构造共享正交框架 $$\widetilde{\bm{U}} = \bm{U}\bm{G}_u^{-1/2}$$ 与 $$\widetilde{\bm{V}} = \bm{G}_v^{-1/2}\bm{V}$$，保证 $$\widetilde{\bm{U}}^\top \widetilde{\bm{U}} = \bm{I}$$ 且 $$\widetilde{\bm{V}}\widetilde{\bm{V}}^\top = \bm{I}$$。

记源自专家 $$i$$ 的奇异原子索引集合为 $$B_i$$，其保留谱能量为 $$e_i = \sum_{a \in B_i} s_a^2$$，总保留能量为 $$M = \sum_{j=1}^N e_j$$，对应的默认 TSV 份额为 $$\alpha_i = e_i / M$$。传统谱方法直接沿用 $$\bm{t} = \bm{e}$$ 的供给配额，DESA 则在保持该正交框架不变的前提下，分两步完成显式的专家级重分配。

### 熵正则均衡参考

要打破供给主导的失衡格局，又不能彻底丢弃各专家原有的谱供给信息，自然需要在均匀分配与供给比例之间建立连续权衡。DESA 引入均衡指数（equalization exponent）$$\beta \ge 0$$，在概率单纯形（probability simplex）$$\Delta_N = \{q \in \mathbb{R}_{\ge 0}^N : \sum_{i=1}^N q_i = 1\}$$ 上求解一个熵正则优化目标：



{% raw %}$$q^\star = \arg\max_{q \in \Delta_N} \left[ (1-\beta)\sum_{i=1}^N q_i \log \alpha_i + H(q) \right]$${% endraw %}



其中，香农熵 $$H(q) = -\sum_{i=1}^N q_i \log q_i$$ 将配额拉向均匀分布以抑制过度集中，线性倾斜项 $$\sum_{i=1}^N q_i \log \alpha_i$$ 衡量分配方案与原始谱供给 $$\alpha_i$$ 的贴合度，$$\beta$$ 控制两者的相对权重。该凸优化问题具有唯一的幂律闭式解，乘以总能量 $$M$$ 后即得参考配额 $$u_i = M \cdot \alpha_i^{1-\beta} / \sum_{j=1}^N \alpha_j^{1-\beta}$$。不同 $$\beta$$ 取值对应的分配行为如下表所示：


| 均衡指数 $$\beta$$ | 参考份额 $$q_i^\star$$ 形态 | 分配语义与典型行为 |
| :--- | :--- | :--- |
| $$\beta = 0$$ | $$q_i^\star = \alpha_i$$ | 退化为标准 TSV，完全按各专家保留谱能量供给分配 |
| $$0 < \beta < 1$$ | $$q_i^\star \propto \alpha_i^{1-\beta}$$ | 温和压平供给差距，兼顾原有谱能量与弱势专家补偿 |
| $$\beta = 1$$ | $$q_i^\star = 1/N$$ | 消除能量异质性，在所有专家之间严格均分交付预算 |
| $$\beta > 1$$ | $$q_i^\star \propto \alpha_i^{1-\beta}$$ | 反转供给权重，主动向低能量弱势专家倾斜更多预算 |

### 保底约束投影

单靠调大 $$\beta$$ 固然能扶持弱势专家，但只要均衡力度过高，原本高能量的专家便会被过度削减；<span class="hl hl-red">一旦超出其耐受阈值，对应领域的能力就会急剧滑落</span>。为此，DESA 为每个专家引入保留底线（retention floor）$$\phi_i \in [0, 1)$$，强制规定目标配额至少保留其 TSV 份额的 $$\phi_i$$ 倍，即在总预算守恒 $$\sum_{i=1}^N t_i = M$$ 的前提下满足 $$t_i \ge \phi_i \alpha_i M$$。由于各底线之和满足 $$\sum_{i=1}^N \phi_i \alpha_i M < \sum_{i=1}^N \alpha_i M = M$$，可行域 $$\mathcal{C}$$ 始终非空。

随后，DESA 通过最小化广义 KL 散度（generalized Kullback–Leibler divergence），将参考配额 $$\bm{u}$$ 投影至可行域 $$\mathcal{C}$$ 内，以得到最终的专家级目标配额 $$\bm{t}^\star$$：



{% raw %}$$\bm{t}^\star = \arg\min_{\bm{t} \in \mathcal{C}} D(\bm{t} \| \bm{u}), \quad D(\bm{t} \| \bm{u}) = \sum_{i=1}^N \left( t_i \log \frac{t_i}{u_i} - t_i + u_i \right)$${% endraw %}



这一投影在守住所有底线约束的同时，尽量贴近 $$\beta$$ 设定的参考比例。由 KKT 条件可直接导出其闭式解：



{% raw %}$$t_i^\star = \max\left(\phi_i \alpha_i M,\; \lambda u_i\right)$${% endraw %}



其中 $$\lambda > 0$$ 是使总能量守恒 $$\sum_{i=1}^N t_i^\star = M$$ 成立的唯一标量乘子。实现上，这对应一套<span class="hl hl-blue">截断重归一化（clamp-and-renormalize）</span>流程：凡是参考配额低于底线的专家，其预算直接截断锁定为 $$\phi_i \alpha_i M$$；扣除触底专家的保底份额后，剩余预算再按 $$\bm{u}$$ 的相对比例分摊给未受约束的其余专家。由此，$$\beta$$ 掌控均衡倾斜的激进程度，$$\phi_i$$ 为预算敏感专家划出安全底线；当 $$\beta = 0$$ 且 $$\bm{\phi} = \bm{0}$$ 时，有 $$\bm{u} = \bm{e}$$ 且 $$\bm{t}^\star = \bm{e}$$，整个算子自然退化为标准 TSV。

## 块级重缩放守恒

算出各专家的目标谱能量配额 $$t_i^\star$$ 后，还剩下一个落地问题：共享正交谱框架 $$\widetilde{\bm{U}}$$ 与 $$\widetilde{\bm{V}}$$ 中存放的是原子级奇异值 $$s_a$$，如何把专家粒度的宏观配额拆回单个奇异值，又不打乱专家内部的知识结构？若对同一专家的不同奇异方向各自调参，很容易扭曲主次奇异值的比例，破坏低秩子空间几何。

为此，DESA 采用块级重缩放（Block-wise Rescaling）：对源自专家 $$i$$ 的全部保留原子 $$a \in B_i$$ 施加统一缩放因子 $$\rho_i > 0$$，令 $$s_a^{\mathrm{alloc}} = \rho_i s_a$$。由于正交框架下的块内交付能量等于奇异值平方和，要使缩放后的块能量 $$\sum_{a \in B_i} (\rho_i s_a)^2 = \rho_i^2 e_i$$ 严格对齐 $$t_i^\star$$，可唯一解出 $$\rho_i = \sqrt{t_i^\star / e_i}$$：



{% raw %}$$
s_a^{\mathrm{alloc}} = \sqrt{\frac{t_i^\star}{e_i}}\, s_a, \quad a \in B_i
$${% endraw %}



其中 $$e_i = \sum_{a \in B_i} s_a^2$$ 为专家 $$i$$ 原本保留的谱能量。块内奇异值同乘常数 $$\rho_i$$，<span class="hl hl-green">专家内部各奇异方向的相对谱结构便得以严格保留</span>，改变的只有该专家块在合并预算中的能量占比。

不过，跨专家调整权重时若缺少整体模长约束，合并更新幅度容易漂移。DESA 继而执行全局 $$\ell_2$$ 范数重归一化（Global $$\ell_2$$ Renormalization），对 $$\bm{s}^{\mathrm{alloc}}$$ 乘以单一全局常数，使其满足 $$\|\bm{s}^{\mathrm{alloc}}\|_2 = \|\bm{s}\|_2$$，在不改动相对配额的前提下恢复总保留谱能量。借助框架的正交保范数性质（$$\widetilde{\bm{U}}^\top \widetilde{\bm{U}} = \bm{I}$$、$$\widetilde{\bm{V}}\widetilde{\bm{V}}^\top = \bm{I}$$），单位步长下的合并增量自然满足 $$\|\bm{\Delta}_{\mathrm{DESA}}\|_F = \|\bm{s}^{\mathrm{alloc}}\|_2 = \|\bm{s}\|_2$$。最终的张量级合并算子为：



{% raw %}$$
\bm{\Delta}_{\mathrm{DESA}} = s_c\, \widetilde{\bm{U}}\,\mathrm{diag}(\bm{s}^{\mathrm{alloc}})\,\widetilde{\bm{V}}
$${% endraw %}



至此，控制职责彻底解耦：均衡指数 $$\beta$$ 与保留底线 $$\bm{\phi}$$ 专职负责专家间的相对能量切分，全局标量 $$s_c$$ 单独控制整体合并强度。语言专家池上的消融实验印证了守恒约束的必要性——移除最终重归一化后，合并位移的 Frobenius 范数从 $4.88$ 飙升至 $180.63$（放大 $$37.0\times$$），宏平均准确率随之从 $$68.62\%$$ 骤降至 $$4.08\%$$。<mark class="hl hl-mark">唯有在保结构重缩放之外守住总能量边界，显式谱分配才能稳健落地</mark>。

## 实证收益的边界

从机制推演落回实际评测，显式谱能量分配在语言与视觉语言两类 RLVR 专家池上均体现出稳定的优势。评测依托 MergeKit，与包括 TSV、Iso-C、ISO-Merger、TIES、DARE、Model Stock 在内的 15 种主流合并基线展开对照，两类专家池的核心表现汇总如下：


| 评测池 | 基座模型与专家规模 | DESA 平均准确率 | DESA 平均恢复率 | 平均恢复率增益 | 关键表现 |
| --- | --- | --- | --- | --- | --- |
| 语言 RLVR | Qwen2.5-7B-Instruct（5 领域） | 68.62% | 82.29% | +7.96% | 表格推理与工具使用大幅回升 |
| 视觉语言 RLVR | OneThinker-SFT（4 领域） | 57.34% | 114.70% | +22.57% | 超越联合强化训练，出现正向迁移 |

数字背后，预算重分配与领域收益的因果链条相当清晰。在语言池固定总预算（全局缩放 $$s_c=1.0$$）的对照中，将默认 TSV（宏平均 66.57%）改为严格均分只能把成绩抬升至 67.21%，而 DESA（$$\beta=1.5$$ 并施加保留底线）进一步达到 68.56%。其中，表格推理与工具使用分别获得 14.8% 和 19.5% 的额外交付份额，准确率对应从 70.9%、55.5% 升至 76.5%、58.4%；作为预算让渡方的具身控制虽减少了 4.5% 份额，准确率反由 90.3% 升至 94.0%，印证了近饱和领域的耐受空间。跨配置扫描显示，交付份额变化与恢复余量变化的斯皮尔曼相关系数（Spearman correlation）达 $$\rho=+0.917$$；视觉语言池平均恢复率突破 100%，则表明<span class="hl hl-green">互补的多模态能力在共享谱框架下产生了正向跨专家迁移</span>。

不过，无训练谱算子也有明确的工程边界与使用代价。其一，均衡指数 $$\beta$$ 与保留底线 $$\phi_i$$ 带有明确的配置代价：缺少底线保护时，过大的 $$\beta$$ 会迅速抽干弱抗压领域并引发性能滑坡；即便引入底线能让宏平均随 $$\beta$$ 平滑变化，识别哪些专家临近饱和、为敏感领域设定多高底线，仍依赖验证集上的诊断评估。其二，整套推导建立在同基座初始化（共享 $$\theta_0$$）的前提之上，一旦专家源自不同预训练底座或异构架构，任务向量便失去可加性与共享正交基。其三，在多专家合并的技术选型中，DESA 瞄准的是 RLVR 更新幅度小、能量悬殊且方向近乎正交的特定区间；它只负责在既有奇异方向上重排能量，<span class="hl hl-red">既无法凭空生成新特征，也难以化解深层子空间冲突</span>。当业务具备充足算力与无冲突多领域数据时，联合训练仍是上限更高的方案，而 DESA 提供的，是在免重训约束下逼近该上限的一条务实路径。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">无训练谱合并的适用边界</strong></div>
  <p class="article-callout__body">DESA 严格依赖同基座初始化与验证集底线诊断，仅在既有正交方向上重排能量。若专家异构或存在深层特征冲突，仍应优先采用联合训练。</p>
</aside>

<img src="/images/2612.39741v2/fig_04.webp" alt="均衡强度 β 与具身保留底线 φ 对宏平均及具身得分的影响：无底线保护时过高 β 易引发性能滑坡，施加底线后表现显著趋稳。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*均衡强度 β 与具身保留底线 φ 对宏平均及具身得分的影响：无底线保护时过高 β 易引发性能滑坡，施加底线后表现显著趋稳。*
