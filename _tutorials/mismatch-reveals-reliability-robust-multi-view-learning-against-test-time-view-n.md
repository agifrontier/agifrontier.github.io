---
layout: default
title: "MRR框架：用受控视图错配揭示多视图测试期可靠性"
seo_title: "MRR框架：用受控视图错配揭示多视图测试期可靠性 | Mismatch Reveals Reliability"
description: "MRR 框架通过训练期受控错配构造显式可靠性监督，实现了跨噪声类型的鲁棒自适应融合。多视图学习（Multi-View Learning）通常依赖一个理想前提：样本的所有视图完整、清晰且语义对齐，共同描述同一个目标对象。"
arxiv_id: "2612.38261"
paper_published: "2026-12-23"
published_at: "2027-01-01T13:15:08.881979+08:00"
topics:
  - "基础模型"
tags:
  - "Controlled Correspondence Perturbations"
  - "Cross-View Prediction Discrepancies"
  - "Hesitation-Aware Adaptive Fusion"
  - "Mismatch Reveals Reliability (MRR)"
  - "Multi-View Learning"
  - "Reliability Transfer"
related_tutorials:
  - "learning-to-discover-at-test-time"
  - "reconstructing-kv-caches-with-cross-layer-fusion-for-enhanced-transformers"
  - "s1-simple-test-time-scaling"
  - "end-to-end-test-time-training-for-long-context"
---

<p class="paper-original-title" lang="en">Mismatch Reveals Reliability: Robust Multi-View Learning against Test-Time View Noise</p>

多视图模型在真实部署中常同时面临语义错配与质量退化，而基于干净对齐数据训练的传统方法难以在未知干扰下识别可信视图。MRR 框架通过训练期受控错配构造显式可靠性监督，实现了跨噪声类型的鲁棒自适应融合。

> ArXiv 原文：https://arxiv.org/abs/2612.38261v1

## 测试期视图噪声困局

多视图学习（Multi-View Learning）通常依赖一个理想前提：样本的所有视图完整、清晰且语义对齐，共同描述同一个目标对象。不过，系统真正部署到物理世界后，传感器异步、通信故障或环境干扰随时可能发生。推理阶段收到的多视图输入，往往夹杂着语义错配（譬如把厨房的 RGB 图像错配给客厅的深度图与文本描述）或质量退化（如图像模糊、脉冲噪声、文本截断）。将这两类干扰及其混合情形统一起来，便构成了**测试期视图噪声（Test-time View Noise, TVN）**问题。在 $$M$$ 个视图的设定下，设样本 $$i$$ 的潜在可靠性状态为 $$\mathbf{z}_i = (z_i^{(1)}, \dots, z_i^{(M)}) \in \{0, 1\}^M$$，TVN 意味着测试样本至少有一个视图受损，同时至少有 $$\lceil M/2 \rceil$$ 个视图保持可信，而具体的噪声类型与受损视图子集在推理期完全未知。

<img src="/images/2612.38261v1/fig_01.webp" alt="测试期视图噪声与受控错配思路：当客厅样本的 RGB 视图错配为厨房场景时，均匀融合易导致误判，需借助受控错配学习视图可靠性。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*测试期视图噪声与受控错配思路：当客厅样本的 RGB 视图错配为厨房场景时，均匀融合易导致误判，需借助受控错配学习视图可靠性。*

面对质量不均或存在干扰的视图，既有研究发展出几条代表性路线，但在 TVN 场景下仍存在难以绕开的瓶颈：


| 技术路线 | 代表方法 | 核心加权依据 | TVN 下的核心失效点 |
| :--- | :--- | :--- | :--- |
| 证据融合 | TMC、ECML | 视图级类别证据与预测不确定性 | 清晰但语义错配的视图会输出高置信度的错误证据，直接误导融合结果 |
| 冲突感知 | ECML、CCML | 跨视图预测分歧与一致性正则 | 冲突检测只能发现分歧，无法判定哪一侧可信，弱有效视图易被强错配压制 |
| 动态加权 | QMF、PDF、FUML | 预测质量信号或模糊不确定性与冲突组合 | 依赖干净对齐数据学得的启发式映射，测试期可靠与误导视图共存时容易失灵 |

拆解这些失效现象，根源指向一个共同的训练困局。无论是证据深度学习还是结合模糊不确定性与冲突的动态融合，其权重估计机制都是在干净、对齐的训练集上拟合出来的——训练过程中，每个样本的所有视图都默认指向同一个标签。这种训练方式<span class="hl hl-red">缺少针对“可靠视图与误导视图同场共存”的直接监督</span>。一旦推理期出现高置信度错配，或者某个有效视图本身信息较弱、与错误视图产生分歧，训练期建立起来的“高置信度即高可靠”“有冲突即降权”等隐式关联就会失效。如何在不穷举未知测试期退化类型的前提下，<span class="hl hl-blue">为视图可靠性估计提供明确、可迁移的监督信号</span>，成为破解 TVN 困局的关键。

## 构造受控错配监督

真实场景中的测试期噪声千变万化，训练阶段既无法穷举所有退化形态，也难以拿到视图级的可靠性标注；而常规的样本级类别标签只能约束整体分类结果，无法在干扰出现时指明究竟该信任哪一视图。为了在不增加额外标注、也不预设退化类型的前提下获得显式的视图级监督，MRR（Mismatch Reveals Reliability）选择<span class="hl hl-blue">在训练过程中动态引入受控对应扰动</span>（controlled correspondence perturbation）。具体做法是：对于拥有 $$M$$ 个视图的训练样本 $$i$$，随机挑选 $$\lfloor M/2 \rfloor$$ 个视图组成扰动子集 $$\mathcal{P}_i$$，其余 $$\lceil M/2 \rceil$$ 个视图组成保留子集 $$\mathcal{G}_i$$ 并维持原始对应关系；随后在每个视图维度上，将所有被选中扰动的样本观测值彼此随机置换，使干扰与可信信号在同一个样本中共存。

完成置换后，样本 $$i$$ 在第 $$m$$ 个视图上实际接收到的观测记为 $$\widetilde{x}_i^{(m)} = x_{j_m}^{(m)}$$，其中 $$j_m$$ 为该观测的来源样本索引（对未扰动视图 $$m \in \mathcal{G}_i$$，有 $$j_m = i$$）。由于来源样本的真实标签 $$y_{j_m}$$ 已知，只需比对来源标签与当前样本的目标标签 $$y_i$$ 是否一致，便能直接生成揭示监督（revealed supervision）下的任务一致性（task consistency）目标：



{% raw %}$$
s_i^{(m)} = \mathbf{1}(y_{j_m} = y_i)
$${% endraw %}



其中 $$\mathbf{1}(\cdot)$$ 为指示函数，全部视图拼成的监督向量记为 $$\mathbf{s}_i = (s_i^{(1)}, \dots, s_i^{(M)})$$。这一设计<mark class="hl hl-mark">将“是否被替换”与“是否任务一致”明确区分开来</mark>：即便某视图经过了置换，只要来源样本恰好属于同一类别，其目标值 $$s_i^{(m)}$$ 仍为 $1$；唯有跨类置换才会得到 $0$，从而构造出清晰却具误导性的反面证据。此外，$$s_i^{(m)}$$ 完全取决于标签一致性，与分类器当前的预测置信度无关，因此那些本身较难识别但语义一致的视图依然会被保留为正例，避免模型把低置信度简单等同于不可靠。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">错配监督的解耦价值</strong></div>
  <p class="article-callout__body">受控置换以标签一致性而非“是否被替换”定正负，既构造出高置信度的反面证据，又避免将本身难判但语义正确的弱视图误杀，实现零额外标注的视图级监督。</p>
</aside>

通过原位对应置换挖掘视图级监督的思路，最早由 BML（Bootstrapped Multi-view Learning）引入。不过，MRR 在此基础上沿着三个方向做了关键演进，将错配监督从单一的对应噪声拓展为面向混合测试期视图噪声的通用框架：


| 演进维度 | BML | MRR |
| :--- | :--- | :--- |
| 噪声适用范围 | 聚焦测试期对应错配场景 | 探索错配监督向图像/文本质量退化及混合噪声的跨噪声迁移 |
| 估计与监督方式 | 视图独立估计器搭配逐点二元监督 | 基于预测分布与跨视图差异的联合上下文估计，以分布匹配与计数双损失实现跨视图耦合监督 |
| 融合调节机制 | 直接按估计可靠性执行加权融合 | 引入犹豫感知自适应融合，依据场景级统计动态平衡加权融合与均匀融合 |

依托这种零额外标注的受控错配构造，MRR 为后续上下文可靠性学习提供了直接且无偏的监督信号，也为理解错配监督为何能泛化至未见质量退化奠定了起点。

## 上下文可靠性估计

### 跨视图关系建模

拿到受控错配生成的任务一致性标签 $$s_i^{(m)}$$ 后，下一步是让模型学会仅凭推理期可观测的信号，给每个视图打出靠谱的可靠性分数。最直观的线索来自各视图的分类预测分布 $$p_i^{(m)} = \operatorname{softmax}(\ell_i^{(m)})$$，其中 $$\ell_i^{(m)}$$ 为第 $$m$$ 个视图分类头输出的 Logit 向量。不过，单看预测分布本身很容易看走眼——一个被张冠李戴的错配视图往往画面清晰、特征明确，分类器依然会给出极高置信度。

要识破这种“自信的错误”，必须引入跨视图的横向参照。MRR 为每个视图计算关系差异（Relational Discrepancy）$$d_i^{(m)}$$，用该视图与其他所有视图之间的平均对称 KL 散度（Kullback–Leibler Divergence）来度量它在群体中的偏离程度：



{% raw %}$$
d_i^{(m)} = \frac{1}{M-1} \sum_{v \neq m} \left[ D_{\mathrm{KL}}\!\left(p_i^{(m)} \middle\| p_i^{(v)}\right) + D_{\mathrm{KL}}\!\left(p_i^{(v)} \middle\| p_i^{(m)}\right) \right]
$${% endraw %}



式中 $$M$$ 为视图总数。随后，系统将单个视图的预测分布与关系差异拼接为视图 Token $$t_i^{(m)} = [p_i^{(m)};\, d_i^{(m)}]$$，经共享线性投影映射至统一嵌入空间并堆叠，送入一个 $$L$$ 层共享 Transformer 编码器。借助自注意力机制，每个视图都能在完整样本的上下文中反复比对自身置信度与跨视图分歧；最终，编码器输出经标量预测头与 Sigmoid 函数，为每个视图生成 $$(0,1)$$ 区间内的可靠性分数 $$r_i^{(m)}$$。

<img src="/images/2612.38261v1/fig_02.webp" alt="MRR 整体架构：先以样本间视图置换与标签比对构造视图级监督，再由共享 Transformer 建模跨视图上下文关系并输出可靠性分数。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*MRR 整体架构：先以样本间视图置换与标签比对构造视图级监督，再由共享 Transformer 建模跨视图上下文关系并输出可靠性分数。*

### 双损失排序约束

有了上下文估计器，如何监督输出的可靠性向量 $$\mathbf{r}_i = (r_i^{(1)}, \dots, r_i^{(M)})$$ 同样讲究。记预测总可靠性质量 $$R_i = \sum_{m=1}^M r_i^{(m)}$$，样本中真实任务一致的视图数为 $$K_i = \sum_{m=1}^M s_i^{(m)}$$，对应归一化分布为 $$\boldsymbol{\pi}_i = \mathbf{r}_i / R_i$$ 与 $$\mathbf{q}_i = \mathbf{s}_i / K_i$$。MRR 跳过了逐视图独立二分类的常规做法，设计了相互耦合的双损失机制：


| 损失项 | 数学形式 | 核心分工 | 局限与互补 |
| :--- | :--- | :--- | :--- |
| 分布匹配损失 $$\ell_{\mathrm{dist}}^{(i)}$$ | $$D_{\mathrm{KL}}(\mathbf{q}_i \| \boldsymbol{\pi}_i)$$ | 对齐归一化相对分配，压低错配视图权重 | 对正数缩放不变（$$\mathbf{r}_i = c_i \mathbf{s}_i$$ 时损失仍为零） |
| 计数损失 $$\ell_{\mathrm{count}}^{(i)}$$ | $$\left(\frac{R_i - K_i}{M}\right)^2$$ | 将预测总质量 $$R_i$$ 锚定至一致视图数 $$K_i$$ | 仅管总量不管分配，专治分布损失的尺度模糊 |

这两项约束在理论上给出了清晰的可靠性保证。一方面，引理 1 指出，分布匹配损失直接限制了分配给任务不一致视图集合 $$\mathcal{U}_i$$ 的总归一化质量上限，即 $$\sum_{m \in \mathcal{U}_i} \pi_i^{(m)} \le 1 - \exp(-\ell_{\mathrm{dist}}^{(i)}) \le \ell_{\mathrm{dist}}^{(i)}$$，损失越小，流向噪声视图的相对权重就被压缩得越死。另一方面，命题 2 结合两项损失刻画了原始分数的恢复误差与排序边界：设误差上界 $$B_i = M\sqrt{\ell_{\mathrm{count}}^{(i)}} + K_i\sqrt{2\ell_{\mathrm{dist}}^{(i)}}$$，则预测向量与真实目标的 $$L_1$$ 误差满足 $$\|\mathbf{r}_i - \mathbf{s}_i\|_1 \le B_i$$；对样本内任意任务一致视图 $$a$$ 与不一致视图 $$b$$，其得分差满足



{% raw %}$$
r_i^{(a)} - r_i^{(b)} \ge 1 - B_i
$${% endraw %}



只要满足 $$K_i \ell_{\mathrm{dist}}^{(i)} < \log 2$$，就能严格保证该样本中所有任务一致视图的可靠性排序全部高于不一致视图，这一结论同样适用于测试期的错配样本。

消融实验也印证了二者的互补关系：在十个特征向量基准的错配测试中，单用分布损失或计数损失的平均准确率分别为 73.26% 与 69.77%，联用后跃升至 76.76%；在 FG3D 上，Macro-F1 也从单损失的 80.20% 与 76.97% 提升至 84.38%。<span class="hl hl-blue">相对分配管“谁更可信”，总质量刻度管“有几个可信”</span>，双管齐下才让可靠性分数具备了稳定的校准基础。

## 犹豫感知自适应融合

拿到每个视图的可靠性分数后，最直觉的做法是直接按分数加权求和。不过在实际推理中，可靠性估计器无法保证在每种场景下都判得斩钉截铁。一旦估计出现偏差，完全依赖可靠性加权就会放大误判，甚至压制掉原本有用的视图线索；反过来，若一律退回均匀融合，虽然保守稳妥，却又挡不住明显出错的噪声视图。为了在“果断剔除噪声”与“保守保留信息”之间取得平衡，MRR 在可靠性加权与均匀融合之间引入线性插值，将第 $$i$$ 个样本的融合权重与最终预测 logits 定义为：



{% raw %}$$w_i^{(m)} = \alpha_{\mathcal{T}} \frac{r_i^{(m)}}{R_i} + (1 - \alpha_{\mathcal{T}}) \frac{1}{M}, \quad \tilde{\ell}_i = \sum_{m=1}^{M} w_i^{(m)} \ell_i^{(m)}$${% endraw %}



其中 $$R_i = \sum_{m=1}^{M} r_i^{(m)}$$ 为单样本的可靠性总质量，插值系数 $$\alpha_{\mathcal{T}} \in [0, 1]$$ 控制当前测试场景对可靠性权重的依赖程度：$$\alpha_{\mathcal{T}}$$ 越接近 $1$，融合越偏向选择性加权；越接近 $0$，则越趋近均匀平均。

决定 $$\alpha_{\mathcal{T}}$$ 取值的关键线索，藏在估计器自身的“犹豫度”里。对于单个样本，先计算归一化可靠性分布 $$r_i^{(m)} / R_i$$ 的香农熵（Shannon Entropy）：



{% raw %}$$h_i = -\sum_{m=1}^{M} \frac{r_i^{(m)}}{R_i} \log \frac{r_i^{(m)}}{R_i}$${% endraw %}



熵值 $$h_i$$ 越大，说明各视图分得的权重越接近均分，估计器对孰优孰劣越拿不准。将测试集 $$\mathcal{T}$$ 上所有样本熵值的均值 $$\bar{h}_{\mathcal{T}}$$ 与总体标准差 $$\sigma_h$$ 拼接为场景级统计向量 $$\zeta_{\mathcal{T}} = [\bar{h}_{\mathcal{T}}, \sigma_h]$$，送入一个小型多层感知机（Multi-Layer Perceptron, MLP）$$g_{\gamma}$$，经 sigmoid 函数映射即可输出融合系数 $$\alpha_{\mathcal{T}} = \sigma(g_{\gamma}(\zeta_{\mathcal{T}}))$$。

为教会 $$g_{\gamma}$$ 识别不同噪声烈度，MRR 在冻结主模型参数后，沿用受控错配策略构造出三档校准集，并赋予由低到高的监督锚点，通过最小化均方误差 $$\mathcal{L}_{\alpha} = \sum_{k \in \{\mathrm{c}, \mathrm{m}, \mathrm{p}\}} (\sigma(g_{\gamma}(\zeta_k)) - a_k^{\star})^2$$ 完成校准：


| 校准集 | 样本构成 | 目标锚点 $$a_k^{\star}$$ | 对应的融合倾向 |
| :--- | :--- | :---: | :--- |
| $$\mathcal{D}_{\mathrm{c}}$$ | 全部为干净对齐样本 | $0$ | 退回均匀融合，避免误伤有效视图 |
| $$\mathcal{D}_{\mathrm{m}}$$ | 干净与扰动样本各占一半 | $0.5$ | 折中平衡选择性加权与均匀平均 |
| $$\mathcal{D}_{\mathrm{p}}$$ | 全部为受控错配扰动样本 | $1$ | 完全依赖可靠性加权以抑制噪声 |

<span class="hl hl-green">推理阶段无需任何噪声类型先验或真实标签</span>，系统仅凭这组可观测的熵统计量即可自动调节 $$\alpha_{\mathcal{T}}$$。不过，这套自适应机制也有明确的前提边界：SUN R-D-T 上的消融实验表明，只有当分布损失与计数损失同时就位时，加入校准损失 $$\mathcal{L}_{\alpha}$$ 才能稳定带来收益（错配噪声下准确率由 $$67.50\%$$ 升至 $$68.24\%$$，三类质量退化下提升 $1.23$$–$$1.68$ 个百分点）；<span class="hl hl-red">若上游可靠性监督本身残缺，单靠后端调节融合力度无法兜底</span>。

## 跨噪声迁移的边界

### 概率空间的排序传递

训练阶段只接触过视图置换造成的语义错配，推理期却能应对从未见过的图像模糊、脉冲噪声或文本词替换，原因在于原始感官退化无法直接进入估计器 $$f_\phi$$，须先经单视图分类器映射为概率—差异 Token 矩阵 $$\mathbf{T}_D$$。<mark class="hl hl-mark">进入概率空间后，不同物理形态的噪声会收敛为相似的分布异常</mark>。

任取一对干净视图 $$a$$ 与受损视图 $$b$$，将两者的关系差异相减，互项恰好抵消，得到 $$\Delta_{ab} = d^{(b)} - d^{(a)} = \frac{1}{M-1}\sum_{v \neq a, b}\big[S(p^{(b)}, p^{(v)}) - S(p^{(a)}, p^{(v)})\big]$$，其中 $$S(p, q)=D_{\mathrm{KL}}(p\|q)+D_{\mathrm{KL}}(q\|p)$$ 为对称 KL 散度。无论视图 $$b$$ 是因错配转向错误类别，还是因质量退化坍缩为均匀分布，只要超过半数的干净视图（$$K > M/2$$）达成共识，受损视图与其余视图的平均对称 KL 距离就严格更大。不过，遇到干净与受损视图对半开（$$K = M/2$$）或退化程度参差不齐时，单靠 $$d^{(m)}$$ 未必能拉开差距，这正是视图 Token 必须同步保留完整预测分布 $$p^{(m)}$$ 的缘由。

在此基础上，若估计器 $$f_\phi$$ 满足 $$L$$-Lipschitz 连续性，对于任意退化测试样本 $$D$$ 与低损失错配参考样本 $$I$$（$$s_I^{(a)}=1, s_I^{(b)}=0$$），两视图的可靠性得分差满足局部稳定性下界：



{% raw %}$$
r_D^{(a)} - r_D^{(b)} \ge 1 - B_I - 2L\|\mathbf{T}_D - \mathbf{T}_I\|_F
$${% endraw %}



其中 $$B_I$$ 为参考样本在双损失下的误差上界，$$\|\cdot\|_F$$ 为 Frobenius 范数。只要退化样本在 Token 空间中落在低损失错配样本的邻域内（即 $$2L\|\mathbf{T}_D - \mathbf{T}_I\|_F < 1 - B_I$$），错配阶段学到的排序间隔就能平稳传递至未见过的质量退化场景。

### 工程落地的前提约束

上述迁移机制在三类多视图基准上均得到印证，涵盖纯错配、未见过的图文退化及混合噪声测试：

<img src="/images/2612.38261v1/fig_05.webp" alt="FG3D 与 SUN R-D-T 上的可靠性可视化：对比干净视图与噪声视图的预测可靠性密度分布，直观反映估计器区分可信与受损视图的能力。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*FG3D 与 SUN R-D-T 上的可靠性可视化：对比干净视图与噪声视图的预测可靠性密度分布，直观反映估计器区分可信与受损视图的能力。*


| 基准类型 | 视图构成 | 代表性测试条件与核心表现 |
| :--- | :--- | :--- |
| 特征向量（10 组） | 多源特征视图 | 100% 错配噪声下平均准确率 73.21%（超 BML 1.60 个百分点），10 组均列第一 |
| 多视图图像（FG3D） | 4 视角渲染图 | 100% 脉冲噪声下准确率 84.43%、Macro-F1 83.34%（最优基线 82.46% / 79.51%）；干净正确而退化误判时排序正确率 83.10% |
| 多模态场景（SUN R-D-T） | RGB、深度、文本 | 6 类图文退化及混合噪声全面领先；干净正确而退化误判时排序正确率 87.92%，可靠性 AUROC 达 0.908 |

不过，将这套方案投入生产仍需满足两项前提约束。其一是**视图完整与半数可信**：框架默认所有视图均在场（暂未覆盖视图缺失），且至少 $$\lceil M/2 \rceil$$ 个视图保持语义可靠；一旦极端故障导致多数甚至全部视图同时失真，<span class="hl hl-red">跨视图的多数派共识瓦解，排序机制便会失效</span>。其二是**场景级统计窗口**：犹豫感知融合依赖测试场景内归一化可靠性熵的均值与标准差来推算插值系数 $$\alpha_{\mathcal{T}}$$，部署时需依托批量推理或稳定的流式滑窗完成场景级统计，难以直接照搬至噪声剧烈跳变的单样本孤立请求。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">生产部署的两道硬边界</strong></div>
  <p class="article-callout__body">若多视图同时大面积失效导致半数可信前提崩塌，跨视图排序将直接失灵；此外，犹豫感知融合依赖批量或稳态滑窗统计熵分布，难以直接适配噪声突变的单样本孤立推理。</p>
</aside>
