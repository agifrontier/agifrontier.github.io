---
layout: default
title: "BatonKV：面向多轮未见追问的全视野视觉 KV 分组筛选"
seo_title: "BatonKV：面向多轮未见追问的全视野视觉 KV 分组筛选"
description: "BatonKV 放弃在线空间驱逐，转而沿 GQA 注意力头维度离线筛选稀疏的全视野视觉分组，在零在线选择开销下以 15%–25% 视觉缓存逼近全量精度。"
arxiv_id: "2612.39449"
paper_published: "2026-12-23"
published_at: "2026-12-25T13:15:09.332875+08:00"
topics:
  - "多模态&视觉"
tags:
  - "多模态&视觉"
  - "AI论文解读"
related_tutorials:
  - "qwen-cua-native-computer-use-for-almost-everything"
  - "mirror-learning"
  - "compositional-diffusion-with-maximal-noise-transitions-for-long-horizon-planning"
  - "navmoments-benchmarking-open-world-navigation-reasoning-in-vision-language-model"
---

<p class="paper-original-title" lang="en">BatonKV: Full-FOV Visual KV Group Selection for Unseen Multi-Turn Queries in Vision-Language Models</p>

多轮视觉语言交互中，在后续问题尚未到达前不可逆地压缩视觉 KV 缓存，极易删去关键图像区域并引发回答崩塌。BatonKV 放弃在线空间驱逐，转而沿 GQA 注意力头维度离线筛选稀疏的全视野视觉分组，在零在线选择开销下以 15%–25% 视觉缓存逼近全量精度。

> ArXiv 原文：https://arxiv.org/abs/2612.39449v1

## 未见追问的坍塌

在多轮视觉交互中，视觉语言模型（Vision-Language Model, VLM）通常对一张高分辨率截图或扫描文档做一次编码，随后应对用户的连续追问。随着分辨率、层数与并发批次增长，视觉键值缓存（KV Cache）的显存占用线性膨胀。不过，许多现有压缩方案在评测时默许模型先看到测试问题再做裁剪，注意力权重提前暴露了目标区域。若回归真实服务场景，执行**严格未见追问协议（Strict Unseen-Query Protocol）**——首轮完成 $$[I, Q_1]$$ 预填充并保留回答 $$A_1$$ 后，在次轮问题 $$Q_2$$ 到来前即<span class="hl hl-blue">不可逆地切片视觉 KV</span>，且后续轮次禁止重编码原图（全程保留 100% 文本 KV）——主流压缩方案便会遭遇精度断崖下跌，即**未见追问坍塌（Unseen-Query Collapse）**。

空间驱逐方法首当其冲。譬如在 Qwen3-VL-32B 上以 25% 视觉 KV 预算处理移动端界面（ScreenSpot）与扫描文档（DocVQA），首轮分别询问“Try It Free”与“Pages = 4”，次轮突然转向不同象限的“Search Bar”和“Time = 4:15 PM EST”。依赖首轮注意力的 PyramidKV 仅给次轮目标留下 13.6%–25.0% 的视觉块；即便按头分配不同空间长度，SparseMM 在目标框内的平均头保留率也碎裂至 23.8%–26.6%。在 Qwen3-VL-32B-Instruct 约 25% 视觉 KV 预算下，跨象限（Cross-Quadrant, XQ）定位基准 ScreenSpot-369 XQ（完整 KV 为 87.93%）与桌面多轮定位基准 OSWorld-G（完整 KV 为 63.76%）的实测对比，进一步揭示了各类路线的短板：

<img src="/images/2612.39449v1/fig_02.webp" alt="Qwen3-VL-32B 在 25% 预算下的定性对比：首轮聚焦蓝框区域后，BatonKV 全视野分组仍完整保留其余视觉块，支撑次轮未见追问。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Qwen3-VL-32B 在 25% 预算下的定性对比：首轮聚焦蓝框区域后，BatonKV 全视野分组仍完整保留其余视觉块，支撑次轮未见追问。*


| 压缩方法 | 压缩范式 | ScreenSpot-369 XQ | OSWorld-G（全追问） |
| :--- | :--- | :---: | :---: |
| KVzip | 查询无关空间驱逐 | 35.70% | 11.79% |
| Ada-KV | 自适应逐头空间驱逐 | 46.46% | 29.26% |
| SparseMM（SynthDoG-1K） | 连续逐头空间分配 | 56.96% | 36.24% |
| Task-KV（视觉适配） | 头级异构缓存 | 26.25% | 18.34% |
| DuoAttention-Text | 头级双分支缓存 | 79.00% | 43.23% |

其中，KVzip 在精度暴跌之余，还在 DocVQA 上额外付出 1,384 ms 的图像描述重建开销；而现有头级缓存（Task-KV、DuoAttention-Text）虽在保留头上避免了空间空洞，却因未能准确识别视觉关键头，在精细定位任务上同样大幅失分。

<span class="hl hl-red">视觉证据丢失在推理模型上还会触发输出失控</span>。在 Qwen3-VL-4B-Thinking（涵盖 50 页 DocVQA、50 张 ChartQA 与 60 张 ScreenSpot 截图）评测中，关键画面被驱逐后，模型会因反复猜测引发长思维链（Long-CoT）膨胀：即使单轮生成上限设在 384 Token，SparseMM-BBox 的跨轮平均总输出仍从完整 KV 的 184 Token 飙升至 295 Token，DocVQA 的 ANLS 得分跌至 12.94，ScreenSpot XQ 仅剩 7.32%。相比之下，在稀疏精选分组上保住完整视野的 BatonKV-Interp 将输出稳在 191 Token，同时维持了 85.73 的 DocVQA ANLS 与 79.27% 的 ScreenSpot XQ。

## 稀疏视觉中继头

既然空间驱逐会在未见追问中裁掉关键视觉块，一个顺理成章的替代思路便是换个维度压缩：放弃在所有注意力头上削减空间分辨率，<mark class="hl hl-mark">改为只在少数关键头上保留完整视野</mark>。这一设想成立的前提，在于细粒度视觉证据确实经由模型内部极少数固定的注意力头传递。为了验证这一点，可以在 Qwen3-VL-32B-Instruct（共 64 层、每层 8 个分组查询注意力 [Grouped-Query Attention, GQA] 的 KV 分组，总计 512 组）上开展反事实视觉 KV 移植（Counterfactual Visual-KV Transplantation）实验。

实验的做法很直接：准备成对的“受体图像”与“供体图像”，固定受体侧的首轮文本缓存，仅在待测的 GQA 分组上用供体的视觉 KV 覆盖受体，随后提出针对供体图像的问题。若模型答出了供体内容，说明视觉证据正是借由这批分组完成中继的。测试涵盖两套严格筛选的样本：80 对上下半图互换的 GUI 截图（排除跨中线目标），以及 100 对完全无页面重叠的严格不相交 DocVQA 文档页。在仅移植 15%（77/512）GQA 分组的条件下，不同筛选策略的因果迁移表现差异悬殊：


| 移植分组来源（Qwen3-VL-32B） | 移植比例 | GUI 半图互换命中率（80 对） | 严格不相交文档 ANLS（100 对） |
| :--- | :---: | :---: | :---: |
| BatonKV（2R 参考掩码） | 15%（77 组） | 98.75%（79/80） | 96.46 |
| BatonKV-AttnMass（无梯度） | 15%（77 组） | 100.00% | 84.60 |
| Duo-Visual MSE | 15%（77 组） | 26.25% | 24.99 |
| 互补集合（BatonKV 其余分组） | 85%（435 组） | 0.00%（0/80） | 12.11* |

*\*注：互补集合的文档测试基于 80 对相邻文档集，同集下 BatonKV 为 93.74 ANLS。*

这组对照揭示了视觉信息通路极高的稀疏性：仅占总量 15% 的 77 个分组，便承载了 98.75% 的 GUI 空间定位迁移与 96.46 的文档识别迁移；反观剩下的 435 个分组（占 85% 显存），即便全部移植也几乎无法传递空间坐标信息（GUI 命中率 0.00%）。同时，不同视觉任务所依赖的中继头存在明显分化——在 80 对相邻文档与 GUI 的对照中，基于 OCR 框标定的 SparseMM 能拿到 95.77 的文档 ANLS，但 GUI 命中率只有 20.00%。此外，<span class="hl hl-blue">这些关键中继头在网络深度上呈非连续分布</span>：它们主要聚集在中高层（L34–L58），但在较浅层（L15–L30）和最末端（L59–L63）仍零星保留着负责字形与拼写的 OCR 专用分组。正因如此，简单的连续层带剪枝会导致 DocVQA 精度下降 12.7 个百分点。

<img src="/images/2612.39449v1/fig_04.webp" alt="Qwen3-VL-32B 反事实视觉 KV 移植结果：在 GUI 定位与文档问答成对样本上，少数关键分组承载了绝大部分供体视觉信息迁移。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Qwen3-VL-32B 反事实视觉 KV 移植结果：在 GUI 定位与文档问答成对样本上，少数关键分组承载了绝大部分供体视觉信息迁移。*

更关键的是，反事实移植测得的因果迁移率能够强预测留出集上的真实压缩表现。在 15% 预算下横向评估 12 种截然不同的分组掩码（涵盖 BatonKV 各变体、前归一化梯度、SparseMM、DuoAttention 及随机掩码等），双域因果迁移率与留出四任务综合得分 Macro-4 的皮尔逊相关系数达到 $$r = 0.901$$（斯皮尔曼 $$\rho = 0.916$$，$$p = 0.0005$$）。单域迁移同样能跨分布预测下游任务：GUI 迁移率强预测分布外基准 OSWorld-G（$$r = 0.934$$），严格不相交文档迁移率则强预测 DocVQA（$$r = 0.942$$）与 ChartQA（$$r = 0.884$$）。即便剔除随机掩码、低分掩码或整个 BatonKV 家族，这一强相关性依然稳固（$$r > 0.85$$）。这表明，精准锁定这批稀疏且非连续分布的全视野视觉中继头，正是破解多轮未见追问压缩难题的核心抓手。

## 全视野分组掩码

明确了视觉证据高度集中在少数中继头之后，工程上最直接的落地方案，就是把多轮推理的缓存布局彻底固化下来，省去在线筛选的开销。BatonKV 采用静态双桶的 GQA（Grouped-Query Attention）分组布局，为模型的 $$L$$ 层共 $$L \times H_{\text{kv}}$$ 个 KV 分组构造一张查询无关的二值掩码 $$M^* \in \{0, 1\}^{L \times H_{\text{kv}}}$$。在总预算 $$\sum_{l,h} M^*_{l,h} = K$$ 下，被选中的分组（$$M^*_{l,h}=1$$）保留全部 $$N_v$$ 个视觉 Token 以维持完整视野，其余分组（$$M^*_{l,h}=0$$）则剔除可驱逐视觉集合 $$\mathcal{E}$$，仅保留 4 个均匀分布的空间锚点（Spatial Anchors）与全部文本 KV。这样一来，在线推理时每层最多只需维护两种定长序列桶，既保留了多模态旋转位置编码的逻辑索引，又大幅简化了底层调度——以 Qwen3-VL-32B 在 25% 预算下为例，平均每层仅需 1.61 个桶，远低于连续分配方案 SparseMM 的 5.75 个桶。

确定哪 $$K$$ 个分组该留下来，仅依赖极轻量的离线校准。整个过程只需 48 条与测试集严格隔离的两轮纯答案探针，包括 24 条 GUI 定位样本（以目标框中心坐标的交叉熵作为监督，无需推理期边界框）和 24 条 DocVQA 文档问答样本（无需 OCR 词级框）。校准阶段在全保留状态下对两轮回答做一次带梯度检查点的前向与反向传播，统计各 GQA 分组对答案交叉熵的绝对梯度敏感度，再将 GUI 与 OCR 两个域的得分各自转为百分位排名并取逐元素最大值，最终截取 Top-$$K$$ 冻结为 $$M^*$$。这套看似简单的单轮梯度筛选之所以有效，背后依赖两项关键机制：规避注意力归一化带来的梯度衰减，以及避开连续门控硬截断时的二值化失真。

<img src="/images/2612.39449v1/fig_01.webp" alt="BatonKV 整体框架与离线校准流程：基于 24 条 GUI 定位与 24 条文档问答两轮纯答案探针筛选关键 GQA 分组，固化静态双桶视觉缓存布局。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*BatonKV 整体框架与离线校准流程：基于 24 条 GUI 定位与 24 条文档问答两轮纯答案探针筛选关键 GQA 分组，固化静态双桶视觉缓存布局。*

### 后归一化插值

衡量某个视觉分组有多重要，直觉做法是在 Softmax 归一化之前，给可驱逐视觉集合 $$\mathcal{E}$$ 的注意力权重乘上一个标量门控 $$g \in (0, 1]$$，再看输出对 $$g$$ 的一阶导数。不过，一旦放进 Softmax 分母中求导，就会触发隐蔽的饱和衰减陷阱。记单个查询头落在 $$\mathcal{E}$$ 上的注意力总质量为 $$m = \sum_{j \in \mathcal{E}} p_j$$，前归一化门控输出 $$o_{\text{pre}}(g)$$ 在 $$g=1$$ 处的局部梯度满足：



{% raw %}$$
\left.\frac{\partial o_{\text{pre}}}{\partial g}\right\vert{}_{g=1} = m(1-m)(\bar{v}_{\mathcal{E}} - \bar{v}_{\bar{\mathcal{E}}})
$${% endraw %}



其中 $$\bar{v}_{\mathcal{E}}$$ 与 $$\bar{v}_{\bar{\mathcal{E}}}$$ 分别代表可驱逐视觉区域与保留上下文区域的条件值向量均值。问题出在系数 $$(1-m)$$ 上：某个视觉头越是死死盯住图像细节，它的视觉注意力质量 $$m$$ 就越趋近于 1，结果 $$(1-m)$$ 反而把它的梯度硬生生压向零。譬如当 $$m = 0.92$$ 时，$$m(1-m) = 0.0736$$，仅保留了原始权重 $$m$$ 的 8%，最核心的视觉中继头因此被严重低估。

破局的方法是<span class="hl hl-blue">把门控移到 Softmax 之后</span>，即后归一化线性插值（Post-Softmax Linear Interpolation）。对于首轮之后的查询，分别独立计算全视野分支 $$o_{\text{full}}$$ 与剔除 $$\mathcal{E}$$ 后的受限分支 $$o_{\text{evict}}$$，再以标量 $$\alpha$$ 做线性混合 $$o_{\text{post}}(\alpha) = \alpha o_{\text{full}} + (1-\alpha) o_{\text{evict}}$$。此时输出对 $$\alpha$$ 的导数恒等于 $$o_{\text{full}} - o_{\text{evict}} = m(\bar{v}_{\mathcal{E}} - \bar{v}_{\bar{\mathcal{E}}})$$，彻底消除了 $$(1-m)$$ 衰减因子。推广到共享同一组 KV 的 GQA 分组时，若记各查询头及答案位置上的局部内积为 $$u_r$$，两种参数化的分组梯度分别为 $$g_{\text{pre}} = \sum_r (1-m_r)u_r$$ 与 $$g_{\text{post}} = \sum_r u_r$$。由于分组内部各位置存在符号抵消，后归一化带来的端到端增益随模型架构而异：在 Qwen3-VL-32B 上，15% 预算下仅带来 +1.31 pp 的温和提升（25% 预算下为 +0.77 pp）；但在 InternVL3.5-4B 的 DocVQA-150 上，将前归一化切换为后归一化可直接挽回 +21.5 pp 的精度（从 53.0% 升至 74.5%）。

### 二值化投影代价

光有后归一化插值还不足以解释全部现象。同样采用后归一化混合、且在完全相同的 48 张校准图上训练的 Duo-Visual MSE，在 32B 模型 15% 视觉预算下的四任务均分依然暴跌至 39.64，而 BatonKV 能维持在 81.31（单轮）至 81.42（两轮参考）。症结在于训练时的连续门控与部署时的硬截断之间存在一道鸿沟。

将连续优化得到的门控向量 $$a \in [0, 1]^N$$ 按固定预算硬投影为二值掩码 $$b_K = \mathrm{TopK}(a) \in \{0, 1\}^N$$ 时，以第二轮回答交叉熵 $$L(\cdot)$$ 衡量，隐状态均方误差（MSE）蒸馏与答案交叉熵（CE）监督在部署端的最终误差之差 $$\Delta L_{\text{hard}}$$，可以拆解为连续解差距与二值化投影代价两项之和：



{% raw %}$$
\Delta L_{\text{hard}} = \Delta L_{\text{soft}} + \Delta R
$${% endraw %}



其中 $$\Delta L_{\text{soft}} = L(a_{\text{MSE}}) - L(a_{\text{CE}})$$ 衡量连续门控阶段的损失差，而 $$\Delta R = \bigl(L(b_{K,\text{MSE}}) - L(a_{\text{MSE}})\bigr) - \bigl(L(b_{K,\text{CE}}) - L(a_{\text{CE}})\bigr)$$ 则刻画了硬 Top-$$K$$ 截断给 MSE 带来的额外投影惩罚。在 Qwen3-VL-4B 与 8B 上进行的严格受控诊断（固定 288 组取 $$K=43$$、对齐初始化与优化器步长，在 761 条固定首轮样本上评估）清晰暴露了这一机制：在同域的 ScreenSpot 与 DocVQA 上，MSE 在硬投影后承受了显著更高的额外代价，$$\Delta R$$ 分别达到 +0.340 nats/token（4B）和 +0.177 nats/token（8B）。在 8B 模型上，连续态下的 MSE 甚至原本占优（$$\Delta L_{\text{soft}} = -0.137$$），可一旦执行 Top-$$K$$ 二值化，这笔优势立刻被 $$\Delta R$$ 吞噬殆尽，最终反转为 $$\Delta L_{\text{hard}} = +0.040$$。

从机理上看，隐状态 MSE 倾向于用大量处于中间小数态的门控共同拼凑出中间层特征的近似表达，<span class="hl hl-red">这些脆弱的软组合在硬截断为 0 或 1 时极易崩塌</span>；答案交叉熵则直接锚定最终生成目标，迫使梯度集中在真正决定答案输出的稀疏中继头上。更进一步，上述受控实验还表明，免参的单轮绝对梯度打分不仅省去了多轮迭代调参，在 4B 与 8B 诊断集上反而比迭代 3 轮的 CE 优化高出 +6.05–7.86 pp 与 +7.31–7.46 pp，在 32B 上也与可选的两轮重打分持平甚至略优（25% 预算下 83.75 对比 83.23）。以极简的单轮后归一化交叉熵梯度完成分组筛选，由此成为 BatonKV 的默认核心算法。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">离线单轮筛选的两重避坑</strong></div>
  <p class="article-callout__body">把门控后置到 Softmax 之外可消除高视觉注意力头的梯度衰减，而直接用答案交叉熵替代隐状态蒸馏，能避免软门控硬二值化时的精度崩塌，使单轮免参打分成为最优解。</p>
</aside>

## 极限预算下的表现

为了在统一口径下衡量多轮未见追问的精度退化，评估体系采用四任务等权均值指标 Macro-4，涵盖 DocVQA 追问 ANLS、ChartQA 追问准确率、ScreenSpot 跨象限（Cross-Quadrant）定位与 OSWorld-G 桌面多轮定位。在 Qwen3-VL-32B-Instruct 上，当全视野分组预算为 25%（128/512 组）时，仅需<span class="hl hl-green">离线单轮校准、在线筛选耗时 0.0 ms</span> 的 BatonKV（1R MaxPct）取得 83.75 分，紧贴未压缩的 Full KV（83.78 分）；同期对比的同行评审基线则普遍下滑，Ada-KV、KVzip 与 Task-KV 分别落后 BatonKV（2R Ref.）24.01、35.83 与 49.30 个百分点。


| 方法（Qwen3-VL-32B） | 筛选方式 | 25% 预算 Macro-4 | 15% 预算 Macro-4 |
| :--- | :--- | :---: | :---: |
| BatonKV（1R MaxPct） | 离线单轮梯度 | 83.75 | 81.31 |
| BatonKV（2R Ref.） | 离线两轮梯度 | 83.23 | 81.42 |
| Duo-Visual MSE | 隐状态蒸馏 | 77.97 | 39.64 |
| SparseMM（SynthDoG-1K） | 在线连续驱逐 | 68.52 | 56.85 |
| Task-KV | 在线头级分配 | 33.94 | 16.29 |

*注：Full KV 基线为 83.78；所有方法均完整保留 100% 对话文本 KV。*

真正拉开差距的考验在 15% 极限预算（77/512 组）。此时主流基线大面积失守，Duo-Visual MSE 跌至 39.64，SparseMM 降至 56.85，而 BatonKV 仍维持在 81.31（1R MaxPct）至 82.06（1R Joint）。与无梯度变体 BatonKV-AttnMass（仅按视觉注意力质量排序）的对照尤为清晰：25% 预算下两者相近（32B 差 0.71 pp，8B 差 2.43 pp）；收紧至 15% 后，BatonKV 的优势在 32B 上扩至 +4.75 pp（81.42 对比 76.66），在 8B 上更跃升至 +18.01 pp（预算收紧交互效应分别为 +4.04 pp 与 +15.58 pp，$$p=0.0001$$）。预算宽裕时，按注意力质量粗选尚能覆盖多数中继头；一旦预算见底，唯有对答案交叉熵求导，才能把真正传递跨轮证据的稀疏中继头从高注意力噪声头中剥离出来。

至于收益究竟归功于头筛选、二值布局还是在线动态挑词，两组解耦实验给出了明确拆解。在锁定 SparseMM 连续长度分布不变的固定多重集置换中，仅将头排序换为 BatonKV，15% 预算下的 ScreenSpot 追问准确率即暴涨 +44.01 pp；再改为二值 $$\{N_v, 4\}$$ 布局，跨象限准确率另增 +2.89 pp 并省去在线打分。进一步在 8B 与 32B 上以相同实际保留率（$$\rho_{\text{vis}}=24.9\%$$）展开 $$3\times 2$$ 因子交叉实验，将三类头筛选器（STE、AttnMass、BatonKV）与静态均匀锚点、在线动态前景选词 $$\mathcal{F}$$ 正交组合。结果表明，只要用 BatonKV 选准全视野分组，在线动态选词在 32B 上与静态锚点无显著差异（差值 0.44 pp，$$p=0.519$$），在 8B 上反而拉低了精度（静态锚点领先 +7.79 pp）。可见，<mark class="hl hl-mark">精准的头筛选才是守住多轮视觉保真度的关键</mark>，配套零开销的静态锚点已足够稳健。

## 物理部署的权衡

压缩率若不能转化为真实的硬件吞吐，在工程落地时便失去了意义。连续异构缓存（譬如 SparseMM）按头分配了精细的保留长度，但在 Qwen3-VL-32B 的 25% 预算下平均每层会产生 5.75 个不同长度的计算桶，带来明显的调度碎片；在线筛选方案则额外增加了首轮打分延迟。

BatonKV 的静态双桶布局规避了这两类开销。掩码离线冻结使在线筛选延迟归零（0.0 ms）；在 32B 模型 25% 预算下，全网有 39% 的层完全剪枝（单桶），61% 为混合层（双桶），平均每层仅需维护 1.61 个计算桶，并独立追踪逻辑位置以兼容多模态三维旋转位置编码（3D M-RoPE）。物理实测中，这一规整布局将缩放点积注意力（Scaled Dot-Product Attention, SDPA）延迟从 14.6 ms 降至 5.3 ms（降低 2.75 倍），峰值解码吞吐量由 787 tok/s 升至 1,238 tok/s（提升 1.57 倍）。

### 显存换分辨率

头级筛选作用于空间维度，与数值量化天然正交。将分桶张量与逐 Token、逐头的对称物理 INT8 量化结合后，计入 FP16 缩放因子，每元素仅占 8.125 比特；在 25% 分组预算下，随着视觉 Token 增多，<span class="hl hl-green">视觉 KV 显存最高可缩减 7.88 倍</span>。

省出的显存除了支撑更高并发，还能直接反哺图像分辨率。在严格的单图物理 INT8 字节预算测试中（要求每张高分辨率图的实际缓存均不超过低分辨率基线，350 张图达成 0/350 违规），将节省的显存重分配给更高分辨率后，Qwen3-VL-32B 在高密界面定位上获得大幅跃升：OSWorld-G 提升 28.5 个百分点，ScreenSpot-Pro 提升 50.0 个百分点（$$p = 0.0001$$）。


| 物理部署维度（Qwen3-VL-32B） | 基线表现 | BatonKV 实测效果 | 测试条件 |
| :--- | :--- | :--- | :--- |
| 每层计算桶数 | 5.75（SparseMM） | 1.61（39% 单桶 / 61% 双桶） | 25% 视觉分组，0.0 ms 筛选 |
| SDPA 计算延迟 | 14.6 ms | 5.3 ms（降 2.75 倍） | 物理推理，静态双桶布局 |
| 峰值解码吞吐 | 787 tok/s | 1,238 tok/s（升 1.57 倍） | 物理推理，静态双桶布局 |
| 显存换分辨率（OSWorld-G / ScreenSpot-Pro） | 低分辨率全缓存 | +28.5 pp / +50.0 pp | 严格单图物理 INT8 约束（0/350 违规） |

### 架构适用边界

全视野头级缓存存在明确的工程边界，在两类场景下收益会明显收窄。

其一是粗粒度语义基准。将 32B 的 25% 冻结掩码零重校准迁移至自然图像与视频任务时，TextVQA（83.96% 对 Full KV 85.07%）与 MMBench（90.00% 对 90.11%）均保持了高保真度。不过，在 RefCOCO+、GQA 和 Video-MME 这类偏重物体级或全局视频脉络的任务上，图像的宏观语义本就能在空间驱逐下幸存，BatonKV 仅与 SparseMM 持平（分别相差 -0.25、-0.69 与 -0.39 个百分点）。只有当未见追问需要反复回查精确坐标、微小图标或密集文字时，全视野中继头才能建立决定性优势。

其二是混合线性注意力架构。譬如结合门控增量网络（Gated DeltaNet）与全 Softmax 注意力的 Qwen3.5-9B，其<span class="hl hl-red">线性层已将大部分序列历史折叠进固定尺寸状态</span>，可供头级缓存压缩的视觉冗余相应减少，因此不同压缩方案之间的精度差距明显收敛，实际选型时需结合模型自身的注意力配比综合权衡。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">选型边界与架构适配警示</strong></div>
  <p class="article-callout__body">静态双桶布局在细粒度定位与密集文档多轮追问中收益最大，还可将省出的显存反哺分辨率；但在粗粒度视频语义任务或混合线性注意力架构上，头级压缩的相对优势会显著收窄。</p>
</aside>
