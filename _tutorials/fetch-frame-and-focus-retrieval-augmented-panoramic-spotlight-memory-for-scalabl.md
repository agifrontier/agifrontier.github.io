---
layout: default
title: "F³SVG：面向自回归矢量图生成的检索增强双路视觉记忆"
seo_title: "F³SVG：面向自回归矢量图生成的检索增强双路视觉记忆"
description: "F³SVG 在冻结的 7.6B 骨干末层仅增加 3.3% 的可训练双路记忆参数，便为单遍矢量图解码补齐了结构化外部视觉引导。可缩放矢量图形（Scalable Vector Graphics, SVG）以路径、曲线、填充和图层等顺序指令描述视觉内容，具备语义可编辑和分辨率无关的特性。"
arxiv_id: "2612.40242"
paper_published: "2026-12-24"
published_at: "2026-12-29T13:15:10.647565+08:00"
topics:
  - "RAG"
  - "知识系统"
tags:
  - "Autoregressive SVG Decoding"
  - "CLIP-Based Retrieval"
  - "Decoder-Side Visual Guidance"
  - "F³SVG"
  - "MMSVGBench"
  - "Panoramic Memory"
related_tutorials:
  - "retrieval-augmented-generation-for-large-language-models-a-survey"
  - "learning-to-focus-focal-attention-for-selective-and-scalable-transformers"
  - "mom-mixtures-of-scenario-aware-document-memories-for-retrieval-augmented-generat"
  - "spotlight-attention-towards-efficient-llm-generation-via-non-linear-hashing-base"
---

<p class="paper-original-title" lang="en">Fetch, Frame, and Focus: Retrieval-Augmented Panoramic-Spotlight Memory for Scalable Vector Graphics Generation</p>

自回归语言模型虽能逐令牌生成矢量图代码，却常因缺乏显式视觉参考而陷入部件缺失、布局漂移或笔触重复。F³SVG 在冻结的 7.6B 骨干末层仅增加 3.3% 的可训练双路记忆参数，便为单遍矢量图解码补齐了结构化外部视觉引导。

> ArXiv 原文：https://arxiv.org/abs/2612.40242v1

## 纯文本解码的盲区

可缩放矢量图形（Scalable Vector Graphics, SVG）以路径、曲线、填充和图层等顺序指令描述视觉内容，具备语义可编辑和分辨率无关的特性。由于底层代码天然呈现文本序列形态，近年来的文本到 SVG（Text-to-SVG）生成顺理成章地转向了自回归路线：将矢量图序列化为 Token 流，由大语言模型逐词解码。这种做法优雅且易于扩展，但只要目标图形包含较多部件、较深的组合层级或需要长距离空间协同，纯文本解码的脆弱性就会迅速暴露。

实际生成中，纯文本自回归模型反复出现三类典型失效：其一是部件缺失（Part Omission），肢体、配饰或背景等关键语义元素被直接略过；其二是布局漂移（Layout Drift），随着解码步数拉长，各部件的相对位置与比例逐渐失调；其三是重复笔触（Repetitive Strokes），解码器陷入局部循环，持续输出冗余的绘制指令。这三类问题指向同一个根源：SVG 生成横跨语言与视觉的特殊边界，<mark class="hl hl-mark">代码语法是线性的，目标产物却要求严格的二维几何与构图一致性</mark>。文本提示虽然交代了“画什么”，却极少提供“如何排布坐标与组织层级”的结构上下文。解码器在漫长的序列生成中缺乏显式视觉参照，好比蒙眼临摹，一旦早期坐标稍有偏差，后续步骤便难以自我纠偏。

为缓解这一困境，现有文生矢量图方案大致演化出三条相邻路线，各自在结构可控性与推理效率之间做了不同取舍：


| 生成范式 | 代表方法 | 核心机制 | 主要局限 |
| :--- | :--- | :--- | :--- |
| 无外部参考自回归 | IconShop、StarVector、OmniSVG | 直接以文本提示驱动单遍逐 Token 解码 | 缺乏外部视觉参照，长序列易出现部件缺失、布局漂移与重复笔触 |
| 迭代光栅优化 | DiffVG、VectorFusion、SVGDreamer | 借助可微光栅化与文生图先验，在像素空间反复优化路径 | 迭代耗时高，且像素目标易产生杂乱、缺乏语义结构的冗余路径 |
| 内部视觉引导 | DuetSVG | 在 SVG 解码前先由模型内部生成中间视觉引导 | 仍受限于模型自身先验，缺少外部显式且结构化的参考约束 |

梳理这三条路线不难发现，现有方案仍留有一块清晰的范式缺口：如何在保留单遍自回归高效性的前提下，于解码阶段引入外部检索且结构化的视觉参考。面向这一缺口，F³SVG（Fetch, Frame, and Focus）提出了一套检索增强的解码侧视觉记忆框架——先检索并按绘制顺序拆解参考矢量图，再将<span class="hl hl-blue">全局与局部双路视觉记忆轻量注入冻结的自回归骨干</span>。接下来的章节将沿着这一数据流，依次拆解其参考检索、双路记忆与末层注入机制。

<img src="/images/2612.40242v1/fig_01.webp" alt="现有文生矢量图生成范式对比与 F³SVG 生成样例，凸显单遍自回归引入外部视觉参考后的结构完整性。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*现有文生矢量图生成范式对比与 F³SVG 生成样例，凸显单遍自回归引入外部视觉参考后的结构完整性。*

## 拆解参考路径

要在单遍自回归解码中引入外部视觉参考，首要环节是高效地找到相关样例，并将其转化为模型易于消化的结构化表征。F³SVG 将这一前置流程称为 Fetch 阶段。为避免在训练的每个优化步重复执行在线检索与特征提取，<span class="hl hl-green">参考库构建采用离线预计算策略</span>：利用冻结的 CLIP-ViT-L/14 文本编码器，将 250K 规模参考语料库（采样自 MMSVG-Illustration）中的 SVG 文本描述编码为归一化向量，再借助 FAISS 构建检索索引。面对任意文本提示，系统通过文本相似度检索出 Top-3（$$K=3$$）个参考 SVG；训练阶段会预先剔除样本自身匹配，并将检索结果与后续视觉特征一并缓存，推理阶段则直接以用户输入提示词查询同一索引库。

不过，整张参考图虽然能呈现大致构图，却难以直接指导具体笔触的局部绘制。SVG 本质上是一段按先后次序排列的 `<path>` 元素序列，天然携带绘制顺序与部件层次。为此，Fetch 阶段为每条路径计算复杂度分数——综合按指令类型加权的绘制命令数量与路径边界框的空间跨度——再沿原始绘制顺序，通过复杂度均衡启发式算法将每个参考 SVG 切分为 $$G=4$$ 个有序路径组（path groups）。为防止切分后丢失局部部件在画布与绘制时序中的坐标，每个路径组 $$g_i$$ 都会附带一个六维空间标签（spatial tag）：



{% raw %}$$
\mathbf{m}_i = (c_x, c_y, w, h, z_{\mathrm{start}}, z_{\mathrm{end}})
$${% endraw %}



其中 $$(c_x, c_y, w, h)$$ 表示该路径组边界框的归一化中心坐标与宽高，$$z_{\mathrm{start}}, z_{\mathrm{end}} \in [0, 1]$$ 对应组内首尾路径在整个 SVG 绘制序列中的起止位置（$$z=0$$ 为首条路径，$$z=1$$ 为末条路径）。

完成分组后，系统将整张参考 SVG 与切分出的 $$N_s = K \times G = 12$$ 个路径组分别光栅化渲染为图像，交由冻结的 Qwen2.5-VL 视觉编码器提取两路互补的视觉表征：


| 视觉表征类型 | 渲染输入来源 | 样本规模 | 承载的结构信息 |
| :--- | :--- | :--- | :--- |
| 场景令牌（scene tokens） | 完整参考 SVG 图像 | $$K = 3$$ 组（每组长 $$T$$） | 整体构图、部件清单与全局空间布局 |
| 细节令牌（detail tokens） | 独立路径组子图像 | $$N_s = 12$$ 组 | 绑定于有序分组的局部几何与轮廓结构 |

经过检索、有序切分与双路编码，原本扁平的外部矢量样例被整理为<span class="hl hl-blue">“全局场景 + 局部有序组”的分层视觉素材</span>，为后续双路视觉记忆的压缩与路由奠定了基础。

## 双路视觉记忆

拿到场景令牌与细节令牌后，若将全部视觉特征直接拼接送入解码器，不仅会拉长上下文序列，还会让不同参考图与局部路径的特征相互混杂。为此，F³SVG 将视觉参考拆成一静一动两条记忆路径：Frame 阶段提炼全局构图，Focus 阶段按需调取局部几何。

<img src="/images/2612.40242v1/fig_02.webp" alt="F³SVG 整体架构流程，串联 Fetch 参考检索与有序路径分组、Frame 全景压缩及 Focus 局部稀疏路由三阶段。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*F³SVG 整体架构流程，串联 Fetch 参考检索与有序路径分组、Frame 全景压缩及 Focus 局部稀疏路由三阶段。*

### 全景记忆

同一提示词检索出的 $$K=3$$ 张参考 SVG，在部件清单、主体比例与整体布局上往往高度相似，但落到单根曲线的走势与笔触风格又各不相同。全景记忆（Panoramic Memory）的任务，正是跨参考图提取共性构图，同时滤除单张图的笔画差异。

具体做法是将 $$K$$ 张参考图的场景令牌展平为 $$\mathbf{X}_{\mathrm{flat}} \in \mathbb{R}^{KT \times d}$$（$$T$$ 为单图令牌数，$$d$$ 为骨干特征维度），先投影至 $$d_q = 1024$$ 维空间，再由带 $$P=32$$ 个可学习查询向量的 6 层 Q-Former 联合编码，最后映射回 $$d$$ 维，得到全景记忆 $$\mathbf{M}_{\mathrm{pan}} \in \mathbb{R}^{32 \times d}$$。联合编码让查询向量能够同时关注全部参考图，把反复出现的空间排布强化下来。由于槽位数 $$P$$ 远小于原始令牌总数 $$KT$$，这 32 个槽位天然构成了一道信息瓶颈（information bottleneck），<span class="hl hl-blue">迫使模型舍弃细碎的笔触几何，只保留稳定的全局布局与部件结构</span>，并在解码全过程中持久广播给每一个生成位置。

### 聚光灯路由

全景记忆稳住了大局，但高度压缩也会抹去绘制具体路径所需的局部几何。Focus 阶段承接此前切分出的 $$N_s = K \times G = 12$$ 个有序路径组，构建面向局部细节的聚光灯记忆（Spotlight Memory）。

这里采用“单组单槽”的独立编码策略：12 个路径组分别经过参数共享的 6 层 Q-Former（维度同样为 $$d_q = 1024$$），每组仅分配 1 个共享查询向量 $$\mathbf{q}_{\mathrm{spot}}$$，输出 1 个对应槽位。之所以避免提前混合，是因为不同路径组在绘制次序和几何形态上差异很大，过早聚合会模糊部件边界。为在共享编码后保留槽位身份，每个槽位还会叠加两项位置信息：可学习的组编号嵌入 $$\mathbf{e}_{\mathrm{id}}^{(i)}$$，以及经两层 MLP 映射至 $$d$$ 维的空间标签 $$\mathbf{m}_i$$，最终堆叠成 12 槽记忆库 $$\mathbf{M}_{\mathrm{spot}} \in \mathbb{R}^{12 \times d}$$。

即便局部特征已按槽归位，解码器在绘制某一路径时，绝大多数槽位仍与当前笔画无关，<span class="hl hl-red">全量平均反而会重新引入干扰</span>。Focus 因此引入了基于令牌状态的轻量稀疏路由（sparse routing）：路由器将解码隐藏状态 $$\mathbf{h}$$ 与 $$\mathbf{M}_{\mathrm{spot}}$$ 投影至 $$d_r = 256$$ 维共享空间，通过点积计算每个位置 $$\ell$$ 对 12 个槽位的打分 $$\mathrm{score}_{\ell:}$$，并经 Softmax 得到完整分布 $$\mathbf{p}_{\ell}^{\mathrm{full}}$$。

为了同时决定“看哪个槽”以及“多大程度信任它”，路由器先根据 $$\mathbf{p}_{\ell}^{\mathrm{full}}$$ 的信息熵计算熵置信度（entropy-based confidence）$$c_\ell$$——分布越集中，置信度越高；随后执行硬 Top-1 选择（$$k=1$$），直接以选中槽位作为输出值（不额外叠加值投影），按置信度调制注入强度：



{% raw %}$$
\mathbf{r}_\ell = c_\ell \cdot \mathbf{M}_{\mathrm{spot}}[j^*], \quad j^* = \arg\max_j \mathrm{score}_{\ell j}
$${% endraw %}



式中 $$j^*$$ 为位置 $$\ell$$ 得分最高的唯一槽位索引，$$\mathbf{M}_{\mathrm{spot}}[j^*]$$ 为该槽对应的局部特征向量。借助这种稀疏选择，每个解码步只聚焦一个路径组，在保留精细几何的同时避免了多组特征混叠。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">一静一动的双路分工</strong></div>
  <p class="article-callout__body">全景记忆借窄槽位瓶颈滤除单图笔触噪声，为全序列提供稳定构图骨架；聚光灯记忆则以硬 Top-1 稀疏路由按需取用单一路径组，在不混叠特征的前提下补齐局部几何。</p>
</aside>


| 对比维度 | 全景记忆（Frame） | 聚光灯记忆（Focus） |
| :--- | :--- | :--- |
| 输入来源 | 3 张整图的场景令牌（展平联合输入） | 12 个路径组的细节令牌（逐组独立输入） |
| 编码与槽位 | 6 层 Q-Former（$$d_q=1024$$），32 槽 | 共享 6 层 Q-Former（$$d_q=1024$$），12 槽（单组单槽） |
| 身份标识 | 无 | 组编号嵌入 $$\mathbf{e}_{\mathrm{id}}^{(i)}$$ + 两层 MLP 空间标签 |
| 访问方式 | 全局持久广播至所有解码位置 | $$d_r=256$$ 路由器执行熵置信度调制的 Top-1 稀疏选择 |

## 末层门控注入

双路视觉记忆就绪后，如何接入冻结的 28 层 OmniSVG 骨干而不冲垮预训练先验，成为关键的工程取舍。F³SVG <span class="hl hl-blue">仅在解码器末四层（L25–L28）实施注入</span>——隐藏状态在此处才直接决定具体路径坐标与几何形态。具体而言，先对当前层隐藏特征 $$\mathbf{h}$$ 做层归一化（Layer Normalization）得到 $$\tilde{\mathbf{h}} = \mathrm{LN}(\mathbf{h})$$，再让全景分支经多头跨注意力（Multi-Head Cross-Attention，MHA）广播全局构图，聚光灯分支经稀疏路由器提取局部上下文，最后以残差形式汇入主干：



{% raw %}$$\mathbf{h}' = \mathbf{h} + \alpha_{\mathrm{pan}}\,\mathrm{MHA}(\tilde{\mathbf{h}}, \mathbf{M}_{\mathrm{pan}}) + \alpha_{\mathrm{spot}}\,\mathrm{Router}(\tilde{\mathbf{h}}, \mathbf{M}_{\mathrm{spot}})$${% endraw %}



其中 $$\alpha_{\mathrm{pan}}$$ 与 $$\alpha_{\mathrm{spot}}$$ 是逐层独立的可学习标量门控，初值均设为 $0.05$。偏小的初始化能让训练初期的解码分布贴近冻结骨干，避免未经对齐的外部特征骤然扰乱自回归生成。

在 10K 训练样本、1K 留出测试集的受控消融协议下，完整模型在各项指标上全面领先。仅保留全景记忆的变体位居其次，能稳住整体轮廓但易遗漏局部细节；直接叠加聚光灯记忆却撤掉路由时，部分局部属性虽有补足，整体稳定性反而低于完整方案。保持架构不变、仅在输入端分别打乱全景或聚光灯参考时，生成质量均明显下滑，且打乱全景输入引发的全局构图崩坏更为剧烈，这排除了单纯靠增加参数量涨点的可能，证实增益来自语义对齐的外部视觉参考。

沿着同一 10K 协议继续对照输入形态、访问方式与注入深度，可提炼出三条可迁移的设计原则：


| 设计原则 | 10K 协议消融对照变体 | 核心发现 |
| :--- | :--- | :--- |
| 保留结构拆解 | 扁平化双跨注意力（Dense Ref Attn）、视觉前缀（Visual Prefix）、移除空间标签 | 层级组织优于直接拼入平铺视觉令牌；缺少位置与绘制顺序标签会导致槽位分工弥散 |
| 选择性访问局部 | 全槽聚合（Top-12）、移除熵置信度调制、随机槽位 | 广播全部槽位或脱钩解码状态均削弱效果，局部参考须稀疏按需读取并叠加置信度加权 |
| 深层连续注入 | 均匀四层（L7/14/21/28）、仅末层（L28）、固定缩放 0.03 | 同参数量下浅层注入收益偏弱，单层干预过窄，视觉引导宜集中于末段连续数层 |

门控参数的训练轨迹也印证了双路的层级分工。随着优化推进，L27–L28 层中全景门控的均方根幅值（RMS）显著拉大并占据主导，聚光灯门控则维持在接近零的轻量区间。即便不做人工调度，解码器也会自发以全景记忆担当持久的构图骨架，仅在必要位置借聚光灯记忆做克制的局部微调。

<img src="/images/2612.40242v1/fig_05.webp" alt="解码器 L26 层的路径级路由置信度诊断与门控训练动态，反映双路视觉记忆在生成过程中的层级分工。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*解码器 L26 层的路径级路由置信度诊断与门控训练动态，反映双路视觉记忆在生成过程中的层级分工。*

## 轻量扩展的边界

在 MMSVGBench（包含 MMSVG-Icon 与 MMSVG-Illustration 两个子集）的统一评测下，F³SVG 仅在 250K 插画样本上微调了 257M 新增参数，占冻结 7.6B 骨干（OmniSVG）的 3.3%。在完全保留单遍自回归解码与原骨干权重的前提下，该方案在成功率（Success Rate）、CLIP-T、美学评分（Aesthetic Score）及 HPS v2 等核心指标上持续优于或持平 OmniSVG，整体表现也能与 GPT-5.4 等闭源前沿通用模型并驾齐驱，呈现出更均衡的跨指标发挥。


| 生成范式 | 外部视觉先验 | 输出结构特征 | 主要工程约束 |
| :--- | :--- | :--- | :--- |
| 迭代光栅优化 | 借助光栅化目标反复微调 | 视觉丰富，但路径易杂乱、缺乏连贯层级 | 推理耗时高，难以单遍生成 |
| 纯文本自回归（OmniSVG） | 无显式参考 | 单遍解码快，长序列易现漏件与漂移 | 依赖基座内化几何先验 |
| 闭源前沿通用模型（如 GPT-5.4） | 依赖超大规模通识预训练 | 粗粒度语义稳健，常退化为简陋几何基元 | 局部刻画偏弱，部署成本高 |
| 检索增强双路记忆（F³SVG） | 离线检索并拆解有序路径组 | 部件几何、轮廓与空间关系更完整连贯 | 依赖高质量参考库与特征预计算 |

不过，参数侧的轻量扩展将一部分成本转移到了数据与检索链路。构建涵盖 250K 矢量样本的离线索引，需要用冻结的 CLIP-ViT-L/14 维护 FAISS 向量库，并提前经 Qwen2.5-VL 计算场景与细节特征。同时，双路记忆的收益高度依赖参考对齐度——打乱输入的对照实验已经表明，参考错配会直接拉低生成质量，其中全景记忆错配引发的衰减尤为明显，因为错误的全局骨架会直接带偏画面构图。

因此，这套架构在工程上有着清晰的适用边界。譬如在图标库、设计系统或特定风格的商业插画等垂直场景中，团队本就积累了结构规整的存量矢量资产，在冻结 7B 级基座上挂载 3.3% 的记忆模块，就能以较低训练开销（8 张 A100 80 GB 即可完成微调）显著补齐几何保真度。但只要面对极度开放、<span class="hl hl-red">参考库内缺乏相似结构的长尾题材，检索引入的先验便容易失效甚至产生干扰</span>，此时退回无参考解码或交由前沿通用模型兜底，反而是更稳妥的选型。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">检索增强的隐性前提</strong></div>
  <p class="article-callout__body">参数微调的轻量收益建立在离线特征库与高语义对齐之上。存量资产规整的垂直设计场景最能放大这套架构的性价比；面对开放长尾题材时，参考错配反而会带偏全局构图。</p>
</aside>
