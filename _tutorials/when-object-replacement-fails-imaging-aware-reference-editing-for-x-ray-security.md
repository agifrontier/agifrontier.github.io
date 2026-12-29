---
layout: default
title: "XrayDoor：突破内容替换假设的 X 光成像感知编辑"
seo_title: "XrayDoor：突破内容替换假设的 X 光成像感知编辑"
description: "XrayDoor 将违禁品合成重构为成像感知参考编辑，在自动预测合理布局的基础上保留物体与背景的真实重叠交互。在自然图像编辑中，往场景里插入一个新物体通常等价于局部像素替换。这是因为可见光成像遵循光学遮挡（Occlusion）与深度排序规律，前景物体会自然盖住后方的背景。"
arxiv_id: "2612.40782"
paper_published: "2026-12-24"
published_at: "2026-12-29T13:15:10.647565+08:00"
topics:
  - "AI安全"
tags:
  - "BLM"
  - "PAF"
  - "X-ray security image synthesis"
  - "XRCS"
  - "XrayDoor"
  - "attenuation-inspired diffusion guidance"
related_tutorials:
  - "mememind-reference-guided-trace-construction-for-offline-context-optimization"
  - "recursive-synthesis-for-long-horizon-terminal-tasks"
  - "compositional-diffusion-with-maximal-noise-transitions-for-long-horizon-planning"
  - "a-survey-on-large-language-model-llm-security-and-privacy-the-good-the-bad-and-t"
---

<p class="paper-original-title" lang="en">When Object Replacement Fails: Imaging-Aware Reference Editing for X-ray Security Images</p>

自然图像编辑常将物体插入视作局部内容替换，但 X 光安检图像遵循物质衰减叠加规律，直接替换极易抹除原有背景结构。XrayDoor 将违禁品合成重构为成像感知参考编辑，在自动预测合理布局的基础上保留物体与背景的真实重叠交互。

> ArXiv 原文：https://arxiv.org/abs/2612.40782v1

## 内容替换的失效

在自然图像编辑中，往场景里插入一个新物体通常等价于局部像素替换。这是因为可见光成像遵循光学遮挡（Occlusion）与深度排序规律，前景物体会自然盖住后方的背景。一旦进入 X 光安检场景，这条常识就会彻底失效。安检机采用双能 X 光透射成像，射线穿过层叠行李时，不同材质依据有效原子序数产生差异化衰减，在伪彩色图像中分别呈现为橙色（有机物）、绿色（混合物）和蓝色（无机物）。相互重叠的物品会共同决定最终的透射强度与显色，哪怕新插入的违禁品本身画得再逼真，只要强行覆盖原有像素，就会破坏底层行李结构，制造出违背成像规律的失真重叠。

面对这种随空间变化的材质叠加，现有的两类合成思路各有局限。早期的 X 光数据增强多采用 Alpha 混合（Alpha Blending）、泊松融合（Poisson Fusion）或手工合成规则，虽能保留一部分背景轮廓，但固定的融合权重很难适应复杂行李中千变万化的局部材质交互。近年来兴起的扩散模型参考图像编辑器（Reference-based Image Editor），譬如 Paint-by-Example 和 AnyDoor，在目标外观保真度上表现突出，却依然沿用区域内容替换的建模假设：模型越是追求插入物体的纹理还原，就越容易<span class="hl hl-red">擦除或扭曲重叠区域的原有背景</span>；反之，若强行保留背景，插入目标的特征又会变得模糊。此外，这类编辑器普遍依赖人工框选插入区域，随意指定的位置和尺寸极易与行李容器上下文脱节。

<img src="/images/2612.40782v1/fig_01.webp" alt="传统参考编辑依赖人工布局与像素替换，易致 X 光背景失真与重叠异常；XrayDoor 以自动布局与成像感知融合保留透射结构。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*传统参考编辑依赖人工布局与像素替换，易致 X 光背景失真与重叠异常；XrayDoor 以自动布局与成像感知融合保留透射结构。*


| 合成范式 | 代表方法 | 布局来源 | 区域融合机制 | X 光场景下的主要局限 |
| :--- | :--- | :--- | :--- | :--- |
| 传统手工融合 | Alpha 混合、泊松融合 | 人工或随机 | 固定权重或梯度混合 | 难以适应空间变化的材质重叠交互 |
| 常规扩散编辑 | Paint-by-Example、AnyDoor | 人工指定掩码 | 区域内容替换与重绘 | 背景结构畸变、重叠失真、位置尺度失衡 |
| 成像感知编辑 | XrayDoor | 上下文自动预测 | 衰减启发的自适应融合 | 属于图像空间近似，非严格物理透射仿真 |

要跳出内容替换的陷阱，X 光违禁品合成需要被重新定义为<span class="hl hl-blue">成像感知的参考编辑</span>（Imaging-Aware Reference Editing）问题。在给定背景图像 $$I_{bg}$$ 和参考目标 $$I_{tg}$$ 时，编辑过程需要用上下文感知的自动布局 $$L$$ 替代人工指定的编辑掩码 $$M$$，同时引入衰减启发的融合引导 $$\Theta$$，将整个任务拆解为两个互补的核心问题：物体应当插在哪里，以及如何在保留既有背景结构的前提下与周围材质自然融合。

## 上下文布局预测

在解决违禁品与背景如何叠加之前，X 光参考编辑首先要回答“插在哪里”的问题。传统参考编辑器多依赖人工划定插入框，一旦位置偏离行李轮廓或尺度失调，后续融合再精细也会显得突兀。为此，XrayDoor 引入边界框定位模块（Box Location Module，BLM），将违禁品放置转化为类目标检测任务，自动输出契合场景的插入位置与尺度。

不同违禁品的尺寸差异显著，但直接建模边界框的宽 $$w$$ 和高 $$h$$ 并不稳定。譬如刀具、剪刀等细长物品，在传送带上只要发生平面旋转，宽高就会剧烈变化。为了获取<span class="hl hl-blue">对旋转更稳健的尺度表征</span>，BLM 改用最大边长 $$s = \max(w, h)$$ 刻画目标大小，并为每个类别 $$c$$ 建立三分量高斯混合模型（Gaussian Mixture Model，GMM，取 $$K=3$$）来拟合其尺度分布：



{% raw %}$$
p(s \mid c) = \sum_{k=1}^{K} \pi_{c,k}\,\mathcal{N}(s \mid \mu_{c,k}, \sigma_{c,k}^2)
$${% endraw %}



其中 $$\pi_{c,k}$$、$$\mu_{c,k}$$ 与 $$\sigma_{c,k}$$ 分别表示类别 $$c$$ 下第 $$k$$ 个高斯分量的混合权重、均值和标准差。三个分量既能覆盖同类物品的常见尺度变化，又可保持先验结构简洁。

预测插入框时，BLM 通过特征融合模块 $$\Phi(\cdot)$$ 整合三路互补信息：感知行李内部结构的场景上下文特征 $$F_{bg}$$、提供语义条件的类别特征 $$F'_{class}$$，以及由 GMM 统计量编码的类别几何先验特征 $$F_{prior}(c)$$，再交由轻量级 YOLOv5 风格检测头输出插入框的中心坐标与宽高 $$(x, y, w, h)$$。训练阶段，该模块在 $$512 \times 512$$ 分辨率下独立优化，联合采用目标性、Smooth L1 框回归、GIoU 与分类四项标准检测损失，权重均设为 1.0。

由于同一件行李往往存在多个合理的放置点，布局质量更适合以合理性而非检测精度衡量。在 PIXray 基准上，相比随机放置策略，BLM 将面积比例误差（ARE）降至 31.64%，容器包含率（CIR）达到 88.20%，同时满足中心落在行李内且覆盖率不低于 80% 的<span class="hl hl-green">有效放置率（VPR）升至 72.56%</span>；其位置熵（PE）为 87.39，略低于随机放置，说明它在大幅提升放置合理性的同时，仍保留了较好的空间分布多样性。

## 物理启发自适应融合

确定违禁品的插入位置与尺度后，核心难题转向如何将其融入原有行李结构。X 光图像的透射叠加特性决定了全局统一权重难以适应空间变化的材质交互。为此，XrayDoor 引入物理启发自适应融合（Physics-inspired Adaptive Fusion, PAF）模块，由优先级映射模块（Priority Mapping Module, PMM）与三阶段自适应融合（Three-stage Adaptive Fusion, TAF）协同完成衰减启发的扩散引导。

<img src="/images/2612.40782v1/fig_02.webp" alt="XrayDoor 整体流程：边界框定位模块依背景与参考物类别预测插入布局，物理启发自适应融合模块完成透射叠加编辑。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*XrayDoor 整体流程：边界框定位模块依背景与参考物类别预测插入布局，物理启发自适应融合模块完成透射叠加编辑。*

### 像素级融合优先级

在重叠区域内，保留参考物体、保留原有背景还是让两者共同显现，取决于双方像素的相对衰减强弱。PMM 将裁剪后的参考物体 $$I'_{tg}$$ 与背景区域 $$I'_{bg}$$ 输入共享的多层感知机（MLP）编码器与回归头 $$H_\tau$$，预测像素级相对融合优先级 $$\tau \in [0, 1]$$。这里的 $$\tau$$ <span class="hl hl-red">仅表征衰减相关的相对顺序，不等同于标定的物理衰减系数</span>。

取差值 $$\Delta\tau = \tau_{tg} - \tau_{bg}$$ 后，正值偏向插入物，负值偏向背景。PMM 先以带灵敏度参数 $$\beta$$ 的 Sigmoid 映射转换 $$\Delta\tau$$，再借助邻近权重（$$\gamma = 0.06$$）将优先级相近的像素拉向中性值 $0.5$，随后经 $$\operatorname{Refine}(\cdot)$$ 对类背景像素及暗部、强边缘结构做规则修正，输出最终的软重叠优先级图 $$M_{\mathrm{soft}}$$。

由于安检图像缺乏像素级物理衰减真值，PMM 依靠 X 光伪彩色规则构造伪标签进行独立训练：依据 RGB 比例、亮度与饱和度划分有机（橙）、混合（绿）、无机（蓝）三类材质，按蓝高于绿、绿高于橙的经验顺序结合亮度映射生成连续优先级监督。损失函数联合材质分类与优先级回归两项，权重设为 $$\lambda_{\mathrm{mat}} = 1.0$$ 与 $$\lambda_{\tau} = 1000$$，以平衡两类损失的数值量级。

### 三阶段扩散引导

拿到 $$M_{\mathrm{soft}}$$ 后，TAF 摒弃一刀切的像素替换，以低阈值 $$t_l = 0.4$$ 和高阈值 $$t_h = 0.6$$ 将归一化至 $$[0, 1]$$ 的像素划分为三类区域：


| 区域类型 | $$M_{\mathrm{soft}}(p)$$ 区间 | 融合目标 | 成像意图 |
| :--- | :--- | :--- | :--- |
| 参考保留区 | $$\ge 0.6$$ | $$I'_{tg}(p)$$ | 突出高衰减插入物主体外观 |
| 乘性融合区 | $$(0.4, 0.6)$$ | $$I'_{tg}(p) \odot I'_{bg}(p)$$ | 近似相近材质叠加后的变暗效应 |
| 背景保留区 | $$\le 0.4$$ | $$I'_{bg}(p)$$ | 完整保留强衰减原有行李结构 |

其中逐元素相乘 $$\odot$$ 以简洁的图像空间运算近似透射叠加的变暗现象。为了将三阶段偏好注入 Stable Diffusion v2.1，TAF 在训练与推理期采取了分层介入策略。

训练期同步施加潜空间与图像空间约束。潜空间中，先将 $$M_{\mathrm{soft}}$$ 缩放至潜变量分辨率得到 $$M_z$$，对变分自编码器（VAE）编码的背景潜变量施加与当前扩散潜变量 $$x_t$$ 共享的高斯噪声 $$\epsilon \sim \mathcal{N}(0, \mathbf{I})$$ 得到 $$x_{bg,t}$$，再按掩码更新潜表示：



{% raw %}$$
\tilde{x}_t = M_z \odot x_t + (1 - M_z) \odot x_{bg,t}
$${% endraw %}



该操作在参考主导区保留生成特征，在背景主导区恢复原始结构。在训练去噪轨迹的末期 20%，TAF 进一步在图像空间构造融合教师图像 $$I_{\mathrm{tea}}$$，在掩码 $$M = M_{\mathrm{soft}} \odot M_{\mathrm{shape}}$$ 内计算解码预测图与教师图的颜色一致性损失，以 $$\lambda_{\mathrm{color}} = 0.05$$ 并入标准扩散目标。

推理期则刻意收窄干预窗口：在默认 46 步采样中，<mark class="hl hl-mark">前 90% 步数保持自由生成，仅在最后 10% 步数激活 TAF</mark>，每步执行“解码至图像空间—按 $$M_{\mathrm{soft}}$$ 自适应融合—重编码回潜空间”的闭环更新。这种末期引导兼顾了扩散模型的生成弹性与最终的重叠细节。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">末期引导的权衡之道</strong></div>
  <p class="article-callout__body">TAF 不在全采样链路强行锁死像素，而是留出前九成步数释放扩散先验，仅在收尾阶段用软优先级图纠偏重叠细节，以较低介入代价兼顾纹理自然度与透射结构。</p>
</aside>

## 区域一致性度量

在自然图像编辑中，CLIP-I、DINO-I 等特征相似度指标通常足够可靠：只要生成区域与参考物体在语义和纹理上高度一致，编辑结果便算成功。不过，将这套标准直接搬到 X 光安检场景中，反而会产生明显的误判。在透射叠加机制下，<mark class="hl hl-mark">一味追求参考相似度会诱导模型直接覆盖原有行李结构</mark>；譬如 AnyDoor 在 CLIP-I、DINO-I 和 DINO 三项指标上均高于 XrayDoor，但它以破坏重叠区背景为代价，换来的却是失真的合成外观。

为同时衡量前景保真与背景留存，需要引入 X 射线区域感知一致性分数（X-ray Region-aware Consistency Score, XRCS）。测试时，所有方法共用冻结的 PMM，仅凭参考物体与原始背景生成软优先级图 $$M_{\mathrm{soft}}$$，将图像划分为前景区、掩码内背景主导区（$$M_{\mathrm{soft}} < 0.3$$）与外部背景区，避免区域划分受生成结果干扰。基于局部结构相似性（SSIM），该方法分别计算前景相对于未编辑背景的归一化相似度增益 $$S_{\mathrm{obj}}$$，以及内外背景保留得分的调和平均 $$S_{\mathrm{bg}}$$，最终定义为：



{% raw %}$$
\mathrm{XRCS} = 100 \times \mathrm{HM}(S_{\mathrm{obj}}, S_{\mathrm{bg}})
$${% endraw %}



其中 $$\mathrm{HM}(\cdot)$$ 为带数值稳定项的调和平均。调和平均对短板极为敏感，顾此失彼的方案会直接失分——在 PIXray 的 7,500 对样本基准上，AnyDoor 的 XRCS 仅为 9.65，XrayDoor 则达到 29.02。

<img src="/images/2612.40782v1/fig_03.webp" alt="XrayDoor 与 AnyDoor、XSyn、DreamFuse 等方法的定性对比，呈现 X 光重叠区前景保真与背景留存的效果差异。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*XrayDoor 与 AnyDoor、XSyn、DreamFuse 等方法的定性对比，呈现 X 光重叠区前景保真与背景留存的效果差异。*

除自动指标外，PIXray 基准还从大模型评审、人工盲测与下游检测三个维度进行了交叉验证：


| 评估维度 | 测试条件与基线 | 核心结果 |
| :--- | :--- | :--- |
| 区域一致性（XRCS） | PIXray 7,500 对样本，统一 BLM 布局 | XrayDoor 达 29.02，显著高于 AnyDoor（9.65） |
| GPT 感知评审 | 15 类共 75 例/方法，四维 1–5 分制 | Top-1 占比 50.44%，平均排名 1.83（全方法最优） |
| 人类偏好研究 | 50 名受试者，30 组对比样本盲测 | Top-1 占比 54.40%，平均排名 1.77（全方法最优） |
| 指标与人类一致性 | 对比 30 组样本的人工排序 | 斯皮尔曼相关系数 0.744，成对一致率 81.9% |
| 下游违禁品检测 | PIXray 高重叠场景，对比仅真实数据训练 | RetinaNet、Faster R-CNN、FCOS 的 AP 分别提升 1.34、1.20、0.85 个百分点 |

其中，XRCS 的斯皮尔曼秩相关系数（Spearman's rank correlation）与成对一致率均高于 CLIP-I、DINO-I、DINO 及 GMSD-I，更能贴合人眼对 X 光重叠合理性的判断。而在下游检测端，加入 XrayDoor 合成数据后，三类检测器的整体 AP 与 $$\mathrm{AP}_{75}$$ 均达到最优，且<span class="hl hl-green">在高重叠杂乱场景中增益最明显</span>，直接印证了成像感知编辑对安检识别的实用价值。

## 物理近似的边界

将成像先验引入扩散编辑，缓解了内容替换假设在 X 光场景下的水土不服，但落到实际工程中，仍需看清这套机制的近似本质与运行代价。无论是 PMM 预测的相对优先级 $$\tau \in [0, 1]$$，还是 TAF 在混合区域采用的逐像素乘性融合，本质上都属于受比尔-朗伯定律（Beer-Lambert Law）启发的 RGB 空间近似，距离经过严格标定的双能 X 光透射仿真还有明显差距。$$\tau$$ 并未与真实的线性衰减系数 $$\mu$$ 建立定量对应，图像空间的相乘也只能定性模拟重叠变暗，无法精确还原复杂材质在高低能射线下的真实衰减比。

这种近似定位带来了几处明确的工程边界。首先在跨设备泛化上，PMM 的监督信号源自经验性的伪彩色规则——依据 RGB 比例、亮度与饱和度，将橙、绿、蓝三色分别映射为有机、混合与无机材质优先级。不同安检机厂商的伪彩调色板往往存在差异，<span class="hl hl-red">一旦迁移到配色标准不同的机台，既有规则伪标签便可能失效</span>，需要重新标定或微调 PMM。其次在推理开销上，默认 46 步采样的末期 10% 阶段需要在每一步执行 VAE 解码、图像空间融合与重编码，相比纯潜空间扩散增加了额外的编解码延迟与重建损耗。此外，当前框架仅面向单目标插入，尚未显式建模多件违禁品相互叠压时的耦合衰减；而评估指标 XRCS 依赖冻结的 PMM 划分区域，衡量的是视觉层面的区域一致性，同样不能等同于物理成像精度。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">跨机台迁移与叠压边界</strong></div>
  <p class="article-callout__body">伪彩规则依赖特定厂商的调色板定义，更换安检机型时需重新校准或微调优先级模块；若业务涉及多件违禁品相互叠压，现有单目标乘性近似也难以保证物理保真。</p>
</aside>

在安检数据增强的落地选型中，可以结合业务约束权衡取舍：


| 合成路线 | 核心机制 | 主要代价与局限 | 推荐适用场景 |
| :--- | :--- | :--- | :--- |
| 手工融合（Alpha / 泊松） | 固定权重或梯度混合 | 难以适应空间变化的材质重叠 | 在线实时增强、低重叠常规样本扩充 |
| XrayDoor 成像感知编辑 | 上下文布局与衰减启发融合 | 依赖伪彩规则、末期编解码开销、单目标 | 离线长尾违禁品扩充、高重叠包裹检测 |
| 物理透射仿真 | 双能衰减系数与射线追踪 | 依赖底层物理标定参数，建模门槛高 | 跨机台物理验证、新型安检设备仿真 |

对多数基于固定型号安检机的检测任务而言，离线采用 XrayDoor 补充高重叠与长尾类别样本，能够<span class="hl hl-green">在视觉合理性与工程成本之间取得务实平衡</span>。若业务需要跨厂商机台部署，或要求在单张包裹图像中同时合成多件相互叠压的违禁品，则需在管线中补充面向目标设备的伪彩校准，或引入更严格的物理先验加以约束。
