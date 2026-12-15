---
layout: default
title: "MAPP：不是硬拉近跨语言表征，而是用探针专攻性能差距"
seo_title: "MAPP：不是硬拉近跨语言表征，而是用探针专攻性能差距"
description: "本文提出的 MAPP 框架改用非线性探针直接捕捉跨语言性能差距，在三项任务上超越传统距离与对比对齐基线，同时稳住了低资源语言的输出身份。在多语言场景下，大语言模型（LLM）的能力分布极其不均。"
arxiv_id: "2612.15402"
paper_published: "2026-12-09"
published_at: "2026-12-15T13:15:08.463834+08:00"
topics:
  - "AI安全"
tags:
  - "Cross-Lingual Representation Alignment"
  - "MAPP"
  - "Machine Translation"
  - "Middle-Layer Representations"
  - "Multilingual Large Language Models"
  - "Nonlinear Probes"
related_tutorials:
  - "rethinking-cross-lingual-gaps-from-a-statistical-viewpoint"
  - "hplt-30-very-large-scale-multilingual-resources-for-llm-and-mt-mono-and-bi-lingu"
  - "reconstructing-kv-caches-with-cross-layer-fusion-for-enhanced-transformers"
  - "omnilingualgaia2-evaluating-the-multilingual-gap-in-frontier-ai-agents"
---

<p class="paper-original-title" lang="en">MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing</p>

直接拉近大语言模型的跨语言表征距离，往往在提升低资源语言能力的同时洗掉其语种身份。本文提出的 MAPP 框架改用非线性探针直接捕捉跨语言性能差距，在三项任务上超越传统距离与对比对齐基线，同时稳住了低资源语言的输出身份。

> ArXiv URL：https://arxiv.org/abs/2612.15402

在多语言场景下，大语言模型（LLM）的能力分布极其不均。以 MGSM 数学基准为例，当要求模型使用提问语种进行推理时，Qwen3-30B-A3B 在英文上的正确率高达 $$96.3\%$$，切换到斯瓦希里语后却骤降至 $$41.2\%$$。由于绝大多数高质量标注数据集中在少数高资源语言中，如何通过跨语言迁移（Cross-Lingual Transfer）将模型在英文等强势语种上具备或新学到的能力，无痛迁移到低资源语言，一直是多语言大模型的核心课题。

早期路线多在输出层做文章，比如把高资源语言的回答翻译成低资源语言做监督微调，或用高资源上下文作为教师策略进行蒸馏。但模型的隐藏状态（Hidden States）蕴含着比最终解码文本稠密得多的内部信息，单靠输出分布监督不仅会漏掉这些未完全言说出来的推理线索，还会受困于跨语言语义等价判断的难题。随着学界发现大模型在中间层会把不同语言的同义句编码到相近的语义空间——这一现象与柏拉图表征假说（Platonic Representation Hypothesis）高度契合，且某语种的中间层表征越接近英文，模型在该语种上的任务表现往往越好——“跨语言表征对齐”逐渐成为主流方向。

然而，这条路线隐藏着一个棘手的副作用：无论是基于欧氏距离的直接拉近，还是利用对比学习（Contrastive Learning）让平行句对的隐状态彼此靠拢，这些目标都在奖励平行句表征的“完全重合”。它们没有区分表征差异里哪些与任务能力有关，哪些只是语种本身的身份标识。结果就是，模型在对齐训练后常常出现语种漂移，明明被要求用低资源语言作答，却张口输出英文。即便加入额外的语言保持损失函数，也只是在输出端亡羊补牢，没能解决训练信号本身混杂着噪声的根本问题。另一派思路试图通过奇异值分解或线性概念擦除，把表征空间切分成“语种无关的语义子空间”和“语种专属子空间”，但这又强行假设语义与语种信息是线性可分的——而已有研究表明，大模型中大量跨语言知识并不能靠线性变换解耦。

### 把“语种味”和“能力差”拆开看

在设计新方法之前，作者先做了一组控制变量极严的激活引导（Activation Steering）实验，用来验证一个直觉：跨语言表征差异里，真正该对齐的到底是什么？

实验选在 Llama-3.1-8B-Instruct 的第 16 层（典型的中间层）和 MASSIVE 槽位填充任务上进行。作者先用高资源语言（如英文）的任务数据微调出一个基础模型 $$B$$，此时模型在英文上表现优异，在低资源语言上明显落后。接着，用带有标注的同领域低资源语言数据继续微调模型 $$B$$，直到它在高低资源两种语言上的任务表现大致持平，得到一个“神谕”模型 $$O$$。为了保证微调前后的隐状态处于同一计算基准，两个阶段的微调都只在第 16 层挂载 LoRA 适配器，其余所有参数全部冻结。

基于这两个模型处理平行句对时的均值池化隐状态，作者将基础模型中从低资源语言 $$l$$ 指向高资源语言 $$h$$ 的表征位移，近似拆解为语种分量 $$\Delta_{\mathrm{lang}}$$ 与性能分量 $$\Delta_{\mathrm{perf}}$$ 之和。由于神谕模型在两种语言上已基本消除性能差距，其残余的表征差异被用来估计语种分量：



{% raw %}$$\Delta_{\mathrm{lang}} \approx h_h^O - h_l^O$${% endraw %}



再从基础模型的完整位移中减去这一语种分量，便分离出了代表任务能力落差的性能分量：



{% raw %}$$\Delta_{\mathrm{perf}} = (h_h^B - h_l^B) - (h_h^O - h_l^O)$${% endraw %}



作者对这套诊断框架的局限性保持了清醒的态度：它依然依赖线性可分假设，且假定语种分量在微调前后大致稳定，整体任务指标持平也不意味着每一条样本都完全对齐。但恰恰是在这样一套近似拆解下，两个分量依然展现出了截然不同的几何性格。

<img src="/images/2612.15402v1/6f6b55fab8ed8f2435e650fa782818157f05a0e8b83acb24c16e1ebaaff4098d_fig_01.webp" alt="英文与斯瓦希里语在第16层PCA平面上的质心分布" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

第一个发现直接戳破了“全量距离对齐”的幻觉。即便在任务表现已经拉平的神谕模型中，英文与斯瓦希里语的隐状态依然各自抱团、按语种聚类。在英文与四种低资源语言的配对统计中，$$\Delta_{\mathrm{lang}}$$ 的欧氏范数远大于 $$\Delta_{\mathrm{perf}}$$。换句话说，平行句对之间绝大部分的表征距离，其实是由“这是两种不同语言”造成的，而非“模型没理解这句话”。拿完整表征距离当训练目标，模型大部分力气都花在了抹除语种特征上。

<img src="/images/2612.15402v1/e5c226eed5b7e3587ea9dc4d6d67a430ffafc7dd523932c139b25882aacb660d_fig_02.webp" alt="语种分量与性能分量的范数分布、夹角及随层数变化的比例" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

第二个发现印证了中间层的特殊地位。当作者逐层重复上述单层 LoRA 实验并绘制 $$\|\Delta_{\mathrm{perf}}\|_2 / \|\Delta_{\mathrm{lang}}\|_2$$ 的中位数比值时，性能分量的相对占比在第 10 层附近达到峰值（约 $0.54$）。这说明模型确实在中间层执行着更具语种无关性的核心语义加工，也是跨语言对齐最值得介入的黄金区间。第三个发现则说明这两个分量并非同一方向的缩放：在原始第 16 层空间中，每条样本的 $$\Delta_{\mathrm{perf}}$$ 与 $$\Delta_{\mathrm{lang}}$$ 向量夹角中位数高达 $$104^\circ$$，对应余弦相似度约 $$-0.25$$，方向重叠非常有限。

几何差异最终在推理干预中转化成了剧烈的行为分化。作者在基础模型推理低资源样本时，将缩放系数为 $$\alpha$$ 的引导向量叠加到第 16 层的每个低资源内容 Token 上，分别测试沿性能分量、语种分量、完整表征差异以及随机向量的干预效果。

<img src="/images/2612.15402v1/c266131d6a0d4cac49d8fd36b9902e381a4af9071e3ac9b0a017ec0841669f77_fig_03.webp" alt="不同引导方向与强度下的槽位F1分数及低资源语种Token保留率" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

结果极具说服力。当引导强度提升至 $$\alpha = 1.5$$ 时，仅沿着 $$\Delta_{\mathrm{perf}}$$ 引导，宏平均槽位 F1 从无干预时的约 $16.5$ 跃升至 $28.1$，同时低资源语言的输出 Token 占比仍稳稳停留在 $$90.9\%$$（无干预基准约为 $$92\%$$）。事实上，早在 $$\alpha = 1$$ 时性能分量就已确立领先，到了 $$\alpha = 1.5$$ 更是在全部 12 组语言配对中无一例外拿下了最高 F1。反观沿着完整表征差异或语种分量进行引导，中等强度下虽有微弱起色，但到了 $$\alpha = 1.5$$，槽位 F1 分别暴跌至 $11.5$ 和 $10.7$，低资源语种保留率更是崩塌到 $$33.8\%$$ 和 $$33.3\%$$。强行混入语种分量，不仅摧毁了输出语言身份，连带着任务表现也一起拖下了水。

### 用翻译差距训练“性能探针”

既然性能分量如此有效，为什么不直接拿神谕模型算出来的 $$\Delta_{\mathrm{perf}}$$ 去训练大模型？原因很现实：构造神谕模型需要目标任务的低资源标注数据，而现实中恰恰缺的就是这些数据；此外，线性拆解的假设在复杂任务和深层非线性表征面前也很容易失效。

面对这一困境，作者提出了 **MAPP**（Multilingual Alignment through Performance-gap Probing）。它的核心转向非常干脆：既然手工拆解语种和性能既昂贵又不准确，不如直接用探针（Probe）去“学”出一个对语种免疫、只对性能差距敏感的非线性对齐信号。

<img src="/images/2612.15402v1/107fa017caedbfcd146407adf1cc25a0aad95dc1b5964ae2237ebe6025017279_fig_04.webp" alt="MAPP框架流程：左侧利用三语平行语料训练探针，右侧利用探针指导双语表征对齐" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

要让探针具备跨任务泛化能力，监督信号不能绑定在某个特定下游任务上。作者选择了一个极为巧妙的通用代理指标：让冻结的大模型把一对高、低资源平行句 $$x_h^{(i)}$$ 和 $$x_l^{(i)}$$，分别翻译成同一种第三语言 $$o$$，并计算模型生成同一条参考译文 $$y_o^{(i)}$$ 时的归一化对数似然差值 $$g_i$$。

这一设计一举解决了两个老大难问题。一方面，机器翻译本身高度依赖通用语言理解，已有研究证实跨语言的翻译质量与多种下游任务表现存在强相关性，因此翻译性能差距足以作为通用能力落差的代理信号。另一方面，如果直接用平行语料的下一个 Token 预测（Next-Token Prediction）困惑度来衡量模型在不同语言上的好坏，会陷入“苹果比橘子”的困境，因为不同语言的词表切分和信息密度天生不同；而统一翻译到同一个第三语言参考译文 $$y_o^{(i)}$$ 上，相当于把输出语种和措辞彻底锁死，两个对数似然值因此可以直接相减比较。当低资源输入的翻译似然低于高资源输入时，$$g_i$$ 为负；两者翻译水平一致时，$$g_i$$ 归零。

更务实的是数据的复用效率。三语平行语料只在训练轻量级探针 $$f_\phi$$ 时用到一次，第三语言的参考译文仅负责算出监督标签 $$g_i$$。探针本身只接收冻结大模型某一层的双语隐状态序列 $$(H_h^{(i)}, H_l^{(i)})$$ 作为输入。一旦探针训练完成并冻结参数，后续指导大模型做表征对齐时，只需要普通的双语平行句对，完全不再需要第三语言参考译文，也不需要任何低资源语言的下游任务标注。

在具体训练大模型时，MAPP 将“探针引导的双语表征对齐”与“高资源语言标注数据上的常规监督微调”交替进行。这一训练范式有一个非常优雅的收敛性质：如果大模型本身已经进化成了一个真正的多语言强者，在高低资源语言上的表现旗鼓相当，那么 MAPP 探针预测出的性能差距就会趋近于零，几乎不再施加任何梯度惩罚；而传统的全量距离对齐目标即便在模型能力完全持平后，依然会执着地去消除残余的语种身份差异。

### 两条非线性探针路线：跨注意力与稀疏编码

为了避免重蹈线性假设的覆辙，作者为 MAPP 设计并评估了两种截然不同的非线性探针架构，分别代表了“直接预测差距”和“构建语种无关特征空间”两种思路。

第一种是**跨注意力探针**（Cross-Attention Probe）。由于不同语言的平行句在 Token 长度上往往不相等，直接做句子级的均值池化很容易丢失细粒度的语义错位。作者没有引入外部的词对齐工具，而是让探针自己在翻译差距信号的监督下学习 Token 对齐：由低资源语言的每个 Token 隐状态作为查询（Query），去注意力机制中检索高资源语言的 Token 键与值（Key / Value），经由逐 Token 的多层感知机（MLP）变换后再均值池化，最后通过第二层 MLP 直接回归预测性能差距 $$\hat{g}_i$$。为了防止少数极端翻译样本的异常标签带偏训练，作者采用了 Huber 损失函数——误差小时呈二次惩罚，超过阈值后转为线性惩罚。消融实验证实，这种学会了动态对齐的跨注意力结构，在下游迁移效果上明显优于均匀注意力以及直接对比均值池化向量的普通 MLP。

第二种是**稀疏编码探针**（Sparse-Encoding Probe），它借力了近年来在可解释性领域大放异彩的稀疏自编码器（Sparse Autoencoder，简称 SAE）。预训练好的 SAE 能将稠密隐状态拆解为少量激活的稀疏概念特征，且已有研究表明其中不少特征在跨语言场景下会响应同一概念。但标准的重建与稀疏损失并没有强制要求所有特征都对语种免疫，仍有小部分特征绑定在特定语种上。

因此，作者在 SAE 的基础上额外加入了一项惩罚项，用来缩小平行句稀疏编码之间的距离，并用最终稀疏编码的距离作为内容差异信号。这里藏着一个非常细腻的权衡：探针绝不能把每一对平行句的稀疏编码都硬生生压成完全一样。毕竟，当大模型在不同语言上能力不均时，它从低资源句子里实际解码出的语义本来就和高资源句子存在偏差。好的稀疏探针应当只抹掉“语种差异”，同时忠实保留“因能力不足导致的语义偏差”——唯有当大模型对两种语言解码出相同内容时，两者的稀疏编码才应当重合。

### 实验表现与范式启示

作者在 ARC-Challenge 科学问答、MASSIVE 槽位填充以及 HellaSwag 常识推理三项差异显著的基准上验证了 MAPP，测试场景既包含将低资源语言单独对齐到英文，也涵盖了同时对齐到多个高资源语言组合。在全部三项任务中，MAPP 在低资源语言上的性能提升均稳定超过了基于距离的对齐方法和对比学习基线，并且牢牢保住了低资源语言的输出语种身份。一个同样值得留意的附带收益是，相比传统对齐方法，MAPP 在交替训练中普遍减轻了模型对高资源监督语言的灾难性遗忘——这从侧面印证了，当对齐信号不再粗暴扭曲模型的语种表征结构时，原本学到的高资源能力也更容易得以保全。

跳出具体实验来看，这项工作最值得玩味的地方，在于它重新定义了多语言表征对齐的底层逻辑。过去几年，跨语言对齐大多停留在“几何模仿”阶段，默认只要把低资源语言的隐状态向量搬运到和英文重合的位置，能力就会自然跟上。作者通过受控的引导实验证明，向量空间里的绝大多数距离其实承载着合法的语种身份，强行拉近不仅事倍功半，还会适得其反。

MAPP 将对齐范式从“几何重合”推向了“功能对齐”：不再要求不同语言的隐状态长得一模一样，而是用外部可观测的性能差距去反推哪些隐状态差异真正阻碍了任务表现，再精准消除这一部分。当然，这套机制的上限在很大程度上取决于代理信号的覆盖面——通用领域的机器翻译似然差距虽然与多种理解、推理任务高度相关，但面对高度依赖特定文化常识或复杂代码逻辑的任务时，翻译探针捕捉到的信号是否依然足够完整，仍留有广阔的探索空间。不过至少在当下，用轻量级非线性探针把“能力差”从“语种味”里干净地剥离出来，已经为低资源语言的跨语言迁移指出了一条更克制、也更精准的技术路径。

## 关键图表

<img src="/images/2612.15402v1/cabe36222d95827364585f2a137322f269efb479b34d276b9e633e7a8a38d8a3_fig_06.webp" alt="Figure 6: Base and oracle representations projected onto a common PCA plane within each panel. Triangles mark low-resource language centroids and circles mark high-resource language centroids. The performance-component arrow Δ perf \Delta_{\mathrm{perf}} (5) followed by the dashe" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*Figure 6: Base and oracle representations projected onto a common PCA plane within each panel. Triangles mark low-resource language centroids and circles mark high-resource language centroids. The performance-component arrow Δ perf \Delta_{\mathrm{perf}} (5) followed by the dashe*
