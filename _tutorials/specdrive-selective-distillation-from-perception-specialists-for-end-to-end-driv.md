---
layout: default
title: "SpecDrive：用感知专家选择性蒸馏重塑端到端轨迹规划"
seo_title: "SpecDrive：用感知专家选择性蒸馏重塑端到端轨迹规划"
description: "SpecDrive 通过探针引导的特征筛选与候选轨迹精修蒸馏，将冻结检测、建图专家的几何先验定向注入纯视觉规划器，在多项开闭环基准上取得领先表现。端到端驾驶模型直接将传感器观测映射为未来轨迹，主流做法是先生成一组候选轨迹，再基于学到的场景表征逐一打分、择优输出。"
arxiv_id: "2612.40291"
paper_published: "2026-12-24"
published_at: "2026-12-29T13:15:10.647565+08:00"
topics:
  - "推理"
  - "模型优化"
tags:
  - "Bird's-Eye-View (BEV) Features"
  - "Camera-Only Autonomous Driving"
  - "End-to-End Driving"
  - "Probe-Guided BEV KD"
  - "Refiner KD"
  - "Selective Knowledge Distillation"
related_tutorials:
  - "drivezero-end-to-end-driving-beyond-human-demonstrations"
  - "memorization-dynamics-in-knowledge-distillation-for-language-models"
  - "a-survey-of-reasoning-in-autonomous-driving-systems-open-challenges-and-emerging"
  - "cogflow-bridging-perception-and-reasoning-through-knowledge-internalization-for-"
---

<p class="paper-original-title" lang="en">SpecDrive: Selective Distillation from Perception Specialists for End-to-End Driving</p>

端到端驾驶规划常受困于辅助感知监督失焦、轨迹监督信号稀疏的结构性矛盾。SpecDrive 通过探针引导的特征筛选与候选轨迹精修蒸馏，将冻结检测、建图专家的几何先验定向注入纯视觉规划器，在多项开闭环基准上取得领先表现。

> ArXiv 原文：https://arxiv.org/abs/2612.40291v1

## 感知监督的盲区

端到端驾驶模型直接将传感器观测映射为未来轨迹，主流做法是先生成一组候选轨迹，再基于学到的场景表征逐一打分、择优输出。每条候选的得分都受限于表征捕获到的线索，且相近候选的胜负往往只系于一个细微信号：譬如同一条路径上不同速度的两条候选，前方慢车只影响更快的那一条；略微偏向路沿的候选，才会被道路边界否决。线索的重要性取决于它能否改写候选轨迹的排序，哪怕目标很小或距离很远，也可能决定最终取舍。

为了塑造这样的表征，常见方案是给主干网络挂接 3D 检测、在线建图等辅助感知任务。不过，常规感知损失始终对照标注真值（Ground Truth）评估每个预测框或像素，对候选排序毫无感知；哪怕用规划梯度去重加权感知损失，也很难精确控制共享表征编码了什么。因此，辅助感知指标提升未必换来规划变好，甚至不少舍弃感知标注的模型依然表现不俗。这就暴露出一对核心矛盾：<span class="hl hl-red">标签级感知监督足够稠密，却脱离候选决策</span>；轨迹监督直指决策，却过于稀疏，难以让紧凑的纯视觉编码器独自学出精细的三维几何与道路结构。

预训练的独立感知专家（Perception Specialists，如 3D 检测与在线建图模型）恰好握有这类精细先验，但将其知识迁移到规划器却存在明显盲区。仅模仿输出层的检测框或语义图，信息量几乎超不过原始标注；若直接对齐全量鸟瞰图（Bird's-Eye View, BEV）中间特征，又会因为感知专家本身不做驾驶决策，将大量无关背景噪声塞进容量有限的学生网络，反而拖累性能。另一种思路是向更强的规划教师（Planner Teacher）做知识蒸馏（Knowledge Distillation, KD），但驾驶失误多发生在高度相近的备选方案之间，规划教师只展示了最终偏好的轨迹，既难以点明拉开相近候选差距的场景线索，也无法直接评判学生自己生成的候选。

<img src="/images/2612.40291v1/fig_01.webp" alt="三种端到端驾驶监督范式对比：直接监督真值标注与轨迹、模仿教师规划器输出，以及从感知专家向学生选择性迁移规划相关线索。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*三种端到端驾驶监督范式对比：直接监督真值标注与轨迹、模仿教师规划器输出，以及从感知专家向学生选择性迁移规划相关线索。*


| 监督与蒸馏范式 | 监督信号密度 | 与候选排序的关联 | 核心局限 |
| :--- | :--- | :--- | :--- |
| 标签级辅助感知监督 | 稠密 | 弱（按标注真值评估） | 无法突出决定候选胜负的关键线索 |
| 纯轨迹规划监督 | 稀疏 | 强（直指轨迹目标） | 难以支撑视觉编码器学全精细几何 |
| 全量感知特征蒸馏 | 稠密 | 弱（无差别特征模仿） | 引入大量与行驶无关的背景噪声 |
| 规划教师蒸馏 | 中等 | 间接（依赖教师自有方案） | 难揭示相近候选差异，不评判学生候选 |

由此可见，端到端规划真正需要的，是<mark class="hl hl-mark">拿轨迹评估这把尺子去过滤感知专家的表征</mark>：一方面在 BEV 空间里只抽取左右候选排序的区域、通道与响应，另一方面直接依托感知专家去评判并修正学生自己的候选轨迹。这正是选择性蒸馏（Selective Distillation）框架 SpecDrive 的切入点。

## 探针引导 BEV 蒸馏

预训练的 3D 检测（$$b=\text{det}$$）与在线建图（$$b=\text{map}$$）教师模型各自沉淀了细粒度的目标几何与道路拓扑特征，但它们在独立训练时并未引入规划目标，冻结后的教师鸟瞰图特征（Bird's-Eye View, BEV）$$F_t^{(b)}$$ 自然也不会主动标明哪些空间区域或特征通道决定轨迹安危。为此，探针引导 BEV 蒸馏（Probe-Guided BEV KD）在每个冻结教师 BEV 上外挂一个规划探针（Planning-Grounded Probe，$$P_b$$），充当面向轨迹评估的筛选透镜，再以此驱动网格特征对齐（Grid KD）与锚点响应对齐（Probe KD）两路蒸馏。

探针 $$P_b$$ 本质上是一个以 $$K$$ 条固定锚点轨迹为查询的多头交叉注意力模块，其结构包含两处关键约束。一方面，所有候选锚点在自车附近高度重合，随推演时域拉长才逐渐分岔，若所有注意力头共享同一全时域视野，近处与远处线索就会混作一谈。探针于是将 4 个注意力头划分至近场、中场、远场与全时域四个区间 $$\mathcal{T}_h$$，对应走廊宽度 $$\sigma_h \in \{1.5, 2.2, 2.8, 4.5\}\text{ m}$$，在计算锚点 $$k$$ 对网格单元 $$u$$ 的交叉注意力时，按单元到锚点在该时域内的最小距离 $$d_{h,k,u}$$ <span class="hl hl-blue">施加分时域高斯走廊偏置</span>，并由 Sigmoid 限幅的可学习门控 $$\gamma_h^{(b)} > 0$$ 动态调节偏置强度。另一方面，探针刻意去掉了查询残差连接，避免模型仅凭静态锚点几何就死记硬背安全先验，迫使其纯粹依赖从教师 BEV 中读取的特征，预测与各自感知域匹配的规则真值子分数——检测探针关注碰撞（NC）、碰撞时间（TTC）与自车推进（EP），建图探针则聚焦可行驶区域合规（DAC）、推进度、车道保持（LK）与行驶方向合规（DDC）。

<img src="/images/2612.40291v1/fig_03.webp" alt="探针引导 BEV 蒸馏流程：在冻结教师特征上训练锚点探针，为网格蒸馏提供空间与通道权重，并在查询空间对齐锚点响应。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*探针引导 BEV 蒸馏流程：在冻结教师特征上训练锚点探针，为网格蒸馏提供空间与通道权重，并在查询空间对齐锚点响应。*

### 网格特征对齐

有了能定位关键线索的规划探针，Grid KD 便可在 BEV 空间内将经过 $$1\times 1$$ 适配的学生特征 $$\hat{F}_s$$ 与教师特征 $$F_t^{(b)}$$ 对齐，避免将紧凑主干的容量耗费在无关背景上。通道维度上，探针输入层归一化权重 $$g_c$$ 与键值投影矩阵 $$W_K, W_V$$ 直接反映了各通道对轨迹打分的贡献，按 $$\eta_c = \vert{}g_c\vert{}\sqrt{\|W_{K,:,c}\|_2^2 + \|W_{V,:,c}\|_2^2}$$ 归一化即可导出通道权重 $$w_{\text{ch}}^{(b)}$$。空间维度上，权重图 $$w_{\text{cor}}^{(b)}$$ 将均匀底噪、基础规划器高分提案周围的在线高斯走廊（$$\sigma=2.4\text{ m}$$）以及探针交叉注意力图融合在一起，其中交叉注意力按轨迹邻近度、覆盖均衡度与安全风险加权聚合。

为同时保留障碍物轮廓与道路边界的锐利过渡，Grid KD 将逐单元特征差 $$D_u = \hat{F}_{s,u} - F_{t,u}^{(b)}$$ 与其空间梯度 $$\nabla D_u$$ 一并纳入约束，以通道加权 $$L_2$$ 范数 $$\|\mathbf{v}\|_{w_{\text{ch}}}^2 = \sum_{c=1}^{C} w_{\text{ch},c}^{(b)} v_c^2$$ 度量误差，并由权重 $$\lambda_g = 0.18$$ 平衡梯度项与逐点特征项。经过这一约束，学生 BEV 不再向道路外侧弥散激活，而是集中复现教师在规划关键走廊内的局部几何结构。

### 锚点响应对齐

局部网格对齐解决了“特征像不像”的问题，但学生 BEV 在被规划器查询时能否精准拉开相近候选的差距，仍需在查询空间直接检验。Probe KD 将学生特征 $$\hat{F}_s$$ 送入共享的冻结探针（蒸馏阶段采用探针的指数移动平均副本，且蒸馏损失不向探针回传梯度），提取学生侧的锚点特征 $$z_s$$、注意力图 $$A_s$$ 与安全预测 $$\hat{\rho}_s$$，并与教师侧的 $$(z_t, A_t, \hat{\rho}_t)$$ 逐锚点对齐：特征采用归一化 $$L_2$$ 与余弦距离，注意力图采用 KL 散度，安全预测采用二元 KL 散度，合称 $$\mathcal{L}_{\text{align}}^{(b)}$$。

不过，端到端驾驶中许多失误发生在同路径、不同速度的候选之间——前方障碍物或制动区边界往往只对车速更快的那一条构成威胁。为此，Probe KD 在逐锚点对齐之外补充了兄弟轨迹对比项，将沿同一路径相邻的快慢锚点配成对 $$(i,j) \in \mathcal{S}$$，迫使学生复现教师的相对特征偏移 $$\Delta_{ij} z = z_j - z_i$$：



{% raw %}$$
\mathcal{L}_{\text{probe}}^{(b)} = \mathcal{L}_{\text{align}}^{(b)} + \lambda_{\text{sib}} \sum_{(i,j)\in\mathcal{S}} \pi_{ij}\,\ell(\Delta_{ij} z_s, \Delta_{ij} z_t)
$${% endraw %}



其中 $$\ell(\cdot,\cdot)$$ 为特征距离函数，$$\pi_{ij}$$ 综合锚点先验权重与真值安全差距，$$\lambda_{\text{sib}}$$ 设为 $1$ 以平衡两项贡献。两路蒸馏在特征几何与决策判别上形成互补，在 NAVSIM-v2 `navtest` 上<span class="hl hl-green">仅作用于基础规划器即可将 EPDMS 从 88.3 提升至 90.1</span>：

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">探针蒸馏的核心分工</strong></div>
  <p class="article-callout__body">规划探针充当面向轨迹排序的滤波器：网格对齐负责把关键走廊内的几何轮廓压进学生特征，锚点与兄弟轨迹对齐则确保学生能拉开同路径快慢候选的判别差距。</p>
</aside>


| 蒸馏分支 | 作用空间 | 核心对齐对象 | 基础规划器上的互补侧重 |
| --- | --- | --- | --- |
| Grid KD（网格特征对齐） | BEV 网格空间 | 通道与走廊加权的特征差 $$D_u$$ 及空间梯度 $$\nabla D_u$$ | 侧重提升可行驶区域合规（DAC）与推进度（EP） |
| Probe KD（锚点响应对齐） | 锚点查询空间 | 锚点特征 $$z$$、注意力图 $$A$$、安全预测 $$\hat{\rho}$$ 及兄弟特征差 $$\Delta_{ij}z$$ | 侧重提升推进度（EP）与车道保持（LK） |

## 精修候选轨迹

基础规划器通过自车中心查询一次性为所有固定锚点打分，沿单条候选路径的局部空间分辨率有限；而前文的 BEV 蒸馏虽能对齐场景表征，却未直接约束感知线索如何转化为安全评判与纠偏动作。为此，模型引入二阶段轨迹精修器（Trajectory Refiner）与精修蒸馏（Refiner KD），将候选评估从全局粗筛推进到沿途细查。

### 走廊特征精修器

进入二阶段后，精修器不再遍历全部锚点，而是截取基础规划器排名前 16 的高分提案，为每条提案派生 $$M=5$$ 个运动学变体——涵盖 3 档纵向加速度调整（$$-1.0$$、$$-0.5$$、$$+0.5\,\text{m/s}^2$$）与 2 档横向平移（$$\pm 0.5\,\text{m}$$），推理期共形成 $$N_c=96$$ 条候选轨迹 $$\tau_c$$。其中，<span class="hl hl-blue">速度控制借由离散加速度变体的打分比选完成</span>，省去了预实验中几乎不被触发的减速偏移回归。

针对每条候选轨迹 $$\tau_c$$，精修器从 BEV 特征中提取三路表征：一是对全图 BEV 经两层 $$1\times 1$$ 适配与 $$5\times 5$$ 平均池化生成的 400 个全局 Token（每场景仅算一次并供所有候选复用）；二是沿路径布设的 48 个走廊 Token（Corridor Token），每个 Token 汇总路径对应位置横向 $$\pm 4.8\,\text{m}$$ 范围内的 17 个采样点；三是 1 个轨迹-自车 Token。随后，4 层 Transformer 解码器先在轨迹与走廊 Token 间执行自注意力，再交叉关注全局 BEV Token，输出规则子分数 $$\hat{\mathbf{p}}_c = \{\hat{p}_c^m\}$$ 以及 6 个横向控制偏移 $$\mathbf{e}_c$$，将 $$\tau_c$$ 形变为精修轨迹 $$\tau'_c$$。推理时，精修子分数按 PDM 公式合成为候选分，再与父提案的基础规划分融合选优。

### 分域教师打分

为了让精修器学会在走廊特征中准确识别风险并纠偏，方案在冻结的检测（$$b=\text{det}$$）和建图（$$b=\text{map}$$）教师缓存 BEV 上，分别离线预训练 3.6M 参数的教师精修器 $$R_t^{(b)}$$ 后冻结。教师训练候选 $$\mathcal{C}_t$$ 采自固定锚点及其变体，其规则真值由 NAVSIM 评估器预先离线算出。为<span class="hl hl-red">防止教师凭静态轨迹先验臆断跨领域风险</span>，每个教师仅在对应感知任务的规则子集 $$\mathcal{M}_b$$ 上计算二元交叉熵损失。

由于候选轨迹不存在真值横向纠偏标注，方案在靠近人类轨迹的未扰动锚点上引入可微代理损失（Differentiable Surrogate Loss）$$\mathcal{L}_{\text{sur}}$$，对 4 秒内按 $$0.1\,\text{s}$$ 密采样的精修轨迹施加软碰撞、道路有向距离场越界、中心线进展损失、运动学超限及位移 $$L_1$$ 惩罚，驱动教师自发学会横向避让。

学生端到端训练时，学生精修器 $$R_s$$ 在线评估基础规划器自身生成的候选集 $$\mathcal{C}_s$$（top-16 提案加随机采样的 32 个变体）。两个冻结教师同步评估同一批 $$\mathcal{C}_s$$，按领域路由校准后的概率 $$\tilde{\mathbf{p}}_c$$ 与横向纠偏均值目标 $$\bar{\mathbf{e}}_c$$，直接监督学生的打分与控向：



{% raw %}$$
\mathcal{L}_{\text{ref-kd}} = \frac{1}{\lvert \mathcal{C}_s \rvert}\sum_{c \in \mathcal{C}_s}\left[\operatorname{KL}_{\mathcal{M}_{\text{kd}}}\!\left(\tilde{\mathbf{p}}_c \,\|\, \hat{\mathbf{p}}_c\right) + \lambda_{\text{lat}}\,\ell\!\left(\mathbf{e}_c, \bar{\mathbf{e}}_c\right)\right]
$${% endraw %}



其中，$$\operatorname{KL}_{\mathcal{M}_{\text{kd}}}$$ 表示排除舒适度后的逐指标二元 KL 散度（Binary KL Divergence），$$\ell(\cdot,\cdot)$$ 度量横向控制偏移误差，$$\lambda_{\text{lat}}$$ 动态匹配 $$0.5\,\mathcal{L}_{\text{sur}}$$。三类精修器的分工与蒸馏路由如下表所示：


| 精修器角色 | 训练时机与样本 | 离线/在线监督子分数 | Refiner KD 路由输出 |
| :--- | :--- | :--- | :--- |
| 检测教师 $$R_t^{(\text{det})}$$ | 离线 10 轮，固定锚点及变体 $$\mathcal{C}_t$$ | 碰撞 NC、碰撞时间 TTC、进展 EP、舒适度 | 提供 NC、TTC；与建图均分 EP 与 $$\bar{\mathbf{e}}_c$$ |
| 建图教师 $$R_t^{(\text{map})}$$ | 离线 10 轮，固定锚点及变体 $$\mathcal{C}_t$$ | 可行驶区域 DAC、进展 EP | 提供 DAC；与检测均分 EP 与 $$\bar{\mathbf{e}}_c$$ |
| 学生精修器 $$R_s$$ | 在线 30 轮，自产提案及变体 $$\mathcal{C}_s$$ | 全部四类规则指标（异步在线真值）+ $$\mathcal{L}_{\text{sur}}$$ | 接收分域路由概率 $$\tilde{\mathbf{p}}_c$$ 与纠偏均值 $$\bar{\mathbf{e}}_c$$ |

通过这层分域路由，检测与建图专家各自守住擅长的风险边界，直接针对学生自己生成的候选给出打分与纠偏示范，把感知表征真正落到了轨迹决策上。

## 基准实测表现

训练期引入的冻结检测与建图教师、规划探针以及教师精修器，在推理阶段都会被彻底剥离。实际部署时，系统只保留纯视觉学生网络——接收当前与 0.5 秒前的三路前视相机图像，经基础规划器筛选出前 16 个高分提案，各扩展 5 个运动学变体形成 96 条候选轨迹，再由仅 3.6M 参数的走廊特征精修器统一打分并输出横向修正后的最优轨迹。这种形态使<span class="hl hl-green">线上推理完全不承担任何教师侧的计算开销</span>。

在仅使用 85k `navtrain` 样本训练 30 轮的标准设置下，这套零教师开销的学生模型在开环评测与闭环仿真基准上均展现出显著优势：


| 测试基准（评测协议） | 骨干网络 | SpecDrive 实测成绩 | 同条件代表基线对比 |
| :--- | :--- | :--- | :--- |
| NAVSIM-v1 `navtest`（12,146 场景，开环） | ResNet-34 / ViT-S | **93.2** / **93.7** PDMS | SparseDriveV2 92.0（R34）；DrivoR 93.1（ViT-S） |
| NAVSIM-v2 `navtest`（修正版官方指标） | ResNet-34 / ViT-S | **92.3** / **92.5** EPDMS | SparseDriveV2 90.1（R34）；WA-JEPA 91.7（ViT-L） |
| NAVSIM-v2 `navhard`（两阶段扰动渲染） | ResNet-34 / ViT-S | **45.7** / **51.3** EPDMS | DriveSuprim 36.6（R34）；CLOVER 48.3（ViT-S） |
| HUGSIM（345 条跨数据集路线，零样本闭环） | ResNet-34 | **41.2** HD-Score | FPD-Drive 37.8（规划教师蒸馏基线） |

从指标演进来看，在常规开环测试 NAVSIM-v1 的预测驾驶模型得分（Predictive Driver Model Score, PDMS）上，ResNet-34 版本已逼近人类驾驶员参考线（94.8）；在更严苛的 NAVSIM-v2 扩展得分（Extended PDMS, EPDMS）中，ViT-S 版本以更轻量的骨干超越了采用 ViT-L 的 WA-JEPA。一旦进入两阶段合成视角扰动的 `navhard` 场景——该协议会在第二阶段重新渲染偏移后的观测画面以放大累积误差——优势进一步拉大，ResNet-34 版本领先 DriveSuprim 达 9.1 分，若为 ViT-S 补充 SimScale 237K 数据，成绩还可攀升至 58.6 EPDMS。零样本迁移至未做任何针对性微调的闭环基准 HUGSIM 时，相比从能观测未来状态的规划教师中蒸馏的 FPD-Drive，SpecDrive 在无碰撞率（65.6 对比 73.3）与碰撞时间（61.0 对比 70.7）上略逊一筹，但凭借更高的路线完成度（52.0 对比 46.5）、可行驶区域合规率（97.7）以及舒适度（97.3 对比 83.3），最终在综合驾驶得分（HD-Score）上反超 3.4 分，体现出更均衡的闭环推进能力。

<img src="/images/2612.40291v1/fig_04.webp" alt="面对对向来车场景的定性对比：DrivoR 与 SparseDriveV2 均发生碰撞，SpecDrive 规划出安全无碰撞轨迹。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*面对对向来车场景的定性对比：DrivoR 与 SparseDriveV2 均发生碰撞，SpecDrive 规划出安全无碰撞轨迹。*

在 NAVSIM-v2 `navtest` 上以 ResNet-34 开展的消融实验，进一步拆解了各模块的实际贡献。无蒸馏、无精修的基础规划器得分为 88.3 EPDMS；加入二阶段精修器后跳升至 91.3，其中沿路径走廊的精细读取与速度变体比选，重点拉高了可行驶区域合规率（+2.0）与自车行进效率（+4.8）。在此基础上叠加 Probe 与 Grid KD，学生 BEV 特征中溢向路外的弥散响应被明显抑制，得分升至 91.9；再引入 Refiner KD 补齐走廊内的危害判断与横向纠偏监督，最终达到 92.3 EPDMS。就教师分工而言，在 91.3 的精修器基线上单独接入建图教师可升至 91.6，单独接入检测教师可升至 92.1，双教师协同方达最优。此外，将包含激光雷达的 BEVFusion 与包含卫星影像的 ReSMap 替换为纯相机教师 BEVFormer 和 Mask2Map 后，同等蒸馏流程仍能取得 92.1 EPDMS。这一结果说明，性能跃升的核心在于按候选轨迹评估筛选感知线索的蒸馏机制，<mark class="hl hl-mark">无须依赖特权多模态传感器也能稳定兑现收益</mark>。

## 工程落地的边界

<span class="hl hl-red">推理阶段的零教师开销，换来的是训练管线复杂度的上升</span>。为了让多教师蒸馏在常规算力下跑通，训练流程做了两层解耦：一是冻结检测与建图教师，一次性离线缓存对齐后的 $$100 \times 100 \times 256$$（单格 $$0.64\,\text{m}$$）BEV 特征，各 $$3.6\text{M}$$ 参数的教师精修器仅在缓存特征上离线预训练 10 轮，避免学生训练时反复前向计算教师主干；二是引入滞后一轮的异步在线评估器，为学生动态候选集 $$\mathcal{C}_s$$ 补充规则真值，防止规则仿真阻塞 GPU 训练。

不过，这套机制对上游资产有明确门槛。训练期同时依赖多领域感知专家与完备的规则打分器（含道路有符号距离场等可微代理惩罚，用于监督横向纠偏），且教师与学生需共享同一套 BEV 网格划分。好在教师不必依赖激光雷达或卫星图等特权传感器，在 NAVSIM-v2 navtest 上，纯视觉教师（BEVFormer 与 Mask2Map）即可达到 92.1 EPDMS，逼近多模态教师的 92.3 EPDMS。

在控制策略上，精修器刻意放弃纵向减速回归，改由离散运动学变体比选定速。前期实验显示，学出的减速回归头在 navtest 上仅于 2.2% 的场景被激活；改用 $$M=5$$ 组变体（加速度 $$\{-1.0, -0.5, +0.5\}\,\text{m/s}^2$$ 与 $$\pm 0.5\,\text{m}$$ 横向平移，共 96 条候选）<span class="hl hl-green">既能稳健控速，又避免了候选膨胀</span>——扩至 12 组变体（208 条候选）时，navhard 反而从 45.7 降至 45.1 EPDMS。


| 工程维度 | 核心约束与开销 | 落地选型建议 |
| :--- | :--- | :--- |
| 教师特征缓存 | 需离线存储对齐的 BEV 网格特征 | 存储带宽充足时优先启用，换取训练提速 |
| 异步规则评估 | 存在一轮标签滞后，依赖规则打分器 | 适合具备成熟仿真与规则评测基建的团队 |
| 多领域专家 | 需维护检测与建图教师且网格对齐 | 无多模态专家时可复用纯视觉单任务模型 |
| 离散变体控速 | 依赖预设档位，连续微调受限 | 常规工况够用，急刹场景需针对性扩档 |

因此，在技术选型上，这类选择性蒸馏方案更适合已沉淀单任务感知模型与规则评测体系、希望在端侧部署紧凑纯视觉规划器的团队；若仍处数据与规则基建早期，直接从轻量端到端基线起步反而更具性价比。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">落地选型的先决条件</strong></div>
  <p class="article-callout__body">该方案的收益建立在现成单任务感知专家、统一网格划分与可微规则打分器之上。若团队尚未补齐评测基建，盲目引入多教师蒸馏管线反而会显著拖慢迭代效率。</p>
</aside>
