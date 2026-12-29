---
layout: default
title: "Seasoned Place：用长程事件历史评测机器人空间理解"
seo_title: "Seasoned Place：用长程事件历史评测机器人空间理解"
description: "Seasoned Place 基准首次将跨周实景扫描、全量物体 6DoF 位姿及触发变化的事件记录串成完整历史，系统检验机器人能否真正变“老练”。长期在同一个房间生活或工作的人，会自然记住物品的常见归属，以及不同日常活动如何改变室内布局。"
arxiv_id: "2612.41439"
paper_published: "2026-12-24"
published_at: "2026-12-28T13:15:14.724897+08:00"
topics:
  - "具身智能"
  - "AI评测"
tags:
  - "6DoF object poses"
  - "Activity context"
  - "Event-conditioned inference"
  - "Longitudinal object-state histories"
  - "Persistent instance identity"
  - "RGB-D, LiDAR, and IMU"
related_tutorials:
  - "finperma-a-theory-informed-event-grounded-personalized-memory-benchmark-for-llm-"
  - "gesto-human-centric-spatio-temporal-memory-for-reasoning-in-dynamic-scenes"
  - "kascade-a-practical-sparse-attention-method-for-long-context-llm-inference"
  - "memprism-task-conditioned-relational-memory-views-for-long-horizon-agents"
---

<p class="paper-original-title" lang="en">Seasoned Place: Benchmarking Spatial Understanding for Seasoned Robots</p>

长期驻留在同一房间的机器人不应把物体移动视作噪声，而应像熟悉环境的住户一样，从日常活动中习得空间排布规律。Seasoned Place 基准首次将跨周实景扫描、全量物体 6DoF 位姿及触发变化的事件记录串成完整历史，系统检验机器人能否真正变“老练”。

> ArXiv 原文：https://arxiv.org/abs/2612.41439v1

## 静态地图的局限

长期在同一个房间生活或工作的人，会自然记住物品的常见归属，以及不同日常活动如何改变室内布局。譬如会议结束后需要整理房间，刚入场的新手机器人即便能准确识别眼前的杯子、白板笔和座椅，也无从判断哪些物品刚刚被挪动过、原本应该放回何处；反复经历过会前与会后变化的老练机器人（Seasoned Robots），则能直接从过往规律中推断出需要归位的物品及其落点。要具备这种能力，机器人需要把环境变化视为可供学习的规律，借此指导后续行动。

遗憾的是，现有 3D 场景理解基准普遍存在结构性短板。大多数室内基准侧重单次空间重建与语义识别，默认场景静止不变；部分支持多次重访的数据集，又在重访频次、物体级真值或活动记录上顾此失彼：

<img src="/images/2612.41439v1/fig_05.webp" alt="对比同类室内重访数据集与 Seasoned Place 的发布形式，从 RGB 视角、场景地图与单物体追踪维度呈现表征差异。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*对比同类室内重访数据集与 Seasoned Place 的发布形式，从 RGB 视角、场景地图与单物体追踪维度呈现表征差异。*


| 基准类别 / 代表 | 真实重访规模 | 物体级真值 | 变化归因事件 |
| :--- | :--- | :--- | :--- |
| 静态 3D 场景基准 | 单次扫描 | 完整语义与实例标注 | 无 |
| 3RScan | 每环境 2–12 次重扫 | 跨扫描实例对应与 6DoF 变换 | 无 |
| LaMAR | 大量长期重访 | 仅提供精确相机轨迹，缺物体真值 | 无 |
| PredictiveGraphs / EGG | 3 周 84 次扫描（或单次交互录制） | 仅跟踪 21 个可动物体 | PredictiveGraphs 缺活动标签；EGG 规模有限 |

除了上述真实数据集，DynamicTHOR 与 HOMER+ 等基准虽然能在仿真环境中按日程生成物体历史，却难以反映真实传感器噪声与复杂物理布局。仅靠场次（Session）的时间戳，或许能粗略推测常规日程，<span class="hl hl-red">一旦活动安排出现波动，机器人依然无法知晓究竟发生了什么事件</span>。

因此，要系统训练并衡量老练机器人的空间理解能力，评测基准必须同时满足四项条件：其一，提供长程、按时间顺序排列的真实多模态观测历史；其二，为每次场次中所有在场物体提供持久实例身份（Persistent Identity）与 6DoF 位姿真值；其三，<span class="hl hl-blue">记录引发每次物体增删、移动或状态改变的归因事件</span>（Event）；其四，设计配套的任务与评测协议，量化历史积累与事件上下文对建图、预测及推理的实际贡献。Seasoned Place 正是针对这四项空白构建的实景长程基准。

## 采集长程空间历史

### 实景日程录制

要让机器人从日常变动中总结出空间规律，单靠零星重扫远远不够，必须把真实房间里周而复始的活动按时间顺序录下来。Seasoned Place 选取了两类截然不同的实景空间，按脚本重演日程展开长程采集：实验室办公室面积 $$55\,\mathrm{m}^2$$，日常活动频繁且小物件繁多，6 周内录得 119 场会话（Session），涵盖前两周全部 10 类日常事件与后四周抽选的 4 天；共享会议室面积 $$68\,\mathrm{m}^2$$，以周会和大型家具挪动为主，11 周内录得 61 场会话。两处空间合计 180 场会话、15 类重演事件，追踪 362 个物体实例与约 5,500 次变化，并按时间划分为历史阶段（办公室第 1–2 周、会议室第 1–9 周）与包含间隔重访的测试阶段（办公室 18 场、会议室 9 场）。

<img src="/images/2612.41439v1/fig_01.webp" alt="办公室（上）与会议室（下）的时序会话排列及前置事件着色，配合关键场次的 3D 场景快照呈现长程空间演变。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*办公室（上）与会议室（下）的时序会话排列及前置事件着色，配合关键场次的 3D 场景快照呈现长程空间演变。*

采集端采用手持多传感器支架，集成同步时钟的 Intel RealSense D455 RGB-D 相机（$$1280\times 720$$，$$30\,\mathrm{Hz}$$）、Ouster OS1-64 激光雷达（LiDAR，$$64\times 1024$$，$$10\,\mathrm{Hz}$$）及配套惯性测量单元（IMU）。每场会话均按覆盖精细度录制三组轨迹：公开的 SEMI 与 SPARSE 构成评测输入 $$\mathcal{M}_i$$，共 359 段录制、60 万帧 RGB-D 图像（5.6 小时）；覆盖最彻底的 DENSE 版本<span class="hl hl-blue">仅作真值构建而不公开，避免算法在评测中接触超规格观测</span>。

### 多模态真值构建

在缺乏动作捕捉系统的普通室内，要为数百个物体持续数周给出高精度 6DoF 位姿（6-DoF Pose）和完整网格，只能依托 DENSE 观测搭建离线多模态管线，并用未参与拟合的留出（Held-out）观测核验精度。每场会话的真值包含统一世界坐标系下的轨迹 $$\mathcal{T}_i$$、语义地图 $$\mathcal{S}_i$$ 及相邻场次的变化量 $$\Delta\mathcal{S}_{pc}$$，核心几何真值的构建与验证指标如下：


| 真值维度 | 构建管线与核心工具 | 留出观测验证精度与对照基线 |
| :--- | :--- | :--- |
| 传感器轨迹 $$\mathcal{T}_i$$ | GLIM 结合回环检测、扫描配准与因子图融合（LiDAR-IMU、ORB-SLAM3、RGB-D），输出 $$30\,\mathrm{Hz}$$ 位姿 | 留出 LiDAR 点到地图中位残差 11–12 mm（静态标定板为 10.8 mm） |
| 实例完整网格 | 单独扫描后经 SAM 3 分割、RGB-D 融合与 ShapeR 补全（其余用模板/长方体，铰接物体按场次记录状态） | 点到网格中位距离 2.7 mm（处于深度噪声内）；未用视角剪影 IoU 中位数 0.91 |
| 逐场 6DoF 位姿 | 基于 DENSE 观测，用迭代最近点（ICP）与 FoundationPose 候选假设拟合，变化物体辅以人工微调 | SEMI/SPARSE 视角渲染深度残差中位数 12 mm（静态背景物体为 10–11 mm） |

在此基础上，结合支撑关系图与人工变化日志即可导出相邻会话间的场景变化量 $$\Delta\mathcal{S}_{pc}$$，逐条记录变化类型、前后支撑面或容器、位姿偏移以及对应的责任事件。原始传感流由此沉淀为可供长程推理的结构化空间历史。

## 五项评测任务

机器人要想在熟悉的空间里越用越顺手，能力建设必须分成前后两步：先得把每次巡检的所见所闻整理成连贯的档案，再<span class="hl hl-blue">把这份档案转化为感知、预测与推理的先验</span>。围绕这条“先建史、再用史”的演进脉络，Seasoned Place 设计了五项递进的评测任务，前两项为常规任务（Conventional Tasks, CT），后三项为老练任务（Seasoned Tasks, ST）。

<img src="/images/2612.41439v1/fig_03.webp" alt="Seasoned Place 评测任务架构，区分仅用当前场次的常规建图与关联任务（CT1–CT2）及引入历史上下文的老练推理任务。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Seasoned Place 评测任务架构，区分仅用当前场次的常规建图与关联任务（CT1–CT2）及引入历史上下文的老练推理任务。*

### 常规历史构建

常规任务只看眼前的单场观测或两场对比，不依赖过往积累，检验的是机器人组装历史档案的基本功。此时输入均采用场次局部的实例编号与局部世界坐标系，评测统一使用 SPARSE 级别的 30 Hz RGB-D 视频流及初始真值位姿。

其中，**CT1（单场语义 SLAM 与建图）**要求根据单场传感器观测 $$\mathcal{M}_i$$ 重建语义地图 $$\mathcal{S}_i$$，分为同时估计相机轨迹的 SLAM 模式（含在线实时回放与离线无时限两种）和给定真值轨迹的离线建图模式。**CT2（跨场物体关联与变化检测）**则将视角拉长到两场之间，要求在未知全局对齐的前提下，找出同一物体的跨场对应关系 $$\mathcal{C}_{ij}$$ 并计算场景变化量（Scene Delta）$$\Delta\mathcal{S}_{ij}$$。只要身份关联与坐标系对齐准确，两场地图便满足状态转移关系：



{% raw %}$$\mathcal{S}_j = \mathcal{S}_i \oplus \Delta\mathcal{S}_{ij}$${% endraw %}



式中 $$\oplus$$ 表示将新增、移除、位姿移动（位移至少 $$10\,\mathrm{cm}$$ 或旋转至少 $$10^\circ$$）及状态变更作用于前序地图并更新时间戳。为了充分考验跨时段稳定性，常规任务测试集在办公室抽取了 50 个单场与 50 组场次对，在会议室抽取了 25 个单场与 25 组场次对，既包含相邻场次，也涵盖隔日或隔周重访与大幅重排。

### 老练历史推理

当单场建图与跨场关联串联起截至前一场 $$p$$ 的有序历史 $$\mathcal{H}_{1:p}$$ 后，老练任务便开始检验机器人能否真正读懂这份经历。此时历史地图与当前地图共享持久实例编号和统一世界坐标系，仅对新出现的物体分配新编号。

三项老练任务层层深入：**ST1（历史辅助 SLAM 与建图）**在 CT1 的基础上引入历史 $$\mathcal{H}_{1:p}$$ 与期间发生的事件序列 $$\mathcal{E}_{pc}$$，利用物体常驻规律辅助当前场的建图与变化追踪；**ST2（局部地图补全预测）**模拟机器人只巡视了房间一角的情形，要求结合 $$\mathcal{H}_{1:p}$$、$$\mathcal{E}_{pc}$$ 和局部观测地图 $$\bar{\mathcal{S}}_c$$（在办公室中特意排除了最近一次事件发生的区域），推演未观测物体的去向；**ST3（事件反推，Seasoned Retrodiction）**则逆转因果，当用户未告知期间发生过什么时，要求仅凭历史 $$\mathcal{H}_{1:p}$$ 与当前完整地图 $$\mathcal{S}_c$$，按时间顺序反推出介入事件 $$\mathcal{E}_{pc}$$。


| 任务 | 定位 | 核心输入 | 目标输出 | 核心评测指标 |
| :--- | :--- | :--- | :--- | :--- |
| CT1 | 单场语义 SLAM / 建图 | $$\mathcal{M}_i$$（及可选 $$\mathcal{T}_i$$） | $$\mathcal{S}_i$$（及可选 $$\mathcal{T}_i$$） | 轨迹 APE/RPE、跟踪失败数、类无关实例 F1 |
| CT2 | 跨场关联与变化检测 | 两场 $$\mathcal{M}$$ 或 $$\mathcal{S}$$ | $$\mathcal{C}_{ij}, \Delta\mathcal{S}_{ij}$$ | 匹配 F1、变化分类准确率、运动估计准确率 |
| ST1 | 历史辅助建图 | $$\mathcal{H}_{1:p}, \mathcal{E}_{pc}, \mathcal{M}_c$$（及可选 $$\mathcal{T}_c$$） | 统一坐标系下的 $$\mathcal{S}_c$$ | 沿用 CT1 与 CT2 全部指标 |
| ST2 | 局部地图补全预测 | $$\mathcal{H}_{1:p}, \mathcal{E}_{pc}, \bar{\mathcal{S}}_c$$ | 完整地图 $$\mathcal{S}_c$$ | 落点容器（Receptacle）准确率、变化检测 F1 |
| ST3 | 未报告事件反推 | $$\mathcal{H}_{1:p}, \mathcal{S}_c$$ | 有序事件序列 $$\mathcal{E}_{pc}$$ | Top-1 准确率、事件类型 F1、集合完全匹配率 |

为了防止模型在老练任务中靠死记作息表“抄近道”，评测集在剔除训练数据（办公室第 1–9 天、会议室第 1–7 周）后，对连续采集的场次对 $$(p, c)$$ 做了两组对照切分：剩余历史期保留原始时间戳，构成 **18 组分布内（In-Distribution, ID）** 配对，用于衡量常态作息下的表现；后期测试期则构成 **24 组分布外（Out-of-Distribution, OOD）** 配对，其时间戳 $$(t_p, t_c)$$ 被特意替换为其他不同事件配对的时间戳。这种人为打乱直接<mark class="hl hl-mark">切断了时间与事件的常态绑定，使单纯依赖钟点规律的捷径失效</mark>，从而清晰剥离出“周期时间规律”与“具体活动上下文”各自的真实贡献。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">拆解时间捷径的评测设计</strong></div>
  <p class="article-callout__body">常态日程中时间与活动高度耦合，模型只需背诵作息表就能拿到高分。通过置换测试集时间戳，评测得以将周期记忆与真正的事件因果推理彻底剥离。</p>
</aside>

## 基线实验拆解

### 参考系统建图表现

常规任务引入了 RGB-D 参考系统 Preseasoned-SLAM，由单场语义建图与跨场匹配两段构成。单场建图（CT1）以 YOLOE 分割实例，提取 DeDoDe 关键点与深度几何，并融合 DINOv3、SigLIP 2 外观特征，联合估计轨迹与语义地图，再经局部光束平差与回环检测抑制漂移；ConceptGraphs、Khronos、REACT 等对比方法则依赖外部 ORB-SLAM3 轨迹。在办公室与会议室的全部三种设定（在线 SLAM、离线 SLAM、真值轨迹建图）下，Preseasoned-SLAM 均取得最高类无关实例 F1。轨迹方面，尽管其在办公室的平移绝对位姿误差（Absolute Pose Error, APE）略高于 ORB-SLAM3（在线 3.77 对 3.69 cm，离线 3.99 对 3.63 cm），但在尺度更大的会议室中降至 5.97 cm（在线）与 5.00 cm（离线），优于 ORB-SLAM3 的 8.58 cm 和 9.16 cm，且完全规避了后者在 25 场测试中的 4 次（在线）与 2 次（离线）跟踪失败。

跨场匹配（CT2）采用带 Tukey 损失的点到面迭代最近点（Iterative Closest Point, ICP）对齐两场地图，先以外观与重叠度关联实例，再结合自由空间冲突（Free-Space Violation）筛选移动假设。基于离线 SLAM 地图，该模块在办公室和会议室取得 0.668 与 0.533 的最高匹配 F1，以及 51.0% 和 54.0% 的综合变化分类准确率。不过，两场景下严格的物体运动准确率（位姿误差在 10 cm 与 $$10^\circ$$ 以内）仅为 43.5% 和 33.6%，跨场精确估计移动位姿仍具挑战。

### 时间失配下的事件增益

老练任务（ST1–ST3）通过递增输入（仅历史 Base、+时间、+时间+事件），在 18 组常态日程（ID）与 24 组时间失配（OOD）配对上呈现了一个反直觉现象：作息规律时，时间足以充当活动代理；<mark class="hl hl-mark">一旦日程打乱，依赖时间反而误导模型，事件上下文才成为决定性信号</mark>。


| 任务与基线 | 核心指标 | 常态日程（ID） | 时间失配（OOD） |
| :--- | :--- | :--- | :--- |
| ST1 历史辅助建图（真值轨迹） | 综合变化分类准确率 | Base 33.5% → +时间 62.3% | +时间 46.8% → +事件 59.5% |
| ST2 LLM 局部地图补全 | 变化物体落点准确率 | Base 79.4% → +时间 89.0%（+事件无增益） | Base 47.7% → +时间 39.5% → +事件 79.9% |
| ST3 历史事件反推 | 事件集合 F1 | 时段众数 92.6 | 时段众数 26.4；LLM 65.5 → +历史事件 87.4 |

常态日程下，固定时段强绑定特定活动，ST2 的 LLM 基线仅加时间便将变化物体落点准确率从 79.4% 提至 89.0%，再加事件无额外增益；ST3 仅靠按时段猜众数也能拿到 92.6 的事件集合 F1。但时间戳失配后，时间规律转为干扰，令 ST2 的 LLM 落点准确率从 47.7% 跌至 39.5%，ST3 时段众数基线更骤降至 26.4。此时引入事件信息才扭转局面：<span class="hl hl-green">ST2 中 LLM 落点准确率从 39.5% 跃升至 79.9%</span>，专用预测模型 STOT 也从 45.0% 提至 57.8%；ST1 变化分类准确率与 ST3 事件反推 F1 同样随之显著回升。

## 真实落地的边界

将长程空间历史纳入评测，为长期服务机器人提供了可量化的标尺，但从基准测试走向真实物理环境，仍需看清数据构建假设与现有算法能力的两道边界。

在数据层面，受限于实景录制缺乏动捕系统与标注成本，基准存在三处工程妥协。首先，15 类活动均按脚本日程重演，虽能复现周期规律，却<span class="hl hl-red">与真实生活中自发、并发、临时起意的长尾交互存在差距</span>。其次，经由 ShapeR 补全的物体未观测背面属于生成假设，在需要精细抓取或避障的下游控制中，这类几何偏差可能带来风险。最后，对于收进容器或被遮挡的不可见物体（譬如收纳起来的电钻），其位姿依赖人工规则定位，无法等同于直接传感器观测。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">从基准到真机部署的盲区</strong></div>
  <p class="article-callout__body">脚本重演、生成补全背面与规则标注隐藏物体，使基准与真实物理环境存在偏差。在涉及精细抓取或高并发长尾交互的场景中，不宜直接将离线指标等同于真机可靠性。</p>
</aside>

在算法层面，即便提供完整历史与事件标签，现有方法在定位移动物体和反推事件上仍有明显误差：


| 任务维度 | 测试条件与基线 | 当前指标 | 剩余瓶颈 |
| :--- | :--- | :--- | :--- |
| 跨场运动估计（CT2） | Preseasoned-SLAM（10 cm / 10°） | 办公室 43.5% / 会议室 33.6% | 大幅位移后的关联与配准易失效 |
| 移动物体分类（ST1） | OOD 配对（含时间与事件） | 51.4% | 历史先验难以覆盖异常变动 |
| 移动物体落点（ST2） | OOD 配对（含时间与事件） | STOT 44.6% / LLM 71.2% | 局部观测下对新位置泛化有限 |
| 精确事件反推（ST3） | OOD 配对（含历史事件标签） | 事件集精确匹配 62.5% | 多事件叠加导致归因模糊 |

由此可见，开发长期服务机器人时，工程上必须将时间周期规律与活动上下文拆开评测。如果只在常态日程下验收，模型很容易对时间戳形成捷径依赖，掩盖理解能力的短板；一旦用户作息调整或会议改期，系统表现就会骤降。在架构设计与测试阶段，主动引入时间戳失配的压力用例，把依赖时钟的惯性预测与依赖活动的因果推理分别验证，才是让机器人在动态空间里真正站稳脚跟的务实做法。
