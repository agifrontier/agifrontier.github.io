---
layout: default
title: "SLED：用可分离隐空间演化攻克 DeepONet 时间外推瓶颈"
seo_title: "SLED：用可分离隐空间演化攻克 DeepONet 时间外推瓶颈"
description: "SLED 通过在低维隐空间推进动力学并复用轴向分解的空间基，兼顾了长时外推精度与细网格训练效率。在设计优化、反问题求解等需要反复推演物理场的场景中，有限元与有限差分等传统数值求解器开销过高。"
arxiv_id: "2612.38293"
paper_published: "2026-12-23"
published_at: "2026-12-31T13:15:08.054736+08:00"
topics:
  - "模型训练"
tags:
  - "DeepONet"
  - "Latent-state dynamics"
  - "Neural operators for PDEs"
  - "Phase-field fracture"
  - "Physics-informed training"
  - "Separable latent evolution DeepONet (SLED)"
related_tutorials:
  - "fourier-neural-operators-explained-a-practical-perspective"
  - "evopinn-agentic-discovery-of-executable-algorithms-for-physics-informed-neural-n"
  - "parameter-efficient-fine-tuning-for-large-models-a-comprehensive-survey"
  - "beft-bias-efficient-fine-tuning-of-language-models"
---

<p class="paper-original-title" lang="en">Separable latent evolution DeepONet for temporal extrapolation and efficient training on fine spatial grids</p>

求解含时偏微分方程的神经算子长期困于两难：常规时空网络难以跨越训练时间窗口进行外推，而全网格时间积分方案在细密三维网格上极易触发显存墙。SLED 通过在低维隐空间推进动力学并复用轴向分解的空间基，兼顾了长时外推精度与细网格训练效率。

> ArXiv 原文：https://arxiv.org/abs/2612.38293v1

## 时空算子的外推瓶颈

在设计优化、反问题求解等需要反复推演物理场的场景中，有限元与有限差分等传统数值求解器开销过高。神经算子（Neural Operator）直接学习从初始条件到偏微分方程（Partial Differential Equation，PDE）解场的映射，推理速度大幅提升。不过，一旦面对含时方程并要求在细网格上向训练区间之外预测，现有架构普遍在时间外推与计算代价上顾此失彼。

常规时空深度算子网络（Deep Operator Network，DeepONet，下称 Vanilla）采用全轨迹直接映射：分支网络编码初始条件，主干网络以时空坐标 $$(t, \bm{x})$$ 为输入生成基函数。这种做法省去了时间步进，但只要推理时刻超出训练区间，<span class="hl hl-red">主干网络就会遭遇未见时间输入，输出失去约束</span>。改用自回归方式逐窗预测虽能保持时间因果律，却会因单步偏差层层累积而在长时域推演中失稳。

后续改进大多只解开了半个结。时间积分 DeepONet（TI-DeepONet 及物理信息版本 PITI-DeepONet）转而学习物理场的时间导数并用经典数值积分器推进，缓解了误差漂移；但被积分的是完整物理场，每个积分步的每一子阶段都需在全空间网格上评估网络，二维与三维细网格上代价高昂。既有隐空间算子（如 L-DeepONet、PI-Latent-NO）借助自编码器压缩状态维度，可分离网络（如 SepONet）则将主干按坐标轴分解，但二者仍把时间作为网络输入，训练区间外遭遇未见时刻的局限并未消除。


| 既有架构路线 | 时间演化机制 | 外推核心瓶颈 | 细网格训练代价 |
| :--- | :--- | :--- | :--- |
| 常规时空 DeepONet（Vanilla） | 主干网络直接输入 $$(t, \bm{x})$$ | 超出训练区间遭遇未见时刻 | 随 $$KP$$ 膨胀，显存易溢出 |
| 自回归神经算子 | 逐窗迭代预测下一时刻解场 | 误差随步数累积，长时失稳 | 每步需处理全网格，反传重 |
| TI-DeepONet / PITI-DeepONet | 预测物理场时间导数并积分 | 高维细网格上难以训练 | 每步每阶段均需全网格评估 |
| 既有隐空间 / 可分离时空算子 | 状态压缩或时空坐标轴分解 | 时间仍为网络输入，外推受限 | 仅缓解单一维度评估开销 |

细网格的算力瓶颈在单步优化器更新中暴露无遗。设每批含 $$n_s$$ 个初始条件、$$K$$ 个输出时刻，空间张量网格共 $$P = \prod_{j=1}^{d} N_j$$ 个点，Vanilla 主干网络每步需在全部 $$KP$$ 个时空点上前向计算。譬如在 $$128^3 \times 16$$ 的三维时空网格上，单次更新的主干评估量便高达约 $$3.4 \times 10^7$$ 次。在物理信息训练（Physics-Informed Training）中，通过自动微分（Automatic Differentiation）求取一阶导数会产生 $$n_s \times K \times P \times (d+1)$$ 规模的张量，每多一项二阶导数残差再叠一份 $$n_s \times K \times P$$ 开销，且反向传播必须留存全部 $$KP$$ 个点的主干激活值。实测在两类二维偏微分方程的物理信息训练中，网格细化至 $$648 \times 648$$ 时，Vanilla 单步更新即超出单张 A100 80GB 显存上限。

要同时破解外推与细网格困局，必须让时间演化在低维隐空间（Latent Space）中脱离空间分辨率独立推进，同时<mark class="hl hl-mark">将时间彻底移出空间主干网络</mark>。

## 可分离隐空间演化

要同时化解时间外推失真与细网格算力膨胀，需要将<span class="hl hl-blue">状态演化与空间重构解耦</span>。可分离隐空间演化 DeepONet（Separable Latent Evolution DeepONet，SLED）由编码器（Encoder）$$E_\eta$$、切向量网络（Tangent Network）$$F_\phi$$ 与 DeepONet 解码器（Decoder）$$D_\theta$$ 联合训练构成：初值先压缩至低维隐空间沿时间推进，再经由不含时间输入的空间基还原全网格物理场。

<img src="/images/2612.38293v1/fig_01.webp" alt="SLED 架构流程：编码器将初值观测映射至隐状态，切向量网络配合经典积分器推进演化，最后由可分离分支-主干解码器重构物理场。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*SLED 架构流程：编码器将初值观测映射至隐状态，切向量网络配合经典积分器推进演化，最后由可分离分支-主干解码器重构物理场。*

### 隐状态时间积分

前馈编码器 $$E_\eta$$ 直接将固定传感器位置采集的初值 $$a\vert{}_{\mathcal{S}}$$ 映射为低维隐状态 $$z_0 \in \mathbb{R}^{d_z}$$（维度 $$d_z$$ 远小于传感器数量），推理时无需像自解码（Auto-decoding）方法那样额外求解优化问题。随后的时间演化由切向量网络 $$F_\phi$$ 定义隐状态的时间导数 $$\frac{dz}{dt} = F_\phi(z, t)$$，再交由经典数值积分器逐步推进。

训练期采用四阶龙格-库塔法（RK4），梯度在 JAX 编译循环中反向穿透全部积分步。RK4 单个步长的四次中间阶段均只调用 $$F_\phi$$，既不触发解码器，也不像自回归模型那样将预测场重新送回编码器，因此单步积分代价仅取决于 $$d_z$$，<span class="hl hl-green">彻底脱离空间网格分辨率</span>。由于 $$F_\phi$$ 刻画的是连续时间常微分方程，推理期可灵活切换积分格式或步长，譬如改用二阶亚当斯-巴什福思法（AB2）或结合梯形法则的预测-校正格式（AB2–AM2）。


| 积分格式 | 适用阶段 | 首步启动 | $$M$$ 步推进 $$F_\phi$$ 调用次数 | 步长放大时的精度特征 |
| :--- | :--- | :--- | :--- | :--- |
| RK4 | 训练与推理 | 单步自启动 | $4M$ | 步长增至下一测试档位时，终点误差变动不超过 $0.04$ 个百分点 |
| AB2 | 推理 | RK4 启动 | $$M + 3$$ | 小步长下与 RK4 相当，步长增大后精度衰减早于 RK4 |
| AB2–AM2 | 推理 | RK4 启动 | $2M + 2$ | 小步长下与 RK4 相当，步长增大后精度衰减早于 RK4 |

对于不显式含时的自治偏微分方程，切向量网络省去时间输入，直接写作 $$F_\phi(z)$$，超出训练区间后继续积分即可实现外推。面对含时变外力的受迫 Navier–Stokes 方程，则向 $$F_\phi$$ 额外注入两个描述外力衰减与振荡的时变特征 $$e^{-\alpha t}\cos(\omega_f t)$$ 与 $$e^{-\alpha t}\sin(\omega_f t)$$（其中衰减率 $$\alpha$$ 与频率 $$\omega_f$$ 均取 $1/2$），并在积分器每个中间阶段对应的时刻实时求值，确保外力在任意积分格式与步长下都能准确介入演化。

### 空间基轴向分解

解码器 $$D_\theta$$ 沿用 DeepONet 的分支-主干（Branch–Trunk）结构：分支网络将各时刻的隐状态 $$z(t)$$ 映射为权重系数 $$b_k(z(t))$$，主干网络仅接收空间坐标 $$\bm{x}$$ 生成空间基 $$p_k(\bm{x})$$，最终加权求和输出 $$\hat{u}(t, \bm{x}) = \sum_{k=1}^{q} b_k(z(t)) p_k(\bm{x})$$。主干网络彻底剥离时间输入后，外推阶段不会遇到未见时间坐标，同一套空间基在查询网格上计算一次即可跨全部 $$K$$ 个输出时刻复用。

在二维与三维问题中，主干网络进一步按坐标轴拆分为 $$d$$ 个独立子网络。第 $$j$$ 个子网络接收经傅里叶特征等固定嵌入处理后的单轴坐标 $$\gamma_j(x_j)$$，输出 $$Rq$$ 个分量 $$p_{\ell k}^{(j)}$$，再通过跨轴连乘与求和拼装出第 $$k$$ 个空间基函数：



{% raw %}$$
p_k(\bm{x}) = \sum_{\ell=1}^{R} \prod_{j=1}^{d} p_{\ell k}^{(j)}\big(\gamma_j(x_j)\big)
$${% endraw %}



其中 $$R$$ 为分离秩（Separation Rank），$$q$$ 为基函数总数，$$d \in \{2, 3\}$$ 为空间维度。在各轴包含 $$N_j$$ 个离散点的张量网格上，主干子网络只需在 $$\sum_{j=1}^{d} N_j$$ 个独立轴向位置上各评估一次，再组合成全网格空间基。以 $$128^3 \times 16$$ 的三维时空网格为例，常规时空主干单步更新需评估约 $$3.4 \times 10^7$$ 个时空点，而 SLED 将其压缩至 $$128 \times 3 = 384$$ 个轴向位置，从架构层面大幅削减了细网格训练的计算开销。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">解耦演化的双重红利</strong></div>
  <p class="article-callout__body">把时间推进压入低维隐空间、将空间基按轴拆分，本质上把时空耦合的乘法复杂度拆成了加法。这不仅让外推不再遭遇未见时间坐标，还令高维细网格的主干计算量骤降数个量级。</p>
</aside>

## 隐空间链式求导

把时间变量从主干网络剥离后，数据驱动训练变得顺畅，但只要引入物理信息（physics-informed）训练，一个直接的问题便浮出水面：控制方程的残差要求计算预测场对时间的一阶导数 $$\partial_t \widehat{u}$$ 与各类空间导数，而解码器主干已不再接收时间输入，常规对时空坐标直接求导的路径就此失效。

解决这一问题的关键在于顺着隐状态 $$z(t)$$ 展开链式法则。既然预测场的时间演化完全由隐状态驱动，且切向量网络 $$F_\phi$$ 已经定义了隐状态的时间导数，物理场的时间导数便可经由分支网络传递出来：



{% raw %}$$\partial_t \widehat{u}(t, \bm{x}) = \sum_{k=1}^{q} \left[ J_z b\big(z(t)\big)\, F_\phi\big(z(t), t\big) \right]_k p_k(\bm{x})$${% endraw %}



其中 $$J_z b(z) \in \mathbb{R}^{q \times d_z}$$ 是分支网络对隐状态的雅可比矩阵（Jacobian），$$p_k(\bm{x})$$ 为第 $$k$$ 个空间基函数。实际计算时无需显式构造完整的 $$q \times d_z$$ 矩阵，借助前向自动微分（forward-mode automatic differentiation）求取雅可比-向量积（Jacobian-vector product, JVP），即沿方向 $$F_\phi(z, t)$$ 对分支网络求方向导数，计算开销与单次分支网络前向传播相当。该导数在积分器输出的各个隐状态上求值，由此将方程残差约束直接施加于切向量网络；不过，<span class="hl hl-red">残差项本身不反映积分器因步长引入的截断误差</span>。

空间导数的计算同样受益于轴向分解。由于分支系数仅依赖隐状态，空间微分算子只作用于基函数 $$p_k(\bm{x})$$：对第 $$j$$ 轴求偏导时，只需在该轴的 $$N_j$$ 个坐标点上对对应的轴向子网络求导，再与其余轴的输出合并。相比之下，常规时空 DeepONet 必须在全部 $$KP$$ 个时空网格点上对主干网络求导并缓存中间激活。针对二维周期性受迫 Navier-Stokes 方程中的涡度场，空间导数则改用快速傅里叶变换（Fast Fourier Transform, FFT）完成，同时将预测涡度及其时间导数的空间均值置零以满足零均值投影约束。

<img src="/images/2612.38293v1/fig_03.webp" alt="二维 Burgers 方程在 DD 与 PI 训练下，Vanilla 与联合或可分离主干 SLED 的单步耗时及峰值显存对比。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*二维 Burgers 方程在 DD 与 PI 训练下，Vanilla 与联合或可分离主干 SLED 的单步耗时及峰值显存对比。*


| 微分与约束环节 | 常规时空 DeepONet（Vanilla） | SLED |
| :--- | :--- | :--- |
| 时间导数 $$\partial_t \widehat{u}$$ | 主干网络对 $$t$$ 在 $$KP$$ 个时空点前向求导 | 经隐状态链式求导，对分支网络计算 JVP |
| 空间导数 $$\nabla \widehat{u}, \Delta \widehat{u}$$ | 主干网络对 $$\bm{x}$$ 在 $$KP$$ 个时空点逐点求导 | 仅在单轴 $$N_j$$ 点对轴向子网络求导（周期涡度场用 FFT） |
| 周期边界处理 | 依赖边界损失项或坐标特征嵌入 | 主干傅里叶特征天然满足周期条件，可省去 $$\mathcal{L}_b$$ |

依托这条微分路径，SLED 以统一架构兼容多种训练范式，优化目标写作：



{% raw %}$$\mathcal{L} = w_d \mathcal{L}_d + w_r \mathcal{L}_r + w_0 \mathcal{L}_0 + w_b \mathcal{L}_b + w_{\rm rt} \mathcal{L}_{\rm rt}$${% endraw %}



式中 $$\mathcal{L}_d$$ 为监督数据均方误差，$$\mathcal{L}_r$$ 为配点处的方程残差均方误差，$$\mathcal{L}_0$$ 与 $$\mathcal{L}_b$$ 分别为初值与边值误差，各项由权重 $$w$$ 调节。仅保留 $$\mathcal{L}_d$$ 即为纯数据驱动；舍弃 $$\mathcal{L}_d$$ 而启用 $$\mathcal{L}_r$$、$$\mathcal{L}_0$$ 与 $$\mathcal{L}_b$$ 即构成物理信息训练；在 Kuramoto-Sivashinsky 等强非线性问题中，将监督项与物理项并用便形成混合训练。

末尾的 $$\mathcal{L}_{\rm rt}$$ 是 SLED 独有的往返惩罚（round-trip penalty）。编码器在训练中仅接触初始时刻的物理场，若缺乏额外约束，积分演化至后续时刻的隐状态 $$z(t)$$ 未必与解码后再编码所得的状态一致。往返惩罚在各损失时刻与批次维度上度量 $$\left\| z(t) - E_\eta\big(D_\theta(z(t), \mathcal{S})\big) \right\|_2^2$$ 的均值，其中 $$\mathcal{S}$$ 为固定传感器位置集合。该项不依赖控制方程，因此在数据驱动、物理信息与混合训练中均可直接叠加，用于<span class="hl hl-blue">维持编解码与隐空间演化之间的一致性</span>。

## 跨维度外推实证

架构设计上的算力压缩与因果演化，最终需要跨维度的基准测试来检验。为了验证可分离隐空间演化在不同物理机制与空间维度下的表现，基准实验覆盖了从一维到三维的五类经典偏微分方程，并进一步延伸至三维固体力学中的准静态相场断裂问题。所有对比均在相同的数据划分、预测网格与参数更新预算下进行，每组模型独立运行 5 个随机种子，以测试集上的平均相对 $$L^2$$ 误差衡量预测精度。

### 五类方程的精度跃升

偏微分方程测试集包含一维 Burgers 方程、一维 Kuramoto–Sivashinsky（KS）方程、二维 Burgers 方程、二维受迫 Navier–Stokes 方程以及 L 形截面的三维热传导方程，同时考察数据驱动（DD）与物理信息（PI）两类训练范式（KS 方程在物理信息损失中额外引入 200 条标注轨迹构成混合训练）。各方程的测试跨度均大幅超出训练时间窗口，譬如二维 Navier–Stokes 仅在 $$t \in [0, 7.5]$$ 内训练却外推至 $$t = 25$$，三维热传导更是从 $$t = 0.33$$ 外推至 $$t = 5$$。

在训练时间区间内，SLED 与常规时空 DeepONet（Vanilla）的误差处于同一量级。但只要越过训练终点，两者的误差曲线便迅速分化：Vanilla 由于主干网络遭遇未见时间输入，在物理规律上频频失真——在一维 Burgers 外推后期预测出反号速度，在二维 Navier–Stokes 中无法追踪涡度场的渐进衰减，而在三维热传导的 10 个独立种子模型中甚至有 4 个预测出负温度，终点平均误差超过了直接输出零场的平凡基线。相比之下，SLED 凭借隐空间数值积分延续了系统的动力学演化，在全部 10 组方程与训练范式组合中均压低了外推误差：数据驱动下的外推终点平均相对 $$L^2$$ 误差较 Vanilla 降低 59.2%–95.7%，物理信息或混合训练下降低 61.8%–88.5%。

<img src="/images/2612.38293v1/fig_02.webp" alt="各基准方程在数据驱动（左）与物理信息或混合训练（右）下的相对 L2 误差时间曲线，直观呈现训练区间内外的外推精度演变。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*各基准方程在数据驱动（左）与物理信息或混合训练（右）下的相对 L2 误差时间曲线，直观呈现训练区间内外的外推精度演变。*

在物理信息与混合训练的常规网格上，算力收益同样直接落地。由于省去了全时空网格上的主干求值与高维自动微分，SLED 单次优化器更新耗时比 Vanilla 提速 1.4–2.4 倍，峰值显存占用降至原来的 $1/13.6$ 至 $1/5.5$，降幅最高达 92.6%。

### 三维断裂位移迁移

隐空间积分的演化变量不必局限于物理时间，<mark class="hl hl-mark">任何驱动系统演变的单调加载参数都可以扮演同样角色</mark>。在三维非均质复合材料的相场断裂（phase-field fracture）任务中，带有缺口与四个圆形夹杂的试件承受准静态拉伸载荷，归一化外加位移 $$\lambda = \bar{u}_y / 0.02 \in [0, 1]$$ 直接替代时间作为演化轴。训练阶段将损伤场插值到笛卡尔规则网格以发挥轴向分解优势，测试阶段则在 220 个未见几何构型的试件上，于每个试件的 4,096 个有限元采样节点处评估损伤演化。

实测结果显示，在三维训练网格上，Vanilla 单次更新耗时 116.87 ms、峰值显存高达 13.32 GiB，而 SLED 分别压缩至 54.80 ms 与 0.21 GiB，<span class="hl hl-green">单步耗时下降 53.1%，峰值显存骤降 98.4%</span>。精度层面，全加载路径的平均相对 $$L^2$$ 误差从 Vanilla 的 20.08% 降至 12.89%（在 220 个测试试件中有 199 个占优），终点载荷误差从 15.29% 降至 12.83%，且裂纹扩展过程中的尖端定位峰值误差更低、裂纹区域交并比（IoU）更高。需要说明的是，该对比中两类模型参数量并未拉齐（SLED 约 232 万参数，Vanilla 约 13 万参数），且两者均未硬性约束损伤的不可逆性，在裂纹剧烈扩展阶段仍会出现局部损伤值小幅回退。


| 实验场景与训练范式 | 外推 / 全路径精度变化（相对 Vanilla） | 单步训练耗时变化 | 峰值显存变化 |
| :--- | :--- | :--- | :--- |
| 五类 PDE（数据驱动） | 终点相对 $$L^2$$ 误差降 **59.2%–95.7%** | 随网格加密显现优势 | 显著低于 Vanilla |
| 五类 PDE（物理信息 / 混合） | 终点相对 $$L^2$$ 误差降 **61.8%–88.5%** | 提速 **1.4–2.4 倍** | 最高降 **92.6%**（降 5.5–13.6 倍） |
| 三维相场断裂（数据驱动） | 全路径误差 **20.08% → 12.89%** | 降 **53.1%**（116.87 → 54.80 ms） | 降 **98.4%**（13.32 → 0.21 GiB） |

## 架构的适用边界

任何架构优化都伴随成本转移，可分离隐空间演化 DeepONet（SLED）将计算重心从时空主干转移到隐空间积分后，也划定了自身的适用边界。尽管轴向分解大幅削减了主干网络评估次数，但最终预测场仍是规模为 $$n_s \times K \times P$$ 的张量，由分支系数与空间基收缩得到，这一步的复杂度依然为 $$O(n_s K P q)$$，因此单步训练的显存与耗时仍会随查询点数 $$P$$ 增长，只是增幅远缓于常规 DeepONet（Vanilla）。与此同时，编码器映射、训练期 RK4 所需的 $4M$ 次切向量评估以及往返惩罚（round-trip penalty）构成了一笔与 $$P$$ 无关的固定开销。在粗网格上，Vanilla 主干本身评估代价极低，这笔固定开销反而会拖慢 SLED：在最小测试网格的数据驱动训练中，一维 Burgers 与三维热传导的 Vanilla 单步更新仅需 1.70 ms 与 2.76 ms，而 SLED 分别达到 17.64 ms 与 31.11 ms。

网格拓扑与问题维度同样影响选型。<span class="hl hl-red">轴向分解的加速前提是查询点构成规则张量网格</span>（tensor grid）；一旦面对散乱采样点（scattered points），各轴向子网络必须在每个点上单独评估，分解优势随之消退。譬如在三维相场断裂的推理测试中，评估位置为不规则分布的 4,096 个有限元节点，SLED 与 Vanilla 的单样本推理耗时基本持平，仅靠跨载荷步复用空间基才在全测试集上保留速度优势。此外，在一维数据驱动任务（一维 Burgers 与 Kuramoto–Sivashinsky 方程）中，直接在物理空间推进的 TI-DeepONet 反而取得了更低的全轨迹平均相对 $$L^2$$ 误差，在 KS 方程上的终点误差也优于 SLED；直到切入物理信息或混合训练，或者网格扩展到高维细粒度时，SLED 才稳定超越 PITI-DeepONet 与 Vanilla。


| 考察维度 | SLED 的性能表现与主要代价 | 工程选型建议 |
| :--- | :--- | :--- |
| 粗网格 / 低维数据驱动 | $4M$ 次切向量与编码器固定开销占主导，单步慢于 Vanilla；一维全轨迹精度逊于 TI-DeepONet | 一维低成本数据拟合优先考虑 TI-DeepONet 或 Vanilla |
| 高维细网格 / 物理信息训练 | 轴向分解与时间解耦大幅压低主干求导与显存开销，张量收缩 $$O(n_s K P q)$$ 成为余留瓶颈 | 二、三维细网格及物理约束场景优先选用 SLED |
| 散乱采样点（非张量网格） | 无法按坐标轴复用评估，单样本推理耗时接近 Vanilla，仅保留跨时刻基复用收益 | 复杂非结构网格可先插值至规则网格训练，推理再按需采样 |
| 长时程外推稳定性 | 依赖隐状态不偏离训练分布，且受积分器截断误差制约 | 控制推理步长 $$h$$，高精度外推优先采用 RK4 |

从机理上看，SLED 的外推能力同样受制于两重底层约束。其一是隐状态分布漂移（distribution shift）：对于不含显式时间输入的自治切向量网络，持续积分能否维持精度，取决于<span class="hl hl-red">外推阶段到达的隐状态是否仍落在训练轨迹覆盖的状态邻域内</span>。其二是数值积分器的截断误差（truncation error）：物理信息训练的残差仅在积分器算出的隐状态处约束切向量，并未消除步长 $$h$$ 引入的离散误差；当推理步长放大时，二阶多步法 AB2 与 AB2–AM2 会比四阶 RK4 更早失真。认清这些算力门槛、网格前提与误差边界，才能在物理代理建模中把 SLED 用在最匹配的场景里。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">SLED 场景选型建议</strong></div>
  <p class="article-callout__body">面对三维细网格、长时域外推或物理信息训练，SLED 的显存与精度优势最为突出；若任务属于一维粗网格纯数据驱动或散乱点云采样，优先考虑传统时空算子或物理空间积分。</p>
</aside>
