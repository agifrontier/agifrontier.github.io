---
layout: default
title: "MaxCD：用最大噪声转移破解组合扩散长程规划的模态平均"
seo_title: "MaxCD：用最大噪声转移破解组合扩散长程规划的模态平均"
description: "MaxCD 无需额外训练或增加去噪计算，仅通过修改重叠区的采样转移机制，即可打破模态平均的持续滞留。扩散模型（Diffusion Model）能够直接对整条轨迹的联合分布建模，在离线强化学习规划任务中表现亮眼。"
arxiv_id: "2612.34797"
paper_published: "2026-12-21"
published_at: "2026-12-23T13:15:08.779416+08:00"
topics:
  - "推理"
  - "多模态&视觉"
tags:
  - "推理"
  - "多模态&视觉"
  - "AI论文解读"
related_tutorials:
  - "tracevit-grounded-trace-supervision-for-visual-abstract-reasoning"
  - "mirror-learning"
  - "crayotter-learning-long-horizon-video-editing-agents-via-group-relative-preferen"
  - "dreamtraj-generating-6-dof-object-trajectories-by-reading-unrendered-video-diffu"
---

<p class="paper-original-title" lang="en">Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning</p>

组合扩散模型通过联合去噪重叠的局部片段来生成长程轨迹，但在多模态分布下极易因模态平均落入不可行区域。MaxCD 无需额外训练或增加去噪计算，仅通过修改重叠区的采样转移机制，即可打破模态平均的持续滞留。

> ArXiv 原文：https://arxiv.org/abs/2612.34797v1

## 模态平均困局

扩散模型（Diffusion Model）能够直接对整条轨迹的联合分布建模，在离线强化学习规划任务中表现亮眼。不过，要把这种规划器直接扩展到长程任务并不容易——采集覆盖多样起点与终点组合的长程演示数据代价高昂。为了绕开这一瓶颈，组合扩散（Compositional Diffusion）转而在推理阶段做文章：复用预训练好的短程局部扩散模型，将多段首尾重叠的局部规划拼接成长程轨迹，并在联合去噪过程中借助重叠区传递信息、维持全局一致。具体实现上，GSC（Generative Skill Chaining）等方法在每步去噪时对重叠区的噪声预测取平均，CompDiffuser 则让每段局部规划保留各自的噪声状态，并以相邻片段的噪声重叠区作为条件。同一套思路也广泛用于全景图像生成，通过重叠窗口拼接出超宽画幅。

一旦局部轨迹分布呈现多模态特性，这种拼接机制就会暴露出棘手的冲突。譬如在存在多条连通走廊的迷宫里，包含起点与终点的局部片段可能各自朝向不同的走廊去噪；夹在中间的局部片段同时受两端重叠区约束，去噪结果往往落向两个不兼容模态的折中位置，<span class="hl hl-red">掉进训练分布未覆盖的低密度区</span>，最终生成径直穿墙的无效轨迹。这种现象称为模态平均（Mode-Averaging）。一个经典的圆弧玩具实验直观地复现了这一困局：局部模型仅在圆周上的 $$60^\circ$$ 短弧段上训练，测试时由三段重叠局部规划连接起点与终点，合理路径理应沿上半圆或下半圆绕行；然而 CompDiffuser 经常生成穿过圆内的轨迹，而且单纯增加去噪步数也无法稳定消除这一偏差。

<img src="/images/2612.34797v1/fig_04.webp" alt="CompDiffuser 拼接多模态局部片段时的轨迹分布，重叠区在冲突方向间发生模态平均，生成偏离可行区域的无效路径。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*CompDiffuser 拼接多模态局部片段时的轨迹分布，重叠区在冲突方向间发生模态平均，生成偏离可行区域的无效路径。*

为了纠正拼接冲突，既有研究大多在搜索、引导或组合规则上加码，但无一例外带来了额外的计算开销：


| 代表方法 | 核心修正机制 | 主要开销来源 |
| :--- | :--- | :--- |
| CDGS | 种群搜索结合迭代重采样与似然剪枝 | 大量额外的去噪网络前向评估 |
| ECD | 由局部桥接势能构造全局能量，沿负梯度修正轨迹 | 全局能量构造与梯度校正 |
| SyncDiffusion | 基于去噪窗口间的感知损失梯度对齐全景一致性 | 感知损失计算与反向梯度传播 |

这些方案虽然各自缓解了部分不一致性，却共享一个容易被忽略的前提：它们都原封不动地保留了基础采样器的转移方程。事实上，正是采样转移中一直被留下的预测噪声方向，让轨迹一旦滑入模态平均区便难以脱身。

## 采样转移的惯性

面对模态平均，单纯增加去噪步数往往无济于事：轨迹一旦落入冲突模态之间的低密度区，常常会一路滞留到采样结束。症结藏在扩散模型习以为常的采样转移方程里。

涵盖 DDIM 与 DDPM 的标准采样器在构造下一步状态 $$y_j^{(t-1)}$$ 时，会组合去噪估计 $$\hat{y}_{j,0}^{(t)}$$、预测噪声方向 $$\bm{\epsilon}_\theta(y_j^{(t)}, t)$$ 与独立采样的高斯噪声 $$\sigma_t \mathbf{z}$$（$$0 \le \sigma_t \le \sqrt{1-\alpha_{t-1}}$$）。借由 Tweedie 公式（Tweedie's formula）将后验均值与当前噪声状态的关系反解为 $$\bm{\epsilon}_\theta(y_j^{(t)}, t) = \big(y_j^{(t)} - \sqrt{\alpha_t}\,\hat{y}_{j,0}^{(t)}\big)/\sqrt{1-\alpha_t}$$ 并代回转移方程，隐含的耦合便显现出来：



{% raw %}$$
y_j^{(t-1)} = \left(\sqrt{\alpha_{t-1}} - c_t\sqrt{\alpha_t}\right)\hat{y}_{j,0}^{(t)} + c_t y_j^{(t)} + \sigma_t \mathbf{z}, \quad c_t = \sqrt{\frac{1-\alpha_{t-1}-\sigma_t^2}{1-\alpha_t}}
$${% endraw %}



式中 $$\alpha_t$$ 为前向噪声调度系数，$$c_t$$ 衡量当前状态的残留比例。只要保留了预测噪声方向，哪怕叠加新噪声，当前噪声状态 $$y_j^{(t)}$$ 仍会按系数 $$c_t$$ 带入下一步。增大 $$\sigma_t$$ 可压低 $$c_t$$，当 $$\sigma_t$$ 取到上界 $$\sqrt{1-\alpha_{t-1}}$$ 时，$$c_t$$ 彻底归零，这种状态惯性才被切断。

为量化惯性如何锁死模态平均，可以取局部片段重叠区上的单个标量坐标 $$y^{(t)}$$ 构建局部中点模型（local midpoint model）：记噪声标准差 $$s_t = \sqrt{1-\alpha_t}$$，将两冲突模态的中点设在原点，当坐标位于收缩区间 $$[-b s_t, b s_t]$$ 内时，去噪估计固定为 $$\hat{y}_0^{(t)} = 0$$。此时预测噪声退化为 $$y^{(t)} / s_t$$，单步更新化简为 $$y^{(t-1)} = \frac{\sqrt{s_{t-1}^2-\sigma_t^2}}{s_t} y^{(t)} + \sigma_t z_t$$（$$z_t \sim \mathcal{N}(0,1)$$ 相互独立）。设初始坐标 $$y^{(t_{\mathrm{hi}})} \sim \mathcal{N}(0, s_{t_{\mathrm{hi}}}^2)$$ 且已落入该区间，Proposition 1 给出了连续 $$K = t_{\mathrm{hi}} - t_{\mathrm{lo}} \ge 1$$ 步转移后仍滞留区间的概率下界：



{% raw %}$$
\mathbb{P}\!\left(\bigcap_{t=t_{\mathrm{lo}}}^{t_{\mathrm{hi}}-1}\{\vert{}y^{(t)}\vert{} \le b s_t\} \,\Big\vert{}\, \vert{}y^{(t_{\mathrm{hi}})}\vert{} \le b s_{t_{\mathrm{hi}}}\right) \ge q_b^K, \quad q_b = 2\Phi(b) - 1
$${% endraw %}



其中 $$\Phi$$ 为标准正态累积分布函数，等号仅在每步均取最大方差 $$\sigma_t = s_{t-1}$$ 时成立。不同方差设定下的滞留行为对照如下：


| 转移设定 | 噪声标准差 $$\sigma_t$$ | 残留系数 $$c_t$$ | 中点区间内更新 | 连续 $$K$$ 步滞留概率 |
| :--- | :--- | :--- | :--- | :--- |
| 确定性 DDIM | $0$ | $$s_{t-1}/s_t$$ | 按 $$s_{t-1}/s_t$$ 缩放 $$y^{(t)}$$ | $1$（完全锁死） |
| 常规随机采样（如 DDPM） | $$0 < \sigma_t < s_{t-1}$$ | $$> 0$$ | 残留旧状态并叠加新噪声 | 严格大于 $$q_b^K$$ |
| 最大方差转移 | $$s_{t-1}$$ | $0$ | $$y^{(t-1)} = s_{t-1} z_t$$ | 达到下界 $$q_b^K$$ |

<span class="hl hl-red">确定性 DDIM 将坐标与区间宽度同比例缩放，一旦进入便无从逃逸</span>；常规随机采样只要在任意一步保留了预测噪声方向，连续滞留概率就会高于下界；<span class="hl hl-blue">唯有每步都采用最大方差转移，清空旧状态残留</span>，才能把连续 $$K$$ 步的滞留概率压至最低值 $$q_b^K$$。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">模态平均的动力学根源</strong></div>
  <p class="article-callout__body">常规采样器保留的预测噪声方向会在相邻步之间传递旧状态残留。即便增加去噪步数，确定性采样也只会等比缩放死区坐标，唯有将单步新增噪声推至上界才能切断惯性滞留。</p>
</aside>

## 最大噪声转移

既然保留预测噪声方向会放大模态平均的滞留惯性，打破困局的直接思路便是在推理采样阶段抹除这一惯性项。最大噪声组合扩散（Maximal-Noise Compositional Diffusion, MaxCD）沿此思路设计了一套免训练机制：它在不改变原有组合规则、也不增加去噪网络调用次数的前提下，<span class="hl hl-blue">仅对局部片段重叠区的低频分量施加最大噪声转移</span>。

### 重写重叠区转移

在标准采样转移方程中，将新增随机噪声的标准差推至上界 $$\sigma_t = \sqrt{1 - \alpha_{t-1}}$$，预测噪声方向的系数随之归零。此时下一步噪声状态完全由当前去噪估计与全新高斯噪声共同构成：



{% raw %}$$
y_j^{(t-1)} = \sqrt{\alpha_{t-1}}\,\hat{y}_{j,0}^{(t)} + \sqrt{1 - \alpha_{t-1}}\,\mathbf{z}
$${% endraw %}



其中 $$\hat{y}_{j,0}^{(t)}$$ 是第 $$j$$ 个局部片段在时间步 $$t$$ 的去噪估计，$$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$ 为独立采样的标准高斯噪声。抹除历史噪声方向后，相邻片段在后续去噪步中更容易借助条件信息把重叠区拉向某个真实可行模态。

<img src="/images/2612.34797v1/fig_05.webp" alt="MaxCD 在重叠区采用最大噪声转移后的拼接轨迹分布，抹除历史噪声方向惯性后，生成路径稳定贴合真实可行走廊。" style="width:min(600px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; display:block;">

*MaxCD 在重叠区采用最大噪声转移后的拼接轨迹分布，抹除历史噪声方向惯性后，生成路径稳定贴合真实可行走廊。*

不过，MaxCD 并未在整个轨迹和全部去噪步上粗暴替换转移方程，只在信息交换最关键、结构尚未定型的区域与阶段介入。设局部片段 $$y_j^{(t)} \in \mathbb{R}^{h \times D}$$ 的长度为 $$h$$，定义掩码 $$\mathbf{m}_j \in \{0, 1\}^h$$（按状态维度广播），仅在内部片段的重叠坐标处取 $1$，其余坐标取 $0$；同时令首尾两个受起终点条件约束的片段满足 $$\mathbf{m}_1 = \mathbf{m}_M = \mathbf{0}$$，保留其原有采样转移以稳固任务边界。在时间维度上，只有高噪声阶段（$$t/T > \gamma$$，默认阈值 $$\gamma = 0.2$$）才启用新转移，低噪声阶段（$$t/T \le \gamma$$）全量切回原转移 $$\tilde{y}_j^{(t-1)}$$（使用独立采样的 $$\mathbf{z}' \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$），以便在采样末期专注局部精修。

### 频谱切分

直接把最大噪声转移作用于重叠区的全频段会引出另一个副作用。去噪估计 $$\hat{y}_{j,0}^{(t)}$$ 本质上是对清洁轨迹的后验均值（Posterior Mean）近似，当局部存在不确定性时，精细的高频细节容易在均值化过程中被抹平。如果在高噪声阶段反复丢弃预测噪声方向，<span class="hl hl-red">轨迹的高频动力学特征或图像中的细腻纹理就会被持续削弱</span>。

为了在修正宏观几何走向的同时保住高频细节，MaxCD 引入了正交频谱投影（Orthogonal Spectral Projection）。令 $$\mathcal{L}_\rho$$ 表示向归一化频率 $$\lvert f \rvert \le \rho$$（默认带宽 $$\rho = 0.25$$）投影的低通算子，$$\mathcal{H}_\rho = I - \mathcal{L}_\rho$$ 为对应的高通补算子。轨迹规划中，投影沿局部片段的时间轴逐状态维度执行；全景图像生成中，则沿二维空间轴执行。由此构造出经过频谱切分的候选状态 $$\bar{y}_{j,\rho}^{(t-1)}$$：



{% raw %}$$
\bar{y}_{j,\rho}^{(t-1)} = \sqrt{\alpha_{t-1}}\,\hat{y}_{j,0}^{(t)} + \sqrt{1 - \alpha_{t-1}}\,\mathcal{L}_\rho\mathbf{z} + \mathcal{H}_\rho\left(\sqrt{1 - \alpha_{t-1} - \sigma_t^2}\,\boldsymbol{\epsilon}_\theta(y_j^{(t)}, t) + \sigma_t\mathbf{z}\right)
$${% endraw %}



其中 $$\sigma_t$$ 与 $$\boldsymbol{\epsilon}_\theta(y_j^{(t)}, t)$$ 沿用原采样器的噪声标准差与噪声预测结果。在高噪声阶段（$$t/T > \gamma$$），最终更新通过掩码混合两路候选状态：$$y_j^{(t-1)} = \mathbf{m}_j \odot \bar{y}_{j,\rho}^{(t-1)} + (\mathbf{1} - \mathbf{m}_j) \odot \tilde{y}_j^{(t-1)}$$。


| 作用域与采样阶段 | 频段 | 转移策略 | 工程意图 |
| :--- | :--- | :--- | :--- |
| 内部片段重叠区（$$t/T > 0.2$$） | 低频（$$\|f\| \le 0.25$$） | 最大噪声转移（移除预测噪声方向） | 打破模态平均滞留，重塑宏观轨迹走向 |
| 内部片段重叠区（$$t/T > 0.2$$） | 高频（$$\|f\| > 0.25$$） | 原采样转移（保留预测噪声方向） | 避免后验均值过度平滑，保留局部精细结构 |
| 非重叠区、起终点片段，或 $$t/T \le 0.2$$ | 全频段 | 原采样转移 $$\tilde{y}_j^{(t-1)}$$ | 稳固起终点条件约束，保障低噪声阶段精修 |

由于 $$\bar{y}_{j,\rho}^{(t-1)}$$ 与 $$\tilde{y}_j^{(t-1)}$$ 复用同一次前向传播得到的去噪估计和噪声预测，整套机制无需重新训练模型，也不引入额外的去噪网络前向计算开销。

## 跨场景实证

最大噪声转移与频谱切分机制无需重新训练模型，也不会增加去噪网络的前向计算次数。为了检验这套方法在不同数据模态下的通用性，实验在离线目标条件强化学习（offline goal-conditioned reinforcement learning）基准 OGBench 与全景图像生成两个场景中展开，全程沿用同一组默认超参数：噪声阈值 $$\gamma = 0.2$$、频谱带宽 $$\rho = 0.25$$。

### 长程轨迹规划

OGBench 评测涵盖两类需要跨越多段局部轨迹拼接的长程任务：一是运动控制，包含 PointMaze、AntMaze 与 HumanoidMaze 的 Stitch 数据集（从 Medium 延伸至 Giant 迷宫）；二是物体操作，包含 Play 数据集上的单至四方块排列（Cube）以及 Stitch 数据集上的 AntSoccer（Arena 与 Medium）。其中，Stitch 数据集仅提供局部片段，求解测试任务必须依靠推理期的轨迹拼接。对比基线囊括 GCBC、HIQL 等离线强化学习算法，以及 GSC、CompDiffuser（CD）、CDGS 和 ECD 等组合扩散规划器；所有组合扩散方法均共享相同的预训练局部规划器与底层控制器（PointMaze 采用 PD 控制器，AntMaze、HumanoidMaze 与 17 维状态空间的 AntSoccer 采用习得的逆动力学模型，Cube 任务采用目标条件扩散 Q 学习策略）。

先看轨迹本身的可行性。在难度最高的 AntMaze-Giant-Stitch 中，针对 5 个测试任务各采样 20 条轨迹，统计不穿越迷宫墙壁的有效轨迹率。在相同的起终点与局部模型条件下，CD 频繁生成穿墙轨迹，ECD 与 CDGS 虽有所缓解，但仍残留穿墙样本；引入 MaxCD 后，5 个任务的<span class="hl hl-green">平均有效轨迹率从 36% 提升至 86%</span>。

可行性的跃升直接转化为端到端执行成功率。在三类最具挑战的 Giant 迷宫中，MaxCD 均取得最高成功率；在需要机械臂与物体协同规划的 Cube 任务以及 AntSoccer 中，MaxCD 同样位居首位，并在所有多方块任务与两类足球场地布局上稳定优于 CD。

<img src="/images/2612.34797v1/fig_01.webp" alt="PointMaze 与 AntMaze 巨型迷宫上的平均规划成功率与单次耗时对比，MaxCD 兼顾高成功率与低推理延迟。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*PointMaze 与 AntMaze 巨型迷宫上的平均规划成功率与单次耗时对比，MaxCD 兼顾高成功率与低推理延迟。*

### 全景图像生成

组合扩散的逻辑同样适用于大图生成。实验以 Stable Diffusion 2.0 为基础模型，将 17 个 $$512 \times 512$$ 窗口按 50% 重叠率拼接为 $$512 \times 4608$$ 全景图，把 MaxCD 的空间频谱切分直接叠加在基础拼接方法 GSC（图像领域对应 MultiDiffusion）之上，并与 SyncDiffusion、CDGS 和 ECD 对比。评测使用三项指标：衡量非重叠裁剪块感知一致性的 Intra-LPIPS、衡量风格一致性的 Intra-Style-L，以及衡量文本对齐度的 CLIP-S。

相较于 GSC，MaxCD <span class="hl hl-green">在几乎不增加生成耗时的前提下，全面改善了上述三项指标</span>。譬如在柯基主题的全景生成中，GSC 会在局部窗口误生成成群路人，而 MaxCD 能够在跨度极大的画面中保持主体与风格的连贯。与依赖种群搜索与重采样的 CDGS 相比，MaxCD 的 Intra-LPIPS 更低、CLIP-S 更高；CDGS 虽保持了最低的 Intra-Style-L，但生成耗时约为 MaxCD 的 90 倍。


| 方法 | 额外去噪开销 | OGBench 长程规划表现 | $$512 \times 4608$$ 全景图生成表现 |
| :--- | :--- | :--- | :--- |
| CompDiffuser / GSC | 无（基线） | AntMaze-Giant 有效轨迹率 36%，易穿墙 | 耗时最短，跨窗口主体与风格易漂移 |
| ECD / SyncDiffusion | 需梯度引导修正 | 穿墙减少但仍有残留 | 引入能量或感知损失梯度，改善一致性 |
| CDGS | 极高（全景约 $$90\times$$） | 借种群搜索与剪枝提升可行性 | Intra-Style-L 最低，耗时约为 MaxCD 的 90 倍 |
| MaxCD | 无（与基线近乎持平） | 有效轨迹率提至 86%，Giant 迷宫、多方块与 AntSoccer 成功率居首 | 三项指标全面优于 GSC，Intra-LPIPS 与 CLIP-S 优于 CDGS |

## 工程权衡

将最大噪声转移直接套用在所有维度与频段上，虽然能最彻底地切断采样惯性，却会引出另一重代价：转移公式所依赖的后验均值天然倾向于抹平不确定的高频波动。在仅规划平面位置的 2D 导航任务中，轨迹可行性主要取决于粗粒度的走廊走向，高频细节损失尚不致命；但只要状态空间扩展到包含机械臂或四足机器人关节姿态的高维规划，全频带刷新就会过度平滑局部动力学特征，令底层控制器难以准确跟踪。

在 Giant 迷宫上固定预训练规划器与其余采样配置，对 2D、15D 和 29D 三种状态维度的规划器进行频谱切分（带宽 $$\rho = 0.25$$）消融测试，结果直观反映了这一差异：


| 规划器维度 | 无频谱切分成功率 | 加入频谱切分成功率 | 绝对增幅 |
| :--- | :---: | :---: | :---: |
| 2D（平面坐标） | 83% | 88% | +5% |
| 15D（含部分关节状态） | 38% | 61% | +23% |
| 29D（高维完整状态） | 27% | 45% | +18% |

不加频谱切分时，15D 与 29D 规划器的成功率几乎退回到基础的 CompDiffuser 水平；引入高频保留后，两者的成功率分别跃升 23 和 18 个百分点，远高于 2D 规划器 5 个百分点的提升。这表明在工程实践中，最大噪声转移更适合作为修正低频宏观几何的工具，精细的关节协调与图像纹理仍需交由原采样转移维系。

除了频段划分，应用 MaxCD 时还需认清其理论边界。Proposition 1 仅在局部中点模型下约束了重叠区脱离模态平均区域的概率下界，至于跳出低密度死区后最终收敛到哪一条合法路径，完全取决于以相邻局部片段为条件的预训练去噪器本身。换言之，最大噪声转移只负责消除转移方程带来的惯性滞留，<span class="hl hl-red">无法弥补局部模型数据覆盖不足或全局起终点之间本就缺乏可行连通解的缺陷</span>；同时，噪声阈值 $$\gamma$$ 与频谱带宽 $$\rho$$ 也需要在早期结构纠偏与后期细节收敛之间保持克制。

落到具体技术选型上，各类缓解模态平均的方案本质上是在推理延迟与全局筛选能力之间做取舍。MaxCD 免训练且不增加去噪网络评估次数，推理耗时与基础采样器几乎持平，对于需要高频在线重规划的机器人控制，或单步计算开销高昂的大尺寸视觉生成（在全景图任务中耗时仅为 CDGS 的约九十分之一）具有明显的部署优势。如果任务处于离线规划场景、算力预算充裕，且对全局最优路径筛选或跨窗口极致风格统一有严苛要求，CDGS 的群体搜索重采样、ECD 的能量梯度修正以及 SyncDiffusion 的感知损失引导依然具备独特价值——譬如 CDGS 在全景图生成中仍保持着最低的 Intra-Style-L 风格差异。由于这些高开销方法默认沿用标准采样转移，工程上也可按需将 MaxCD 作为底层采样器的轻量替换件组合使用，以更低代价换取更稳定的逃逸能力。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">高维规划与部署选型建议</strong></div>
  <p class="article-callout__body">高维控制与大图生成务必开启频谱切分，避免后验均值抹平关节动力学与纹理。在线高频重规划优先单用 MaxCD；若离线算力充裕且追求极致全局一致性，可将其作为底层采样器与搜索引导方案组合。</p>
</aside>
