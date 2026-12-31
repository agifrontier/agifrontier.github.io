---
layout: default
title: "Plug-in Posteriors：为图像重建点估计补全闭式后验"
seo_title: "Plug-in Posteriors：为图像重建点估计补全闭式后验"
description: "Plug-in Posteriors 作为轻量级后处理插件，在任意基线估计周围构造感知局部数据几何的高斯先验，仅凭单次网络前向传播与快速线性求解即可输出闭式空间相关后验。"
arxiv_id: "2612.39430"
paper_published: "2026-12-23"
published_at: "2026-12-31T13:15:08.054736+08:00"
topics:
  - "多模态&视觉"
tags:
  - "Analytic posterior conditioning"
  - "Data-geometry-aware Gaussian prior"
  - "Image restoration"
  - "Imaging inverse problems"
  - "MRI reconstruction"
  - "Plug-in posteriors"
related_tutorials:
  - "uncovering-scaling-laws-for-large-language-models-via-inverse-problems"
  - "camel-framework-a-comprehensive-framework-for-scaling-agent-systems-and-applicat"
  - "sigmoid-loss-for-language-image-pre-training"
  - "statem-reaching-953-raw-accuracy-or-a-15-frontier-run-on-terminal-bench-21-via-h"
---

<p class="paper-original-title" lang="en">Plug-in Posteriors: From Point Estimates to Structured and Interpretable Uncertainty</p>

图像逆问题求解器通常只输出单一重建结果或缺乏空间结构的逐像素方差，难以刻画成片相干的幻觉误差。Plug-in Posteriors 作为轻量级后处理插件，在任意基线估计周围构造感知局部数据几何的高斯先验，仅凭单次网络前向传播与快速线性求解即可输出闭式空间相关后验。

> ArXiv 原文：https://arxiv.org/abs/2612.39430v1

## 点估计的盲区

在医学磁共振重建、图像去模糊或超分辨率等线性图像逆问题中，从受限观测反推原始图像，本质上是在求解给定观测下的后验分布。在贝叶斯框架下，这一目标可以写作：



{% raw %}$$p(\mathbf{x}\mid\mathbf{y}) \propto \mathcal{N}(\mathbf{y}\mid\mathbf{A}\mathbf{x}, \sigma_y^2 I)\, p(\mathbf{x})$${% endraw %}



其中 $$\mathbf{x}$$ 为待恢复的干净图像，$$\mathbf{y}$$ 为观测数据，$$\mathbf{A}$$ 是已知的前向线性算子，$$\sigma_y^2$$ 表示高斯观测噪声的方差，$$p(\mathbf{x})$$ 则是图像先验分布。这一形式对解空间作出了严格划分：在噪声容限内，似然项将 $$\mathbf{x}$$ 锁定在算子 $$\mathbf{A}$$ 的值域（range）之中，而算子的零空间（null space）则几乎完全交由先验 $$p(\mathbf{x})$$ 填补。因此，面对一张视觉逼真的重建结果，仅凭画面本身很难判断哪些细节受观测约束、哪些结构只是模型依据先验做出的猜测。

围绕这一后验分布，现有重建范式各有侧重，但在不确定性刻画上都留下了明显缺口：


| 方法范式 | 典型代表与估计目标 | 不确定性表达与主要瓶颈 |
| :--- | :--- | :--- |
| 确定性方法 | 监督回归（后验均值 $$\mathbb{E}[\mathbf{x}\mid\mathbf{y}]$$）、正则化优化（最大后验众数 $$\hat{\mathbf{x}}_{\text{MAP}}$$） | 仅输出单个点估计，完全缺失不确定性度量 |
| 采样与集成方法 | 深度集成、条件生成模型、零样本生成采样（近似采样 $$p(\mathbf{x}\mid\mathbf{y})$$） | 零样本采样缺乏收敛保证，可能偏离真实分布；少量样本下经验方差过窄 |
| 免采样方法 | 贝叶斯神经网络、高斯末层、异方差集成（直接预测方差） | 多局限于端到端训练，假设逐像素独立或低秩方差，丢失空间相关性 |

在工程实践中，确定性方法最为普及，但无论是端到端回归还是最大后验估计（Maximum A Posteriori, MAP），都只交付一张确定的重建图。为了获取分布信息，零样本（zero-shot）生成采样尝试将无条件先验与推理期引导结合，然而这类近似采样通常缺乏严格的收敛保证，有时会收敛到错误的分布；在实际算力受限、仅抽取少量样本（譬如 5 个样本）时，其经验方差又会远窄于真实误差范围。

至于免采样方法，虽然绕开了高昂的采样开销，却大多<span class="hl hl-red">隐含了逐像素独立或低秩协方差的假设</span>。这种简化掩盖了一个关键事实：一块由互不相关的随机噪声构成的区域，与一条具有空间相关性的相干幻觉误差（譬如偏移的解剖边缘或虚构的毛发纹理），在逐像素方差图上可以呈现完全相同的幅值，但二者的统计信息量与下游风险截然不同。

要补上这一盲区，需要一种不改动既有重建管线、直接<mark class="hl hl-mark">为任意点估计赋予空间相关闭式后验</mark>的轻量机制。

## 构造局部高斯先验

求解图像逆问题时，真正决定后验分布形态的区域其实很有限——只有在观测似然较高的邻域内，先验分布才需要足够精确。现有的重建方法无论基于回归、优化还是生成采样，大多已经能把点估计 $$\hat{\mathbf{x}}$$ 落在这个高似然区域附近，缺的只是对周边不确定性结构的准确刻画。Plug-in Posteriors 顺着这一思路，不再试图在整张图像空间里拟合复杂的全局先验，改为以任意基线重建 $$\hat{\mathbf{x}}$$ 为锚点构造一个局部高斯先验（Local Prior），再与观测似然做解析条件化，直接得到闭式后验。

### 通过去噪划定邻域

要把全局数据分布 $$p(\mathbf{x})$$ 约束到中心点 $$\mathbf{c}$$ 附近，最直观的做法是按距离加权，用半径 $$\ell$$ 控制邻域大小。这种距离加权的局部数据分布，恰好<span class="hl hl-blue">与贝叶斯去噪分布完全等价</span>。考虑对干净图像 $$\mathbf{x}$$ 施加加噪过程得到带噪状态 $$\mathbf{x}_\tau$$（其中 $$\alpha_\tau$$ 与 $$\sigma_\tau$$ 分别为信号缩放系数和噪声标准差），由贝叶斯公式可得去噪后验：



{% raw %}$$p(\mathbf{x} \mid \mathbf{x}_\tau) \propto \mathcal{N}(\mathbf{x}_\tau; \alpha_\tau \mathbf{x}, \sigma_\tau^2 I)\, p(\mathbf{x})$${% endraw %}



上式等价于以 $$\mathbf{c} = \mathbf{x}_\tau / \alpha_\tau$$ 为中心、以 $$\ell = \sigma_\tau / \alpha_\tau$$ 为半径对 $$p(\mathbf{x})$$ 做高斯距离加权。噪声水平 $$\tau$$ 由此成为调节邻域尺度的旋钮：$$\tau$$ 越小，邻域越紧贴当前图像；$$\tau$$ 越大，覆盖的局部数据流形越宽。

借助这一等价性，无需针对具体逆问题重新训练，只需在干净图像上训练一个协方差预测网络，就能直接建模局部去噪分布的二阶结构。推理阶段，先对基线估计 $$\hat{\mathbf{x}}$$ 注入对应噪声得到副本 $$\hat{\mathbf{x}}_\tau \sim p(\hat{\mathbf{x}}_\tau \mid \hat{\mathbf{x}})$$，再以 $$\hat{\mathbf{x}}$$ 为均值、以网络预测的 $$\Sigma_\theta(\hat{\mathbf{x}}_\tau, \tau)$$ 为协方差，定义局部高斯先验：



{% raw %}$$p_\theta(\mathbf{x} \mid \hat{\mathbf{x}}, \hat{\mathbf{x}}_\tau) = \mathcal{N}\bigl(\mathbf{x}; \hat{\mathbf{x}}, \Sigma_\theta(\hat{\mathbf{x}}_\tau, \tau)\bigr)$${% endraw %}



若基线给出多个采样结果 $$\hat{\mathbf{x}}_n$$，将各自对应的解析后验做蒙特卡洛平均，即可自然扩展为高斯混合后验。

### 稀疏精度矩阵建模

全分辨率图像的像素维度动辄数十万，直接输出稠密协方差矩阵 $$\Sigma_\theta$$ 在显存与算力上都不可行；退回对角协方差又会丢掉像素间的空间相关性，无法区分独立噪点与成片伪影。为此，局部先验转而对精度矩阵（Precision Matrix）$$\Sigma_\theta^{-1}$$ 进行参数化，由神经网络预测其稀疏乔列斯基因子（Cholesky Factor）$$L_\theta$$，令 $$\Sigma_\theta^{-1} = L_\theta L_\theta^\top$$。

具体而言，网络在每个像素位置仅建立 $$5 \times 5$$ 的局部空间连接并辅以跨通道耦合项，使局部先验成为定义在像素网格上的高斯马尔可夫随机场（Gaussian Markov Random Field, GMRF）。这一参数化的精妙之处在于，<span class="hl hl-blue">精度矩阵虽然高度稀疏，求逆后对应的协方差矩阵却是稠密的</span>，既能捕捉跨像素的细粒度空间相关性，又能维持极低的存储与矩阵乘法开销。


| 参数化方式 | 空间相关性表达 | 全分辨率可行性 | 解析条件化代价 |
| :--- | :--- | :--- | :--- |
| 对角协方差（逐像素独立） | 无，无法识别相干伪影 | 高，线性级存储 | 极低，逐像素求解 |
| 稠密协方差矩阵 | 完整表达全局相关 | 不可行，平方级显存 | 极高，立方级求逆 |
| 稀疏 Cholesky 精度矩阵（GMRF） | 对应稠密协方差，捕捉精细结构 | 高，仅存 $$5 \times 5$$ 及跨通道项 | 低，支持迭代线性求解 |

有了高斯形式的局部先验，下一步将其与线性高斯观测似然 $$p(\mathbf{y} \mid \mathbf{x}) = \mathcal{N}(\mathbf{y} \mid \mathbf{A}\mathbf{x}, \sigma_y^2 I)$$ 相乘（$$\mathbf{A}$$ 为已知正向算子，$$\sigma_y^2$$ 为观测噪声方差），两个高斯分布的乘积依然是高斯分布，插拔后验 $$\mathcal{N}(\boldsymbol{\mu}_{\text{post}}, \Sigma_{\text{post}})$$ 由此具备严格的解析闭式。实际求解时无需显式构造庞大的 $$\Sigma_{\text{post}}$$；依托 $$\Sigma_\theta^{-1}$$ 的稀疏结构与正向算子 $$\mathbf{A}$$ 的快速矩阵向量乘，后验均值 $$\boldsymbol{\mu}_{\text{post}}$$ 的计算及后验采样均可转化为稀疏对称正定线性方程组，交由共轭梯度法（Conjugate Gradient, CG）在全分辨率下高效求得。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">稀疏精度换取稠密相关</strong></div>
  <p class="article-callout__body">与其在像素空间硬拟合高维协方差，不如参数化稀疏精度矩阵并交由共轭梯度求解。这种设计在保持低显存开销的同时，让求逆后的后验保留了跨像素的空间相关性。</p>
</aside>

<img src="/images/2612.39430v1/fig_01.webp" alt="二维示意：围绕点估计构造局部高斯先验，再与观测似然解析条件化，得到兼具数据一致性与局部结构的闭式后验。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*二维示意：围绕点估计构造局部高斯先验，再与观测似然解析条件化，得到兼具数据一致性与局部结构的闭式后验。*

## 条件流似然目标

确定了局部高斯先验的稀疏精度矩阵参数化形式后，接下来的核心问题在于如何稳定地训练出协方差网络，并确认它学到的究竟是什么几何量。

### 速度空间的协方差回归

在流匹配（Flow Matching）框架下，独立耦合过程会将干净图像 $$\mathbf{x}_0 \sim p(\mathbf{x})$$ 与标准高斯噪声 $$\mathbf{x}_1 \sim \mathcal{N}(0, I)$$ 线性组合为加噪状态 $$\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \mathbf{x}_1$$，对应的瞬时速度为 $$\mathbf{v}_t = \alpha_t' \mathbf{x}_0 + \sigma_t' \mathbf{x}_1$$。标准流匹配通过均方误差回归速度场的条件期望 $$\mathbf{v}_\lambda(\mathbf{x}_t, t) \approx \mathbb{E}[\mathbf{v}_t \mid \mathbf{x}_t]$$；由于给定 $$\mathbf{x}_t$$ 时 $$\mathbf{x}_0$$ 是 $$\mathbf{v}_t$$ 的仿射函数，速度均值便隐式决定了去噪均值 $$\boldsymbol{\mu}_\lambda = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$$。

顺着这一仿射关系再往前推一步，去噪误差与速度误差之间只相差一个已知的标量缩放因子，二者满足如下协方差恒等式：



{% raw %}$$
\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t) = \gamma_t \mathrm{Cov}(\mathbf{v}_t \mid \mathbf{x}_t), \quad \gamma_t = \frac{\sigma_t^2}{(\alpha_t \sigma_t' - \sigma_t \alpha_t')^2}
$${% endraw %}



其中 $$\alpha_t$$ 与 $$\sigma_t$$ 为加噪调度系数，$$\alpha_t'$$ 与 $$\sigma_t'$$ 为其对时间 $$t$$ 的导数。借助这一线性缩放关系，条件流似然（Conditional Flow-Likelihood, CFL）目标得以直接在速度空间构造：以速度均值 $$\mathbf{v}_\lambda(\mathbf{x}_t, t)$$ 为中心，通过高斯极大似然训练网络输出速度协方差 $$S_\theta(\mathbf{x}_t, t) \approx \mathrm{Cov}(\mathbf{v}_t \mid \mathbf{x}_t)$$，随后只需乘以 $$\gamma_t$$ 即可闭式还原数据空间的局部协方差 $$\Sigma_\theta = \gamma_t S_\theta$$。这种做法的好处十分直接：它把一阶速度回归所忽略的二阶变异性显式纳入优化，配合稀疏 Cholesky 因子参数化可天然保证协方差矩阵合法有效，且推理阶段只需单次前向传播，<span class="hl hl-green">彻底免去了高昂的雅可比矩阵（Jacobian）求导计算</span>。

### 海森矩阵的局部几何

从表面看，CFL 目标只是在拟合去噪分布的二阶矩，但背后的几何含义远比经验回归扎实。根据 Tweedie 二阶公式（Tweedie's second-order formula），对任意数据分布 $$p_0$$ 与噪声水平 $$\tau > 0$$，加噪边际分布 $$p_\tau(\mathbf{x}_\tau)$$ 的对数密度海森矩阵（Hessian）与去噪协方差之间存在精确对应：



{% raw %}$$
\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_\tau) = \frac{\sigma_\tau^4}{\alpha_\tau^2} \left( \nabla^2 \log p_\tau(\mathbf{x}_\tau) + \frac{1}{\sigma_\tau^2} I \right)
$${% endraw %}



其中 $$I$$ 为单位矩阵。加噪卷积相当于把局部邻域内的概率结构压缩到了单点曲率之中，因此在 $$\mathbf{x}_\tau$$ 处求取海森矩阵，与在距离加权邻域内统计局部协方差携带了等价的几何信息。

更进一步，公式括号中 $$\frac{1}{\sigma_\tau^2} I$$ 这一对角平移具有明确的理论最优性：在所有不依赖于具体数据分布 $$p_0$$ 的一致近似中，它恰好给出了距离 $$\nabla^2 \log p_\tau(\mathbf{x}_\tau)$$ 最近的半正定（Positive-Semidefinite）矩阵，因而构成了刻画局部数据流形的标准高斯近似。同时，由于平移仅作用于单位矩阵，<span class="hl hl-blue">目标协方差与海森矩阵共享完全相同的特征基</span>（Eigenbasis）与谱序（Spectrum Ordering）。落实到图像空间，这意味着 $$\Sigma_\theta$$ 能够沿着真实数据的局部二阶曲率展开，将毛发、细微纹理与解剖学边缘等高不确定性结构精准编码进协方差中，且其覆盖的空间尺度会随邻域半径 $$\tau$$ 的增大而自然延展。

## 闭式后验的实证

在 3 个数据集（$$128\times 128$$ CelebA、$$256\times 256$$ AFHQ-cat 与复数 $$128\times 128$$ FastMRI 膝部切片）、8 种基线（零样本流方法 DPS、D-Flow、$$\beta$$-Flow，基础模型 RAM、RAM-FT，以及监督模型 E2E、5 成员深度集成与 CFM）与 7 类线性逆问题（自然图像的 $$9\times 9$$ 高斯去模糊、30% 随机修复、盒状修复、$$4\times$$ 超分，以及 FastMRI 的笛卡尔、径向与低通采样，观测噪声均为 $$\sigma_y=0.01$$）构成的 88 组开箱测试中，所有实验均直接沿用 $$N=1$$、$$\tau=0.5$$ 的单一默认配置，不做逐任务微调。

### 跨任务精度增益

仅看点估计精度，后验均值在 72/88 组设定中追平或提升了 PSNR（最大降幅仅 0.28 dB），在 86/88 组中追平或降低了 LPIPS，在 67/88 组中追平或提升了 SSIM；若剔除本身面向均方误差（MSE）直接回归训练的 RAM-FT、E2E 与深度集成，PSNR 胜率进一步升至 51/55。


| 评估维度 | 测试条件与范围 | 核心量化结果 |
| :--- | :--- | :--- |
| 全局点估计精度 | 88 组默认配置（$$N=1, \tau=0.5$$） | PSNR 72/88、LPIPS 86/88、SSIM 67/88 追平或提升 |
| FastMRI 全面增益 | 笛卡尔采样，全部 8 种基线 | 全线提升：CFM +3.4 dB、E2E +2.3 dB、DPS +2.0 dB |
| 自然图像显著增益 | 30% 随机修复与去模糊 | DPS 最高提 5.11 dB，CelebA 随机修复上 RAM 提 2.6 dB |
| 空间相关性消融 | 完整 GMRF 先验 vs. 同方差 IID 先验 | 精度 79/88 组胜出（91% 图像），真值对数似然 88/88 全胜 |

其中，FastMRI 的收益最为全面，所有基线均获正向提升，笛卡尔采样下 E2E 的 LPIPS 从 0.040 降至 0.014，深度集成也录得 2.1 dB 的 PSNR 增益，说明解析条件化补上了迭代引导或纯回归网络遗漏的频域一致性。自然图像上的随机修复同样受益明显，由于缺失像素紧邻观测像素，局部空间相关性得以充分传递，最高提升 5.11 dB。对照消融实验表明，相比像素级方差完全相同的独立同分布（IID）先验，引入空间相关性的完整后验不仅在绝大多数设定中精度更高，还在全部 88 组设定中赋予真值更高的对数似然。

<img src="/images/2612.39430v1/fig_03.webp" alt="测试集重建对比：插件后验均值在多数任务中明显提升基线点估计精度，仅在方框修复任务上与原基线基本持平。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*测试集重建对比：插件后验均值在多数任务中明显提升基线点估计精度，仅在方框修复任务上与原基线基本持平。*

### 少样本校准优势

在不确定性评估上，闭式后验的连续分级概率评分（Continuous Ranked Probability Score, CRPS）在全部 88 组设定中均低于原始基线。以标准高斯分布理想的 $$\pm 2\sigma$$ 覆盖率（0.954）为参照，FastMRI 配合 E2E、深度集成与 RAM-FT 的覆盖率达到 0.942–0.964，校准严密，而基线自带的少量样本经验方差普遍偏窄。

这种局部高斯先验也大幅压缩了采样预算。面对零样本生成采样器，仅凭 1 个基线样本构造闭式后验，就在 19/22 个案例中比 100 次原始采样的校准效果更好；将样本数增至 $$N=5$$ 构成混合后验后，则在 22/22 个案例中全面胜出，把自然图像上 DPS、$$\beta$$-Flow 与 D-Flow 的 $$\pm 2\sigma$$ 覆盖率从 0.74–0.93 拉升至 0.85–0.97，并为随机采样器额外带来 0.1–2.4 dB 的 PSNR 增益（混合平均会略微平滑纹理，40/44 组采样器设定的 LPIPS 小幅上升）。甚至确定性的 E2E 基线配合 $$N=1$$ 闭式后验，就能<span class="hl hl-green">在精度与校准上逼近 100 次采样的生成式方法</span>。

更关键的是，闭式后验无需真值即可复现误差的空间相关尺度。将后验采样减去后验均值后，波动不会退化为无序噪点，反而会精准聚集在毛发、眼部与解剖边缘等易生歧义的区域；随着观测变粗（譬如超分倍率从 $$2\times$$ 增至 $$6\times$$），距离平均空间自相关尺度会同步拉长并与真实误差的自相关曲线高度吻合，从而<mark class="hl hl-mark">直接以像素为单位标定相干幻觉可能波及的范围</mark>。

## 适用边界

一种后处理插件能否真正进入生产管线，首先要看它引入的计算代价。由于局部高斯先验采用稀疏精度矩阵与免雅可比前向推理，整套后验求解只需执行一次网络前向传播，外加一次基于共轭梯度（conjugate gradient）的线性求解。在单张 RTX 4090 显卡上，<span class="hl hl-green">全分辨率后验求解耗时全部低于 0.3 秒</span>，其中 $$256 \times 256 \times 3$$ 图像的典型耗时约为 0.23 秒，几乎不会给现有重建流程带来显著延迟。

不过，轻量和即插即用并不意味着在所有场景下都能收获同等幅度的收益。插件后验的发挥建立在两个隐含前提之上：一是局部协方差网络<span class="hl hl-red">只刻画了训练数据流形附近的二阶几何</span>，二是闭式条件化需要观测算子或近邻像素提供足够的数据约束。只要实际任务触及这些前提的边缘，精度增益或校准表现就会收窄。


| 受限场景 | 触发原因 | 实测表现 | 工程应对 |
| :--- | :--- | :--- | :--- |
| 强监督 MSE 回归基线 | E2E、RAM-FT 与深度集成在自然图像上已直接逼近后验均值 | PSNR 变化仅 $$-0.28$$ 至 $$+0.27\text{ dB}$$，但 CRPS 仍全线改善 | 主要用于补全空间相关不确定性，无需期待大幅提点 |
| 大块盒状修复 | 掩膜内部缺乏观测，中心像素距已观测区域较远，局部相关性鞭长莫及 | PSNR 仅变动 $$-0.11$$ 至 $$+0.98\text{ dB}$$（远低于随机修复最高 $$+5.11\text{ dB}$$） | 若缺失区远超局部连接感受野，需配合全局生成先验 |
| 未微调基线的分布外伪影 | 基线输出的异常结构偏离训练数据流形，落在局部先验覆盖之外 | 未微调 RAM 在 FastMRI 上仅提 $0.1$ 至 $$0.4\text{ dB}$$，且易过度自信 | 先对基线做基础适配或微调，确保点估计落在合理邻域 |
| 自然图像尾部残差 | 真实残差存在轻微非高斯性，单高斯近似难以同时贴合中心与尾部 | $$N=1$$ 时 $$\pm 2\sigma$$ 轻微过度自信、$$\pm 1\sigma$$ 内略欠自信 | 取 $$N=5$$ 构造混合后验，可将自然图像采样基线 $$\pm 2\sigma$$ 覆盖率从 $$0.74\text{–}0.93$$ 提至 $$0.85\text{–}0.97$$ |

回到工程落地，接入策略可以按现有基线类型区分。如果业务管线原本就部署了 E2E 或微调后的基础模型这类高精度确定性求解器，直接以默认配置（$$N=1$$、$$\tau=0.5$$）挂载插件后验是最省心的方案——高质量的点估计能把局部先验精准锚定在高似然区域，仅凭单次前向即可获得逼近百次采样的校准度与空间误差结构。反观以 DPS 为代表的零样本随机采样器，若对尾部风险覆盖要求严格，建议抽取少量样本（譬如 $$N=5$$）构造混合后验，并随样本数增多适当收窄邻域尺度 $$\tau$$（在 $0.05$ 至 $0.5$ 之间权衡），以抵消采样器自身方差并缓解非高斯残差。只是混合均值会引入一定平滑效应（采样类基线的 LPIPS 在 44 组设定中的 40 组略有上升），在对纹理锐度敏感的任务里，需要在像素稳健性与感知清晰度之间按需取舍。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">按基线类型选择挂载策略</strong></div>
  <p class="article-callout__body">确定性回归基线直接挂载单样本默认配置即可兼顾精度与校准；面对零样本随机采样器，建议抽取少量样本构造混合后验并适当收窄邻域尺度，同时留意均值平滑对纹理锐度的影响。</p>
</aside>

<img src="/images/2612.39430v1/fig_05.webp" alt="DPS、CFM 随样本数 N 变化及 E2E（N=1）的对比曲线，呈现基线（实线）与插件后验（虚线）的 CRPS 及均值 PSNR。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*DPS、CFM 随样本数 N 变化及 E2E（N=1）的对比曲线，呈现基线（实线）与插件后验（虚线）的 CRPS 及均值 PSNR。*
