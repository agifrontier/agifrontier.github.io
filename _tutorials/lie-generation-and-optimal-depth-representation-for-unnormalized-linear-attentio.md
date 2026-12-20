---
layout: default
title: "未归一化 Linear Attention 的李代数生成：最优深度精确表示"
seo_title: "未归一化 Linear Attention 的李代数生成：最优深度精确表示"
description: "设输入矩阵，单个未归一化线性注意力头（unnormalized linear attention head）对应的映射可以写作：其中 在实数域表示转置、复数域表示共轭转置， 为输入的格拉姆矩阵（Gram matrix）。"
arxiv_id: "2612.06913"
paper_published: "2026-12-04"
published_at: "2026-12-20T13:15:07.925449+08:00"
topics:
  - "模型优化"
tags:
  - "Exact polynomial representation"
  - "Formal real Lie algebra"
  - "Gram-polynomial interactions"
  - "Multi-head residual networks"
  - "Optimal attention depth"
  - "Polynomial-degree growth"
related_tutorials:
  - "higher-order-linear-attention"
  - "who-said-neural-networks-arent-linear"
  - "a-survey-of-weight-space-learning-understanding-representation-and-generation"
  - "spotlight-attention-towards-efficient-llm-generation-via-non-linear-hashing-base"
---

<p class="paper-original-title" lang="en">Lie Generation and Optimal-Depth Representation for Unnormalized Linear Attention</p>

单个未归一化线性注意力头仅定义输入的三次多项式映射，多层堆叠究竟能触及多大范围的高阶交互，此前缺乏精确的代数刻画。本文梳理最新的李代数生成理论，拆解其从形式完备性到对数最优深度网络构造的完整脉络。

> ArXiv 原文：https://arxiv.org/abs/2612.06913v1

## 三次映射的表达瓶颈

去掉 Softmax 归一化后，点积注意力退化为纯粹的矩阵连乘。设输入矩阵 $$X \in \mathbb{F}^{N \times d}$$ 包含 $$N$$ 个维度为 $$d$$ 的 Token（数域 $$\mathbb{F}$$ 为实数 $$\mathbb{R}$$ 或复数 $$\mathbb{C}$$），将查询—键投影合并为 $$A = W_Q W_K^\dagger$$，值—输出投影合并为 $$B = W_V W_O$$，单个未归一化线性注意力头（unnormalized linear attention head）对应的映射可以写作：



{% raw %}$$
F_{A,B}(X) = X A (X^\dagger X) B
$${% endraw %}



其中 $$\dagger$$ 在实数域表示转置、复数域表示共轭转置，$$G = X^\dagger X$$ 为输入的格拉姆矩阵（Gram matrix）。从系数视角看，$$A G B$$ 关于 $$G$$ 是线性的；但从状态视角看，$$F_{A,B}(X)$$ 关于输入 $$X$$ 是一个三次多项式。把这样的注意力头放进残差结构反复叠加，输出的多项式次数固然会随之攀升，不过次数增长本身并不能回答一个更根本的代数问题：在所有矩阵值的格拉姆多项式系数中，究竟哪些方向是这套架构真正能生成的，又是否存在永远触及不到的盲区？

之所以把考察目标锁定在格拉姆多项式，源于线性注意力在 Token 维度上天然满足一种比置换等变更强的对称性——<span class="hl hl-blue">正交或酉等变性</span>（orthogonal/unitary equivariance）。对任意满足 $$T^\dagger T = I_N$$ 的矩阵 $$T \in \mathbb{F}^{N \times N}$$，注意力头始终保持 $$F(TX) = T F(X)$$。只要一个向量场具备这种左等变性，其输出的每一列就必然落在 $$X$$ 的列空间内，且右乘的系数矩阵只依赖于 $$G = X^\dagger X$$，从而总能写成 $$F(X) = X H(X^\dagger X)$$ 的形式。进一步，若 $$H$$ 在原点邻域具备 $$C^{R+1}$$ 光滑延拓，对其做泰勒展开便自然引出有限次数的格拉姆多项式目标 $$X P(X^\dagger X)$$。

为了在不依赖具体序列长度 $$N$$ 的前提下讨论表达能力，还需要把形式系数（formal coefficient）与实现向量场（realized vector field）区分开来。记 $$V_d$$ 为全体 $$d \times d$$ 实对称或复埃尔米特矩阵空间，$$E_r$$ 为定义在整个 $$V_d$$ 上、关于 $$G$$ 的实坐标呈 $$r$$ 次齐次的矩阵值多项式空间，其中格拉姆次数 $$r$$ 对应状态空间上的 $$2r+1$$ 次映射。每个 $$P \in E_r$$ 都是独立于 $$N$$ 的形式系数，而将其代入 $$G = X^\dagger X$$ 得到的 $$X \mapsto X P(X^\dagger X)$$ 才是具体的实现向量场。当 $$N \ge d$$ 时，$$X$$ 可取满列秩，形式系数到实现向量场的求值映射是单射，两者一一对应；当 $$N < d$$ 时，可达的格拉姆矩阵秩受限于 $$N$$，<span class="hl hl-red">不同的形式系数可能退化为同一个实现向量场</span>。因此，先在形式系数空间上刻画代数生成结构，才能得到适用于任意 $$N$$ 的统一结论。

## 李代数完全生成

### 分级括号升次

单层未归一化线性注意力头的系数 $$G \mapsto AGB$$ 落在一阶齐次空间 $$E_1$$ 中。把多个注意力头通过残差连接串联起来，高阶多项式交互便随之涌现。不过，单看复合映射的次数增长无法分辨哪些系数方向真正可达，更直接的切入点是考察残差更新对层序的敏感项。

<img src="/images/2612.06913v1/fig_01.webp" alt="未归一化线性注意力的残差复合与李代数完全生成：单头系数对格拉姆矩阵 G 呈线性，多层残差复合可生成全部正次数多项式空间。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*未归一化线性注意力的残差复合与李代数完全生成：单头系数对格拉姆矩阵 G 呈线性，多层残差复合可生成全部正次数多项式空间。*

将输入空间 $$\mathbb{F}^{N \times d}$$（$$\mathbb{F} = \mathbb{R}$$ 或 $$\mathbb{C}$$）统一视为实向量空间，考察两个注意力向量场 $$U, V$$ 对应的残差更新 $$R_U^h = \mathrm{Id} + hU$$ 与 $$R_V^h = \mathrm{Id} + hV$$。交换二者的复合顺序，一阶项 $$h(U+V)$$ 完全一致，首个体现顺序差异的二阶项由向量场的实李括号（Lie bracket）$$[U, V](X) = DV(X)[U(X)] - DU(X)[V(X)]$$ 主导，其中 $$D$$ 为实坐标下的方向导数。对 Gram 多项式场 $$F_P(X) = X P(X^\dagger X)$$ 与 $$F_Q(X) = X Q(X^\dagger X)$$ 求导时，微扰既作用于外侧因子 $$X$$，也通过 $$D(X^\dagger X)[Z] = Z^\dagger X + X^\dagger Z$$ 改变内部的 Gram 矩阵 $$G$$，由此在形式系数空间上导出分级系数括号（graded coefficient bracket）：



{% raw %}$$
\mathcal{B}(P, Q)(G) = P(G)Q(G) - Q(G)P(G) + DQ(G)\big[P(G)^\dagger G + G P(G)\big] - DP(G)\big[Q(G)^\dagger G + G Q(G)\big]
$${% endraw %}



式中前两项为常规矩阵交换子，后两项则是 $$G$$ 随状态演化带来的实弗雷歇导数（Fréchet derivative）修正。当 $$P \in E_r$$、$$Q \in E_s$$ 时，上式每一项的 Gram 次数均为 $$r+s$$，即满足 $$\mathcal{B}(E_r, E_s) \subseteq E_{r+s}$$。两个一次注意力头取括号后即升入 $$E_2$$，嵌套括号让 Gram 次数逐级叠加；同时，正次数空间对括号封闭，<span class="hl hl-red">纯注意力头无法生成零次常数项</span> $$E_0$$（即特征线性场 $$X \mapsto XC$$）。

### 秩一头的完备性

由全体参数化注意力头生成的实李代数记为 $$\mathfrak{L}^{\mathrm{att}}$$。只要特征维度 $$d \ge 2$$，无论实数域还是复数域，$$\mathfrak{L}^{\mathrm{att}}$$ 都覆盖全部正次数齐次空间，即 $$\mathfrak{L}^{\mathrm{att}} = \bigoplus_{r \ge 1} E_r$$。即便将每个生成头的左右投影矩阵 $$A$$ 与 $$B$$ 同时限制为秩一（对应投影宽度 $$d_k = d_v = 1$$），这一完备性依然成立。

证明按 Gram 次数分级归纳。首先是一阶张成：取秩一矩阵单元 $$E_{ik}$$ 与 $$E_{\ell j}$$ 作为两侧投影，$$E_{ik} G E_{\ell j} = G_{k\ell} E_{ij}$$ 可提取 $$G$$ 的任意元素并置入输出指定位置（复数情形下结合共轭对称项即可分离独立实虚部），因此秩一头足以张成整个 $$E_1$$，进而提供所有径向系数（radial coefficient）$$R_\ell(G) = \ell(G)I_d$$（$$\ell$$ 为 $$G$$ 的实线性泛函）。其次是径向括号满射：对 $$g(G)C \in E_r$$，有 $$\mathcal{B}(R_\ell, gC) = 2r\ell g C - g(\rho_C \ell)I_d$$，其中 $$\rho_C$$ 为无穷小特征变换 $$C$$ 对 Gram 泛函的诱导作用。借助有限维对偶与零迹矩阵在该作用下的张成性质，径向括号可从 $$E_r$$ 满射至 $$E_{r+1}$$，逐级填满全部高次空间。

这一完备性严格依赖 $$d \ge 2$$，因为<span class="hl hl-blue">零迹矩阵的诱导作用需要多维特征空间的交换结构</span>；若额外引入特征线性场 $$E_0$$，则可扩展为半直积 $$E_0 \ltimes \bigoplus_{r \ge 1} E_r$$。不同维度下的生成能力对照如下：

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">秩一完备性的核心边界</strong></div>
  <p class="article-callout__body">只要特征维度不低于二维，极窄的秩一投影头便足以借李括号填满全部正次数格拉姆空间；但常数项线性场无法由纯注意力生成，必须依靠额外的残差直连或线性分支补齐。</p>
</aside>


| 特征维度与数域 | 一阶空间 $$\mathfrak{L}_1^{\mathrm{att}}$$ | 高阶空间 $$\mathfrak{L}_r^{\mathrm{att}}$$（$$r \ge 2$$） | 秩一头限制下的表现 |
| :--- | :--- | :--- | :--- |
| $$d = 1,\ \mathbb{F} = \mathbb{R}$$ | 覆盖 $$E_1$$ | $$\{0\}$$（一维自括号恒为零） | 无法升次 |
| $$d = 1,\ \mathbb{F} = \mathbb{C}$$ | 覆盖 $$E_1$$ | $$\{i c g^r : c \in \mathbb{R}\}$$（缺失实部方向） | 仅覆盖虚部方向 |
| $$d \ge 2,\ \mathbb{F} = \mathbb{R}$$ 或 $$\mathbb{C}$$ | 覆盖 $$E_1$$ | 完整覆盖全部 $$E_r$$ | 保持完全生成 |

## 构造精确残差网络

上一节确立了未归一化线性注意力在李代数层面的完备性。顺着直觉往下想，既然迭代括号能生成所有正次数 Gram 多项式，似乎只要把残差更新反复堆叠，就能逼近任意目标映射。不过，有限步残差流本质上是无穷小演化的截断近似，直接拿来模拟李流很难摆脱高阶误差。要得到严格精确的有限网络，路径得换一换：跳过有限步残差流近似，直接把目标多项式的正次数部分展开为有限个径向李词的线性组合，再将化简后的标量多项式交由多头网络前向并行求值。

### 径向李词分解

对于任意目标映射 $$X \mapsto X P(X^{\dagger} X)$$，先将矩阵值 Gram 多项式 $$P(G)$$ 拆分为常数项 $$C_0 = P(0)$$ 与正次数部分。常数项对应的 $$X C_0$$ 是关于输入 $$X$$ 的特征线性变换，无需动用注意力括号，只要在网络中保留一份未修改的原始输入块，最后经线性读出层映射即可补全。代数分解的真正对象，只有正次数部分 $$P(G) - C_0$$。

结合秩一头张成 $$E_1$$ 以及径向括号逐级满射的性质，任何正次数系数都能表示为 $$J \ge 1$$ 个径向李词（radial Lie word）的有限实线性组合。这一分解可以写作：



{% raw %}$$P(G) - C_0 = \sum_{j=1}^{J} a_j W_{r_j}^{(j)}(G)$${% endraw %}



其中，$$W_{r_j}^{(j)}$$ 表示长度为 $$r_j$$ 的第 $$j$$ 个径向李词，$$a_j \in \mathbb{R}$$ 为对应的实权重。整组分解的规模由两个关键量刻画：所有词长之和称为总词长 $$S = \sum_{j=1}^{J} r_j$$，最长单个李词的长度称为最大词长 $$R_* = \max_{1 \le j \le J} r_j$$。

更进一步，径向括号的显式公式带来了一个极简的化简性质。每当径向系数 $$R_\ell(G) = \ell(G)I_d$$ 与形如 $$g(G)C$$ 的项取括号时，结果只会在原固定矩阵 $$C$$ 和单位矩阵 $$I_d$$ 两个方向上衍生出新的标量多项式。递归展开之后，每一个径向李词最终都会化简为两个实标量 Gram 多项式——一个乘在自身的固定矩阵系数上，另一个乘在单位矩阵 $$I_d$$ 上。<mark class="hl hl-mark">原本错综复杂的嵌套矩阵括号，由此彻底转化成了标量多项式的求值问题</mark>。

### 辅助块并行求值

将上述代数分解落地为精确的残差网络，核心在于<span class="hl hl-green">用特征宽度换取并行求值能力</span>。网络首先通过线性输入嵌入，将输入 $$X \in \mathbb{F}^{N \times d}$$ 扩展为隐藏宽度 $$D \ge d$$ 的初始状态：一部分通道原样保留输入 $$X$$，其余通道辟为辅助特征块（auxiliary feature block），专门用于存放输入乘以中间标量多项式后的状态。

随后进入 $$L$$ 层多头残差注意力。每一层包含若干秩一注意力头，它们并行作用于同一输入状态，并将各自输出叠加到公共残差更新中。借助平衡乘法递归（balanced multiplication recursion），网络利用秩一头逐层将低次标量因子相乘，在辅助特征块中并行合成每个径向李词所需的标量 Gram 多项式。最后，线性读出层按权重 $$a_j$$ 汇总各李词对应的特征块，同时把保留下来的原始输入块乘以 $$C_0$$ 累加进来，从而对任意输入 $$X \in \mathbb{F}^{N \times d}$$ 与任意序列长度 $$N \ge 1$$ 严格实现 $$\mathcal{N}(X) = X P(X^{\dagger} X)$$。


| 网络模块 | 核心计算职责 | 规模与参数依赖 |
| :--- | :--- | :--- |
| 线性输入嵌入 | 保留原始输入块 $$X$$，扩展出辅助特征块 | 隐藏宽度 $$D \ge d$$，不计入注意力深度 |
| 秩一多头残差层 | 借平衡乘法递归并行求值标量 Gram 多项式因子 | 深度 $$L$$ 由最大词长 $$R_*$$ 控制，宽度与头数由总词长 $$S$$ 及分解决定 |
| 线性读出层 | 按权重 $$a_j$$ 组合各李词特征块，并补全常数项 $$X C_0$$ | 仅作用于特征维，不计入注意力深度 |

在这套显式构造中，最大词长 $$R_*$$ 决定了注意力深度 $$L$$ 的上界，而总词长 $$S$$ 与分解结构共同给出了隐藏宽度 $$D$$ 与总头数 $$H_{\mathrm{total}}$$ 的显式上界。由于所有线性投影与秩一注意力头都只作用于特征维度，token 数量 $$N$$ 在各层之间始终保持不变，整座网络的参数规模也完全独立于 $$N$$。至于由最大词长 $$R_*$$ 决定的这一深度是否还能继续压缩，则要看多项式次数增长给出的严格下界。

## 对数最优深度下界

前文借助径向李词与辅助特征块给出的显式构造，已将精确表示目标映射所需的注意力层数压缩至对数级。顺着这一结果继续追问：如果进一步拓宽隐藏维度、堆叠更多并行注意力头，或者改用其他参数组合，能否把网络深度压得更低？答案是否定的。<mark class="hl hl-mark">锁死网络深度的硬约束，直接源于未归一化线性注意力自身的多项式次数增长规律</mark>。

考察任意一个包含 $$L$$ 层多头残差注意力的网络。输入矩阵 $$X \in \mathbb{F}^{N \times d}$$ 首先经过线性嵌入得到初始状态 $$Z^{(0)} = X W_{\mathrm{in}}$$，其每个分量关于 $$X$$ 的实坐标都是一次多项式。进入第 $$\ell$$ 层后，所有注意力头并行作用于同一传入状态 $$Z^{(\ell-1)}$$，单个头的输出形式为 $$Z^{(\ell-1)} A_h^{(\ell)} ((Z^{(\ell-1)})^\dagger Z^{(\ell-1)}) B_h^{(\ell)}$$，关于 $$Z^{(\ell-1)}$$ 的实坐标呈三次多项式。无论并行叠加多少个头，再与一次的残差项 $$Z^{(\ell-1)}$$ 相加，整层映射关于传入状态的次数上限依然为 $3$。末端的线性读出层 $$Y = Z^{(L)} W_{\mathrm{out}}$$ 同样不提升多项式次数。按层数逐级归纳，经过 $$L$$ 层注意力复合后，网络输出关于输入 $$X$$ 实坐标的多项式总次数——即状态次数（state degree）——至多为 $$3^L$$。

再对照目标映射 $$F(X) = X P(X^\dagger X)$$。设矩阵值多项式 $$P$$ 的 Gram 次数为 $$R$$，其最高次齐次分量记为 $$P_R$$。由于 Gram 矩阵 $$G = X^\dagger X$$ 本身是输入 $$X$$ 实坐标的二次齐次函数，$$P_R(X^\dagger X)$$ 关于 $$X$$ 的实坐标呈 $$2R$$ 次齐次，左乘 $$X$$ 后的最高次项 $$X P_R(X^\dagger X)$$ 状态次数恰好为 $2R + 1$。只要 $$P_R$$ 在输入空间 $$\mathbb{F}^{N \times d}$$ 上诱导的向量场非零（当 $$N \ge d$$ 时，任何非零形式系数 $$P_R$$ 都自动满足这一条件），目标映射的精确状态次数便是 $2R + 1$。因此，任何能够精确表示该映射的 $$L$$ 层网络，都必须满足次数覆盖不等式：



{% raw %}$$
3^L \ge 2R + 1
$${% endraw %}



对两边取以 $3$ 为底的对数并向上取整，即可确立最小注意力深度的严格下界：



{% raw %}$$
L_{\min} = \left\lceil \log_3(2R + 1) \right\rceil
$${% endraw %}



下表对照了不同 Gram 次数区间对应的目标状态次数与最小注意力深度，直观呈现了三次多项式逐层复合带来的指数级次数扩张：


| 目标 Gram 次数 $$R$$ | 最高次项状态次数 $$2R+1$$ | 最小注意力深度 $$L_{\min}$$ | 网络最大状态次数 $$3^{L_{\min}}$$ |
| :--- | :--- | :--- | :--- |
| $1$ | $3$ | $1$ | $3$ |
| $$2 \sim 4$$ | $$5 \sim 9$$ | $2$ | $9$ |
| $$5 \sim 13$$ | $$11 \sim 27$$ | $3$ | $27$ |
| $$14 \sim 40$$ | $$29 \sim 81$$ | $4$ | $81$ |

<span class="hl hl-green">这一次数下界与前文的显式构造严丝合缝</span>。当径向李词分解中的最大词长 $$R_*$$ 等于目标 Gram 次数 $$R$$ 时，辅助特征块网络消耗的注意力层数 $$\lceil \log_3(2R_* + 1) \rceil$$ 恰好触及下界 $$\lceil \log_3(2R + 1) \rceil$$。换言之，只要最高次齐次项诱导非零向量场，精确表示该 Gram 多项式映射的最小注意力深度就严格等于 $$\lceil \log_3(2R + 1) \rceil$$。不过，这一最优深度是在允许任意有限宽度与头数的前提下成立的，其背后的资源代价与模型边界，仍需放到具体的架构约束中进一步审视。

## 架构适用边界

前文给出的对数最优深度 $$\lceil \log_3(2R+1) \rceil$$ 刻画了无归一化线性注意力在层数上的绝对下界，但这一结论伴随着明确的资源代价。最小深度是在允许任意有限隐藏宽度 $$D$$ 与注意力头数 $$H_{\mathrm{total}}$$ 的前提下取到的，<span class="hl hl-red">理论并未断言宽度或头数同样最优</span>。辅助块构造通过并行求值压缩深度，当目标映射的径向李词较多时，总词长 $$S$$ 会推高宽度与头数，本质上是以空间换时间。

序列长度 $$N$$ 与特征维度 $$d$$ 的相对大小，则决定了形式系数是否会在实现层面上退化。当 $$N \ge d$$ 时，输入矩阵 $$X \in \mathbb{F}^{N \times d}$$ 可以列满秩，可达 Gram 矩阵 $$G = X^\dagger X$$ 覆盖正定锥，形式系数到实现向量场的映射保持单射，任何非零最高次齐次项 $$P_R$$ 都对应非零向量场，最小深度直接由形式 Gram 次数 $$R$$ 决定。一旦 $$N < d$$，所有可达 Gram 矩阵的秩均不超过 $$N$$，不同形式系数可能坍缩为同一向量场；譬如非零形式系数 $$P(G) = \det(G)I_d$$ 在秩亏矩阵上恒为零。此时决定最小深度的，是<span class="hl hl-blue">在秩约束下仍能存活的最高次齐次分量</span>。


| 边界维度 | 理论覆盖情形 | 退化或未覆盖情形 | 对结论的影响 |
| :--- | :--- | :--- | :--- |
| 资源代价 | 深度达到 $$\lceil \log_3(2R+1) \rceil$$ | 宽度 $$D$$ 与头数 $$H_{\mathrm{total}}$$ 仅限有限 | 仅保证深度最优，未断言宽度或头数最优 |
| 秩约束 | $$N \ge d$$（可达 $$G$$ 含满秩阵） | $$N < d$$（$$\operatorname{rank}(G) \le N$$，如 $$\det(G)I_d \equiv 0$$） | 深度下界由秩约束下存活的最高次数决定 |
| 架构组件 | 无归一化线性注意力与线性投影 | Softmax、掩码、位置编码、非线性核特征、FFN | 打破等变性或多项式结构，超出理论范围 |

在模型组件上，整套李代数刻画与精确表示严格限定于无归一化线性点积注意力，并不涵盖现代 Transformer 中常见的 Softmax 归一化、掩码（Mask）、位置编码（Positional Encoding）、非恒等核特征映射（Nonidentity Kernel Features）以及前馈网络（Feed-Forward Network, FFN）层。这些组件会打破词元空间的正交或酉等变性，或引入非多项式非线性，使交互空间脱离纯 Gram 多项式框架，需要留待更一般的分析工具去处理。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">最优深度并非免代价结论</strong></div>
  <p class="article-callout__body">对数级最优深度以不限制隐藏宽度与并行头数为前提，实质是用参数宽度换取计算深度；若引入归一化、位置编码或短序列秩亏约束，纯格拉姆多项式框架下的紧致界将不再直接适用。</p>
</aside>
