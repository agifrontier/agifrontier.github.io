---
layout: default
title: "Bayesian-RUA：为具身智能体引入后验认知控制层"
seo_title: "Bayesian-RUA：为具身智能体引入后验认知控制层"
description: "将视觉语言模型接入 3D 感知接口的具身代码智能体（RUA）在理想仿真中表现出色，却常在真实深度漂移下陷入重复空抓。Bayesian-RUA 在感知与动作边界引入后验认知控制层，无需改动底层仿真即可系统性压缩校准误差与试错遗憾。"
arxiv_id: "2612.22791"
paper_published: "2026-12-14"
published_at: "2026-12-19T13:15:08.880374+08:00"
topics:
  - "具身智能"
  - "AI Agent"
tags:
  - "具身智能"
  - "AI Agent"
  - "AI论文解读"
related_tutorials:
  - "wcm-a-world-critic-model-for-vision-language-action-reinforcement-learning"
  - "when-replanning-becomes-the-bottleneck-budgeted-replanning-for-embodied-agents"
  - "enfold-folding-world-model-imagination-into-predictive-representations-for-ultra"
  - "demystifying-when-and-why-vlas-fail-in-contact-rich-tasks-and-how-to-fix-them"
---

<p class="paper-original-title" lang="en">Bayesian-RUA: Posterior-Guided Epistemic Control Across Robot-Use Agents</p>

将视觉语言模型接入 3D 感知接口的具身代码智能体（RUA）在理想仿真中表现出色，却常在真实深度漂移下陷入重复空抓。Bayesian-RUA 在感知与动作边界引入后验认知控制层，无需改动底层仿真即可系统性压缩校准误差与试错遗憾。

> ArXiv 原文：https://arxiv.org/abs/2612.22791v1

## 点估计假设的代价

相比直接映射到底层关节力矩的视觉语言动作模型（Vision-Language-Action，VLA），机器人使用智能体（Robot-Use Agent，RUA）将空间几何计算交给 3D 感知接口与可执行代码，让视觉语言模型在交互循环中专注语义规划。不过，现有 RUA 普遍隐含了一个脆弱前提：<span class="hl hl-red">将 RGB-D 反投影坐标与物理执行反馈视为精确点估计</span>（Point Estimate），默认深度偏置恒为零（$$\hat{b}\equiv 0$$）且当前执行状态始终正常（$$P_t(\text{nom})\equiv 1$$）。

一旦传感器偏离理想仿真，这一假设便会迅速反噬。在 LIBERO-PRO 强漂移测试（$$+6.0\text{ cm}$$ 光学轴深度偏置、$$1.0\text{ cm}$$ 高斯深度噪声与 $$30\%$$ 外部相机掩码丢失）下，即便经过在线强化学习训练的旗舰模型 Fast-RUA-27B-RL，成功率也会从干净场景的 $$70.8\%$$ 跌至 $$45.8\%$$，平均每回合消耗 $16.4$ 轮交互、耗时 $$395.5\text{ s}$$，反复陷入空抓或桌面碰撞。究其原因，系统性深度漂移会扭曲重建出的物体高度；多语句代码块虽然压低了延迟，却省去了回合中的不确定性核验，导致遮挡或分割丢失后仍在沿用过期坐标；而启发式重试缺乏故障原因的后验分布，无法在有限步数预算内权衡主动复测的信息增益。

要打破这一僵局，可将不完美感知下的单回合操作建模为<span class="hl hl-blue">复合信念部分可观测马尔可夫决策过程（Belief-POMDP）</span>。未知物理隐状态记为 $$z = (b^\star, h^\star, f^\star)$$，涵盖光学轴深度偏置 $$b^\star$$、五种离散物理故障模式 $$h^\star \in \mathcal{H}$$（正常、深度偏置、遮挡丢失、抓取偏移、运动学阻挡）与局部 3D 抓取成功曲面 $$f^\star(\delta)$$；智能体仅依据可观测的多视角图像与工具反馈，在每轮维护分解后的认知信念 $$\mathcal{B}_t = (p_t(b), P_t(H), \mathcal{GP}_t(f))$$。

为了精准定位性能流失的环节，可将部署策略 $$\pi_\theta$$ 在估计几何环境 $$\hat{\mathcal{E}}$$ 中的期望回报，与精确校准下最优信念策略 $$\pi^\star$$ 在真实环境 $$\mathcal{E}$$ 中的回报做差，得到总次优性差距的三项分解：



{% raw %}$$
J(\pi^\star, \mathcal{E}) - J(\pi_\theta, \hat{\mathcal{E}}) = \mathcal{R}_{\text{calib}} + \mathcal{R}_{\text{epistemic}} + \mathcal{R}_{\text{policy}}
$${% endraw %}



其中 $$J(\cdot)$$ 表示回合期望回报，右侧三项依次为校准误差、认知诊断遗憾与策略失配。点估计 RUA 会留下不可消除的 $$\Omega(\lvert b^\star \rvert)$$ 几何误差下界，并因盲目重复空抓产生随轮次线性增长的 $$\Omega(T)$$ 诊断遗憾。Bayesian-RUA 的两阶段认知控制层据此切入：第一阶段冻结策略主干，以零训练贝叶斯原语将 $$\mathcal{R}_{\text{calib}}$$ 压向零、将 $$\mathcal{R}_{\text{epistemic}}$$ 降至亚线性 $$o(T)$$；第二阶段则面向开源模型引入信念条件化后训练，进一步收窄 $$\mathcal{R}_{\text{policy}}$$。

<img src="/images/2612.22791v1/fig_01.webp" alt="常规点估计 RUA 在深度漂移下易陷入空抓循环，Bayesian-RUA 引入后验认知控制层后的整体流程对比。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*常规点估计 RUA 在深度漂移下易陷入空抓循环，Bayesian-RUA 引入后验认知控制层后的整体流程对比。*

## 零步混合深度校准

系统性的光学轴深度漂移会在机械臂移动第一毫米之前，就扭曲所有三维反投影坐标。如果等到抓空或撞击桌面后再去排查原因，既浪费宝贵的回合步数，又存在硬件碰撞风险。为此，Phase 1 在首轮动作执行前的 Step 0 阶段引入了一维混合深度校准（1D mixture depth calibration）：它消耗零仿真步数，仅需约 40 ms（实测 37–45 ms），便能<mark class="hl hl-mark">借助多视角几何一致性将深度偏置拉回毫米级精度</mark>。

校准模块首先会自动挑选一对具备宽视差（wide-parallax）的已标定相机视角 $$(v_1, v_2)$$——譬如桌面机械臂上的腕部与外部固定视角（`wrist ↔ agentview`），或移动平台上的左右双目（`left ↔ right`）。对深度图做 $$5\times 5$$ 中值去噪、对彩色图做高斯平滑后，系统从 $$v_1$$ 采样 $$N \le 1000$$ 个非机械臂前景像素 $$\{x_i\}_{i=1}^N$$，在 $$[-8, +8]\text{ cm}$$ 范围内以 $$\Delta_{\text{grid}} = 2\text{ mm}$$ 为步长构造 81 个候选偏置网格点，并施加高斯先验 $$p_0(b) = \mathcal{N}(0, 0.05^2)$$。判断某个候选偏置 $$b$$ 是否准确，核心思路是检验双视角对同一物理点的观测是否自洽：先按偏置 $$b$$ 将 $$v_1$$ 像素反投影到三维空间，再重投影到 $$v_2$$ 比对深度与色彩。这一几何映射与跨视角深度残差可写为：



{% raw %}$$\mathbf{X}_i(b) = \mathbf{o}_1 + \left(d_{1,i}^{\text{raw}} - b\right)\mathbf{r}_{1,i}, \quad e_{d,i}(b) = \left(d_2^{\text{raw}}(u_{2,i}, v_{2,i}) - b\right) - z_{2,i}(b)$${% endraw %}



其中 $$\mathbf{o}_1$$ 与 $$\mathbf{r}_{1,i}$$ 分别是 $$v_1$$ 的光心与像素射线方向，$$d_{1,i}^{\text{raw}}$$ 和 $$d_2^{\text{raw}}$$ 为双视角原始深度，$$(u_{2,i}, v_{2,i})$$ 与 $$z_{2,i}(b)$$ 则是 $$\mathbf{X}_i(b)$$ 重投影至 $$v_2$$ 后的像素坐标与预测深度。

不过，真实操作场景中充斥着物体遮挡、背景深度跳变与机械臂边缘噪点，直接用高斯似然拟合极易被离群点带偏。为此，对数后验采用内点–离群点混合模型，将深度残差（$$\sigma_d = 8\text{ mm}$$）、RGB 光度残差（$$\sigma_c = 0.08$$）与均匀离群点下界 $$\pi_{\text{out}} = 0.03$$ 结合，并通过 $$\alpha_N = \min(1, 150/N)$$ 抑制相邻像素相关性导致的方差坍缩。引入 $$\pi_{\text{out}} > 0$$ 的关键作用，是在数学上自然构成<span class="hl hl-blue">递降 M 估计（redescending M-estimator）</span>：当遮挡或背景噪点引发极大残差 $$\lvert e \rvert \to \infty$$ 时，其影响函数 $$\psi(e) \to 0$$，异常像素会被自动削权，不再拉偏整体估计。通过置信度检验（峰值内点比例 $$\ge 0.025$$ 且 $$\sigma_b \le 1.5\text{ cm}$$）的后验结果，会经由共轭高斯精度加权融合成 $$b \sim \mathcal{N}(\mu_{\text{post}}, \sigma_{\text{post}}^2)$$ 并随新帧被动更新；仅当 $$\lvert \mu_{\text{post}} \rvert \ge 1.2\text{ cm}$$ 且 $$\lvert \mu_{\text{post}} \rvert/\sigma_{\text{post}} \ge 2.0$$ 时，系统才在深度图上扣除 $$\mu_{\text{post}}$$，避免干净场景下的过度干预。

跨 995 个评测回合的统计显示，该校准器在零步数开销下将各基准分组的平均绝对误差（Mean Absolute Error, MAE）稳定控制在 1.0–1.8 mm，全部低于 2 mm 网格步长：


| 评测基准与框架 | 相机视角组合 | 样本规模与收敛率 | 零步校准 MAE |
| :--- | :--- | :--- | :--- |
| LIBERO-PRO（Fast-RUA） | `agentview ↔ wrist` | 839 回合（多尺度与漂移） | $$\le 2.0\text{ mm}$$（低于网格步长） |
| RoboCasa 365（零样本迁移） | `left ↔ right` 宽基线双目 | 48/48 回合（100% 收敛） | 0.7 mm（干净）/ 1.3 mm（+6.0 cm 漂移） |
| LIBERO-PRO（PyRUA-Lean） | `agentview ↔ wrist` | 108/108 回合（100% 收敛） | 1.3 mm（正漂移）/ 1.6 mm（负漂移） |

在未见过的新厨房场景 RoboCasa 365 上，模块无需微调即自动切换至宽基线双目，取得 0.7–1.3 mm 的零样本校准 MAE，且在正负对称漂移下均无方向偏差，为后续动作规划清除了最底层的几何误差。

## 构建有界纠偏闭环

零步校准消除了初始深度偏置，不过机械臂动起来后，中途仍会遇到遮挡丢框、目标滑脱或位姿偏移。为避免智能体在原地盲目重试，控制层在回合内构建了一套有界纠偏闭环。

### 失效门控主动探测

每轮工具调用或代码单元执行完毕，控制层都会从分割丢框、空夹闭合、物体滑落、运动受阻以及 3 cm 内的重复失败等可观测反馈中提取证据 $$e_t$$，交由模型发现智能体（Model Discovery Agent，MDA）离散滤波器更新五种物理故障假设的后验分布 $$P_t(H)$$，涵盖正常（`nom`）、深度偏置（`bias`）、遮挡丢框（`occ`）、抓取偏移（`off`）与运动受阻（`blk`）。滤波器以 $$P_0 = [0.70, 0.08, 0.08, 0.08, 0.06]$$ 为默认先验，并在状态转移中引入 $$\eta = 0.18$$ 的子目标混合率，防止信念分布随多物体子任务切换而被旧状态锁死。只要系统保持健康（$$P_t(\text{nom}) \ge 0.45$$ 且未发生失败），控制层便走零开销快路径直接放行。

一旦出现异常，控制层会通过贝叶斯实验设计（Bayesian Experimental Design，BED）在五类干预动作间权衡预期任务收益、条件互信息 $$I(H; Y_a \mid P_t)$$（权重 $$\lambda = 0.65$$）与步数延迟代价 $$C(a)$$（惩罚权重 $$\gamma = 0.55$$）。由于条件互信息受限于当前信念熵 $$H(P_t)$$，当后验收敛至 $$H(P_t) < \gamma C(a)/\lambda$$ 时，<span class="hl hl-green">主动探测会在有限步内自然终止</span>。其中，驱动腕部相机悬停目标上方进行近距重检与大视差重校准的 `active_probe` 动作设有严格的失效门控：仅在发生真实抓取滑脱或检测完全中断，且剩余步数超过 140 步、夹爪为空时才予以解锁，避免在原本能够一次抓稳的场景下白白消耗步数预算。

<img src="/images/2612.22791v1/fig_02.webp" alt="Bayesian-RUA 架构：多视角 RGB-D 经零步混合校准后，由 MDA 滤波器追踪五类物理故障以驱动闭环纠偏。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Bayesian-RUA 架构：多视角 RGB-D 经零步混合校准后，由 MDA 滤波器追踪五类物理故障以驱动闭环纠偏。*

### 局部高斯过程搜索

当故障指向局部抓取偏差并选中 `offset_probe` 时，控制层会在目标中心 $$\mathbf{c}$$ 周边启动径向基函数高斯过程上置信界（Gaussian Process Upper Confidence Bound，GP-UCB）搜索。该搜索覆盖 $$[-2, 2] \times [-2, 2] \times [-1.5, 1.0]$$ cm 内的 99 个三维偏移网格点（长度尺度 $$\ell = 1.8$$ cm，观测噪声 $$\sigma_n^2 = 0.04$$，探索系数 $$\beta = 2.0$$），先验均值设为 $$\mu_0(\delta) = -2\|\delta\|_2$$，并在空抓后施加向下的 $$z$$ 轴偏置以贴近真实接触面。为杜绝重复空抓，每次采样都会<span class="hl hl-blue">对历史失败偏移施加 5 mm 排斥半径</span>，将局部抓取搜索的累积遗憾从点估计重试的线性级 $$\Omega(T)$$ 压低至亚线性级 $$o(T)$$。

如果实际异常超出了预设的五模态假设集（即 M-open 情形），控制层会持续监测后验预测检验（Posterior Predictive Check，PPC）的惊奇度，以此判断当前观测是否与所有已知故障模型相悖：



{% raw %}$$
-\log \sum_{h} \tilde{P}_{t-1}(h) P(e_t \mid h)
$${% endraw %}



其中 $$\tilde{P}_{t-1}(h)$$ 为经混合转移后的先验分布，$$P(e_t \mid h)$$ 为观测证据的条件似然。只要连续失败达到 3 次，或针对同一目标的重复失败达到 2 次，系统便会果断升级至 `m_open_replan`，指令规划器放弃当前接近方向或退回像素级重定位。结合 5 mm 排斥半径与 M-open PPC 升级机制，任何无效重试都会被确定性地封顶在 $$T_{\text{loop}} \le 3$$ 轮以内。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">有界纠偏的三重终止保障</strong></div>
  <p class="article-callout__body">贝叶斯实验设计在信息熵收敛后自动停止探测，排斥半径杜绝原地重复空抓，配合后验预测检验对模型外异常果断升级重规划，从机制上封死了无限重试的退化路径。</p>
</aside>


| 干预动作 | 触发条件与门控约束 | 核心纠偏机制 |
| :--- | :--- | :--- |
| `continue` | $$P_t(\text{nom}) \ge 0.45$$ 且无失败 | 零开销快路径，直接延续原规划 |
| `active_probe` | 真实抓取/滑脱或检测中断，剩步 $$> 140$$ 且空爪 | 腕部相机悬停近距重检与大视差重校准 |
| `offset_probe` | 空抓或滑脱且指向抓取偏移假设 | 99 点局部 RBF GP-UCB 搜索与 5 mm 排斥半径 |
| `kinematic_escape` | 运动学或接触受阻假设占优 | 脱离受阻位姿以解除机械卡滞 |
| `m_open_replan` | 连续失败 $$\ge 3$$ 次或同目标失败 $$\ge 2$$ 次 | M-open PPC 升级，切换接近方向或像素重定位 |

## B-AWR 信念内化

依靠外部控制层，Phase 1 能够在冻结主干权重的前提下压低几何校准误差与诊断遗憾，但未经后训练的策略从未见过后验不确定性，只能等到抓取落空后再被动纠偏。要进一步消解信念与策略之间的失配，Phase 2 在每轮工具返回结果中追加一行结构化的 `[BayesState]` 遥测摘要，将当前深度偏置、失效模态后验等外部状态直接暴露给开源主干的上下文，再通过 KL 锚定贝叶斯优势加权回归（Bayesian Advantage-Weighted Regression, B-AWR）完成策略内化。

训练数据全部采自与评测种子（`{0, 1, 2}`）严格隔离的 Phase 1 轨迹（`{10, 11, 12}`），覆盖干净、噪声与 $$\pm 6.0\text{ cm}$$ 深度漂移三种工况。系统按任务与工况分组，依据任务成败、步数效率与空抓次数计算组内相对优势 $$A(s,a)$$，为成功回合的正样本 $$\mathcal{D}^+$$ 赋予截断指数权重 $$w(s,a)=\mathrm{clip}(\exp(A/\tau)\cdot\rho_{\text{reg}},\,0.6,\,2.5)$$；同时从失败回合中每轮至多抽取两步重复失效样本，构成占比不超过 $$12\%$$ 的负样本集 $$\mathcal{D}^-$$。为了在吸收后验先验的同时守住基础泛化能力、避免语言模型因无界负似然惩罚而崩塌，B-AWR 最小化如下三项联合目标：



{% raw %}$$\mathcal{L}_{\text{B-AWR}}(\theta) = \mathbb{E}_{(s,a)\sim\mathcal{D}^+}\!\left[-w(s,a)\log\pi_\theta(a\mid s)\right] + \beta_{\text{KL}}\, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) + \lambda_{\text{neg}}\,\mathbb{E}_{(s^-,a^-)\sim\mathcal{D}^-}\!\left[\max\left(0,\, \bar{\ell}_\theta - \bar{\ell}_{\text{ref}} + m\right)\right]$${% endraw %}



其中 $$\bar{\ell}_\theta$$ 与 $$\bar{\ell}_{\text{ref}}$$ 分别表示当前策略与参考策略在循环失效动作上的平均 Token 对数概率，$$\lambda_{\text{neg}}=0.15$$，边界裕度 $$m=0.5$$。这两项正则各自承担明确的工程约束：反向 KL 项通过切换 LoRA 适配器（`disable_adapter()`）直接计算精确的参考分布，不额外占用显存，并在理论上为干净场景的性能回撤划出上界；循环铰链惩罚则在 $$\bar{\ell}_\theta \le \bar{\ell}_{\text{ref}} - m$$ 后自动将梯度置零，<span class="hl hl-blue">只抑制无效死循环，不破坏自回归生成稳定性</span>。

在总计 1,992 轮的跨基准配对评测中，Fast-RUA 三种规模主干在 LIBERO-PRO 上的递进表现印证了信念内化与 KL 约束的协同效果（下表为 3 种子均值成功率与训练配置对照）：


| 模型规模 | Phase 2 LoRA 与 KL 配置 | 干净场景（基线 $$\to$$ P2） | $$+6.0\text{ cm}$$ 强漂移（基线 $$\to$$ P1 $$\to$$ P2） | 退化汇总（P2） |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-RUA-4B** | 全线性层，$$r=32$$，2 epoch，$$\beta_{\text{KL}}\in\{0.05,0.06\}$$ | $$58.3\% \to 70.8\%$$ | $$25.0\% \to 66.7\% \to 70.8\%$$（$$p=0.0010$$） | $$69.4\%$$ |
| **Fast-RUA-9B** | 全线性层，$$r=32$$，2 epoch，$$\beta_{\text{KL}}=0.06$$（验证 KL $0.0594$） | $$68.8\% \to 72.9\%$$ | $$54.2\% \to 62.5\% \to 66.7\%$$ | $$59.7\%$$（噪声略跌） |
| **Fast-RUA-27B-RL** | 仅注意力层，$$r=16$$，1 epoch，$$\beta_{\text{KL}}=0.12$$（验证 KL $0.00035$） | $$70.8\% \to 70.8\%$$（0W/0L） | $$45.8\% \to 70.8\% \to 79.2\%$$（$$p=0.0215$$） | $$73.6\%$$（$$p=0.0074$$） |

两组对比尤为直观。其一，借助 133 条 9B Phase 1 后验轨迹的蒸馏，4B 小模型在干净场景追平了参数量达其 $6.75$ 倍的 27B-RL 基线（同为 $$70.8\%$$），在退化汇总场景更以 $$69.4\%$$ 反超 27B-RL 基线（$$58.3\%$$）达 $$+11.1$$ 个百分点，同时<span class="hl hl-green">强漂移下的腕部主动探测频次下降了 8 倍</span>（$$0.96 \to 0.12$$ 次/回合），说明策略已学会直接信任 `[BayesState]` 遥测而非盲目试探。其二，KL 锚定力度决定了高能力模型的稳健性：9B 采用较宽松的 2 轮全层 LoRA，在长程噪声子集 `libero_10` 上出现轻微过拟合（噪声整体较基线回落 $2.1$ 个百分点）；而 27B-RL 收紧至 1 轮注意力层 LoRA 与 $$\beta_{\text{KL}}=0.12$$ 后，验证集反向 KL 压低至 $0.00035$（仅为 9B 的 $1/170$），既守住了干净场景的零回撤，又将强漂移成功率推升至 $$79.2\%$$（$$+33.3$$ 个百分点），交互轮数与耗时同步缩减 $$36.6\%$$（$$16.4 \to 10.4$$ 轮）与 $$36.4\%$$（$$395.5 \to 251.5\text{ s}$$）。

<img src="/images/2612.22791v1/fig_03.webp" alt="Fast-RUA 4B/9B/27B-RL 在 LIBERO-PRO 上的三规模递进对比，含三组随机种子均值成功率与个体分布。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Fast-RUA 4B/9B/27B-RL 在 LIBERO-PRO 上的三规模递进对比，含三组随机种子均值成功率与个体分布。*

## 控制层的落地边界

将后验认知控制层接入机械臂系统时，收益的兑现取决于主干规模、适配阶段与硬件前置条件，<mark class="hl hl-mark">盲目开启全部组件反而会拖累执行效率</mark>。

### 主干规模的探测权衡

主动腕部探测（Active Probing）在信息增益与动作开销之间存在天然权衡。当主干在干净环境下的单次成功率 $$p_{\mathrm{base}}$$ 低于临界阈值 $$p_{\mathrm{crit}}$$ 时，开局移动腕部相机核验目标能够显著压低失误率；但只要模型能力跨过 $$p_{\mathrm{crit}}$$，无条件探测便会挤占紧张的 220–300 步回合预算，反而导致净负收益。

Fast-RUA-9B 的 120 组配对消融印证了这一规律：允许首轮投机探测（每回合 0.60–1.04 次）虽能让 4B 在强漂移下大涨 41.7 个百分点，却使 9B 在干净与噪声场景各跌 8.3 个百分点、强漂移跌 4.2 个百分点。切换为失效门控后，9B 探测频率压低至 0.06–0.21 次，干净成功率立刻回归 68.8%（0 胜 0 负），强漂移也跃升至 62.5%，较无门控版本反超 12.5 个百分点。

### 两阶段方案选型

工程落地时，Phase 1 与 Phase 2 分别对应不同的架构约束与算力投入，可按主干开放程度按需选用：


| 选型维度 | Phase 1（零训练外挂层） | Phase 2（B-AWR 开源后训练） |
| :--- | :--- | :--- |
| 适用前提 | 冻结权重即可，兼容闭源 API 与任意框架 | 需可微调开源主干及隔离种子的 Phase 1 轨迹 |
| 代价与收益 | 仅写薄适配层；PyRUA-Lean 3D 抓取 +20.4 pp（54 组，$$p=0.0347$$） | 轻量 LoRA 训练；4B 追平 27B 干净基线，27B 强漂移达 79.2% |
| 推荐场景 | 跨框架快速接入、黑盒模型防深度漂移与空抓循环 | 端侧小模型蒸馏、高阶主干内化信念并减少探测耗时 |

此外，控制层的有效运行受制于三项明确边界。其一，零步校准要求系统具备标定良好的宽视差双视角（如腕部与第三视角，或双目左右视图），主动探测也须在剩余步数大于 140 步且夹爪为空时才会解锁。其二，控制层位于高层感知与运动原语之上，<span class="hl hl-red">无法替代高频力控与触觉闭环，也解决不了三维点估计之外的物理瓶颈</span>——譬如在 RoboCasa 365 未见厨房中，零步校准在全部 48 次测试里都达到了 0.7–1.3 mm 精度，但橱柜与抽屉任务仍受限于移动底盘导航（`robot.drive()`）的可达范围与铰链力学，仅在可达的台面抓取任务上稳住了 66.7% 的成功率。其三，现有验证尚局限于 MuJoCo 仿真，迁往真机时仍需叠加底层力矩限幅、工作空间电子围栏与急停保护，以兜底五模态假设之外的传感器异常。

<aside class="article-callout article-callout--warn" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">边界警示</span><strong class="article-callout__title">真机部署的三重现实边界</strong></div>
  <p class="article-callout__body">高能力主干务必开启失效门控，避免无条件探测反噬步数预算；同时该控制层仅治理高层三维感知不确定性，迁移至真机时必须叠加底层力控、电子围栏与硬件急停兜底。</p>
</aside>
