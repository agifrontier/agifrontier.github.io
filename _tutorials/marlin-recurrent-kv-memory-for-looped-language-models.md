---
layout: default
title: "Marlin：以流形对齐 KV 记忆解锁循环模型无 CoT 推理"
seo_title: "Marlin：以流形对齐 KV 记忆解锁循环模型无 CoT 推理"
description: "Marlin 提出一种零新增参数的循环 KV 记忆机制，借由可微流形投影与虚拟前缀槽位，在原生循环预算内打通了隐式多跳推理。循环语言模型（Looped Language Models）让隐状态反复穿过同一组共享 Transformer 模块，在不输出显式思维链（CoT）的前提下以计算深度换取推理能力。"
arxiv_id: "2612.39723"
paper_published: "2026-12-23"
published_at: "2026-12-25T13:15:09.332875+08:00"
topics:
  - "知识系统"
  - "推理"
tags:
  - "知识系统"
  - "推理"
  - "AI论文解读"
related_tutorials:
  - "memory-enabled-ai-agents-achieve-continual-improvement-in-biomedical-science"
  - "rrm-experience-driven-reflective-retrieval-memory-for-long-horizon-multimodal-re"
  - "attrimem-attribution-guided-process-feedback-for-agent-memory-learning"
  - "knowledge-centric-self-improvement"
---

<p class="paper-original-title" lang="en">Marlin: Recurrent KV Memory for Looped Language Models</p>

预训练循环语言模型通过复用共享 Transformer 块扩展测试时计算，却在无思维链（CoT）的零泄漏两跳推理上准确率归零。Marlin 提出一种零新增参数的循环 KV 记忆机制，借由可微流形投影与虚拟前缀槽位，在原生循环预算内打通了隐式多跳推理。

> ArXiv 原文：https://arxiv.org/abs/2612.39723v1

## 隐式推理的失灵

循环语言模型（Looped Language Models）让隐状态反复穿过同一组共享 Transformer 模块，在不输出显式思维链（CoT）的前提下以计算深度换取推理能力。Ouro、Huginn 与 Dory 等开源循环模型在常规基准上均表现出较高的参数效率，但只要面对隐式多跳组合，这种深度复用便会失灵。在 Balesni 零泄漏合成两跳基准（$$n=243$$，测试集与训练集实体完全隔离）上，即便这些原生模型已经以 100.0% 的准确率记住全部原子事实——譬如知道 $$e_1 \to e_2$$（爱丽丝的配偶是鲍勃）与 $$e_2 \to e_3$$（鲍勃住在巴黎），在不允许写出桥接实体 $$e_2$$ 时，<span class="hl hl-red">所有原生基线的严格两跳准确率仍全线跌至 0.0%</span>。然而，线性探针（Linear Probe）在中间循环层中依然能够解码出 $$e_2$$，说明模型已经算出了第一步结论，却无法在后续循环中顺着 $$e_2$$ 触发第二步检索。

这种“算得出却用不上”的僵局源于两个相互耦合的瓶颈。其一是流形失配：隐状态 $$h_T^{(r)}$$ 离开中间循环时滞留在输出解嵌入头 $$W_{\mathrm{out}}$$ 的输出子空间内，脱离了输入嵌入流形（Input Embedding Manifold）$$E_{\mathrm{in}}$$，而预训练模型早层前馈网络恰恰依赖 $$E_{\mathrm{in}}$$ 上的表征去检索 $$e_2 \to e_3$$。其二是原地更新引发的键值缓存（KV Cache）争用：标准循环始终在提示词的 $$1,\dots,T$$ 位置上原地更新，既缺乏独立空间容纳跨多个词元的桥接实体，也让前缀 KV 缓存持续被初始提示实体 $$e_1$$ 占据，下游注意力难以将中间证据与原始提示隔离开来。

在匹配中间层监督信号的短程微调消融实验中，单独修补其中任何一处都无法奏效：


| 方案变体 | 重映射至 $$E_{\mathrm{in}}$$ 流形 | 独立 KV 记忆槽位 | 零泄漏两跳严格准确率（Ouro） |
| :--- | :---: | :---: | :---: |
| 原生循环基线（Native） | 否 | 否 | 0.0% |
| Raw-Hidden 槽位（仿 Coconut） | 否 | 是 | 0.0% |
| DiscoLoop 原地投影微调 | 是 | 否 | 1.7%–3.7% |

即便在前缀或后缀开辟了独立的虚拟 KV 槽位，只要写入的是未经重映射的原始隐状态（Raw-Hidden），尽管第一阶段的桥接实体召回率很高，最终两跳准确率依然是 0.0%；反过来，若像原生面向从头预训练设计的 DiscoLoop 那样，在微调中通过门控残差将隐状态原地投射回 $$E_{\mathrm{in}}$$，却不分配独立槽位隔离 $$e_1$$ 与 $$e_2$$，在 Ouro 上的严格准确率也仅停留在 1.7%–3.7%（Ouro-1.4B 为 1.7%）。可见<mark class="hl hl-mark">流形对齐与独立 KV 记忆缺一不可</mark>，只有同时打通这两处瓶颈，预训练循环模型才能在无 CoT 条件下完成隐式多跳推理。

## 双阶段循环记忆

既然单一修补无法奏效，解法就必须同时对准流形错位与 KV 槽位竞争两个症结。Marlin 在不引入任何额外可学习参数的前提下，将原本连续执行的循环预算拆分为两个阶段：第一阶段（Phase 1）把中间隐状态映射回输入嵌入流形 $$E_{\mathrm{in}}$$，第二阶段（Phase 2）将其写入独立的虚拟前缀 KV 槽位，让后续提示词直接触发第二跳检索。

<img src="/images/2612.39723v1/fig_01.webp" alt="原生循环、原地 DiscoLoop 与 Marlin 机制对比：Marlin 通过流形对齐与独立虚拟前缀 KV 槽位，化解前两者的失配与竞争瓶颈。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*原生循环、原地 DiscoLoop 与 Marlin 机制对比：Marlin 通过流形对齐与独立虚拟前缀 KV 槽位，化解前两者的失配与竞争瓶颈。*

### 可微重流形化

离开循环层的隐状态 $$h \in \mathbb{R}^d$$ 滞留在输出解嵌入模块 $$W_{\mathrm{out}}$$ 的子空间中，难以被早层前馈网络当作输入词元识别。为弥合这一几何断层，Phase 1 通过稀疏软解码（Sparse Soft Decoding）与均方根范数匹配（RMS Norm Matching），构造了一个端到端可微的零参数映射 $$\Phi_k$$。

具体做法是先用模型自带的 $$W_{\mathrm{out}}$$ 计算词表对数几率 $$\ell = W_{\mathrm{out}}(h)$$——这一操作同时兼容 Ouro、Dory 的非绑定输出头与 Huginn 的绑定输出头——再截取概率最高的 $$k=128$$ 个候选词元索引集合 $$\mathcal{I}_k$$，在温度 $$\tau=1.0$$ 下做归一化加权，形成输入嵌入的凸组合 $$\bar{z}$$。不过，凸组合会向嵌入球壳内部收缩，导致向量模长偏小；因此还需将 $$\bar{z}$$ 的均方根范数拉回词表平均尺度 $$\rho_{\mathrm{in}}$$：



{% raw %}$$
\bar{z} = \sum_{v \in \mathcal{I}_k} \mathrm{softmax}\!\left(\frac{\ell_{\mathcal{I}_k}}{\tau}\right)_v (E_{\mathrm{in}})_v, \qquad \Phi_k(h) = \bar{z} \cdot \frac{\rho_{\mathrm{in}}}{\mathrm{RMS}(\bar{z})}
$${% endraw %}



其中 $$\mathrm{RMS}(v)=\sqrt{\frac{1}{d}\|v\|_2^2}$$，$$\rho_{\mathrm{in}} = \mathrm{sg}\!\left(\frac{1}{V}\sum_{v=1}^{V}\mathrm{RMS}((E_{\mathrm{in}})_v)\right)$$ 为截断梯度的输入嵌入矩阵行均方根均值。对采用归一化超球面结构的模型（如 Dory），范数匹配还会把 $$\bar{z}$$ 重新投影回单位超球面。梯度经由 $$\ell_{\mathcal{I}_k}$$ 完整回传，<span class="hl hl-blue">模型无需离散采样即可在连续空间内完成流形对齐</span>。

<aside class="article-callout article-callout--info" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">核心要点</span><strong class="article-callout__title">零参数对齐的几何本质</strong></div>
  <p class="article-callout__body">稀疏软解码与范数匹配不新增任何权重，而是借模型自带的输出头将隐状态投影回输入嵌入球壳，在保持端到端可微的同时，让早层前馈网络得以无缝识别中间结论。</p>
</aside>

### 虚拟前缀槽位

真实世界的桥接实体往往跨越多个字节对编码（BPE）词元，单个向量难以完整承载。Marlin 因此在 Phase 1 分配 $$M$$ 个记忆槽位：模型先在提示词 $$X = E_{\mathrm{in}}(x_{1:T})$$ 上运行 $$K_1$$ 轮循环，从末尾位置隐状态提取首个软嵌入 $$z_1 = \Phi_k(h_T^{(K_1)})$$；随后将 $$z_{m-1}$$ 逐个追加到序列末尾，借助可微循环 KV 缓存增量推进 $$K_1$$ 轮，依次生成 $$z_2, \dots, z_M$$。

进入 Phase 2 后，系统将这组软嵌入直接拼接在序列起始词元（BOS，即 $$x_1$$）之后，构造带虚拟前缀的新输入序列：



{% raw %}$$
\tilde{X}^{(2)} = \left[E_{\mathrm{in}}(x_1),\; z_{1:M},\; E_{\mathrm{in}}(x_{2:T})\right]
$${% endraw %}



模型随即在 $$\tilde{X}^{(2)}$$ 上执行 $$K_2$$ 轮循环（如在 Ouro 上取 $$K_1=K_2=2$$，总循环数与原生四轮持平）。譬如查询“Alice 的配偶住在哪里”时，Phase 1 将桥接实体“Bob”投影为 $$z_{1:M}$$ 并置于 BOS 之后；Phase 2 中，所有后续提示词元 $$x_{2:T}$$ 在每一层都能因果关注到 $$z_{1:M}$$，从而激活早层检索链路 $$e_2 \to e_3$$，在末尾位置直接输出“Paris”，全程不生成显式思维链。

但<span class="hl hl-red">双阶段结构在训练初期会遭遇冷启动对称性</span>（Cold-Start Symmetry）：初始化时 $$z_{1:M}$$ 不含桥接信号，Phase 2 仍能完整读取原始提示词 $$x_{2:T}$$，仅靠最终答案损失几乎无法把有效梯度回传给 Phase 1。打破这一僵局有两种机制。默认方案是在组合样本上加入中间辅助交叉熵损失 $$\mathcal{L} = \mathcal{L}_{\mathrm{LM}} + \lambda_{\mathrm{aux}}\mathcal{L}_{\mathrm{aux}}$$（$$\lambda_{\mathrm{aux}}=0.5$$），以经 EOS 填充的桥接实体 $$e_2$$ 的 BPE 词元序列监督 Phase 1 各槽位输出。若要彻底摆脱桥接标注，还可在零辅助损失（$$\lambda_{\mathrm{aux}}=0$$）下启用内部提示键随机丢弃（Interior Prompt-Key Dropout）：训练时对每个样本的内部提示词 $$x_{2:T-1}$$ 以 $$p_{\mathrm{drop}}=0.5$$ 采样二值掩码，在 Phase 2 所有层与注意力头中对其键向量施加 $$-10^4$$ 的注意力偏置。这种与实体位置无关的丢弃机制迫使模型在提示线索残缺时转而依赖 Phase 1 写入的记忆槽位——即便在单槽（$$M=1$$）且无任何桥接监督的条件下，Ouro-1.4B 也能仅靠最终答案损失达到 85.2% 的严格两跳准确率，而施加相同掩码的原生基线与 DiscoLoop 仍停留在 0.0%。

## 固定槽位覆写

两跳推理只需写入一组虚拟前缀槽位，但当链条继续加深时，若每一跳都向序列追加新槽位，上下文长度就会随跳数 $$H$$ 线性膨胀，更深层的推理步骤还会遭遇训练阶段未见过的位置索引（Positional Index）。面向仅依赖当前状态即可推导下一步的一阶马尔可夫链（First-Order Markovian Chain，$$e_0 \to e_1 \to \dots \to e_H$$），固定槽位覆写（Fixed-Slot Overwrite）不再持续追加槽位，只在 `BOS` 后的位置 2 维护单个固定寄存器 $$z^{(s)} \in \mathbb{R}^d$$ 并逐跳覆写。

具体而言，第 1 跳省略寄存器直接读取提示词，从第 2 跳起将上一跳重流形化的中间状态填入位置 2，构建恒定长度的输入序列：



{% raw %}$$
X^{(1)} = E_{\mathrm{in}}(x_{1:T}), \qquad X^{(s)} = \big[E_{\mathrm{in}}(x_1),\; z^{(s-1)},\; E_{\mathrm{in}}(x_{2:T})\big] \quad (s = 2, \dots, H)
$${% endraw %}



其中 $$z^{(s)} = \Phi_k\!\big(\mathrm{Loop}_{K_1}(X^{(s)})_{L_s}\big)$$ 表示末位隐状态（$$L_1=T$$，$$s \ge 2$$ 时 $$L_s=T+1$$）经 $$K_1$$ 次核心循环后投影回输入流形 $$E_{\mathrm{in}}$$ 的结果；最后一跳经 $$K_2$$ 次循环后由输出头 $$W_{\mathrm{out}}$$ 直接解码终点 $$e_H$$。当取 $$K_1=K_2=2$$ 时，总循环次数 $$R = K_1(H-1)+K_2 = 2H$$，计算量随深度线性增长，但从第 2 跳起序列长度恒定为 $$T+1$$，KV 缓存占用被锁定在 $$O(1)$$ 常数级，与推理深度 $$H$$ 无关。

在 Ouro-1.4B 上，模型仅用图 A 的短链（$$H \le 3$$）及图 A、图 B 的单跳原子边训练（跨跳梯度端到端反向传播且不截断），随后在实体不相交的图 B 上进行零样本深度外推（提示词省略跳数，由外部指定 $$H$$）：


| 方案（Ouro-1.4B） | 训练链深 | 序列长度 / KV 显存 | 图 B 零样本外推准确率 |
| :--- | :--- | :--- | :--- |
| Native Ouro / DiscoLoop | $$H \le 3$$ | $$T$$ / $$O(1)$$ | 任意多跳深度均为 0.0% |
| 递增槽位（两跳对照组） | $$H = 2$$ | $$T + s - 1$$ / $$O(H)$$ | 3 跳 19.3%，4 跳 1.3%（$$n=150$$） |
| 递增槽位 Marlin | $$H \le 3$$ | $$T + s - 1$$ / $$O(H)$$ | 2–3 跳近乎满分，4 跳 87.3%（$$n=150$$） |
| 固定槽位覆写 Marlin | $$H \le 3$$ | $$T + 1$$ / $$O(1)$$ | 100 跳内全程 100.0%（$$R=200$$，$$n=100$$） |

仅用两跳训练的对照组在深链上迅速失效，说明训练期至少需要三跳样本提供归纳示范，模型才能在测试期持续迭代。在图 B 的 10 个不相交 105-环（共 100 个起点）上，固定槽位覆写实现了 $$33\times$$ 的零样本深度外推，<span class="hl hl-green">在 100 跳内全程保持 100.0% 精确准确率</span>。其稳定性依托两项机制：每跳经 $$\Phi_k$$ 重投影回 $$E_{\mathrm{in}}$$，<span class="hl hl-blue">在无噪单跳召回下阻断了连续隐状态的累积漂移</span>（若单跳召回率 $$p < 1$$，准确率仍会按 $$p^H$$ 衰减）；恒定的 $$T+1$$ 位置布局与固定两循环阶段，使 Ouro 始终工作在预训练循环索引 $$r \in \{0, 1\}$$ 内，避免了原生循环超过两跳后按 $$r \bmod 4$$ 折返的分布偏移。由于覆写会破坏性丢弃前序状态，该方案适用于充分状态可容纳于单个寄存器的单 token 节点马尔可夫链，非马尔可夫分支或树状聚合仍需保留递增式 KV 槽位库。

<img src="/images/2612.39723v1/fig_03.webp" alt="Ouro-1.4B 仅在 H≤3 短链训练后的图 B 零样本外推曲线：固定槽位覆写在长达 100 跳的实体不相交链上全程维持 100.0% 准确率。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*Ouro-1.4B 仅在 H≤3 短链训练后的图 B 零样本外推曲线：固定槽位覆写在长达 100 跳的实体不相交链上全程维持 100.0% 准确率。*

## 跨架构实证表现

一套零参数的记忆机制是否真正通用，需要放在结构差异足够大的预训练底座上检验。在涵盖字节跳动 Ouro-1.4B/2.6B、马里兰大学 Huginn-3.5B（含秩 64 LoRA 与全参微调）以及英伟达 Dory1.0-4B 共三家机构、四款开源循环模型的评测中，Marlin 在不输出显式思维链的前提下，兼顾了跨架构的组合精度与显著的解码加速。

### 零泄漏因果验证

在零实体重叠的合成两跳基准 Balesni（243 条未见测试链）上，所有原生循环基线尽管记住了 100.0% 的原子事实，严格准确率与净因果交换增益却均为 0.0%。经过简短微调后，Marlin <span class="hl hl-green">将四款模型的未见两跳严格准确率推升至 95.5%–99.6%</span>，且全部五组运行的桥接实体泄漏率均低于 0.5%。这一效果同时覆盖了非绑定输出头（Ouro、Dory）与绑定输出头（Huginn 的 LoRA 及全参微调）：Ouro-1.4B 在三组随机种子下平均取得 $$99.0\% \pm 0.9\%$$ 的严格准确率；Dory1.0-4B 通过将原生 4 轮循环（96 个 Transformer 块）拆分为两个单轮阶段（$$K_1=K_2=1$$，共 72 个块），在减少 25% 上层遍历计算的同时仍达到 98.4% 的严格准确率。更重要的是，在 100 对未见测试样本的因果桥接交换实验中，无论是否掩码提示实体 $$e_1$$，将样本 $$A$$ 的第一阶段记忆替换为 $$B$$ 的状态后，模型输出翻转至 $$e_3^{(B)}$$ 的比例高达 96%–100%，且对照组零误翻，排除了静态前缀坍缩（static-prefix collapse）的可能。

<img src="/images/2612.39723v1/fig_02.webp" alt="字节、马里兰大学与英伟达循环模型跨架构评测：在 243 条未见两跳链上，Marlin 严格零泄漏准确率全面超越原生与 DiscoLoop 基线。" style="width:min(1000px, calc(100vw - 2rem)); max-width:none; height:auto; margin:1.5rem auto; position:relative; left:50%; transform:translateX(-50%); display:block;">

*字节、马里兰大学与英伟达循环模型跨架构评测：在 243 条未见两跳链上，Marlin 严格零泄漏准确率全面超越原生与 DiscoLoop 基线。*

转向开放域维基百科基准 TwoHopFact（26 类未见关系组合）时，在过滤已知一跳事实并以标准四轮模式回放 WikiText-2 的统一协议下，Ouro-1.4B 装备 Marlin 后将条件可组合性（conditioned composability）$$C(R)$$ 提升至 83.0%，显著高于基础 Ouro-1.4B（$$p=0.045$$）与零样本 Qwen3-4B（$$p=0.030$$）。受限于微调后双已知样本量偏小，其 $$C(R)$$ 置信区间与微调原生基线存在重叠（$$p=0.445$$），但 $$e_1$$ 掩码下的真实实体因果交换拉开了显著差距（$$p=2.7 \times 10^{-4}$$）：Marlin 录得 +64.3 个百分点的净翻转增益且对照组零误翻，原生基线净增益则为 0。通用语言建模能力同样未受损伤，在标准四轮推理下，WikiText-2 困惑度（perplexity）降至 17.00，ARC-Easy 升至 80.0%，ARC-Challenge 较基础模型提高 6 个百分点。

### H100 延迟基准

显式 CoT 需要逐 token 执行四轮自回归解码，而 Marlin 在第二阶段仅以两轮循环直接输出 3 个答案 token，省去了固定 24-token 思维链的冗长步数。在 NVIDIA H100 PCIe 显卡上，基于 CUDA 同步、BF16 精度、KV 缓存与 eager PyTorch SDPA，针对 15–22 token 的短提示（批大小 1 与 16）实测各配置相对 24-token 显式 CoT 的加速比如下（Dory1.0-4B 另行在 H200 上通过 HuggingFace `generate` 测得）：


| 模型架构 | 测试平台与配置 | Marlin 槽位 | 相对 24-token CoT 加速比 | 精度与延迟特征 |
| :--- | :--- | :---: | :---: | :--- |
| Ouro-1.4B / 2.6B | H100 PCIe（eager SDPA） | 4 槽 | 6.3–7.0× | 与显式 CoT 精度持平 |
| Ouro-1.4B / 2.6B | H100 PCIe（eager SDPA） | 单槽（$$M=1$$） | 11.3–12.3× | 解码循环减半，快于原生无 CoT |
| Dory1.0-4B | H200（HF `generate`） | 4 槽 | >3× | 保持高组合准确率 |
| Dory1.0-4B | H200（HF `generate`） | 单槽（$$M=1$$） | >5× | 受非循环输入/输出块开销制约 |

Dory1.0-4B 的加速倍率低于 Ouro，是因为其每步解码都必须额外执行非循环的 8 层输入块与 8 层输出块，摊薄了循环步数缩减的收益。同时，这组延迟红利建立在短提示前提下：前缀槽位插入后改变了提示词的位置索引，第二阶段需要重算 $$x_{2:T}$$ 的提示 KV 缓存；<span class="hl hl-red">一旦进入预填充耗时主导的长上下文场景，前缀模式的端到端加速比便会随之收窄</span>。

## 能力边界

将隐状态重流形化并写入虚拟 KV 槽位，虽然打通了循环模型的无 CoT 推理路径，但在实际部署与复杂任务迁移中，这套机制仍面临清晰的工程权衡与失效边界。

架构选型上首先存在三组取舍。槽位数 $$M$$ 决定了多 Token 桥接实体的表达上限：在 Ouro-1.4B 上，单槽虽能答对 95.3% 的单 Token 桥接，面对多 Token 人名却骤降至 10.0%，扩至 4 槽后才升至 96.7%（Ouro-2.6B 达 100.0%）；但槽位越多，Phase 1 的串行开销越大。槽位位置则牵动长上下文效率：虚拟前缀（短提示准确率 98.8%）会使提示词 $$x_{2:T}$$ 位置后移并重新关注槽位，迫使 Phase 2 重算提示 KV 且无法复用共享前缀缓存；改用后缀放置（Marlin-Suffix）后，$$x_{1:T}$$ 因果结构不变，<span class="hl hl-green">Phase 2 可完整复用 Phase 1 提示 KV 使预填充减半</span>，代价是短提示准确率微降至 96.3%（$$p=0.141$$，差异不显著）。此外，固定槽位覆写会破坏性丢弃前态并依赖外部给定步数 $$H$$，一旦任务涉及非马尔可夫分支、树状聚合或多变量追踪，单寄存器便力有不逮，仍需退回增长型 KV 记忆库。

<aside class="article-callout article-callout--tip" role="note">
  <div class="article-callout__header"><span class="article-callout__badge">工程建议</span><strong class="article-callout__title">部署选型与缓存权衡</strong></div>
  <p class="article-callout__body">短提示多跳场景优先采用多槽虚拟前缀以换取最高精度；若业务受长上下文预填充耗时制约，则应切换为后缀槽位以复用提示缓存，非马尔可夫推理仍需保留递增式记忆库。</p>
</aside>


| 维度 / 场景 | 代表配置与对比 | 表现与失效根因 |
| :--- | :--- | :--- |
| 槽位数权衡 | $$M=1$$ vs $$M=4$$（多 Token 桥接） | 单槽 10.0%，4 槽 96.7%–100.0%；受限于实体长度与 Phase-1 延迟 |
| 槽位位置 | Prefix（98.8%）vs Suffix（96.3%） | 前缀无法共享前缀缓存；后缀可复用 Phase-1 提示 KV，预填充减半 |
| 固定窗口推理 | GSM8K（16 槽）与 CRUXEval（12 槽） | 21.0% vs 20.2%、33.0%–39.5% vs 37.0%–44.0%；中间值截断且长软步退化 |
| 低资源与开放域 | 希腊语（60 样本）与开放域基准 | 希腊语 Phase 1 解码 82.5% 但 Phase 2 过拟合归零；未掩码交换仅翻转 7.1% |

在需要变长推演的任务中，固定窗口的容量天花板暴露无遗。完整 GSM8K 上，Ouro-1.4B 的 16 槽单阶段 Marlin 准确率为 21.0%，与微调 Native No-CoT 的 20.2% 持平（$$p=0.665$$），且 32 批量解码反而慢 2.56 倍；CRUXEval 的 12 槽两阶段版本在 1.4B 与 2.6B 上分别得 33.0% 与 39.5%，同样未超过对应 Native No-CoT（37.0% 与 44.0%，$$p>0.41$$）。隐式轨迹显示，多步算式或 Python 列表与字符串常在槽位上限处被腰斩（如 `80*2=160` 截断为 `80*2=1`），连续十余步软嵌入展开也会诱发自回归退化。<mark class="hl hl-mark">这类任务亟需带自适应停机的动态槽位预算</mark>。

数据多样性与泛化语境则划定了另一重边界。在仅含 60 条训练链的希腊语测试中，10 槽 Phase 1 原样解码出 82.5% 的未见多 Token 桥接名，但因缺乏提示词丢弃正则，Phase 2 过拟合训练对，导致未见两跳准确率为 0.0%。在开放域 Wikipedia 上，不掩码 $$e_1$$ 时交换槽位仅使 7.1% 的输出翻转，远低于合成链的 96%–100%，表明常规推理中 Phase 2 仍高度倚重原始提示线索；而 1.4B 规模下 Socrates 的双跳事实覆盖过于稀疏，也限制了开放域深度验证。如何将零辅助损失训练从单槽拓展至多槽，并进一步适配冻结权重与非循环稠密模型，仍是留待探索的方向。
