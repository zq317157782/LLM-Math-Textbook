# 1️⃣ 完整章节大纲（含代码标记）

| 章节 | 标题 | 目标 | 核心数学公式 | 代码示例 (code‑optional) |
|------|------|------|--------------|------------------------|
| 02 | 引言 & 背景 | 介绍 LLM 的发展历程与本教材定位 | — | ❌ |
| 03 | 概率语言模型 | 理解条件概率、最大似然估计、交叉熵 | $$\mathcal{L}_{\text{MLE}}(\theta)=\sum_{i}\sum_{t}\log P_\theta(w_t^{(i)}\mid w_{<t}^{(i)})$$ | ✅ |
| 04 | 线性代数基础 | 向量、矩阵、张量运算、点积、外积 | $$\mathbf{a}\cdot\mathbf{b}=\sum_i a_i b_i$$ | ✅ |
| 05 | 激活函数与 Softmax | ReLU、Sigmoid、Softmax 归一化 | $$\operatorname{softmax}(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}$$ | ✅ |
| 06 | 注意力机制 (Attention) | Scaled‑Dot‑Product Attention 推导 | $$\text{Attention}(Q,K,V)=\operatorname{softmax}\Big(\frac{QK^{\top}}{\sqrt{d_k}}\Big) V$$ | ✅ |
| 07 | 多头注意力 (Multi‑Head) | 解释为何要并行多组注意力 | $$\text{MHAtt}=\big[\text{head}_1;\dots;\text{head}_h\big]W^{O}$$ | ✅ |
| 08 | 位置编码 (Positional Encoding) | 正弦‑余弦编码公式 | $$PE_{(pos,2i)}=\sin\Big(\frac{pos}{10000^{2i/d_{model}}}\Big)$$ | ✅ |
| 09 | 完整 Transformer Decoder 层 | 将前几章组合成完整的前向传播方程 | 见章节 09 的完整公式 (1)–(5) | ✅ |
| 10 | 训练概念 & 优化器 | 梯度下降、Adam 更新式 | $$\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$ | ✅ |
| 11 | 小结与练习 | 复习、选择题、思考题 | — | ❌ |

> **注**：标记为 **✅** 的章节将在 `extras/` 中提供对应的 **伪代码**（Python‑style），读者可自行运行以验证公式。
