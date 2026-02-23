# 11️⃣ 小结与练习题

## 本教材核心回顾
| 章节 | 核心公式 | 关键概念 |
|------|----------|----------|
| 3️⃣ 概率语言模型 | $\mathcal{L}_{\text{MLE}}$, $\mathcal{L}_{\text{CE}}$ | 条件概率、最大似然、交叉熵
| 4️⃣ 线性代数 | $\mathbf{a}\cdot\mathbf{b}$, $\mathbf{M}\mathbf{x}$ | 向量、矩阵乘、张量
| 5️⃣ 激活 & Softmax | $\operatorname{softmax}$, ReLU, Sigmoid | 非线性、概率归一化
| 6️⃣ 注意力 | $\text{Attention}(Q,K,V)$ | Scaled‑Dot‑Product、相似度度量
| 7️⃣ 多头注意力 | $\text{MHAtt}=\big[\text{head}_1;…;\text{head}_h\big]W^{O}$ | 并行子空间、拼接
| 8️⃣ 位置编码 | $PE_{(pos,2i)}$, $PE_{(pos,2i+1)}$ | 正弦‑余弦频率、相对位置信息
| 9️⃣ Transformer 层 | 前向公式 (1)–(5) | 残差、LayerNorm、FFN、输出投射
| 10️⃣ 训练概念 | Adam 更新式、学习率调度 | 动量、二阶矩、Warm‑up、Cosine decay

## 选择题（每题 1 分）
1. 在 **Softmax** 实现中，为什么要先 `logits - max(logits)`？
   - A. 防止负数出现
   - B. 防止指数上溢导致 `inf`
   - C. 加速收敛
   - D. 没有任何影响
2. **Scaled‑Dot‑Product Attention** 中的除以 $\sqrt{d_{k}}$ 的作用是？
   - A. 放大相似度
   - B. 缩小梯度
   - C. 防止 Softmax 饱和
   - D. 让注意力矩阵对称
3. 在 **多头注意力** 中，若 $d_{model}=12$ 且 $h=3$，每头的维度 $d_{head}$ 为多少？
   - A. 3
   - B. 4
   - C. 6
   - D. 12
4. **LayerNorm** 与 **BatchNorm** 的区别不包括以下哪项？
   - A. 归一化维度不同
   - B. 需要 mini‑batch 统计
   - C. 局部可微分性相同
   - D. 在推理阶段表现相同
5. Adam 中 $\epsilon$ 的主要作用是？
   - A. 防止除 0
   - B. 加速学习率衰减
   - C. 调整动量
   - D. 增强正则化

## 填空题（每题 2 分）
1. 交叉熵损失的数学表达式为 $\displaystyle \mathcal{L}_{\text{CE}} = \_\_\_$（用 LaTeX 填完整）。
2. 正弦‑余弦位置编码的奇数维公式为 $\displaystyle PE_{(pos,2i+1)} = \_\_\_$。
3. Adam 更新式中的动量修正系数为 $\displaystyle \frac{1}{1-\beta_{1}^{t}}$，二阶矩修正系数为 $\displaystyle \_\_\_$。

## 思考题（每题 5 分）
1. 解释为什么 **残差连接**（Residual）在 Transformer 中至关重要。请从梯度流与信息保留两方面论述。
2. 假设你只使用 **单头注意力**（$h=1$），与多头注意力相比，模型在表达能力上会有什么具体限制？请举例说明。
3. 在大规模语言模型的预训练阶段，**学习率 Warm‑up** 能缓解哪些数值问题？如果不使用 Warm‑up，可能出现的最坏情况是什么？

> **答题提示**：练习题旨在帮助你巩固章节的核心公式与概念。完成后可自行对照章节内容检查答案。
