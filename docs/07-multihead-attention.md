# 7️⃣ 多头注意力 (Multi‑Head Attention)

## 目标
- 理解 **多头注意力** 如何将单一注意力机制并行化，以捕获不同子空间的关联信息。
- 推导其数学结构，并给出对应的 **伪代码**（NumPy）示例。

## 公式定义
给定 **头数** $h$（常见 8、12、16），对每一头 $i\in\{1,\dots,h\}$，我们分别对查询、键、值做线性投影：

$$
\mathbf{Q}_{i}=\mathbf{X}\mathbf{W}_{i}^{Q},\quad
\mathbf{K}_{i}=\mathbf{X}\mathbf{W}_{i}^{K},\quad
\mathbf{V}_{i}=\mathbf{X}\mathbf{W}_{i}^{V}
$$
其中 $\mathbf{X}\in\mathbb{R}^{n\times d_{model}}$ 为输入序列的 **表示矩阵**，$\mathbf{W}_{i}^{Q},\mathbf{W}_{i}^{K},\mathbf{W}_{i}^{V}\in\mathbb{R}^{d_{model}\times d_{k}}$ 为可学习的投影矩阵。

每一头内部执行 **Scaled‑Dot‑Product Attention**（第 6 章公式）得到上下文向量 $\mathbf{O}_{i}$：

$$
\mathbf{O}_{i}=\text{Attention}(\mathbf{Q}_{i},\mathbf{K}_{i},\mathbf{V}_{i})\in\mathbb{R}^{n\times d_{v}}
$$

随后把所有头的输出 **拼接**（concatenate）并再做一次线性变换得到最终的多头注意力输出：

$$
\text{MHAtt}(\mathbf{X}) = \big[\mathbf{O}_{1};\dots;\mathbf{O}_{h}\big] \;\mathbf{W}^{O}
$$
其中 $\mathbf{W}^{O}\in\mathbb{R}^{hd_{v}\times d_{model}}$。

> **维度关系**：通常取 $d_{k}=d_{v}=d_{model}/h$，保证拼接后维度仍为 $d_{model}$。

## 代码示例 (code‑optional)
下面的 **NumPy** 代码演示如何实现多头注意力的核心步骤（不包括残差、LayerNorm 等后处理）。
```python (code‑optional)
import numpy as np

def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def scaled_dot_product_attention(Q, K, V):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)   # (batch, n, n)
    attn = softmax(scores)
    return attn @ V

def multi_head_attention(X, W_q, W_k, W_v, W_o, h):
    # X: (batch, n, d_model)
    batch, n, d_model = X.shape
    d_head = d_model // h
    # Linear projections for all heads at once
    Q = X @ W_q   # (batch, n, h*d_head)
    K = X @ W_k
    V = X @ W_v
    # reshape to (batch, h, n, d_head)
    Q = Q.reshape(batch, n, h, d_head).transpose(0, 2, 1, 3)
    K = K.reshape(batch, n, h, d_head).transpose(0, 2, 1, 3)
    V = V.reshape(batch, n, h, d_head).transpose(0, 2, 1, 3)
    # Apply attention per head
    O = scaled_dot_product_attention(Q, K, V)   # (batch, h, n, d_head)
    # Concatenate heads
    O = O.transpose(0, 2, 1, 3).reshape(batch, n, h*d_head)
    # Final linear projection
    return O @ W_o
```
> 代码中 `W_q, W_k, W_v, W_o` 均为随机初始化矩阵，维度满足上述公式的约束。

## 小练习
1. 设 $d_{model}=8$, $h=2$，手算每头的 $d_{head}$ 应为多少？验证代码中 `d_head = d_model // h` 的结果。
2. 思考：如果所有头共享同一组 $\mathbf{W}^{Q},\mathbf{W}^{K},\mathbf{W}^{V}$（即 **单头注意力**），会失去什么表达能力？
