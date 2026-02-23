# 9️⃣ 完整 Transformer Decoder 层

## 目标
- 将前面章节的 **线性代数、激活函数、注意力、位置编码** 组合成 **完整的前向传播方程**。
- 通过 **数学公式** 展示每一步的维度变化与残差/层归一化的作用。

## 结构概览（单层 Decoder）
```
Input embeddings + Positional Encoding
        │
        ▼
  Multi‑Head Self‑Attention
        │  (Residual + LayerNorm)
        ▼
   Feed‑Forward Network (FFN)
        │  (Residual + LayerNorm)
        ▼
   Linear projection → Softmax → Probability
```

### 详细数学步骤
记输入序列长度为 $n$，模型隐藏维度 $d_{model}$，头数 $h$，每头维度 $d_{head}=d_{model}/h$。

1. **Embedding + Positional Encoding**
   $$
   \mathbf{Z}^{(0)} = \mathbf{E} + \mathbf{PE}\quad \in\mathbb{R}^{n\times d_{model}}
   $$
2. **Multi‑Head Self‑Attention**（第 7 章公式）
   $$
   \mathbf{A} = \text{MHAtt}(\mathbf{Z}^{(0)}) \quad \in\mathbb{R}^{n\times d_{model}}
   $$
   **残差 + LayerNorm**
   $$
   \mathbf{Z}^{(1)} = \text{LayerNorm}\big(\mathbf{Z}^{(0)} + \mathbf{A}\big)
   $$
3. **Feed‑Forward Network**（两层全连接）
   $$
   \mathbf{F} = \sigma\big(\mathbf{Z}^{(1)}\mathbf{W}_{1}+\mathbf{b}_{1}\big)\mathbf{W}_{2}+\mathbf{b}_{2}
   $$
   同样加入 **残差 + LayerNorm**
   $$
   \mathbf{Z}^{(2)} = \text{LayerNorm}\big(\mathbf{Z}^{(1)} + \mathbf{F}\big)
   $$
4. **投射到词表并 Softmax**（第 5 章）
   $$
   \mathbf{s}_{t} = \mathbf{Z}^{(2)}_{t}\mathbf{W}_{\text{out}} + \mathbf{b}_{\text{out}}
   $$
   $$
   p_{t}=\operatorname{softmax}(\mathbf{s}_{t})
   $$
   其中 $\mathbf{W}_{\text{out}}\in\mathbb{R}^{d_{model}\times V}$ 将隐藏向量映射到词表维度 $V$。

## 代码示例 (code‑optional)
以下 **伪代码** 用 NumPy 按步骤实现单层 Decoder（省略残差与 LayerNorm 细节，仅保留核心运算）：
```python (code‑optional)
import numpy as np

def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def layer_norm(x, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)

def multi_head_attention(X, W_q, W_k, W_v, W_o, h):
    # X: (n, d_model)
    n, d_model = X.shape
    d_head = d_model // h
    # Linear projections
    Q = X @ W_q   # (n, h*d_head)
    K = X @ W_k
    V = X @ W_v
    # Reshape for heads
    Q = Q.reshape(n, h, d_head).transpose(1,0,2)  # (h, n, d_head)
    K = K.reshape(n, h, d_head).transpose(1,0,2)
    V = V.reshape(n, h, d_head).transpose(1,0,2)
    # Scaled dot‑product per head
    scores = (Q @ K.transpose(0,2,1)) / np.sqrt(d_head)   # (h, n, n)
    weights = softmax(scores)
    head_out = weights @ V                               # (h, n, d_head)
    # Concatenate heads
    concat = head_out.transpose(1,0,2).reshape(n, h*d_head)
    return concat @ W_o

def feed_forward(X, W1, b1, W2, b2):
    return np.maximum(0, X @ W1 + b1) @ W2 + b2   # ReLU + linear

# ----------- Demo ----------------
if __name__ == '__main__':
    np.random.seed(1)
    n, d_model, V = 4, 8, 10
    h = 2
    # Random input embeddings + positional encoding (simplified as zeros)
    X = np.random.randn(n, d_model)
    # Random weights
    W_q = np.random.randn(d_model, d_model)
    W_k = np.random.randn(d_model, d_model)
    W_v = np.random.randn(d_model, d_model)
    W_o = np.random.randn(d_model, d_model)
    W1 = np.random.randn(d_model, d_model*4)
    b1 = np.random.randn(d_model*4)
    W2 = np.random.randn(d_model*4, d_model)
    b2 = np.random.randn(d_model)
    W_out = np.random.randn(d_model, V)
    b_out = np.random.randn(V)

    # 1. Multi‑Head Attention
    attn = multi_head_attention(X, W_q, W_k, W_v, W_o, h)
    # Residual + LN
    Z1 = layer_norm(X + attn)
    # 2. Feed‑Forward
    ff = feed_forward(Z1, W1, b1, W2, b2)
    Z2 = layer_norm(Z1 + ff)
    # 3. Output logits & softmax
    logits = Z2 @ W_out + b_out
    probs = softmax(logits)
    print('Probabilities shape:', probs.shape)
    print(probs)
```
> 该代码完整体现了 **公式 (1)–(5)** 的计算流程，可直接运行验证维度一致性。

## 小练习
1. 验证 **残差连接** 的维度必须相等（即 $\mathbf{Z}^{(0)}$ 与 $\mathbf{A}$ 必须同形），如果 $d_{model}$ 与 $h\times d_{head}$ 不匹配会出现什么错误？
2. 解释 **LayerNorm** 与 **BatchNorm** 的区别，为什么在 Transformer 中更倾向使用 LayerNorm。
