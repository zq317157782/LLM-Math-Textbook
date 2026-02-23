# 6️⃣ 注意力机制 (Attention)

## 目标
- 掌握 **Scaled‑Dot‑Product Attention** 的数学推导。
- 理解为什么在 **Transformer** 中使用注意力而不是循环结构。

## 公式推导
给定查询矩阵 $\mathbf{Q}\in\mathbb{R}^{n\times d_{k}}$、键矩阵 $\mathbf{K}\in\mathbb{R}^{n\times d_{k}}$、值矩阵 $\mathbf{V}\in\mathbb{R}^{n\times d_{v}}$（这里 $n$ 为序列长度），注意力计算如下：

1. **相似度得分**（点积）
   $$
   \mathbf{S}=\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_{k}}}\in\mathbb{R}^{n\times n}
   $$
   除以 $\sqrt{d_{k}}$ 的原因是防止点积随维度 $d_{k}$ 增大而产生极大值，导致 Softmax 饱和（梯度消失）。
2. **归一化**（Softmax）
   $$
   \mathbf{A}=\operatorname{softmax}(\mathbf{S})\in\mathbb{R}^{n\times n}
   $$
   每一行 $\mathbf{A}_{i,:}$ 表示查询 $i$ 对所有键的注意力权重，和为 1。
3. **加权求和值**
   $$
   \text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V})=\mathbf{A}\mathbf{V}\in\mathbb{R}^{n\times d_{v}}
   $$
   结果是每个位置的 **上下文向量**。 

### 直观解释
- **查询** $\mathbf{q}_{i}$ 询问 “我该关注序列中哪儿？”
- **键** $\mathbf{k}_{j}$ 表示 “这里有什么信息”。
- **值** $\mathbf{v}_{j}$ 是实际要被汇总的内容。
- 通过点积衡量相似度，再用 Softmax 将相似度转化为 **注意力分布**，最后把 **值** 按权重加权求和。

## 代码示例 (code‑optional)
下面的 **NumPy** 示例完整实现了 Scaled‑Dot‑Product Attention。
```python (code‑optional)
import numpy as np

def softmax(x):
    # 行级 Softmax，数值安全版
    x_shift = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / exp_x.sum(axis=1, keepdims=True)

def scaled_dot_product_attention(Q, K, V):
    d_k = Q.shape[1]
    scores = Q @ K.T / np.sqrt(d_k)      # (n, n)
    attn_weights = softmax(scores)      # (n, n)
    return attn_weights @ V, attn_weights

# 示例运行
if __name__ == '__main__':
    np.random.seed(0)
    Q = np.random.rand(3, 4)
    K = np.random.rand(3, 4)
    V = np.random.rand(3, 5)
    out, weights = scaled_dot_product_attention(Q, K, V)
    print('Attention output shape:', out.shape)
    print('Weights (first row):', weights[0])
```
> 这段代码直接对应上面的三步公式：点积 → Softmax → 加权求和。

## 小练习
1. 给定 $\mathbf{Q}=\mathbf{K}=\mathbf{V}=\mathbf{I}_{2}$（2×2 单位矩阵），手算注意力矩阵 $\mathbf{A}$ 并验证代码输出是否得到 **全 1/2** 的均匀分布。
2. 思考：若去掉除以 $\sqrt{d_{k}}$ 的尺度因子，在 $d_{k}=1024$ 时会出现什么数值问题？
