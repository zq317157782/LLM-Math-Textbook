# 5️⃣ 激活函数与 Softmax

## 目标
- 了解常用 **激活函数**（ReLU、Sigmoid、Tanh）以及它们在深度学习中的作用。
- 推导 **Softmax**，并解释其在语言模型中把 **logits** 转化为合法概率分布的关键角色。

## 激活函数概览
| 名称 | 公式 | 特性 |
|------|------|------|
| ReLU | $\text{ReLU}(z)=\max(0,\;z)$ | 非线性且计算简单，避免梯度消失（对正数梯度为 1） |
| Sigmoid | $\sigma(z)=\frac{1}{1+e^{-z}}$ | 输出 $(0,1)$，常用于二分类或门控单元 |
| Tanh | $\tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}$ | 输出 $(-1,1)$，对称于原点 |

## Softmax（归一化）
给定 **logits** 向量 $\mathbf{s}\in\mathbb{R}^{V}$（$V$ 为词表大小），Softmax 定义为
$$
\operatorname{softmax}(s_i)=\frac{e^{s_i}}{\sum_{j=1}^{V}e^{s_j}}
$$
- **归一化**：所有 $\operatorname{softmax}(s_i)$ 的和为 1 → 合法概率分布。
- **数值安全**：常在实现时先减去 $\max_i s_i$，防止指数上溢。

### 示例（伪代码）
```python (code‑optional)
import numpy as np

def softmax(logits):
    # 数值稳定版 Softmax
    logits_shift = logits - np.max(logits)
    exp_vals = np.exp(logits_shift)
    return exp_vals / exp_vals.sum()

logits = np.array([2.0, 1.0, 0.1])
probs = softmax(logits)
print('softmax probabilities:', probs)
print('sum =', probs.sum())
```
> 这里的 `softmax` 完全对应公式中的定义。

## 与交叉熵的配合
在语言模型中，**交叉熵** 使用 Softmax 输出的概率计算负对数似然（参见第 3 章）。
$$
\mathcal{L}_{\text{CE}}=-\log\bigl[\operatorname{softmax}(\mathbf{s})_{c^{*}}\bigr]
$$
其中 $c^{*}$ 为目标词的索引。

## 小练习
1. 手算 logits `[1.0, 2.0, 3.0]` 的 Softmax（提示：先求指数，再归一化），并用上面的代码验证。
2. 解释为什么在 **数值实现** 时需要先 `logits - max(logits)`，并举例说明如果不这样做会出现的错误（如 `inf`、`nan`）。
