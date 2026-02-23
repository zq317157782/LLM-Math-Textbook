# 3️⃣ 概率语言模型

## 目标
- 理解语言模型的 **概率视角**：给定前文预测下一个词的条件概率。
- 掌握 **最大似然估计（MLE）** 与 **交叉熵损失** 的数学推导。

## 关键概念

### 条件概率
语言模型的核心是
$$
P(w_{t}\mid w_{1},\dots,w_{t-1})
$$
其中 $w_{t}$ 为第 $t$ 个词（或 token）。

### 最大似然估计 (MLE)
对训练语料 $\mathcal{D}=\{w^{(i)}\}_{i=1}^{N}$，
$$
\mathcal{L}_{\text{MLE}}(\theta)=\sum_{i=1}^{N}\sum_{t=1}^{T_i}\log P_{\theta}\big(w^{(i)}_{t}\mid w^{(i)}_{<t}\big)
$$
通过**对数似然**最大化来学习模型参数 $\theta$。

### 交叉熵损失
离散词表大小为 $V$，模型输出 logits $\mathbf{s}_{t}\in\mathbb{R}^{V}$，
$$
P_{\theta}(w_t=c)=\frac{e^{s_{t,c}}}{\sum_{k=1}^{V}e^{s_{t,k}}}\quad\text{(Softmax)}
$$
真实标签使用 one‑hot 向量 $\mathbf{y}_{t}$，交叉熵是
$$
\mathcal{L}_{\text{CE}}=-\sum_{t=1}^{T}\sum_{c=1}^{V}y_{t,c}\log P_{\theta}(w_t=c)
$$
对单个目标词 $c^{*}$ 可简化为
$$
\mathcal{L}_{\text{CE}}=-\log P_{\theta}(w_t=c^{*})
$$

## 代码示例 (code‑optional)
下面的 **伪代码** 用 Python 风格展示如何从 logits 计算交叉熵。
```python (code‑optional)
import numpy as np

def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()

def cross_entropy(logits, target_idx):
    probs = softmax(logits)
    return -np.log(probs[target_idx] + 1e-12)  # 防止 log(0)

# 示例
logits = np.array([2.0, 1.0, 0.1])
loss = cross_entropy(logits, target_idx=0)  # 目标词是第 0 项
print("Cross‑entropy loss:", loss)
```
> **解释**：`softmax` 将 logits 转换为合法概率分布，`cross_entropy` 取目标词的负对数概率，即公式 (3) 的数值实现。

## 小练习
1. 给定 logits `[1.2, 0.9, -0.4]`，手算 softmax 结果并验证代码输出是否一致。
2. 证明当目标词的概率趋向 1 时，交叉熵趋向 0；当概率趋向 0 时，交叉熵趋向无穷大。
