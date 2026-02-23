# 8️⃣ 位置编码 (Positional Encoding)

## 目标
- 解释 **Transformer** 为什么需要显式的位置信息。 
- 推导 **正弦‑余弦位置编码** 公式，并展示其在向量空间的周期性特性。 

## 背景
自注意力机制本身对序列中 **位置** 完全不敏感——它只看 **查询/键/值** 的相似度。如果不加入位置信息，模型无法区分 "第 1 个词" 与 "第 5 个词"。为此在每个 token 的 embedding 上加入 **位置向量** ，得到带位置信息的表示：
$$
\mathbf{z}_{pos}=\mathbf{e}_{token}+\mathbf{p}_{pos}
$$
其中 $\mathbf{e}_{token}$ 为词向量，$\mathbf{p}_{pos}$ 为位置编码。

## 正弦‑余弦编码公式
对于每个位置 $pos \in \{0,1,\dots,n-1\}$，编码维度 $i \in \{0,\dots,d_{model}-1\}$ 按以下方式计算：

$$
PE_{(pos,2i)}   = \sin\Big(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\Big)\
PE_{(pos,2i+1)} = \cos\Big(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\Big)
$$
- **偶数维** 使用 **正弦**，**奇数维** 使用 **余弦**。
- 指数基数 $10000$ 确保不同维度对应不同的 **频率**，高维捕获细粒度变化，低维捕获粗粒度趋势。

### 为什么这样设计？
- 任意两个位置的编码在 **欧氏距离** 上呈现 **周期性**，便于模型通过点积判断相对距离。
- 对于任意固定偏移 $k$，存在线性变换能够将 $PE_{pos}$ 映射到 $PE_{pos+k}$，从而让模型在学习时能够自然捕获相对位置信息。

## 代码示例 (code‑optional)
下面的 **NumPy** 实现生成位置编码矩阵：
```python (code‑optional)
import numpy as np

def positional_encoding(seq_len, d_model):
    pos = np.arange(seq_len)[:, np.newaxis]          # (seq_len, 1)
    i = np.arange(d_model)[np.newaxis, :]            # (1, d_model)
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / d_model)
    angle_rads = pos * angle_rates                  # (seq_len, d_model)
    # apply sin to even indices; cos to odd
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return angle_rads

# 示例：生成长度为 5、维度为 8 的位置编码
pe = positional_encoding(5, 8)
print('Positional Encoding shape:', pe.shape)
print(pe)
```
> 该函数返回 $\text{PE}\in\mathbb{R}^{seq\_len\times d_{model}}$，可以直接与词嵌入相加。

## 小练习
1. 手算 $\text{PE}_{(pos=0, i=0)}$ 与 $\text{PE}_{(pos=1, i=0)}$ 的值（使用 $d_{model}=4$），并验证正弦函数在 $0$ 点的取值。
2. 思考：若把 **可学习的位置向量** 替换成上述固定正弦‑余弦形式，会对模型的 **泛化能力** 有何影响？（提示：固定公式不随训练数据改变）
