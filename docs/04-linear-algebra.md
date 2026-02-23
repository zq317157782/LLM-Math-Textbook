# 4️⃣ 线性代数基础

## 目标
- 熟悉 **向量、矩阵、张量** 的基本运算，理解它们在神经网络中的角色。
- 掌握 **点积、矩阵乘法、转置、Hadamard（元素）乘** 以及 **矩阵的秩**、**特征值/特征向量**（可选）概念。

## 向量与矩阵
- **向量** $\mathbf{v}\in\mathbb{R}^{d}$：长度为 $d$ 的列向量。
- **矩阵** $\mathbf{M}\in\mathbb{R}^{m\times n}$：$m$ 行 $n$ 列的二维数组。

### 基本运算
| 符号 | 解释 |
|------|------|
| $\mathbf{a}+\mathbf{b}$ | 向量逐元素相加 |
| $\mathbf{M}\mathbf{v}$ | **矩阵‑向量乘** → 线性变换 |
| $\mathbf{M}^{\top}$ | 矩阵转置 |
| $\mathbf{A}\odot\mathbf{B}$ | 元素（Hadamard）乘法 |
| $\mathbf{a}\cdot\mathbf{b}=\sum_{i}a_i b_i$ | 点积（内积） |

### 示例（伪代码）
```python (code‑optional)
import numpy as np
# 向量 a, b
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
# 点积
dot = np.dot(a, b)   # 1*4 + 2*5 + 3*6 = 32
print('dot =', dot)
# 矩阵乘向量
M = np.array([[1, 2],
              [3, 4],
              [5, 6]])   # 3×2 matrix
v = np.array([7, 8])
print('M @ v =', M @ v)  # 结果 shape (3,)
```
> 该代码展示了 **向量点积** 与 **矩阵‑向量乘**，对应公式中的 $\mathbf{a}\cdot\mathbf{b}$ 与 $\mathbf{M}\mathbf{v}$。

## 张量（高阶数组）
在实现 Transformer 时，我们常处理 **批次 (batch) × 序列长度 × 特征维度** 的张量 $\mathcal{X}\in\mathbb{R}^{B\times n\times d}$。
- **切片**：`X[0, :, :]` 取第一个样本的全部序列。
- **转置**（换轴）可使用 `np.transpose` 或 `torch.permute`（若后期迁移）。

## 线性层（仿射变换）
最常见的 **全连接层** 计算为
$$
\mathbf{h}=\sigma(\mathbf{W}\mathbf{x}+\mathbf{b})
$$
其中 $\mathbf{W}\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$，$\sigma$ 为激活函数（后续章节解释）。

### 示例（伪代码）
```python (code‑optional)
import numpy as np
# 随机初始化权重和偏置
W = np.random.randn(4, 3)   # 4 out, 3 in
b = np.random.randn(4)
x = np.array([0.5, -1.2, 3.0])
# 线性变换 + ReLU 激活
h = np.maximum(0, W @ x + b)
print('h =', h)
```

## 小练习
1. 手算矩阵 $\mathbf{M}=\begin{bmatrix}1&2\\3&4\end{bmatrix}$ 与向量 $\mathbf{v}=\begin{bmatrix}5\\6\end{bmatrix}$ 的乘积，并在 Python 中验证。
2. 证明点积满足 **对称性**：$\mathbf{a}\cdot\mathbf{b}=\mathbf{b}\cdot\mathbf{a}$，并解释在注意力公式中为何可以使用点积度量相似度。
