# 10️⃣ 训练概念与优化器

## 目标
- 解释 **梯度下降** 的数学原理以及 **Adam** 优化器的推导。
- 说明 **学习率调度**（warm‑up + cosine decay）在大模型训练中的实际意义。

## 1. 前向与损失
在章节 3 已经得到交叉熵损失 $\mathcal{L}_{\text{CE}}$，训练的目标是 **最小化** 该损失：
$$
\theta^{*}=\arg\min_{\theta}\; \mathcal{L}_{\text{CE}}(\theta)
$$
其中 $\theta$ 包含所有可学习参数（嵌入、投影、FFN、输出层等）。

## 2. 梯度下降（SGD）
对每个参数 $\theta_{i}$ 计算 **梯度** $g_{i}=\frac{\partial\mathcal{L}}{\partial\theta_{i}}$，更新规则为
$$
\theta_{i}\leftarrow\theta_{i}-\eta\,g_{i}
$$
- $\eta$ 为 **学习率**（step size）。
- 在实际训练中会在 **小批量（mini‑batch）** 上计算梯度，以加速收敛并降低方差。

## 3. Adam（自适应矩估计）
Adam 将 **一阶动量** $m_{t}$（梯度的指数移动平均）和 **二阶动量** $v_{t}$（梯度平方的指数移动平均）结合起来，使学习率对每个参数自适应。
### 公式
Given gradient $g_{t}$ at step $t$:

1. **动量更新**
   $$
   m_{t}=\beta_{1}m_{t-1}+(1-\beta_{1})g_{t}
   $$
2. **二阶矩更新**
   $$
   v_{t}=\beta_{2}v_{t-1}+(1-\beta_{2})g_{t}^{2}
   $$
3. **偏差修正**（因为 $m_{t},v_{t}$ 初始化为 0）
   $$
   \hat{m}_{t}=\frac{m_{t}}{1-\beta_{1}^{t}},\quad
   \hat{v}_{t}=\frac{v_{t}}{1-\beta_{2}^{t}}
   $$
4. **参数更新**
   $$
   \theta_{t+1}=\theta_{t}-\eta\frac{\hat{m}_{t}}{\sqrt{\hat{v}_{t}}+\epsilon}
   $$
- 常用超参数：$\beta_{1}=0.9$, $\beta_{2}=0.999$, $\epsilon=10^{-8}$。

## 4. 学习率调度（Warm‑up + Cosine Decay）
### Warm‑up
前 $T_{\text{warm}}$ 步将学习率 **线性** 从 $0$ 增大到目标值 $\eta$：
$$
\eta_{t}=\eta\times\frac{t}{T_{\text{warm}}}\quad (t \le T_{\text{warm}})
$$
- 防止 **梯度爆炸** 在模型初始化阶段出现大更新。

### Cosine Decay（余弦衰减）
在 warm‑up 之后，学习率随步数 $t$ 按余弦曲线衰减至 $0$（或最小值 $\eta_{\text{min}}$）：
$$
\eta_{t}=\eta_{\text{min}}+\frac{1}{2}(\eta-\eta_{\text{min}})\Big[1+\cos\big(\pi\frac{t-T_{\text{warm}}}{T_{\text{total}}-T_{\text{warm}}}\big)\Big]
$$
该调度在 **大模型**（如 GPT‑3）训练中被证实能提升收敛质量。

## 5. 代码示例 (code‑optional)
下面展示 **纯 NumPy** 版的 Adam 更新（不涉及 autograd，仅演示公式计算）：
```python (code‑optional)
import numpy as np

# simple parameter vector
theta = np.random.randn(5)
# fake gradient (e.g., from loss.backward())
g = np.random.randn(5)

beta1, beta2, eps = 0.9, 0.999, 1e-8
lr = 1e-3

m = np.zeros_like(theta)
v = np.zeros_like(theta)

for t in range(1, 101):
    # simulate a new gradient each step (here just keep same g for demo)
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * (g ** 2)
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)
    if t % 20 == 0:
        print(f'Step {t}, theta approx norm: {np.linalg.norm(theta):.4f}')
```
> 该代码演示了 Adam 的 **动量、二阶矩、偏差校正** 与 **参数更新** 全流程。

## 小练习
1. 证明在 **学习率趋近 0** 时，Adam 更新会收敛到 **局部最小点**（提示：梯度趋于 0）。
2. 计算当 $\beta_{1}=0.9$、$\beta_{2}=0.999$ 时，第 10 步的偏差校正系数 $1-\beta_{1}^{10}$ 与 $1-\beta_{2}^{10}$ 的数值，并解释它们对 $\hat{m}_{t}$、$\hat{v}_{t}$ 的影响。
