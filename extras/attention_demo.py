# attention_demo.py   (code‑optional)
"""Minimal Scaled‑Dot‑Product Attention demo using only NumPy.
The implementation follows the textbook formula:
    Attention(Q, K, V) = softmax(QKᵀ / sqrt(d_k)) · V
"""
import numpy as np

def softmax(x):
    """Row‑wise softmax for a 2‑D array."""
    x_max = np.max(x, axis=1, keepdims=True)
    e = np.exp(x - x_max)               # subtract max for numerical stability
    return e / e.sum(axis=1, keepdims=True)

def attention(Q, K, V):
    d_k = Q.shape[1]
    scores = Q @ K.T / np.sqrt(d_k)      # (seq_len, seq_len)
    probs = softmax(scores)
    return probs @ V

if __name__ == "__main__":
    np.random.seed(42)
    Q = np.random.rand(3, 4)   # 3 tokens, d_k=4
    K = np.random.rand(3, 4)
    V = np.random.rand(3, 5)   # value dimension = 5
    out = attention(Q, K, V)
    print("Attention output shape:", out.shape)
    print(out)
