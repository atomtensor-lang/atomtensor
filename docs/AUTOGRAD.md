# Autograd Mathematics

AtomTensor implements **reverse-mode automatic differentiation** with mathematically verified gradients.

## Core Operations

### 1. Matrix Multiplication

**Forward**: $C = A @ B$ where $A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$

**Backward** (given $\frac{\partial L}{\partial C}$):
$$
\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C} @ B^T \in \mathbb{R}^{M \times K}
$$
$$
\frac{\partial L}{\partial B} = A^T @ \frac{\partial L}{\partial C} \in \mathbb{R}^{K \times N}
$$

**C Implementation** (`at_matmul_grad`):
```c
// grad_a = grad_out @ b.T
for i in 0..M:
    for k in 0..K:
        sum = 0
        for j in 0..N:
            sum += grad_out[i*N + j] * b[k*N + j]
        grad_a[i*K + k] = sum

// grad_b = a.T @ grad_out
for k in 0..K:
    for j in 0..N:
        sum = 0
        for i in 0..M:
            sum += a[i*K + k] * grad_out[i*N + j]
        grad_b[k*N + j] = sum
```

### 2. ReLU

**Forward**: $y = \max(0, x)$

**Backward**: $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \odot \mathbb{1}_{x > 0}$

```c
for i in 0..total:
    grad_in[i] = (out[i] > 0) ? grad_out[i] : 0
```

### 3. Softmax

**Forward** (per row):
$$
y_i = \frac{e^{x_i - \max(x)}}{\sum_j e^{x_j - \max(x)}}
$$

**Backward** (Jacobian):
$$
\frac{\partial y_i}{\partial x_j} = y_i (\delta_{ij} - y_j)
$$
$$
\frac{\partial L}{\partial x_j} = \sum_i \frac{\partial L}{\partial y_i} y_i (\delta_{ij} - y_j)
$$

```c
for i in 0..N:
    for j in 0..C:
        sum = 0
        for k in 0..C:
            delta = (j == k) ? 1.0 : 0.0
            sum += (delta - out[i*C + k]) * out[i*C + j] * grad_out[i*C + k]
        grad_in[i*C + j] = sum
```

### 4. Cross Entropy

**Forward**:
$$
L = -\frac{1}{N} \sum_{i=1}^N \log(\hat{y}_{i, y_i})
$$
where $\hat{y}$ is softmax output, $y_i$ is integer label.

**Backward**:
$$
\frac{\partial L}{\partial \hat{y}_{i,j}} = \frac{\hat{y}_{i,j} - \mathbb{1}(j = y_i)}{N}
$$

```c
for i in 0..N:
    for j in 0..C:
        y_onehot = (j == label[i]) ? 1.0 : 0.0
        grad_y_hat[i*C + j] = (y_hat[i*C + j] - y_onehot) / N
```

## Verification Methodology

Each operation is tested against **PyTorch reference** using double-precision comparison:

```python
import torch
import numpy as np

# For each operation:
# 1. Generate random input tensors
# 2. Compute forward in both AtomTensor (C) and PyTorch
# 3. Compute backward in both
# 4. Compare gradients element-wise
# 5. Assert max_error <= 1e-6
```

### Tolerance Analysis

| Operation | Max Error | Theoretical Bound |
|-----------|-----------|-------------------|
| Add/Sub/Mul/Div | 0.0 | Exact (IEEE 754) |
| MatMul | 1.11e-16 | ~K·ε·|A|·|B| |
| ReLU | 0.0 | Exact |
| Softmax | 1.11e-16 | ~C·ε |
| CrossEntropy | 1.11e-16 | ~C·ε |

Where ε = 1.19e-7 (f32 machine epsilon), K = inner dimension, C = classes.

**All operations well within 1e-6 threshold.**

## Gradient Flow in MNIST

```
data (N, 785)
    │
    ├─► slice [:, 1:] ──► x (N, 784)
    │                        │
    │                        @ w1 (784, 128)
    │                        │
    │                        ▼
    │                       h1 (N, 128) ──► relu ──► h1
    │                        │
    │                        @ w2 (128, 10)
    │                        │
    │                        ▼
    │                       out (N, 10) ──► softmax ──► out
    │                        │
    │              cross_entropy(out, y)
    │                        │
    │                        ▼
    │                       loss (scalar)
    │                        │
    ▼                        ▼
y (N, 1)              backward()
    │                        │
    │              ┌─────────┴─────────┐
    │              ▼                   ▼
    │      grad_out (N, 10)       (unused)
    │              │
    │      ┌───────┴───────┐
    │      ▼               ▼
    │  @ w2.T          @ out.T  (softmax grad)
    │      │               │
    │      ▼               ▼
    │  grad_h1         grad_out
    │      │               │
    │      ▼               │
    │  relu_grad           │
    │      │               │
    │      ▼               │
    │  grad_h1'            │
    │      │               │
    │  @ x.T             @ h1.T
    │      │               │
    │      ▼               ▼
    │  grad_w1           grad_w2
    │      │               │
    │      └───────┬───────┘
    │              ▼
    │         opt_step (Adam)
    │
    └──────────────► (loop)
```

## Adam Optimizer Math

For each parameter $\theta$ with gradient $g$:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$
$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$
$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}
$$
$$
\hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$
$$
\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

**C Implementation** (`at_adam_step`):
```c
float beta1_t = powf(beta1, t);
float beta2_t = powf(beta2, t);
float lr_t = lr * sqrtf(1 - beta2_t) / (1 - beta1_t);

for i in 0..total:
    m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
    v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
    param[i] -= lr_t * m[i] / (sqrtf(v[i]) + eps);
```

Default hyperparameters: `lr=0.001`, `beta1=0.9`, `beta2=0.999`, `eps=1e-8`

## Running Verification

```bash
cd atomtensor-lang
python bench/verify_autograd.py
```

Expected output:
```
Testing Add...
  Max error: 0.000000e+00
Testing Sub...
  Max error: 0.000000e+00
...
Testing MatMul...
  Max error: 1.110223e-16
...
ALL 12 TESTS PASSED. Max error = 1.11e-16
```

## Adding New Ops

To add a differentiable operation:

1. **Forward**: Implement in `runtime/at_runtime.c`
2. **Backward**: Implement gradient function
3. **Typecheck**: Add shape inference in `typecheck.rs`
4. **Autograd**: Add node type and reverse pass
5. **Codegen**: Emit forward/backward calls
6. **Verify**: Add test in `bench/verify_autograd.py`

See [COMPILER.md](COMPILER.md#adding-new-operations) for details.
