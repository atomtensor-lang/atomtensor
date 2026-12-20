import numpy as np
np.random.seed(42)
centers = np.random.randn(10, 784).astype(np.float32)
centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 10
n = 1000
X = np.zeros((n, 784), dtype=np.float32)
y = np.zeros(n, dtype=np.float32)
for i in range(n):
    label = i % 10
    X[i] = centers[label] + np.random.randn(784).astype(np.float32) * 0.5
    y[i] = label
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
np.savetxt('D:\\App-EA\\AtomTensor-lang\\examples\\mnist.csv', np.hstack([y.reshape(-1,1), X]), delimiter=',')
print(f'Generated {n} samples, 10 separable classes')