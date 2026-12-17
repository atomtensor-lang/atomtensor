# AtomTensor v0.3

A minimal tensor compiler for neural networks. Write models in a typed `.at` language, compile to C99, train with reverse-mode autograd.

## Features

- **Static shapes** — `Tensor[f32, (N, 784)]` with symbolic dimensions
- **Typed language** — `model`/`train`/`infer` blocks, `if`/`else`, `for` loops
- **Operators** — `@` (matmul), `+ - * / %`, comparisons `< > <= >= == !=`, logical `&& ||`
- **Reverse-mode autograd** — pre-allocated gradients, reachability analysis from loss
- **Adam optimizer** — built-in `opt_step(model)`
- **C99 runtime** — portable Windows/Linux/macOS/WASM, arena allocator
- **Binary size** — <100KB UPX compressed
- **Compile time** — ~2.5s cold, ~0.5s incremental

## Quick Start

```bash
# Build compiler
cargo build --release

# Compile model
cargo run --release -- examples/mnist.at

# Compile C to binary
cd examples
gcc -Os -flto -s -I../runtime mnist.c ../runtime/at_runtime.c -o mnist.exe -lm

# Train
./mnist.exe
```

## Examples

| Example | Description | Accuracy |
|---------|-------------|----------|
| `xor.at` | 2-4-1 MLP on XOR | 100% |
| `iris.at` | 4-8-3 MLP on Iris | ~97% |
| `linear_mnist.at` | Logistic regression on MNIST | ~92% |

## Language Syntax

```at
model MnistNet:
    w1: Tensor[f32, (784, 128)]
    w2: Tensor[f32, (128, 10)]

    forward(x: Tensor[f32, (N, 784)]) -> Tensor[f32, (N, 10)]:
        h1 = relu(x @ w1)
        out = softmax(h1 @ w2)
        return out

train():
    data = load_csv("mnist.csv")
    m = MnistNet()
    
    for epoch in 1..20:
        y_hat = m.forward(data[:, 1:])
        loss = cross_entropy(y_hat, data[:, 0:1])
        loss.backward()
        opt_step(m)
        
        if epoch % 5 == 0:
            print(loss)

infer():
    y_hat = m.forward(data[:, 1:])
    print(accuracy(y_hat, data[:, 0:1]))
```

## Documentation

- [Language Reference](docs/LANGUAGE.md)
- [Compiler Pipeline](docs/COMPILER.md)
- [Autograd Internals](docs/AUTOGRAD.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT