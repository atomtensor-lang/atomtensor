# AtomTensor Language Reference

## Modules (`import`, v0.7)

`.at` files can reuse model/training definitions from other files:

```
program      := stmt*
stmt         := import_stmt | model_decl | train_fn | infer_fn | ...
import_stmt  := "import" STRING
```

```at
import "shared/models.at"   # resolved relative to the importing file
```

- **Inlining**: at parse time, all top-level items of the imported file are
  spliced into the importing file, so its `model` definitions are available to
  your `train`/`infer` blocks.
- **Relative resolution**: paths are resolved relative to the *importing*
  file's directory.
- **Cycle detection**: a circular import chain is rejected with a clear error
  (`circular import: X is already being processed`).
- **Recursive imports**: an imported file may itself import other files.

## Grammar Overview

AtomTensor uses a **Python-like syntax** with **compile-time shape checking**.

```
program      := stmt*
stmt         := model_decl | train_fn | infer_fn | var_decl | expr_stmt | for_stmt
model_decl   := "model" IDENT ":" "{" field* "}"
train_fn     := "train" "(" ")" ":" block
infer_fn     := "infer" "(" ")" ":" block
field        := IDENT ":" tensor_type
tensor_type  := "Tensor" "[" dtype "," shape "]"
dtype        := "f32" | "f16" | "i32" | "i8"
shape        := "(" dim ("," dim)* ")"
dim          := INT | IDENT          # IDENT = symbolic dim (e.g., N)
```

## Keywords

| Keyword | Purpose |
|---------|---------|
| `model` | Define a neural network class with typed tensor fields |
| `train` | Training loop (auto-generates forward + backward + optimizer) |
| `infer` | Inference-only (forward pass, no autograd — smaller binary) |
| `for` | Iteration (`for i in start..end`) |

## Built-in Functions

| Function | Signature | C Runtime |
|----------|-----------|-----------|
| `load_csv` | `path -> Tensor[f32, (N, C)]` | `at_load_csv` |
| `relu` | `Tensor -> Tensor` | `at_relu` |
| `softmax` | `Tensor[f32, (N, C)] -> Tensor` | `at_softmax` |
| `cross_entropy` | `(y_hat, y) -> scalar` | `at_cross_entropy` |
| `opt_step` | `(model) -> void` | `at_adam_step` |
| `save` | `(model, path) -> void` | `at_model_save` |
| `print` | `(any) -> void` | `printf` |

## Operators

| Operator | Meaning |
|----------|---------|
| `@` | Matrix multiplication |
| `+`, `-`, `*`, `/` | Element-wise arithmetic |
| `[:, a:b]` | Row/column slicing |
| `..` | Range (inclusive end, for loops) |

## Type System

- **f32**: 32-bit float (default)
- **f16**: 16-bit float (for quantization, v0.3)
- **i8/i32**: Integer types (for quantized inference, v0.3)
- **Symbolic dims**: `N`, `B` for batch size (inferred at runtime)

## Example: XOR Network

```atomtensor
model XORNet:
    w1: Tensor[f32, (2, 4)]
    w2: Tensor[f32, (4, 1)]

    forward(x: Tensor[f32, (N, 2)]) -> Tensor[f32, (N, 1)]:
        h = relu(x @ w1)
        out = h @ w2
        return out

train():
    data = load_csv("xor.csv")  # x1, x2, label
    m = XORNet()
    for epoch in 1..100:
        y_hat = m.forward(data[:, 0:2])
        loss = cross_entropy(y_hat, data[:, 2:3])
        loss.backward()
        opt_step(m)
    save(m, "xor.atbin")
```
