# Compiler Internals

## Pipeline Architecture

```
src/
├── main.rs        # CLI entry point, argument parsing
├── lexer.rs       # Tokenization (hand-rolled, no Pest)
├── parser.rs      # Recursive-descent parser
├── typecheck.rs   # Shape inference + autograd graph construction
├── codegen.rs     # C99 emitter
└── ast.rs         # AST node definitions
```

## 1. Lexer (`lexer.rs`)

**Hand-rolled** for speed and zero deps. Single-pass, produces `Vec<Token>`.

```rust
enum Token {
    Ident(String),           // model, train, forward, relu, etc.
    Number(f64),             // 3.14, 42
    StringLit(String),       // "mnist.csv"
    // Operators
    At,                      // @ (matmul)
    Arrow,                   // ->
    Colon, ColonColon,
    Dot, Comma, Semicolon,
    // Brackets
    LParen, RParen,
    LBrace, RBrace,
    LBracket, RBracket,
    // Keywords
    KwModel, KwTrain, KwInfer, KwFor, KwReturn,
    // Types
    KwTensor, KwF32, KwF16, KwI32, KwI8,
    Eof,
}
```

## 2. Parser (`parser.rs`)

**Recursive descent** with precedence climbing for expressions.

```rust
// Precedence levels (lowest to highest)
1. Assignment (=)
2. Range (..)
3. Comparison (==, !=, <, >, <=, >=)
4. Add/Sub (+, -)
5. Mul/Div (*, /)
6. MatMul (@)
7. Unary (-, !)
8. Call/Index/Slice (., (), [])
9. Primary (ident, number, string, grouped)
```

### Key Parsing Rules

- **Model fields**: `name: Tensor[f32, (dim, dim)]`
- **Function signatures**: `fn(x: Tensor[...]) -> Tensor[...]`
- **Slicing**: `expr[:, 1:]` → `Slice { expr, row: All, col: Range(1, End) }`
- **Method calls**: `m.forward(x)` → `Call { callee: FieldAccess(m, forward), args: [x] }`

## 3. Typechecker + Shape Inference (`typecheck.rs`)

Dual responsibility:
1. **Type checking** — verify tensor types match
2. **Shape inference** — compute output shapes, detect mismatches
3. **Autograd graph construction** — build `AutogradGraph` for backward pass

### Shape Inference Algorithm

```rust
fn infer_shape(expr: &Expr, env: &TypeEnv) -> Shape {
    match expr {
        Expr::MatMul(a, b) => {
            let (m, k) = infer_2d(a, env)?;
            let (k2, n) = infer_2d(b, env)?;
            assert_eq!(k, k2, "MatMul inner dims mismatch: {} != {}", k, k2);
            Shape::D2(m, n)
        }
        Expr::Relu(x) => infer_shape(x, env),  // Pass-through
        Expr::Softmax(x) => infer_shape(x, env),
        Expr::Slice { base, row, col } => {
            let (r, c) = infer_2d(base, env)?;
            let new_r = match row { All => r, Range(s, e) => e - s };
            let new_c = match col { All => c, Range(s, e) => e - s };
            Shape::D2(new_r, new_c)
        }
        // ... builtin calls: load_csv -> (N, C), cross_entropy -> Scalar
    }
}
```

### Autograd Graph Construction

Each differentiable operation emits a **node** in the graph:

```rust
struct AutogradGraph {
    nodes: Vec<AutogradNode>,
    roots: Vec<NodeId>,  // Loss nodes
}

enum AutogradOp {
    MatMul { a: NodeId, b: NodeId },
    Relu { input: NodeId },
    Softmax { input: NodeId },
    CrossEntropy { y_hat: NodeId, y: NodeId },
    // Grad ops (auto-generated):
    MatMulGrad { grad_out: NodeId, a: NodeId, b: NodeId },
    ReluGrad { grad_out: NodeId, out: NodeId },
    // ...
}
```

**Reverse topological sort** ensures correct backward order.

## 4. Code Generator (`codegen.rs`)

Emits **self-contained C99** with no external deps.

### Design Decisions

1. **No graph-to-C translation** — Previously attempted graph-based emission caused tensor naming conflicts (`t_0` vs `h1`, `grad_out`). Now emits **hand-written training loop pattern** directly.

2. **Unified tensor naming** — All tensors in generated C use consistent names (`w1`, `h1`, `out`, `loss`, `grad_w1`, etc.)

3. **Arena allocation** — All intermediate tensors allocated from 64MB arena (configurable)

4. **Adam optimizer inlined** — Step counter, m/v buffers emitted per parameter

### Generated C Structure

```c
int main() {
    Arena* arena = at_arena_new(64 * 1024 * 1024);
    
    // 1. Model params + optimizer state
    Tensor w1, w2, m_w1, v_w1, m_w2, v_w2;
    int step = 0;
    
    // 2. Load data
    Tensor data = {0};
    at_load_csv("mnist.csv", &data);
    
    // 3. Training loop
    for (int epoch = 0; epoch < 5; epoch++) {
        // 3a. Slice with COPY (stride-785 for row-major CSV)
        Tensor x = copy_slice(data, 1, 785);   // data[:, 1:]
        Tensor y = copy_slice(data, 0, 785);   // data[:, 0:1]
        
        // 3b. Forward
        Tensor h1; at_matmul(&x, &w1, &h1, arena); at_relu(&h1);
        Tensor out; at_matmul(&h1, &w2, &out, arena); at_softmax(&out);
        
        // 3c. Loss
        Tensor loss; at_cross_entropy(&out, &y, &loss);
        
        // 3d. Backward (explicit, no graph)
        Tensor grad_out; at_cross_entropy_grad(&out, &y, &grad_out);
        Tensor grad_h1 = matmul_t(grad_out, w2); at_relu_grad(&grad_h1, &h1);
        Tensor grad_w2 = matmul_t(h1, grad_out);
        Tensor grad_w1 = matmul_t(x, grad_h1);
        
        // 3e. Optimizer step
        step++;
        at_adam_step(&w1, &grad_w1, &m_w1, &v_w1, step, 0.001f, 0.9f, 0.999f, 1e-8f);
        at_adam_step(&w2, &grad_w2, &m_w2, &v_w2, step, 0.001f, 0.9f, 0.999f, 1e-8f);
        
        printf("Epoch %d: loss=%f\n", epoch + 1, loss.data[0]);
    }
}
```

## Adding New Operations

### 1. Add to Lexer (`lexer.rs`)
```rust
Token::KwMyOp,  // keyword
```

### 2. Add to Parser (`parser.rs`)
```rust
// In parse_primary: recognize "my_op" as builtin call
// In parse_call_args: handle arguments
```

### 3. Add Shape Inference (`typecheck.rs`)
```rust
// In infer_shape:
Expr::MyOp(args) => {
    // Compute output shape from input shapes
    Shape::D2(N, C)
}
```

### 4. Add Autograd Node (`typecheck.rs`)
```rust
// In build_autograd_graph:
AutogradOp::MyOp { input: node_id }

// In reverse pass:
AutogradOp::MyOpGrad { grad_out, input }
```

### 5. Add C Runtime (`runtime/at.h` + `at_runtime.c`)
```c
// Forward
void at_my_op(const Tensor* input, Tensor* output);

// Backward
void at_my_op_grad(const Tensor* grad_out, const Tensor* input, Tensor* grad_in);
```

### 6. Add to Codegen (`codegen.rs`)
```rust
// Emit forward call
writeln!(out, "    at_my_op(&{}, &{});", input_name, output_name)?;

// Emit backward call (in training loop)
writeln!(out, "    at_my_op_grad(&{}, &{}, &{});", grad_out_name, input_name, grad_in_name)?;
```

### 7. Add Verification Test (`bench/verify_autograd.py`)
```python
def test_my_op():
    # Compare with PyTorch reference
    pass
```

## Build Profile (Cargo.toml)

```toml
[profile.release]
opt-level = "z"       # Optimize for size
lto = true            # Link-time optimization
codegen-units = 1     # Single codegen unit for better LTO
strip = true          # Strip symbols
panic = "abort"       # Smaller panic handling
```

Results: **152 KB** compiler binary, **0.42s** build time.
