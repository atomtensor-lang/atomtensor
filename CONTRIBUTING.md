# Contributing to AtomTensor

We ❤️ contributions! This guide will help you get started.

## Quick Links

- [Good First Issues](https://github.com/atomtensor/atomtensor-lang/labels/good%20first%20issue)
- [Help Wanted](https://github.com/atomtensor/atomtensor-lang/labels/help%20wanted)
- [Discord Community](https://discord.gg/atomtensor)
- [Discussions](https://github.com/atomtensor/atomtensor-lang/discussions)

## Ways to Contribute

### 🐛 Bug Reports
- Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.yml)
- Include: OS, Rust version, steps to reproduce, expected vs actual

### ✨ Feature Requests
- Use the [feature request template](.github/ISSUE_TEMPLATE/feature_request.yml)
- Explain the use case and proposed API

### 📝 Documentation
- Fix typos, clarify examples, add tutorials
- No code changes needed — just edit `.md` files!

### 🔧 Code Contributions

#### Good First Issues (⭐ Easy)

| Issue | Area | Est. Time |
|-------|------|-----------|
| Add `sigmoid` / `tanh` built-ins | Runtime + Codegen | 1-2 hrs |
| Implement `mean` / `sum` reduction ops | Runtime + Codegen | 1-2 hrs |
| Add `--emit=wasm` target | Codegen | 2-4 hrs |
| Improve parser error messages | Parser | 2-3 hrs |
| Write more `.at` examples (Iris, XOR, etc.) | Examples | 30 min |

#### Medium Issues (⭐⭐)

| Issue | Area | Est. Time |
|-------|------|-----------|
| Implement `conv2d` forward/backward | Runtime | 4-8 hrs |
| Add `max_pool2d` / `avg_pool2d` | Runtime | 3-5 hrs |
| Implement `layer_norm` | Runtime | 3-5 hrs |
| Add `--optimize` flag (kernel fusion) | Codegen | 5-10 hrs |
| Python bindings (`pip install atomtensor`) | New crate | 10-20 hrs |

#### Advanced Issues (⭐⭐⭐)

| Issue | Area | Est. Time |
|-------|------|-----------|
| SIMD intrinsics (AVX2/NEON/WASM) | Runtime | 20-40 hrs |
| Multi-threaded matmul (OpenMP) | Runtime | 10-20 hrs |
| INT8/FP16 quantization | Runtime + Codegen | 20-30 hrs |
| ONNX export/import | New crate | 30-50 hrs |
| HuggingFace model converter | New crate | 20-30 hrs |

## Development Setup

```bash
# 1. Fork the repo on GitHub
# 2. Clone your fork
git clone https://github.com/YOURNAME/atomtensor-lang
cd atomtensor-lang

# 3. Install Rust (if not installed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env

# 4. Build
cargo build --release

# 5. Run tests
cargo test                    # Unit tests
python bench/verify_autograd.py  # Gradient verification

# 6. Try the MNIST example
python examples/generate_mnist.py
./target/release/atc examples/mnist.at --emit=c -o examples/mnist.c
gcc -Os -flto -s -I. examples/mnist.c runtime/at_runtime.c -o examples/mnist -lm
cd examples && ./mnist
```

## Code Style

### Rust (Compiler)
```bash
# Format
cargo fmt --all

# Lint
cargo clippy -- -D warnings

# Test
cargo test
```

### C (Runtime)
```bash
# Format
clang-format -i runtime/*.c runtime/*.h

# Check
clang-tidy runtime/*.c runtime/*.h -- -I.
```

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add sigmoid activation
fix: correct matmul gradient for non-square matrices
docs: update deployment guide for WASM
perf: optimize arena allocation alignment
refactor: extract shape inference to separate module
test: add verification for softmax gradient
chore: update dependencies
```

## Pull Request Process

1. **Create branch**: `git checkout -b feat/my-feature`
2. **Make changes** with tests
3. **Run full test suite**:
   ```bash
   cargo build --release
   cargo test
   python bench/verify_autograd.py
   # If changing codegen: regenerate and test MNIST
   ```
4. **Update documentation** if needed
5. **Push and open PR** against `main`
6. **CI must pass**: Build, tests, autograd verification
7. **Review**: Maintainers will review within 48h

### PR Checklist

- [ ] Code compiles (`cargo build --release`)
- [ ] Tests pass (`cargo test`)
- [ ] Autograd verified (`python bench/verify_autograd.py`)
- [ ] MNIST trains if codegen changed
- [ ] Documentation updated
- [ ] Commit messages follow convention
- [ ] No clippy warnings
- [ ] Formatted (`cargo fmt`)

## Architecture Overview

```
src/
├── main.rs       # CLI, argument parsing
├── lexer.rs      # Tokenizer (hand-rolled)
├── parser.rs     # Recursive-descent parser
├── typecheck.rs  # Shape inference + autograd graph
├── codegen.rs    # C99 emitter
└── ast.rs        # AST definitions

runtime/
├── at.h          # Public C API
└── at_runtime.c  # Implementation (~800 LOC)
```

### Key Invariants

1. **No LLVM** — Pure C99 emission
2. **Verified autograd** — Every op tested vs PyTorch
3. **Static shapes** — Compile-time checking
4. **Arena allocation** — No per-tensor malloc in hot path
5. **Minimal deps** — `anyhow`, `clap` only

## Community Standards

- **Be respectful** — We follow the [Rust Code of Conduct](https://www.rust-lang.org/policies/code-of-conduct)
- **Welcome newcomers** — Tag issues `good first issue`
- **Review promptly** — PRs reviewed within 48 hours
- **Document decisions** — Update docs with code changes

## Recognition

Contributors are recognized in:
- `CONTRIBUTORS.md` (auto-generated)
- Release notes
- Discord #contributors channel

## Questions?

- **Discord**: Real-time help
- **GitHub Discussions**: Design questions, ideas
- **Issues**: Bug reports, feature requests

---

**Thank you for contributing to AtomTensor!** 🚀

*Together we're building the fastest, smallest, most portable ML compiler.*