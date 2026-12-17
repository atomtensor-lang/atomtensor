# Contributing to AtomTensor

Thank you for contributing! This guide covers the development workflow, code style, and testing requirements.

## Development Setup

```bash
# Rust toolchain (MSRV: 1.75)
rustup default stable

# Build
cargo build --release

# Run tests
cargo test --release

# Format
cargo fmt --all

# Lint
cargo clippy --all-targets --all-features -- -D warnings
```

## Project Structure

```
crates/
├── atc-ast/       # AST definitions (no deps)
├── atc-parser/    # Lexer + Parser (dep: atc-ast)
├── atc-typecheck/ # Typechecker + Autograd (dep: atc-ast)
├── atc-codegen/   # C emitter (dep: atc-ast, atc-typecheck)
└── atc/           # CLI binary (dep: all 4 crates)
runtime/
├── at.h           # C runtime header
└── at_runtime.c   # C runtime implementation
examples/          # .at model files
bench/             # Autograd verification scripts
```

## Code Style

- **Rust**: Standard `rustfmt` + `clippy` (see CI)
- **C99**: `runtime/` — no external deps, portable Windows/Linux/macOS/WASM
- **No panics in hot paths** — use `Result` for all fallible operations
- **Minimal dependencies** — zero runtime deps, `cc` only in `build.rs` (removed in v0.3)

## Adding New Operations

See [docs/COMPILER.md#adding-new-operations](docs/COMPILER.md#adding-new-operations) for the 7-step process:
1. Lexer token
2. Parser recognition
3. Shape inference
4. Autograd node
5. C runtime (forward + backward)
6. Codegen emission
7. Verification test

## Testing

### Unit Tests
```bash
cargo test --release
```

### Autograd Verification (Numerical)
```bash
cd bench
python verify_autograd.py
```
Compares AtomTensor gradients vs PyTorch reference. **Max error must be ≤1e-6**.

### End-to-End Examples
```bash
# Compile
cargo run --release -- examples/mnist.at

# Build C
cd examples
gcc -Os -flto -s -I../runtime mnist.c ../runtime/at_runtime.c -o mnist.exe -lm

# Train
./mnist.exe
# Expect: loss 2.30 → 0.30, accuracy ≥99%
```

## Pull Request Checklist

- [ ] `cargo fmt --all` passes
- [ ] `cargo clippy --all-targets --all-features -- -D warnings` passes
- [ ] `cargo test --release` passes
- [ ] `python bench/verify_autograd.py` — all ops ≤1e-6 error
- [ ] New ops have C runtime + codegen + verification test
- [ ] Documentation updated (if language change)
- [ ] Binary size check: `upx --best <binary> && ls -la <binary>.upx` — must be <100KB

## Release Process

1. Update version in `Cargo.toml` (workspace)
2. `cargo build --release` — verify cold build <2.5s
3. Run all examples end-to-end
4. Tag: `git tag v0.x.x && git push --tags`
5. GitHub Actions builds + publishes artifacts

## Issue Reporting

Include:
- OS / Rust version (`rustc --version`)
- Minimal `.at` file reproducing the issue
- Expected vs actual behavior
- `cargo build --release` output if compile error

## License

MIT — all contributions licensed under MIT.