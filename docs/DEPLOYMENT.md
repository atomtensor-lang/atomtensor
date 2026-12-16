# Deployment Guide

AtomTensor produces **standalone C99 binaries** that run anywhere.

## Target Platforms

| Platform | Compiler | Command | Output |
|----------|----------|---------|--------|
| **Windows x64** | MinGW-w64 | `x86_64-w64-mingw32-gcc -Os -flto -s` | `.exe` (68 KB) |
| **Linux x64** | GCC | `gcc -Os -flto -s` | `a.out` (~65 KB) |
| **Linux ARM64** | GCC | `aarch64-linux-gnu-gcc -Os -flto -s` | `a.out` (~70 KB) |
| **macOS x64/ARM64** | Clang | `clang -Os -flto -s` | `a.out` (~65 KB) |
| **WASM (browser)** | wasi-sdk | `clang --target=wasm32-wasi -Os -flto` | `.wasm` (~45 KB) |
| **Bare Metal** | ARM GCC | `arm-none-eabi-gcc -Os -flto` | `.elf` (~60 KB) |

## Build Commands

### Windows (MinGW-w64)
```bash
# Install: winget install BrechtSanders.WinLibs.POSIX.UCRT
# Or download from winlibs.com

x86_64-w64-mingw32-gcc -Os -flto -s \
  -I. examples/mnist.c runtime/at_runtime.c \
  -o examples/mnist.exe -lm
```

### Linux (Native)
```bash
gcc -Os -flto -s \
  -I. examples/mnist.c runtime/at_runtime.c \
  -o examples/mnist -lm
```

### Cross-compile Linux ARM64 (e.g., Raspberry Pi)
```bash
# Install: sudo apt install gcc-aarch64-linux-gnu
aarch64-linux-gnu-gcc -Os -flto -s \
  -I. examples/mnist.c runtime/at_runtime.c \
  -o examples/mnist_arm64 -lm
```

### WASM (wasi-sdk)
```bash
# Install: https://github.com/WebAssembly/wasi-sdk/releases
/opt/wasi-sdk/bin/clang --target=wasm32-wasi -Os -flto \
  -I. examples/mnist.c runtime/at_runtime.c \
  -o examples/mnist.wasm -lm

# Run with wasmtime:
wasmtime examples/mnist.wasm
```

### Embedded (ARM Cortex-M, e.g., STM32)
```bash
# Install: arm-none-eabi-gcc
arm-none-eabi-gcc -Os -flto -s -mcpu=cortex-m4 -mfloat-abi=hard -mfpu=fpv4-sp-d16 \
  -I. examples/mnist.c runtime/at_runtime.c \
  -o examples/mnist.elf -lm -specs=nosys.specs

# Flash with openocd / st-flash
```

## Memory Configuration

Default arena: **64 MB**. Adjust in generated C:

```c
// For embedded (e.g., 256 KB RAM):
Arena* arena = at_arena_new(200 * 1024);  // 200 KB arena

// For server (large batches):
Arena* arena = at_arena_new(512 * 1024 * 1024);  // 512 MB
```

## Binary Size Optimization

| Flag | Effect | Size Reduction |
|------|--------|----------------|
| `-Os` | Optimize for size | ~30% |
| `-flto` | Link-time optimization | ~20% |
| `-s` | Strip symbols | ~40% |
| `-fno-unwind-tables` | No exception tables | ~5% |
| `-fno-asynchronous-unwind-tables` | No async unwind | ~3% |

**Combined**: `gcc -Os -flto -s -fno-unwind-tables -fno-asynchronous-unwind-tables`

## Model Serialization

### Save (after training)
```atomtensor
save(m, "model.atbin")
```
Produces binary file with:
```
[magic: 4 bytes][version: 1 byte][param_count: 4 bytes]
[name_len: 4 bytes][name][shape_len: 4 bytes][shape...][data...]
...repeat for each param...
```

### Load (for inference)
```atomtensor
infer():
    m = MnistNet()
    load(m, "model.atbin")
    y_hat = m.forward(x)
    return y_hat
```

### C API
```c
// Save
const char* names[] = {"w1", "w2"};
Tensor params[] = {w1, w2};
at_model_save("model.atbin", names, params, 2);

// Load
at_model_load("model.atbin", names, params, 2);
```

## Inference-Only Deployment

Use `infer` keyword to **exclude autograd** from binary:

```atomtensor
model MnistNet:
    w1: Tensor[f32, (784, 128)]
    w2: Tensor[f32, (128, 10)]

    forward(x: Tensor[f32, (N, 784)]) -> Tensor[f32, (N, 10)]:
        h1 = relu(x @ w1)
        out = softmax(h1 @ w2)
        return out

infer():
    m = MnistNet()
    load(m, "mnist.atbin")
    
    # Load single sample
    x = load_csv("sample.csv")[:, 1:]
    y_hat = m.forward(x)
    print(y_hat)
```

**Generated binary: ~45 KB** (no backward passes, no optimizer)

## CI/CD Integration

### GitHub Actions (Linux build)
```yaml
# .github/workflows/build.yml
name: Build
on: [push, pull_request]
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
      - run: cargo build --release
      - run: |
          gcc -Os -flto -s -I. examples/mnist.c runtime/at_runtime.c -o mnist -lm
          ./mnist
      - run: python bench/verify_autograd.py
```

### GitHub Actions (Windows build)
```yaml
- name: Setup MinGW
  uses: egor-tensin/setup-mingw@v2
  with:
    platform: x64
- run: |
    x86_64-w64-mingw32-gcc -Os -flto -s -I. examples/mnist.c runtime/at_runtime.c -o mnist.exe -lm
    ./mnist.exe
```

## Distribution

### Single Binary Distribution
```bash
# Build release
cargo build --release
cp target/release/atc /usr/local/bin/  # or package

# User only needs: atc + runtime/at.h + runtime/at_runtime.c + C compiler
```

### Docker (for reproducible builds)
```dockerfile
# Dockerfile
FROM rust:1.75-slim as builder
WORKDIR /app
COPY . .
RUN cargo build --release

FROM gcc:13-slim
COPY --from=builder /app/target/release/atc /usr/local/bin/
COPY --from=builder /app/runtime /opt/atomtensor/runtime
COPY --from=builder /app/examples /opt/atomtensor/examples
WORKDIR /opt/atomtensor
ENTRYPOINT ["atc"]
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `Failed to open mnist.csv` | Run from `examples/` directory where CSV exists |
| `undefined reference to 'at_matmul'` | Link with `runtime/at_runtime.c` |
| `Arena allocation failed` | Increase arena size in generated C |
| `Segfault in matmul` | Check shape compatibility (K dims must match) |
| `WASM: import not found` | Use `-mexec-model=reactor` for WASI |

## Performance Tuning

1. **Batch size**: Larger batches → better memory efficiency
2. **Arena size**: Match to available RAM (default 64MB)
3. **Compiler flags**: `-O3` for speed, `-Os` for size
4. **SIMD**: Add `#pragma GCC target("avx2")` for x86 (v0.3)
