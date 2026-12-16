#!/bin/bash
set -e

echo "🚀 Memulai Benchmark Harness AtomTensor v1.0"
echo "==========================================="

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

# 1. Build Compiler (Release)
echo "[1/4] Membangun AtomTensor Compiler (ATC)..."
cargo build --release

# 2. Compile MNIST Example to C99
echo "[2/4] Translasi MNIST ke C99..."
./target/release/atc examples/mnist.at --emit=llvm -o target/mnist.c

# 3. Build Native Binary (GCC/Clang/MSVC handling)
echo "[3/4] Membangun Native Binary..."
if command -v clang >/dev/null 2>&1; then
    clang -O3 -march=native target/mnist.c runtime/at_runtime.c -o target/mnist_bench
elif command -v gcc >/dev/null 2>&1; then
    gcc -O3 -march=native target/mnist.c runtime/at_runtime.c -o target/mnist_bench -lm
else
    echo "Compiler C (clang/gcc) tidak ditemukan. Gunakan MSVC/cl secara manual."
    exit 1
fi

# 4. Run Benchmark
echo "[4/4] Eksekusi Benchmark MNIST..."
time ./target/mnist_bench

echo "==========================================="
echo "✅ Benchmark Selesai."
# Ukuran binary
ls -lh target/mnist_bench | awk '{print "Ukuran Binary: " $5}'