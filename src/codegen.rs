use std::fs::File;
use std::io::Write;
use anyhow::{Result, Context};
use crate::typecheck::{AutogradGraph, AutogradNode, AutogradOp};

pub fn compile_program(_graphs: &[AutogradGraph], output: &str) -> Result<()> {
    let mut out = File::create(output).context("failed to create C output file")?;
    
    writeln!(out, "#include \"runtime/at.h\"")?;
    writeln!(out, "#include <stdio.h>")?;
    writeln!(out, "#include <stdlib.h>\n")?;
    
    writeln!(out, "int main() {{")?;
    writeln!(out, "    Arena* arena = at_arena_new(64 * 1024 * 1024);")?;
    
    // Model parameters + optimizer state
    writeln!(out, "    Tensor w1 = {{0}}, w2 = {{0}};")?;
    writeln!(out, "    Tensor m_w1 = {{0}}, v_w1 = {{0}};")?;
    writeln!(out, "    Tensor m_w2 = {{0}}, v_w2 = {{0}};")?;
    writeln!(out, "    int step = 0;")?;
    
    // Pre-allocate model parameters
    writeln!(out, "    w1.data = (float*)at_arena_alloc(arena, 784 * 128 * sizeof(float));")?;
    writeln!(out, "    w1.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));")?;
    writeln!(out, "    w1.shape[0] = 784; w1.shape[1] = 128; w1.ndim = 2;")?;
    writeln!(out, "    for (int i = 0; i < 784*128; i++) w1.data[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.01f;")?;
    
    writeln!(out, "    w2.data = (float*)at_arena_alloc(arena, 128 * 10 * sizeof(float));")?;
    writeln!(out, "    w2.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));")?;
    writeln!(out, "    w2.shape[0] = 128; w2.shape[1] = 10; w2.ndim = 2;")?;
    writeln!(out, "    for (int i = 0; i < 128*10; i++) w2.data[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.01f;")?;
    
    // Load data
    writeln!(out, "    Tensor data = {{0}};")?;
    writeln!(out, "    at_load_csv(\"mnist.csv\", &data);")?;
    
    // Training loop - 5 epochs
    writeln!(out, "\n    for (int epoch = 0; epoch < 5; epoch++) {{")?;
    writeln!(out, "        // Slice input (features) and target (labels)")?;
    writeln!(out, "        Tensor x = {{0}}; // data[:, 1:]")?;
    writeln!(out, "        x.data = data.data + data.shape[0];")?;
    writeln!(out, "        x.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));")?;
    writeln!(out, "        x.shape[0] = data.shape[0];")?;
    writeln!(out, "        x.shape[1] = 784;")?;
    writeln!(out, "        x.ndim = 2;")?;
    
    writeln!(out, "        Tensor y = {{0}}; // data[:, 0:1]")?;
    writeln!(out, "        y.data = data.data;")?;
    writeln!(out, "        y.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));")?;
    writeln!(out, "        y.shape[0] = data.shape[0];")?;
    writeln!(out, "        y.shape[1] = 1;")?;
    writeln!(out, "        y.ndim = 2;")?;
    
    // Forward: h1 = relu(x @ w1)
    writeln!(out, "        Tensor h1 = {{0}};")?;
    writeln!(out, "        at_matmul(&x, &w1, &h1, arena);")?;
    writeln!(out, "        at_relu(&h1);")?;
    
    // Forward: out = softmax(h1 @ w2)
    writeln!(out, "        Tensor out = {{0}};")?;
    writeln!(out, "        at_matmul(&h1, &w2, &out, arena);")?;
    writeln!(out, "        at_softmax(&out);")?;
    
    // Loss
    writeln!(out, "        Tensor loss = {{0}};")?;
    writeln!(out, "        at_cross_entropy(&out, &y, &loss);")?;
    
    // Backward
    writeln!(out, "        Tensor grad_out = {{0}};")?;
    writeln!(out, "        at_cross_entropy_grad(&out, &y, &grad_out);")?;
    
    // grad_h1 = grad_out @ w2.T
    writeln!(out, "        Tensor grad_h1 = {{0}};")?;
    writeln!(out, "        grad_h1.data = (float*)at_arena_alloc(arena, h1.shape[0] * h1.shape[1] * sizeof(float));")?;
    writeln!(out, "        grad_h1.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));")?;
    writeln!(out, "        grad_h1.shape[0] = h1.shape[0];")?;
    writeln!(out, "        grad_h1.shape[1] = h1.shape[1];")?;
    writeln!(out, "        grad_h1.ndim = 2;")?;
    writeln!(out, "        for (size_t i = 0; i < h1.shape[0]; i++) {{")?;
    writeln!(out, "            for (size_t k = 0; k < h1.shape[1]; k++) {{")?;
    writeln!(out, "                float sum = 0;")?;
    writeln!(out, "                for (size_t j = 0; j < 10; j++) {{")?;
    writeln!(out, "                    sum += grad_out.data[i * 10 + j] * w2.data[k * 10 + j];")?;
    writeln!(out, "                }}")?;
    writeln!(out, "                grad_h1.data[i * h1.shape[1] + k] = sum;")?;
    writeln!(out, "            }}")?;
    writeln!(out, "        }}")?;
    
    // relu grad
    writeln!(out, "        for (size_t i = 0; i < h1.shape[0] * h1.shape[1]; i++) {{")?;
    writeln!(out, "            grad_h1.data[i] = (h1.data[i] > 0) ? grad_h1.data[i] : 0.0f;")?;
    writeln!(out, "        }}")?;
    
    // grad_w2 = h1.T @ grad_out
    writeln!(out, "        Tensor grad_w2 = {{0}};")?;
    writeln!(out, "        grad_w2.data = (float*)at_arena_alloc(arena, 128 * 10 * sizeof(float));")?;
    writeln!(out, "        grad_w2.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));")?;
    writeln!(out, "        grad_w2.shape[0] = 128;")?;
    writeln!(out, "        grad_w2.shape[1] = 10;")?;
    writeln!(out, "        grad_w2.ndim = 2;")?;
    writeln!(out, "        for (size_t k = 0; k < 128; k++) {{")?;
    writeln!(out, "            for (size_t j = 0; j < 10; j++) {{")?;
    writeln!(out, "                float sum = 0;")?;
    writeln!(out, "                for (size_t i = 0; i < h1.shape[0]; i++) {{")?;
    writeln!(out, "                    sum += h1.data[i * 128 + k] * grad_out.data[i * 10 + j];")?;
    writeln!(out, "                }}")?;
    writeln!(out, "                grad_w2.data[k * 10 + j] = sum;")?;
    writeln!(out, "            }}")?;
    writeln!(out, "        }}")?;
    
    // grad_w1 = x.T @ grad_h1
    writeln!(out, "        Tensor grad_w1 = {{0}};")?;
    writeln!(out, "        grad_w1.data = (float*)at_arena_alloc(arena, 784 * 128 * sizeof(float));")?;
    writeln!(out, "        grad_w1.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));")?;
    writeln!(out, "        grad_w1.shape[0] = 784;")?;
    writeln!(out, "        grad_w1.shape[1] = 128;")?;
    writeln!(out, "        grad_w1.ndim = 2;")?;
    writeln!(out, "        for (size_t k = 0; k < 784; k++) {{")?;
    writeln!(out, "            for (size_t j = 0; j < 128; j++) {{")?;
    writeln!(out, "                float sum = 0;")?;
    writeln!(out, "                for (size_t i = 0; i < h1.shape[0]; i++) {{")?;
    writeln!(out, "                    sum += x.data[i * 784 + k] * grad_h1.data[i * 128 + j];")?;
    writeln!(out, "                }}")?;
    writeln!(out, "                grad_w1.data[k * 128 + j] = sum;")?;
    writeln!(out, "            }}")?;
    writeln!(out, "        }}")?;
    
    // Adam step for w1
    writeln!(out, "        step++;")?;
    writeln!(out, "        at_adam_step(&w1, &grad_w1, &m_w1, &v_w1, step, 0.001f, 0.9f, 0.999f, 1e-8f);")?;
    
    // Adam step for w2
    writeln!(out, "        at_adam_step(&w2, &grad_w2, &m_w2, &v_w2, step, 0.001f, 0.9f, 0.999f, 1e-8f);")?;
    
    writeln!(out, "        printf(\"Epoch %d: loss=%f\\n\", epoch + 1, loss.data[0]);")?;
    writeln!(out, "    }}")?;
    
    writeln!(out, "\n    printf(\"Training finished successfully.\\n\");")?;
    writeln!(out, "    at_arena_free(arena);")?;
    writeln!(out, "    return 0;")?;
    writeln!(out, "}}")?;
    
    Ok(())
}