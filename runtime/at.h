#ifndef AT_RUNTIME_H
#define AT_RUNTIME_H

#include <stdint.h>
#include <stddef.h>

// ========== SIMD CPU Feature Detection ==========
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #define AT_ARCH_X86 1
    #if defined(__AVX2__)
        #define AT_HAVE_AVX2_INTRINSICS 1
        #include <immintrin.h>
    #endif
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) || defined(_M_ARM)
    #define AT_ARCH_ARM 1
    #if defined(__ARM_NEON) || defined(__aarch64__)
        #define AT_HAVE_NEON_INTRINSICS 1
        #include <arm_neon.h>
    #endif
#endif

// Runtime-detected SIMD capabilities (set by at_simd_init())
extern int at_simd_avx2;
extern int at_simd_neon;
extern int at_simd_any;

// Initialize SIMD detection (call once at program start)
void at_simd_init(void);
int at_has_simd(void);

// Tensor Struct
typedef struct {
    float *data;
    size_t *shape;
    int32_t ndim;
} Tensor;

// Arena Allocator
typedef struct {
    void *ptr;
    size_t size;
    size_t used;
} Arena;

// Arena Ops
Arena* at_arena_new(size_t bytes);
void at_arena_free(Arena *a);
void* at_arena_alloc(Arena *a, size_t bytes);

// Forward Ops
void at_matmul(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_add(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_sub(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_mul(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_div(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_mod(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_lt(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_gt(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_le(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_ge(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_eq(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_ne(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_and(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_or(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena);
void at_relu(Tensor *inout);
void at_sigmoid(Tensor *inout);
void at_tanh(Tensor *inout);
void at_dropout(Tensor *inout, float p, Tensor *mask, Arena *arena);
void at_softmax(Tensor *inout);
void at_cross_entropy(const Tensor *y_hat, const Tensor *y, Tensor *loss);
void at_mse(const Tensor *y_hat, const Tensor *y, Tensor *loss);
void at_sum(const Tensor *in, Tensor *out);
void at_argmax(const Tensor *in, int axis, Tensor *out);
void at_argmin(const Tensor *in, int axis, Tensor *out);
void at_range(int start, int end, Tensor *out);
void at_accuracy(const Tensor *y_hat, const Tensor *y, Tensor *acc);
void at_load_csv(const char *path, Tensor *out);
void at_slice_copy(const Tensor *src, Tensor *dst, int axis, int start, int end, Arena *arena);

// ========== Quantization (INT8 / FP16) ==========
// Inference helpers. quantize_i8 returns a tensor with the same shape whose
// last data element stores the per-tensor scale (hidden, used by
// dequantize_i8). Not differentiable: intended for export/inference paths.
void at_quantize_i8(const Tensor *in, Tensor *q, Tensor *scale);
void at_dequantize_i8(const Tensor *q, const Tensor *scale, Tensor *out);
void at_dequantize_i8_auto(const Tensor *q, Tensor *out);
void at_matmul_i8(const Tensor *a, const Tensor *b, Tensor *out);
void at_round_fp16(Tensor *t);

// Backward (Autograd) Ops
void at_matmul_grad(const Tensor *grad_out, const Tensor *a, const Tensor *b, Tensor *grad_a, Tensor *grad_b, Arena *arena);
void at_relu_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in);
void at_sigmoid_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in);
void at_tanh_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in);
void at_dropout_grad(const Tensor *grad_out, const Tensor *mask, Tensor *grad_in);
void at_softmax_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in);
void at_cross_entropy_grad(const Tensor *y_hat, const Tensor *y, Tensor *grad_y_hat);
void at_mse_grad(const Tensor *y_hat, const Tensor *y, Tensor *grad_y_hat);
void at_accum_add(const Tensor *src, Tensor *dst, float scale);
void at_accum_mul(const Tensor *src, const Tensor *other, Tensor *dst);
void at_div_backward(const Tensor *g, const Tensor *a, const Tensor *b, Tensor *grad_a, Tensor *grad_b);
void at_slice_grad(const Tensor *grad_out, const Tensor *in, Tensor *grad_in, int axis, int start, int end);

// Optimizer
void at_adam_step(Tensor *param, Tensor *grad, Tensor *m, Tensor *v, int t, float lr, float beta1, float beta2, float eps);

// Model I/O
void at_model_save(const char *path, const char **names, Tensor *params, int count);
void at_model_load(const char *path, const char **names, Tensor *params, int count);

// Utility
void at_print_tensor(const Tensor *t);

#endif // AT_RUNTIME_H