#ifndef AT_RUNTIME_H
#define AT_RUNTIME_H

#include <stdint.h>
#include <stddef.h>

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
void at_softmax(Tensor *inout);
void at_cross_entropy(const Tensor *y_hat, const Tensor *y, Tensor *loss);
void at_accuracy(const Tensor *y_hat, const Tensor *y, Tensor *acc);
void at_load_csv(const char *path, Tensor *out);
void at_slice_copy(const Tensor *src, Tensor *dst, int axis, int start, int end, Arena *arena);

// Backward (Autograd) Ops
void at_matmul_grad(const Tensor *grad_out, const Tensor *a, const Tensor *b, Tensor *grad_a, Tensor *grad_b, Arena *arena);
void at_relu_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in);
void at_softmax_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in);
void at_cross_entropy_grad(const Tensor *y_hat, const Tensor *y, Tensor *grad_y_hat);
void at_slice_grad(const Tensor *grad_out, const Tensor *in, Tensor *grad_in, int axis, int start, int end);

// Optimizer
void at_adam_step(Tensor *param, Tensor *grad, Tensor *m, Tensor *v, int t, float lr, float beta1, float beta2, float eps);

// Model I/O
void at_model_save(const char *path, const char **names, Tensor *params, int count);
void at_model_load(const char *path, const char **names, Tensor *params, int count);

// Utility
void at_print_tensor(const Tensor *t);

#endif // AT_RUNTIME_H