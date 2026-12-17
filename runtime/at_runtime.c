#include "at.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>

Arena* at_arena_new(size_t bytes) {
    Arena* a = (Arena*)malloc(sizeof(Arena));
    a->ptr = malloc(bytes);
    a->size = bytes;
    a->used = 0;
    return a;
}

void at_arena_free(Arena *a) {
    free(a->ptr);
    free(a);
}

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

void* at_arena_alloc(Arena *a, size_t bytes) {
    size_t aligned = (bytes + 7) & ~(size_t)7;
    if (a->used + aligned > a->size) return NULL;
    void *res = (char*)a->ptr + a->used;
    a->used += aligned;
    return res;
}

// ========== FORWARD OPS ==========

void at_matmul(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t M = a->shape[0];
    size_t K = a->shape[1];
    size_t N = b->shape[1];
    
    out->data = (float*)at_arena_alloc(arena, M * N * sizeof(float));
    out->shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));
    out->shape[0] = M;
    out->shape[1] = N;
    out->ndim = 2;
    
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0;
            for (size_t k = 0; k < K; k++) {
                sum += a->data[i * K + k] * b->data[k * N + j];
            }
            out->data[i * N + j] = sum;
        }
    }
}

void at_add(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }
}

void at_sub(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }
}

void at_mul(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }
}

void at_div(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = a->data[i] / b->data[i];
    }
}

// ========== NEW OPERATORS (v0.3) ==========

void at_mod(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = fmodf(a->data[i], b->data[i]);
    }
}

void at_lt(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] < b->data[i]) ? 1.0f : 0.0f;
    }
}

void at_gt(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] > b->data[i]) ? 1.0f : 0.0f;
    }
}

void at_le(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] <= b->data[i]) ? 1.0f : 0.0f;
    }
}

void at_ge(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] >= b->data[i]) ? 1.0f : 0.0f;
    }
}

void at_eq(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] == b->data[i]) ? 1.0f : 0.0f;
    }
}

void at_ne(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] != b->data[i]) ? 1.0f : 0.0f;
    }
}

void at_and(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] != 0.0f && b->data[i] != 0.0f) ? 1.0f : 0.0f;
    }
}

void at_or(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = (a->data[i] != 0.0f || b->data[i] != 0.0f) ? 1.0f : 0.0f;
    }
}

void at_relu(Tensor *inout) {
    size_t total = 1;
    for(int i = 0; i < inout->ndim; i++) total *= inout->shape[i];
    for(size_t i = 0; i < total; i++) {
        if (inout->data[i] < 0) inout->data[i] = 0;
    }
}

void at_softmax(Tensor *inout) {
    size_t N = inout->shape[0];
    size_t C = inout->shape[1];
    for(size_t i = 0; i < N; i++) {
        float max_val = inout->data[i*C];
        for(size_t j = 1; j < C; j++) {
            if(inout->data[i*C + j] > max_val) max_val = inout->data[i*C + j];
        }
        float sum = 0;
        for(size_t j = 0; j < C; j++) {
            inout->data[i*C + j] = expf(inout->data[i*C + j] - max_val);
            sum += inout->data[i*C + j];
        }
        for(size_t j = 0; j < C; j++) {
            inout->data[i*C + j] /= sum;
        }
    }
}

void at_cross_entropy(const Tensor *y_hat, const Tensor *y, Tensor *loss) {
    size_t N = y_hat->shape[0];
    size_t C = y_hat->shape[1];
    
    // Use pre-allocated data if available, otherwise allocate
    if (loss->data == NULL) {
        loss->data = (float*)malloc(sizeof(float));
    }
    if (loss->shape == NULL) {
        loss->shape = (size_t*)malloc(sizeof(size_t));
    }
    loss->shape[0] = 1;
    loss->ndim = 1;
    
    float total_loss = 0;
    for (size_t i = 0; i < N; i++) {
        int label = (int)y->data[i];
        float prob = y_hat->data[i * C + label];
        total_loss += -logf(fmaxf(prob, 1e-12f));
    }
    loss->data[0] = total_loss / N;
}

void at_accuracy(const Tensor *y_hat, const Tensor *y, Tensor *acc) {
    size_t N = y_hat->shape[0];
    size_t C = y_hat->shape[1];
    
    // Use pre-allocated data if available, otherwise allocate
    if (acc->data == NULL) {
        acc->data = (float*)malloc(sizeof(float));
    }
    if (acc->shape == NULL) {
        acc->shape = (size_t*)malloc(sizeof(size_t));
    }
    acc->shape[0] = 1;
    acc->ndim = 1;
    
    int correct = 0;
    for (size_t i = 0; i < N; i++) {
        int label = (int)y->data[i];
        // Find argmax of y_hat[i]
        float max_val = y_hat->data[i * C];
        int pred = 0;
        for (size_t j = 1; j < C; j++) {
            if (y_hat->data[i * C + j] > max_val) {
                max_val = y_hat->data[i * C + j];
                pred = j;
            }
        }
        if (pred == label) correct++;
    }
    acc->data[0] = (float)correct / (float)N;
}

// ========== BACKWARD OPS (AUTOGRAD) ==========

void at_matmul_grad(const Tensor *grad_out, const Tensor *a, const Tensor *b, Tensor *grad_a, Tensor *grad_b, Arena *arena) {
    size_t M = a->shape[0];
    size_t K = a->shape[1];
    size_t N = b->shape[1];
    
    // Ensure gradients are allocated (accumulate pattern)
    if (grad_a->data == NULL) {
        grad_a->data = (float*)at_arena_alloc(arena, M * K * sizeof(float));
        grad_a->shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));
        grad_a->ndim = 2;
    }
    if (grad_b->data == NULL) {
        grad_b->data = (float*)at_arena_alloc(arena, K * N * sizeof(float));
        grad_b->shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));
        grad_b->ndim = 2;
    }
    
    // Zero gradients for this accumulation (they are zeroed at declaration)
    // grad_a += grad_out @ b.T  (M x K)
    for (size_t i = 0; i < M; i++) {
        for (size_t k = 0; k < K; k++) {
            float sum = 0;
            for (size_t j = 0; j < N; j++) {
                sum += grad_out->data[i * N + j] * b->data[k * N + j];
            }
            grad_a->data[i * K + k] += sum;
        }
    }
    
    // grad_b += a.T @ grad_out  (K x N)
    for (size_t k = 0; k < K; k++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0;
            for (size_t i = 0; i < M; i++) {
                sum += a->data[i * K + k] * grad_out->data[i * N + j];
            }
            grad_b->data[k * N + j] += sum;
        }
    }
}

void at_relu_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in) {
    size_t total = 1;
    for(int i = 0; i < out->ndim; i++) total *= out->shape[i];
    
    // Allocate if not already allocated
    if (grad_in->data == NULL) {
        grad_in->data = (float*)malloc(total * sizeof(float));
        memset(grad_in->data, 0, total * sizeof(float));
        grad_in->shape = out->shape;
        grad_in->ndim = out->ndim;
    }
    
    for(size_t i = 0; i < total; i++) {
        grad_in->data[i] = (out->data[i] > 0) ? grad_out->data[i] : 0;
    }
}

void at_softmax_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in) {
    size_t N = out->shape[0];
    size_t C = out->shape[1];
    
    // Use pre-allocated data if available
    if (grad_in->data == NULL) {
        grad_in->data = (float*)malloc(N * C * sizeof(float));
    }
    grad_in->shape = out->shape;
    grad_in->ndim = out->ndim;
    
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < C; j++) {
            float sum = 0;
            for (size_t k = 0; k < C; k++) {
                float delta = (j == k) ? 1.0f : 0.0f;
                sum += (delta - out->data[i * C + k]) * out->data[i * C + j] * grad_out->data[i * C + k];
            }
            grad_in->data[i * C + j] = sum;
        }
    }
}

void at_cross_entropy_grad(const Tensor *y_hat, const Tensor *y, Tensor *grad_y_hat) {
    size_t N = y_hat->shape[0];
    size_t C = y_hat->shape[1];
    
    // Allocate if not already allocated
    if (grad_y_hat->data == NULL) {
        grad_y_hat->data = (float*)malloc(N * C * sizeof(float));
        memset(grad_y_hat->data, 0, N * C * sizeof(float));
        grad_y_hat->shape = y_hat->shape;
        grad_y_hat->ndim = y_hat->ndim;
    }
    
    // dL/dy_hat = (y_hat - y_onehot) / N
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < C; j++) {
            float y_onehot = (j == (size_t)y->data[i]) ? 1.0f : 0.0f;
            grad_y_hat->data[i * C + j] = (y_hat->data[i * C + j] - y_onehot) / (float)N;
        }
    }
}

void at_slice_grad(const Tensor *grad_out, const Tensor *in, Tensor *grad_in, int axis, int start, int end) {
    // grad_in gets gradient accumulated at the slice positions
    // For simplicity, assume 2D tensor and axis=0 (row slice) or axis=1 (col slice)
    
    // Ensure grad_in is allocated with same shape as input
    size_t total = 1;
    for (int i = 0; i < in->ndim; i++) total *= in->shape[i];
    
    if (grad_in->data == NULL) {
        grad_in->data = (float*)malloc(total * sizeof(float));
        memset(grad_in->data, 0, total * sizeof(float));
        grad_in->shape = (size_t*)malloc(in->ndim * sizeof(size_t));
        for (int i = 0; i < in->ndim; i++) grad_in->shape[i] = in->shape[i];
        grad_in->ndim = in->ndim;
    }
    
    // Handle "to end" sentinel (i32::MAX)
    size_t actual_end;
    if (end == INT_MAX) {
        actual_end = (axis == 0) ? in->shape[0] : in->shape[1];
    } else {
        actual_end = (size_t)end;
    }
    size_t actual_start = (start < 0) ? 0 : (size_t)start;
    
    // Simple case: axis=0 (row slice), copy gradient to corresponding rows
    if (axis == 0 && in->ndim == 2) {
        size_t cols = in->shape[1];
        size_t slice_rows = actual_end - actual_start;
        for (size_t i = 0; i < slice_rows; i++) {
            for (size_t j = 0; j < cols; j++) {
                grad_in->data[(actual_start + i) * cols + j] += grad_out->data[i * cols + j];
            }
        }
    }
    // axis=1 (col slice)
    else if (axis == 1 && in->ndim == 2) {
        size_t rows = in->shape[0];
        size_t cols = in->shape[1];
        size_t slice_cols = actual_end - actual_start;
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < slice_cols; j++) {
                grad_in->data[i * cols + (actual_start + j)] += grad_out->data[i * slice_cols + j];
            }
        }
    }
}

void at_slice_copy(const Tensor *src, Tensor *dst, int axis, int start, int end, Arena *arena) {
    // Copy a slice from src to dst with proper striding
    // Handle "to end" sentinel (INT_MAX)
    size_t actual_end;
    if (end == INT_MAX) {
        actual_end = (axis == 0) ? src->shape[0] : src->shape[1];
    } else {
        actual_end = (size_t)end;
    }
    size_t actual_start = (start < 0) ? 0 : (size_t)start;
    
    // For row slicing, we can just alias the data (contiguous)
    // For column slicing, we need to copy with proper striding
    if (axis == 0 && src->ndim == 2) {
        // Row slice - contiguous, just adjust data pointer
        dst->data = src->data + actual_start * src->shape[1];
        dst->shape = dst->shape; // Already set by emit_shape_init
        dst->ndim = src->ndim;
        return;
    }
    
    // Column slice or other cases - need to copy
    size_t total = 1;
    for (int i = 0; i < dst->ndim; i++) total *= dst->shape[i];
    
    // Allocate only if not already allocated
    if (dst->data == NULL) {
        dst->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    }
    
    // axis=1 (col slice) - strided copy
    if (axis == 1 && src->ndim == 2) {
        size_t rows = src->shape[0];
        size_t cols = src->shape[1];
        size_t slice_cols = actual_end - actual_start;
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < slice_cols; j++) {
                dst->data[i * slice_cols + j] = src->data[i * cols + (actual_start + j)];
            }
        }
    }
    // Fallback: copy all data (for 1D or other cases)
    else {
        memcpy(dst->data, src->data, total * sizeof(float));
    }
}

// ========== OPTIMIZER ==========

void at_adam_step(Tensor *param, Tensor *grad, Tensor *m, Tensor *v, int t, float lr, float beta1, float beta2, float eps) {
    size_t total = 1;
    for(int i = 0; i < param->ndim; i++) total *= param->shape[i];
    
    // Initialize m, v if first step (zero)
    if (m->data == NULL) {
        m->data = (float*)calloc(total, sizeof(float));
        v->data = (float*)calloc(total, sizeof(float));
        m->shape = param->shape;
        v->shape = param->shape;
        m->ndim = param->ndim;
        v->ndim = param->ndim;
    }
    
    float beta1_t = powf(beta1, t);
    float beta2_t = powf(beta2, t);
    float lr_t = lr * sqrtf(1 - beta2_t) / (1 - beta1_t);
    
    for (size_t i = 0; i < total; i++) {
        m->data[i] = beta1 * m->data[i] + (1 - beta1) * grad->data[i];
        v->data[i] = beta2 * v->data[i] + (1 - beta2) * grad->data[i] * grad->data[i];
        param->data[i] -= lr_t * m->data[i] / (sqrtf(v->data[i]) + eps);
    }
}

// ========== DATA LOADER ==========

void at_load_csv(const char *path, Tensor *out) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path);
        exit(1);
    }
    
    // Large fixed buffer (65536 bytes >> 785 cols x ~22 chars per value ≈ 17KB)
    #define CSV_LINE_BUF 65536
    char line_buf[CSV_LINE_BUF];
    
    // Phase 1: Count rows and columns
    size_t rows = 0, cols = 0;
    while (fgets(line_buf, CSV_LINE_BUF, f)) {
        // Strip newline/carriage return
        size_t len = strlen(line_buf);
        while (len > 0 && (line_buf[len-1] == '\n' || line_buf[len-1] == '\r')) {
            line_buf[--len] = '\0';
        }
        
        if (rows == 0) {
            // Count commas in first line → cols = commas + 1
            size_t commas = 0;
            for (size_t i = 0; i < len; i++) {
                if (line_buf[i] == ',') commas++;
            }
            cols = commas + 1;
        }
        rows++;
    }
    rewind(f);
    
    fprintf(stderr, "at_load_csv: %zu rows, %zu cols from %s\n", rows, cols, path);
    
    out->data = (float*)malloc(rows * cols * sizeof(float));
    out->shape = (size_t*)malloc(2 * sizeof(size_t));
    out->shape[0] = rows;
    out->shape[1] = cols;
    out->ndim = 2;
    
    // Phase 2: Read data
    size_t idx = 0;
    while (fgets(line_buf, CSV_LINE_BUF, f)) {
        size_t len = strlen(line_buf);
        while (len > 0 && (line_buf[len-1] == '\n' || line_buf[len-1] == '\r')) {
            line_buf[--len] = '\0';
        }
        
        // Manual comma-separated parsing (no strtok_r dependency)
        size_t start = 0;
        for (size_t i = 0; i <= len; i++) {
            if (line_buf[i] == ',' || line_buf[i] == '\0') {
                if (idx < rows * cols) {
                    line_buf[i] = '\0';
                    out->data[idx++] = (float)atof(line_buf + start);
                }
                start = i + 1;
            }
        }
    }
    
    if (idx != rows * cols) {
        fprintf(stderr, "at_load_csv: WARNING - expected %zu values, got %zu\n", rows * cols, idx);
        for (size_t i = idx; i < rows * cols; i++) {
            out->data[i] = 0.0f;
        }
    }
    
    fclose(f);
}

// ========== MODEL I/O ==========

void at_model_save(const char *path, const char **names, Tensor *params, int count) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Failed to open %s for writing\n", path);
        return;
    }
    
    // Write count
    fwrite(&count, sizeof(int), 1, f);
    
    for (int i = 0; i < count; i++) {
        Tensor *t = &params[i];
        size_t total = 1;
        for (int j = 0; j < t->ndim; j++) total *= t->shape[j];
        
        // Write name length and name
        size_t name_len = strlen(names[i]);
        fwrite(&name_len, sizeof(size_t), 1, f);
        fwrite(names[i], sizeof(char), name_len, f);
        
        // Write shape
        fwrite(&t->ndim, sizeof(int), 1, f);
        fwrite(t->shape, sizeof(size_t), t->ndim, f);
        
        // Write data
        fwrite(t->data, sizeof(float), total, f);
    }
    
    fclose(f);
}

void at_model_load(const char *path, const char **names, Tensor *params, int count) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open %s for reading\n", path);
        return;
    }
    
    int file_count;
    fread(&file_count, sizeof(int), 1, f);
    
    for (int i = 0; i < count; i++) {
        Tensor *t = &params[i];
        
        // Read name
        size_t name_len;
        fread(&name_len, sizeof(size_t), 1, f);
        char *name = (char*)malloc(name_len + 1);
        fread(name, sizeof(char), name_len, f);
        name[name_len] = '\0';
        
        // Verify name matches
        if (strcmp(name, names[i]) != 0) {
            fprintf(stderr, "Model load: name mismatch at index %d: expected %s, got %s\n", i, names[i], name);
        }
        free(name);
        
        // Read shape
        int ndim;
        fread(&ndim, sizeof(int), 1, f);
        size_t *shape = (size_t*)malloc(ndim * sizeof(size_t));
        fread(shape, sizeof(size_t), ndim, f);
        
        // Update tensor if shape matches
        size_t total = 1;
        for (int j = 0; j < ndim; j++) total *= shape[j];
        
        if (t->ndim == ndim) {
            int match = 1;
            for (int j = 0; j < ndim; j++) {
                if (t->shape[j] != shape[j]) { match = 0; break; }
            }
            if (match) {
                fread(t->data, sizeof(float), total, f);
            } else {
                // Skip data
                fseek(f, total * sizeof(float), SEEK_CUR);
            }
        } else {
            fseek(f, total * sizeof(float), SEEK_CUR);
        }
        
        free(shape);
    }
    
    fclose(f);
}

// ========== UTILITY ==========

void at_print_tensor(const Tensor *t) {
    size_t total = 1;
    for (int i = 0; i < t->ndim; i++) total *= t->shape[i];
    
    printf("Tensor(shape=[");
    for (int i = 0; i < t->ndim; i++) {
        if (i > 0) printf(", ");
        printf("%zu", t->shape[i]);
    }
    printf("], ndim=%d):\n", t->ndim);
    
    // Print first few elements
    size_t max_print = total < 20 ? total : 20;
    for (size_t i = 0; i < max_print; i++) {
        printf("  %.6f", t->data[i]);
        if ((i + 1) % 8 == 0) printf("\n");
    }
    if (total > 20) printf("  ... (%zu more)", total - 20);
    printf("\n");
}