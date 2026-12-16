#include "at.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>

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
    size_t aligned = (bytes + 7) & ~7;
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

void at_add(const Tensor *a, const Tensor *b, Tensor *out) {
    size_t total = 1;
    for(int i = 0; i < a->ndim; i++) total *= a->shape[i];
    
    out->data = (float*)malloc(total * sizeof(float));
    out->shape = a->shape;
    out->ndim = a->ndim;
    
    for(size_t i = 0; i < total; i++) {
        out->data[i] = a->data[i] + b->data[i];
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
    
    loss->data = (float*)malloc(sizeof(float));
    loss->shape = (size_t*)malloc(sizeof(size_t));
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

// ========== BACKWARD OPS (AUTOGRAD) ==========

void at_matmul_grad(const Tensor *grad_out, const Tensor *a, const Tensor *b, Tensor *grad_a, Tensor *grad_b, Arena *arena) {
    size_t M = a->shape[0];
    size_t K = a->shape[1];
    size_t N = b->shape[1];
    
    // grad_a = grad_out @ b.T  (M x K)
    grad_a->data = (float*)at_arena_alloc(arena, M * K * sizeof(float));
    grad_a->shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));
    grad_a->shape[0] = M;
    grad_a->shape[1] = K;
    grad_a->ndim = 2;
    
    for (size_t i = 0; i < M; i++) {
        for (size_t k = 0; k < K; k++) {
            float sum = 0;
            for (size_t j = 0; j < N; j++) {
                sum += grad_out->data[i * N + j] * b->data[k * N + j];
            }
            grad_a->data[i * K + k] = sum;
        }
    }
    
    // grad_b = a.T @ grad_out  (K x N)
    grad_b->data = (float*)at_arena_alloc(arena, K * N * sizeof(float));
    grad_b->shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));
    grad_b->shape[0] = K;
    grad_b->shape[1] = N;
    grad_b->ndim = 2;
    
    for (size_t k = 0; k < K; k++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0;
            for (size_t i = 0; i < M; i++) {
                sum += a->data[i * K + k] * grad_out->data[i * N + j];
            }
            grad_b->data[k * N + j] = sum;
        }
    }
}

void at_relu_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in) {
    size_t total = 1;
    for(int i = 0; i < out->ndim; i++) total *= out->shape[i];
    
    grad_in->data = (float*)malloc(total * sizeof(float));
    grad_in->shape = out->shape;
    grad_in->ndim = out->ndim;
    
    for(size_t i = 0; i < total; i++) {
        grad_in->data[i] = (out->data[i] > 0) ? grad_out->data[i] : 0;
    }
}

void at_softmax_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in) {
    size_t N = out->shape[0];
    size_t C = out->shape[1];
    
    grad_in->data = (float*)malloc(N * C * sizeof(float));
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
    
    grad_y_hat->data = (float*)malloc(N * C * sizeof(float));
    grad_y_hat->shape = y_hat->shape;
    grad_y_hat->ndim = y_hat->ndim;
    
    // dL/dy_hat = (y_hat - y_onehot) / N
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < C; j++) {
            float y_onehot = (j == (size_t)y->data[i]) ? 1.0f : 0.0f;
            grad_y_hat->data[i * C + j] = (y_hat->data[i * C + j] - y_onehot) / (float)N;
        }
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