#include "at.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>

// ========== SIMD Runtime State ==========
int at_simd_avx2 = 0;
int at_simd_neon = 0;
int at_simd_any = 0;

// CPUID helper (x86)
#if defined(AT_ARCH_X86)
static void cpuid(int info[4], int leaf) {
#if defined(_MSC_VER)
    __cpuid(info, leaf);
#else
    __asm__ __volatile__("cpuid"
        : "=a"(info[0]), "=b"(info[1]), "=c"(info[2]), "=d"(info[3])
        : "a"(leaf), "c"(0));
#endif
}
static int xsupports_avx2(void) {
    int info[4];
    cpuid(info, 1);
    if (!(info[3] & (1 << 26))) return 0; // AVX not present
    cpuid(info, 7);
    return (info[1] & (1 << 5)) != 0; // AVX2 bit in EBX
}
#endif

void at_simd_init(void) {
#if defined(AT_ARCH_X86)
    at_simd_avx2 = xsupports_avx2();
#elif defined(AT_ARCH_ARM) && defined(AT_HAVE_NEON_INTRINSICS)
    at_simd_neon = 1;
#endif
    at_simd_any = at_simd_avx2 || at_simd_neon;
}

int at_has_simd(void) {
    return at_simd_any;
}

// ========== SIMD KERNELS (element-wise, contiguous) ==========

#if defined(AT_HAVE_AVX2_INTRINSICS)
static void vec_add_avx2(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
    }
    for (; i < n; i++) out[i] = a[i] + b[i];
}
static void vec_sub_avx2(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_sub_ps(va, vb));
    }
    for (; i < n; i++) out[i] = a[i] - b[i];
}
static void vec_mul_avx2(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(va, vb));
    }
    for (; i < n; i++) out[i] = a[i] * b[i];
}
static void vec_div_avx2(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_div_ps(va, vb));
    }
    for (; i < n; i++) out[i] = a[i] / b[i];
}
static void vec_mod_avx2(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 quot = _mm256_div_ps(va, vb);
        __m256 trunc = _mm256_round_ps(quot, _MM_FROUND_TO_ZERO);
        __m256 result = _mm256_sub_ps(va, _mm256_mul_ps(trunc, vb));
        _mm256_storeu_ps(out + i, result);
    }
    for (; i < n; i++) out[i] = fmodf(a[i], b[i]);
}
#endif

#if defined(AT_HAVE_NEON_INTRINSICS)
static void vec_add_neon(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        vst1q_f32(out + i, vaddq_f32(va, vb));
    }
    for (; i < n; i++) out[i] = a[i] + b[i];
}
static void vec_sub_neon(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        vst1q_f32(out + i, vsubq_f32(va, vb));
    }
    for (; i < n; i++) out[i] = a[i] - b[i];
}
static void vec_mul_neon(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 3 < n; i += 8) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        vst1q_f32(out + i, vmulq_f32(va, vb));
        float32x4_t va2 = vld1q_f32(a + i + 4);
        float32x4_t vb2 = vld1q_f32(b + i + 4);
        vst1q_f32(out + i + 4, vmulq_f32(va2, vb2));
    }
    for (; i < n; i++) out[i] = a[i] * b[i];
}
static void vec_div_neon(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        vst1q_f32(out + i, vdivq_f32(va, vb));
    }
    for (; i < n; i++) out[i] = a[i] / b[i];
}
static void vec_mod_neon(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i < n; i++) out[i] = fmodf(a[i], b[i]);
}
#endif

// Dispatch wrappers
static void vec_add(const float *a, const float *b, float *out, size_t n) {
#if defined(AT_HAVE_AVX2_INTRINSICS)
    if (at_simd_avx2) { vec_add_avx2(a, b, out, n); return; }
#endif
#if defined(AT_HAVE_NEON_INTRINSICS)
    if (at_simd_neon) { vec_add_neon(a, b, out, n); return; }
#endif
    for (size_t i = 0; i < n; i++) out[i] = a[i] + b[i];
}
static void vec_sub(const float *a, const float *b, float *out, size_t n) {
#if defined(AT_HAVE_AVX2_INTRINSICS)
    if (at_simd_avx2) { vec_sub_avx2(a, b, out, n); return; }
#endif
#if defined(AT_HAVE_NEON_INTRINSICS)
    if (at_simd_neon) { vec_sub_neon(a, b, out, n); return; }
#endif
    for (size_t i = 0; i < n; i++) out[i] = a[i] - b[i];
}
static void vec_mul(const float *a, const float *b, float *out, size_t n) {
#if defined(AT_HAVE_AVX2_INTRINSICS)
    if (at_simd_avx2) { vec_mul_avx2(a, b, out, n); return; }
#endif
#if defined(AT_HAVE_NEON_INTRINSICS)
    if (at_simd_neon) { vec_mul_neon(a, b, out, n); return; }
#endif
    for (size_t i = 0; i < n; i++) out[i] = a[i] * b[i];
}
static void vec_div(const float *a, const float *b, float *out, size_t n) {
#if defined(AT_HAVE_AVX2_INTRINSICS)
    if (at_simd_avx2) { vec_div_avx2(a, b, out, n); return; }
#endif
#if defined(AT_HAVE_NEON_INTRINSICS)
    if (at_simd_neon) { vec_div_neon(a, b, out, n); return; }
#endif
    for (size_t i = 0; i < n; i++) out[i] = a[i] / b[i];
}
static void vec_mod(const float *a, const float *b, float *out, size_t n) {
#if defined(AT_HAVE_AVX2_INTRINSICS)
    if (at_simd_avx2) { vec_mod_avx2(a, b, out, n); return; }
#endif
#if defined(AT_HAVE_NEON_INTRINSICS)
    if (at_simd_neon) { vec_mod_neon(a, b, out, n); return; }
#endif
    for (size_t i = 0; i < n; i++) out[i] = fmodf(a[i], b[i]);
}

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

// ========== Broadcasting helpers (numpy-style, right-aligned) ==========
#define AT_MAX_NDIM 8

static size_t at_numel(const Tensor *t) {
    size_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}

// Compute the broadcast output shape (right-aligned). Returns 0 on incompatible shapes.
static int at_broadcast_shape(const Tensor *a, const Tensor *b, size_t *out, int *out_ndim) {
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    if (ndim > AT_MAX_NDIM) return 0;
    for (int i = 0; i < ndim; i++) {
        int ai = i - (ndim - a->ndim);
        int bi = i - (ndim - b->ndim);
        size_t da = (ai >= 0) ? a->shape[ai] : 1;
        size_t db = (bi >= 0) ? b->shape[bi] : 1;
        if (da == db) out[i] = da;
        else if (da == 1) out[i] = db;
        else if (db == 1) out[i] = da;
        else return 0;
    }
    *out_ndim = ndim;
    return 1;
}

typedef struct {
    const float *data;
    int ndim;
    size_t shape[AT_MAX_NDIM];   // broadcast shape
    size_t ishape[AT_MAX_NDIM];  // operand shape (1-padded, right-aligned)
    size_t istride[AT_MAX_NDIM];
} ATBroadcast;

static void at_bcast_init(const Tensor *t, int ndim, const size_t *bshape, ATBroadcast *v) {
    v->data = t->data;
    v->ndim = ndim;
    int pad = ndim - t->ndim;
    size_t st = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        int src = i - pad;
        if (src >= 0) {
            v->ishape[i] = t->shape[src];
            v->istride[i] = st;
            st *= t->shape[src];
        } else {
            v->ishape[i] = 1;
            v->istride[i] = 0;
        }
        v->shape[i] = bshape[i];
    }
}

static float at_bcast_get(const ATBroadcast *v, size_t idx) {
    size_t rem = idx, off = 0;
    for (int i = v->ndim - 1; i >= 0; i--) {
        size_t c = rem % v->shape[i];
        rem /= v->shape[i];
        size_t ic = (v->ishape[i] == 1) ? 0 : c;
        off += ic * v->istride[i];
    }
    return v->data[off];
}

// Element-wise binary op with broadcasting. Fast path (identical shapes) uses the
// SIMD vec_* kernel; otherwise iterates the broadcast output with stride mapping.
static void at_elem_binop(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena,
                          void (*vec)(float *, float *, float *, size_t),
                          void (*scalar)(float, float, float *)) {
    size_t bshape[AT_MAX_NDIM];
    int ndim = 0;
    if (!at_broadcast_shape(a, b, bshape, &ndim)) {
        // Incompatible shapes: fall back to a's shape (typechecker should prevent this).
        ndim = a->ndim;
        for (int i = 0; i < ndim; i++) bshape[i] = a->shape[i];
    }
    size_t total = 1;
    for (int i = 0; i < ndim; i++) total *= bshape[i];

    int same = (a->ndim == b->ndim);
    if (same) {
        for (int i = 0; i < ndim; i++) {
            if (a->shape[i] != b->shape[i]) { same = 0; break; }
        }
    }

    if (same) {
        out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
        out->shape = a->shape;
        out->ndim = a->ndim;
        vec(a->data, b->data, out->data, total);
    } else {
        ATBroadcast va, vb;
        at_bcast_init(a, ndim, bshape, &va);
        at_bcast_init(b, ndim, bshape, &vb);
        out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
        out->shape = (size_t*)at_arena_alloc(arena, ndim * sizeof(size_t));
        for (int i = 0; i < ndim; i++) out->shape[i] = bshape[i];
        out->ndim = ndim;
        for (size_t i = 0; i < total; i++) {
            float x = at_bcast_get(&va, i);
            float y = at_bcast_get(&vb, i);
            scalar(x, y, &out->data[i]);
        }
    }
}

static void at_sc_add(float x, float y, float *o) { *o = x + y; }
static void at_sc_sub(float x, float y, float *o) { *o = x - y; }
static void at_sc_mul(float x, float y, float *o) { *o = x * y; }
static void at_sc_div(float x, float y, float *o) { *o = x / (y + 1e-12f); }
static void at_sc_mod(float x, float y, float *o) { *o = fmodf(x, y + 1e-12f); }
static void at_sc_lt(float x, float y, float *o) { *o = (x < y) ? 1.0f : 0.0f; }
static void at_sc_gt(float x, float y, float *o) { *o = (x > y) ? 1.0f : 0.0f; }
static void at_sc_le(float x, float y, float *o) { *o = (x <= y) ? 1.0f : 0.0f; }
static void at_sc_ge(float x, float y, float *o) { *o = (x >= y) ? 1.0f : 0.0f; }
static void at_sc_eq(float x, float y, float *o) { *o = (x == y) ? 1.0f : 0.0f; }
static void at_sc_ne(float x, float y, float *o) { *o = (x != y) ? 1.0f : 0.0f; }
static void at_sc_and(float x, float y, float *o) { *o = (x != 0.0f && y != 0.0f) ? 1.0f : 0.0f; }
static void at_sc_or(float x, float y, float *o) { *o = (x != 0.0f || y != 0.0f) ? 1.0f : 0.0f; }

static int at_same_shape(const Tensor *a, const Tensor *b) {
    if (a->ndim != b->ndim) return 0;
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i]) return 0;
    }
    return 1;
}

// Materialize both operands to the common broadcast shape in the arena.
static void at_broadcast_both(const Tensor *a, const Tensor *b, Tensor *oa, Tensor *ob, Arena *arena) {
    size_t bshape[AT_MAX_NDIM];
    int ndim = 0;
    if (!at_broadcast_shape(a, b, bshape, &ndim)) {
        ndim = a->ndim;
        for (int i = 0; i < ndim; i++) bshape[i] = a->shape[i];
    }
    size_t total = 1;
    for (int i = 0; i < ndim; i++) total *= bshape[i];

    oa->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    oa->shape = (size_t*)at_arena_alloc(arena, ndim * sizeof(size_t));
    for (int i = 0; i < ndim; i++) oa->shape[i] = bshape[i];
    oa->ndim = ndim;

    ob->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    ob->shape = (size_t*)at_arena_alloc(arena, ndim * sizeof(size_t));
    for (int i = 0; i < ndim; i++) ob->shape[i] = bshape[i];
    ob->ndim = ndim;

    ATBroadcast va, vb;
    at_bcast_init(a, ndim, bshape, &va);
    at_bcast_init(b, ndim, bshape, &vb);
    for (size_t i = 0; i < total; i++) {
        oa->data[i] = at_bcast_get(&va, i);
        ob->data[i] = at_bcast_get(&vb, i);
    }
}

#define AT_BINOP_BROADCAST(NAME, VEC)                                          \
    void NAME(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {   \
        if (!at_same_shape(a, b)) {                                            \
            Tensor aa = {0}, bb = {0};                                         \
            at_broadcast_both(a, b, &aa, &bb, arena);                          \
            size_t total = at_numel(&aa);                                      \
            out->data = (float*)at_arena_alloc(arena, total * sizeof(float)); \
            out->shape = aa.shape;                                            \
            out->ndim = aa.ndim;                                              \
            VEC(aa.data, bb.data, out->data, total);                          \
            return;                                                           \
        }                                                                     \
        size_t total = 1;                                                     \
        for (int i = 0; i < a->ndim; i++) total *= a->shape[i];                \
        out->data = (float*)at_arena_alloc(arena, total * sizeof(float));     \
        out->shape = a->shape;                                                \
        out->ndim = a->ndim;                                                  \
        VEC(a->data, b->data, out->data, total);                              \
    }

AT_BINOP_BROADCAST(at_add, vec_add)
AT_BINOP_BROADCAST(at_sub, vec_sub)
AT_BINOP_BROADCAST(at_mul, vec_mul)
AT_BINOP_BROADCAST(at_div, vec_div)
AT_BINOP_BROADCAST(at_mod, vec_mod)

static void at_cmp_binop(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena,
                         void (*scalar)(float, float, float *)) {
    if (at_same_shape(a, b)) {
        size_t total = at_numel(a);
        out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
        out->shape = a->shape;
        out->ndim = a->ndim;
        for (size_t i = 0; i < total; i++) scalar(a->data[i], b->data[i], &out->data[i]);
        return;
    }
    Tensor aa = {0}, bb = {0};
    at_broadcast_both(a, b, &aa, &bb, arena);
    size_t total = at_numel(&aa);
    out->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    out->shape = aa.shape;
    out->ndim = aa.ndim;
    for (size_t i = 0; i < total; i++) scalar(aa.data[i], bb.data[i], &out->data[i]);
}

void at_lt(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_lt);
}

void at_gt(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_gt);
}

void at_le(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_le);
}

void at_ge(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_ge);
}

void at_eq(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_eq);
}

void at_ne(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_ne);
}

void at_and(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_and);
}

void at_or(const Tensor *a, const Tensor *b, Tensor *out, Arena *arena) {
    at_cmp_binop(a, b, out, arena, at_sc_or);
}
void at_relu(Tensor *inout) {
    size_t total = 1;
    for(int i = 0; i < inout->ndim; i++) total *= inout->shape[i];
    for(size_t i = 0; i < total; i++) {
        if (inout->data[i] < 0) inout->data[i] = 0;
    }
}

void at_sigmoid(Tensor *inout) {
    size_t total = 1;
    for(int i = 0; i < inout->ndim; i++) total *= inout->shape[i];
    for(size_t i = 0; i < total; i++) {
        inout->data[i] = 1.0f / (1.0f + expf(-inout->data[i]));
    }
}

void at_tanh(Tensor *inout) {
    size_t total = 1;
    for(int i = 0; i < inout->ndim; i++) total *= inout->shape[i];
    for(size_t i = 0; i < total; i++) {
        inout->data[i] = tanhf(inout->data[i]);
    }
}

void at_dropout(Tensor *inout, float p, Tensor *mask, Arena *arena) {
    // Inverted dropout: scale kept elements by 1/(1-p) so expected value is preserved.
    // mask stores the scaled mask (1/(1-p) for kept, 0 for dropped) so backward
    // only needs element-wise multiply by mask.
    size_t total = 1;
    for(int i = 0; i < inout->ndim; i++) total *= inout->shape[i];
    
    // Allocate mask if needed
    if (mask->data == NULL) {
        mask->data = (float*)at_arena_alloc(arena, total * sizeof(float));
    }
    if (mask->shape == NULL) {
        mask->shape = (size_t*)at_arena_alloc(arena, inout->ndim * sizeof(size_t));
        for(int i = 0; i < inout->ndim; i++) mask->shape[i] = inout->shape[i];
        mask->ndim = inout->ndim;
    }
    
    float keep_prob = 1.0f - p;
    float scale = (keep_prob > 0.0f) ? (1.0f / keep_prob) : 0.0f;
    
    for(size_t i = 0; i < total; i++) {
        float m = ((float)rand() / (float)RAND_MAX) < keep_prob ? scale : 0.0f;
        mask->data[i] = m;
        inout->data[i] *= m;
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

void at_mse(const Tensor *y_hat, const Tensor *y, Tensor *loss) {
    size_t N = y_hat->shape[0];
    size_t C = y_hat->shape[1];
    if (loss->data == NULL) loss->data = (float*)malloc(sizeof(float));
    if (loss->shape == NULL) loss->shape = (size_t*)malloc(sizeof(size_t));
    loss->shape[0] = 1;
    loss->ndim = 1;
    float total = 0;
    for (size_t i = 0; i < N; i++)
        for (size_t j = 0; j < C; j++) {
            float d = y_hat->data[i * C + j] - y->data[i * C + j];
            total += d * d;
        }
    loss->data[0] = total / (float)(N * C);
}

void at_sum(const Tensor *in, Tensor *out) {
    size_t total = 1;
    for (int i = 0; i < in->ndim; i++) total *= in->shape[i];
    if (out->data == NULL) out->data = (float*)malloc(sizeof(float));
    if (out->shape == NULL) out->shape = (size_t*)malloc(sizeof(size_t));
    out->shape[0] = 1;
    out->ndim = 1;
    float s = 0;
    for (size_t i = 0; i < total; i++) s += in->data[i];
    out->data[0] = s;
}

void at_argmax(const Tensor *in, int axis, Tensor *out) {
    size_t N = in->shape[0];
    size_t C = in->shape[1];
    if (out->data == NULL) out->data = (float*)malloc(N * sizeof(float));
    if (out->shape == NULL) out->shape = (size_t*)malloc(sizeof(size_t));
    out->shape[0] = N;
    out->ndim = 1;
    for (size_t i = 0; i < N; i++) {
        int best = 0;
        for (size_t j = 1; j < C; j++)
            if (in->data[i * C + j] > in->data[i * C + best]) best = (int)j;
        out->data[i] = (float)best;
    }
}

void at_argmin(const Tensor *in, int axis, Tensor *out) {
    size_t N = in->shape[0];
    size_t C = in->shape[1];
    if (out->data == NULL) out->data = (float*)malloc(N * sizeof(float));
    if (out->shape == NULL) out->shape = (size_t*)malloc(sizeof(size_t));
    out->shape[0] = N;
    out->ndim = 1;
    for (size_t i = 0; i < N; i++) {
        int best = 0;
        for (size_t j = 1; j < C; j++)
            if (in->data[i * C + j] < in->data[i * C + best]) best = (int)j;
        out->data[i] = (float)best;
    }
}

void at_range(int start, int end, Tensor *out) {
    size_t n = (size_t)(end - start);
    if (out->data == NULL) out->data = (float*)malloc(n * sizeof(float));
    if (out->shape == NULL) out->shape = (size_t*)malloc(sizeof(size_t));
    out->shape[0] = n;
    out->ndim = 1;
    for (size_t i = 0; i < n; i++) out->data[i] = (float)(start + (int)i);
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

void at_sigmoid_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in) {
    size_t total = 1;
    for(int i = 0; i < out->ndim; i++) total *= out->shape[i];
    if (grad_in->data == NULL) {
        grad_in->data = (float*)malloc(total * sizeof(float));
        memset(grad_in->data, 0, total * sizeof(float));
        grad_in->shape = out->shape;
        grad_in->ndim = out->ndim;
    }
    for(size_t i = 0; i < total; i++) {
        float s = out->data[i];
        grad_in->data[i] = grad_out->data[i] * s * (1.0f - s);
    }
}

void at_tanh_grad(const Tensor *grad_out, const Tensor *out, Tensor *grad_in) {
    size_t total = 1;
    for(int i = 0; i < out->ndim; i++) total *= out->shape[i];
    if (grad_in->data == NULL) {
        grad_in->data = (float*)malloc(total * sizeof(float));
        memset(grad_in->data, 0, total * sizeof(float));
        grad_in->shape = out->shape;
        grad_in->ndim = out->ndim;
    }
    // d/dx tanh(x) = 1 - tanh(x)^2 = 1 - out^2
    for(size_t i = 0; i < total; i++) {
        float t = out->data[i];
        grad_in->data[i] = grad_out->data[i] * (1.0f - t * t);
    }
}

void at_dropout_grad(const Tensor *grad_out, const Tensor *mask, Tensor *grad_in) {
    size_t total = 1;
    for(int i = 0; i < mask->ndim; i++) total *= mask->shape[i];
    if (grad_in->data == NULL) {
        grad_in->data = (float*)malloc(total * sizeof(float));
        memset(grad_in->data, 0, total * sizeof(float));
        grad_in->shape = mask->shape;
        grad_in->ndim = mask->ndim;
    }
    // grad_in = grad_out * mask (mask already contains 1/(1-p) scale)
    for(size_t i = 0; i < total; i++) {
        grad_in->data[i] = grad_out->data[i] * mask->data[i];
    }
}

void at_mse_grad(const Tensor *y_hat, const Tensor *y, Tensor *grad_y_hat) {
    size_t N = y_hat->shape[0];
    size_t C = y_hat->shape[1];
    if (grad_y_hat->data == NULL) {
        grad_y_hat->data = (float*)malloc(N * C * sizeof(float));
        memset(grad_y_hat->data, 0, N * C * sizeof(float));
        grad_y_hat->shape = y_hat->shape;
        grad_y_hat->ndim = y_hat->ndim;
    }
    float scale = 2.0f / (float)(N * C);
    for (size_t i = 0; i < N; i++)
        for (size_t j = 0; j < C; j++)
            grad_y_hat->data[i * C + j] = (y_hat->data[i * C + j] - y->data[i * C + j]) * scale;
}

// Accumulate dst += scale * src (element-wise). Used for Add/Sub backward.
void at_accum_add(const Tensor *src, Tensor *dst, float scale) {
    size_t total = 1;
    for (int i = 0; i < dst->ndim; i++) total *= dst->shape[i];
    if (dst->data == NULL) {
        dst->data = (float*)malloc(total * sizeof(float));
        memset(dst->data, 0, total * sizeof(float));
        dst->shape = src->shape;
        dst->ndim = src->ndim;
    }
    for (size_t i = 0; i < total; i++) dst->data[i] += scale * src->data[i];
}

// Accumulate dst += src * other (element-wise). Used for Mul backward.
void at_accum_mul(const Tensor *src, const Tensor *other, Tensor *dst) {
    size_t total = 1;
    for (int i = 0; i < dst->ndim; i++) total *= dst->shape[i];
    if (dst->data == NULL) {
        dst->data = (float*)malloc(total * sizeof(float));
        memset(dst->data, 0, total * sizeof(float));
        dst->shape = src->shape;
        dst->ndim = src->ndim;
    }
    for (size_t i = 0; i < total; i++) dst->data[i] += src->data[i] * other->data[i];
}

// Division backward: grad_a += g/b ; grad_b -= g*a/b^2
void at_div_backward(const Tensor *g, const Tensor *a, const Tensor *b, Tensor *grad_a, Tensor *grad_b) {
    size_t total = 1;
    for (int i = 0; i < grad_a->ndim; i++) total *= grad_a->shape[i];
    if (grad_a->data == NULL) {
        grad_a->data = (float*)malloc(total * sizeof(float));
        memset(grad_a->data, 0, total * sizeof(float));
        grad_a->shape = a->shape;
        grad_a->ndim = a->ndim;
    }
    if (grad_b->data == NULL) {
        grad_b->data = (float*)malloc(total * sizeof(float));
        memset(grad_b->data, 0, total * sizeof(float));
        grad_b->shape = b->shape;
        grad_b->ndim = b->ndim;
    }
    for (size_t i = 0; i < total; i++) {
        float inv = 1.0f / (b->data[i] + 1e-12f);
        grad_a->data[i] += g->data[i] * inv;
        grad_b->data[i] -= g->data[i] * a->data[i] * inv * inv;
    }
}

// ========== QUANTIZATION (INT8 / FP16) ==========
// Per-tensor asymmetric int8 quantization: q = clamp(round(x/scale), -127, 127),
// scale = max|x| / 127. Values stored in float tensors within int8 range.

void at_quantize_i8(const Tensor *in, Tensor *q, Tensor *scale) {
    size_t total = 1;
    for (int i = 0; i < in->ndim; i++) total *= in->shape[i];
    float maxabs = 0.0f;
    for (size_t i = 0; i < total; i++) {
        float v = fabsf(in->data[i]);
        if (v > maxabs) maxabs = v;
    }
    float s = (maxabs > 1e-12f) ? (maxabs / 127.0f) : 1.0f;
    if (scale->data == NULL) scale->data = (float*)malloc(sizeof(float));
    if (scale->shape == NULL) scale->shape = (size_t*)malloc(sizeof(size_t));
    scale->shape[0] = 1;
    scale->ndim = 1;
    scale->data[0] = s;
    // q carries one hidden extra element (data[total]) holding the scale so that
    // dequantize_i8(q) needs no companion tensor. Shape/ndim stay equal to in.
    if (q->data == NULL) q->data = (float*)malloc((total + 1) * sizeof(float));
    if (q->shape == NULL) q->shape = (size_t*)malloc(sizeof(size_t));
    for (int i = 0; i < in->ndim; i++) q->shape[i] = in->shape[i];
    q->ndim = in->ndim;
    for (size_t i = 0; i < total; i++) {
        int v = (int)lroundf(in->data[i] / s);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q->data[i] = (float)v;
    }
    q->data[total] = s;
}

void at_dequantize_i8(const Tensor *q, const Tensor *scale, Tensor *out) {
    size_t total = 1;
    for (int i = 0; i < q->ndim; i++) total *= q->shape[i];
    float s = scale->data[0];
    if (out->data == NULL) out->data = (float*)malloc(total * sizeof(float));
    if (out->shape == NULL) out->shape = (size_t*)malloc(sizeof(size_t));
    for (int i = 0; i < q->ndim; i++) out->shape[i] = q->shape[i];
    out->ndim = q->ndim;
    for (size_t i = 0; i < total; i++) out->data[i] = q->data[i] * s;
}

// Dequantize a quantized tensor produced by quantize_i8 (scale stored in q.data[total]).
void at_dequantize_i8_auto(const Tensor *q, Tensor *out) {
    size_t total = 1;
    for (int i = 0; i < q->ndim; i++) total *= q->shape[i];
    if (total == 0 || q->data == NULL) return;
    float s = q->data[total];
    if (out->data == NULL) out->data = (float*)malloc(total * sizeof(float));
    if (out->shape == NULL) out->shape = (size_t*)malloc(sizeof(size_t));
    for (int i = 0; i < q->ndim; i++) out->shape[i] = q->shape[i];
    out->ndim = q->ndim;
    for (size_t i = 0; i < total; i++) out->data[i] = q->data[i] * s;
}

// Quantized int8 matmul: quantize both operands per-tensor, integer matmul,
// dequantize result with scale_a * scale_b. Inference-only (no autograd).
void at_matmul_i8(const Tensor *a, const Tensor *b, Tensor *out) {
    size_t M = a->shape[0], K = a->shape[1], N = b->shape[1];
    // per-tensor scales
    float amax = 0, bmax = 0;
    for (size_t i = 0; i < M * K; i++) { float v = fabsf(a->data[i]); if (v > amax) amax = v; }
    for (size_t i = 0; i < K * N; i++) { float v = fabsf(b->data[i]); if (v > bmax) bmax = v; }
    float sa = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float sb = (bmax > 1e-12f) ? (bmax / 127.0f) : 1.0f;
    // quantize to int8 (stored as float)
    float *qa = (float*)malloc(M * K * sizeof(float));
    float *qb = (float*)malloc(K * N * sizeof(float));
    int *ia = (int*)malloc(M * K * sizeof(int));
    int *ib = (int*)malloc(K * N * sizeof(int));
    for (size_t i = 0; i < M * K; i++) {
        float v = a->data[i] / sa; int q = (int)lroundf(v); if (q > 127) q = 127; if (q < -127) q = -127;
        qa[i] = (float)q; ia[i] = q;
    }
    for (size_t i = 0; i < K * N; i++) {
        float v = b->data[i] / sb; int q = (int)lroundf(v); if (q > 127) q = 127; if (q < -127) q = -127;
        qb[i] = (float)q; ib[i] = q;
    }
    // int8 matmul accumulate in int32, then dequantize
    if (out->data == NULL) out->data = (float*)malloc(M * N * sizeof(float));
    if (out->shape == NULL) out->shape = (size_t*)malloc(2 * sizeof(size_t));
    out->shape[0] = M; out->shape[1] = N; out->ndim = 2;
    float ds = sa * sb;
    for (size_t i = 0; i < M; i++)
        for (size_t j = 0; j < N; j++) {
            int acc = 0;
            for (size_t k = 0; k < K; k++) acc += ia[i * K + k] * ib[k * N + j];
            out->data[i * N + j] = (float)acc * ds;
        }
    free(qa); free(qb); free(ia); free(ib);
}

// Round a float to nearest fp16 precision (returns float32 holding the value).
static float round_to_fp16(float v) {
    unsigned int x;
    memcpy(&x, &v, 4);
    unsigned int sign = (x >> 16) & 0x8000u;
    unsigned int exp = (x >> 23) & 0xFFu;
    unsigned int frac = x & 0x7FFFFFu;
    if (exp == 0 || exp == 255) return v; // zero/subnormal/inf/nan: leave as-is
    int e = (int)exp - 127;          // float exponent
    int he = e + 15;                 // half exponent (bias 15)
    if (he <= 0) return v;           // half subnormal range: fallback
    if (he >= 31) {
        unsigned int hx = sign | 0x7C00u; // inf/nan saturation
        float out;
        unsigned int fx = (hx & 0x8000u) << 16;
        memcpy(&out, &fx, 4);
        return out;
    }
    frac = (frac + 0x1000u) >> 13;   // round mantissa to 10 bits
    if (frac >= 0x400u) { frac = 0; he++; }
    unsigned int hx = sign | ((unsigned int)he << 10) | (frac & 0x3FFu);
    unsigned int fx = (hx & 0x8000u) << 16
                    | ((unsigned int)(he + 112) << 23)
                    | ((frac & 0x3FFu) << 13);
    float out;
    memcpy(&out, &fx, 4);
    return out;
}

// FP16 storage helper (values rounded to fp16 precision, stored as float32)
void at_round_fp16(Tensor *t) {
    size_t total = 1;
    for (int i = 0; i < t->ndim; i++) total *= t->shape[i];
    for (size_t i = 0; i < total; i++) t->data[i] = round_to_fp16(t->data[i]);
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
    
    // Large fixed buffer (65536 bytes >> 785 cols x ~22 chars per value â‰ˆ 17KB)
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
            // Count commas in first line â†’ cols = commas + 1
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