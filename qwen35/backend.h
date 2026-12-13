#pragma once
#include "ds4_gpu.h"

typedef uint64_t addr;
typedef struct {
    addr w, x, y;
    uint32_t cols, rows, count, add;
    addr ids;
} Mat;
typedef struct {
    addr x, w, y, z;
    uint32_t width, pos, count;
} Op;
typedef struct {
    addr x, state, a, b, y, snap, snap2;
    uint32_t mode, tokens, hk, hv, dim, kernel, s1, s2;
    float eps;
} Gdn;
typedef struct {
    addr x, state, a, b, y, snap0, snap1, snap2;
    uint32_t tokens;
} Scan;
enum { RMS, GATE, SWIGLU, QUERY, KEY, ATTN, ARGMAX, ARGMAX_FINAL, RMS_PAIR, CONV_SNAPSHOT, V_PACK };
enum { ARGMAX_GROUPS = 256 };

unsigned q35_init(void);
unsigned q35_default_batch(void);
addr q35_address(ds4_gpu_tensor *t);
void q35_mat(Mat p, unsigned type);
void q35_mat_nb(Mat p, unsigned type);
bool q35_swiglu_mat(Mat p, unsigned type);
void q35_op(unsigned mode, Op p, unsigned groups);
void q35_op_nb(unsigned mode, Op p, unsigned groups);
void q35_gdn(Gdn p, unsigned groups, unsigned tokens);
void q35_select(addr scores, addr partial, addr result, unsigned vocab, addr gather);
static inline void q35_greedy(addr scores, addr partial, addr result, unsigned vocab) {
    q35_select(scores, partial, result, vocab, 0);
}
void q35_scan(Scan p);
void q35_attention(Op p, addr scores);
