#ifndef DS4_ASAHI_H
#define DS4_ASAHI_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct ds4_asahi ds4_asahi;
typedef struct { uint32_t handle; uint64_t va, bytes; uint8_t *cpu; } ds4_asahi_buffer;
typedef struct { uint64_t p[20]; uint32_t n[12]; float f[8]; uint32_t map[32*3]; } ds4_asahi_args;
/* A quantized matrix uses cols/rows/type and the same tiles as inference.
 * With cols=0, bytes describes a raw range (embedding/table/float matrix). */
typedef struct { uint64_t offset, bytes; uint32_t type, cols, rows; } ds4_asahi_seed;
/* Atomic budget admission, no eviction. Resident ranges cannot be evicted.
 * loaded=false is a capacity limit, not an I/O error. */
bool ds4_asahi_preload(ds4_asahi *a, const ds4_asahi_seed *ranges, unsigned count,
                       bool resident, bool *loaded);
bool ds4_asahi_preload_finish(ds4_asahi *a);
void ds4_asahi_cache_usage(ds4_asahi *a, uint64_t *allocated, uint64_t *budget,
                          unsigned *slots_free);
enum ds4_asahi_op {
    AG_FILL, AG_COPY, AG_ADD, AG_EMBED, AG_RMS, AG_QUANT, AG_MAT_SMALL,
    AG_HC_SPLIT, AG_HC_PRE, AG_HC_POST, AG_HC_HEAD, AG_SWIGLU, AG_ROUTE,
    AG_ROPE, AG_KV_QUANT, AG_KV_STORE, AG_INDEX_QAT, AG_COMP_UPDATE,
    AG_COMP_POOL, AG_COMP_ROLL, AG_INDEX_SCORE, AG_INDEX_SELECT,
    AG_ATTN_SCORE, AG_ATTN_SOFTMAX, AG_ATTN_VALUE, AG_ARGMAX, AG_SAMPLE_INIT, AG_SAMPLE_SORT,
    AG_SAMPLE_PROBS, AG_SAMPLE_PICK,
    AG_MAT_Q8, AG_MAT_Q2, AG_MAT_IQ2, AG_PAIR_Q8, AG_PAIR_IQ2,
    AG_RMS_ROPE, AG_MOE_HC_POST, AG_QUANT_PACK, AG_GROUP_Q8,
    AG_FP_Q8, AG_FP_Q2, AG_FP_IQ2, AG_FP_PAIR_Q8, AG_FP_PAIR_IQ2,
    AG_FP_GROUP_Q8, AG_FP_MOE_GATE, AG_FP_MOE_DOWN, AG_FLASH_ATTN, AG_FLASH_MERGE, AG_FP_SMALL, AG_FP_Q8_DUAL, AG_FP_SMALL_DUAL, AG_HC_PRE_NORM, AG_ADD_HC_POST, AG_Q_KV_NORM, AG_MM_Q8, AG_MM_SMALL, AG_MM_MOE_GATE, AG_MM_MOE_DOWN, AG_FP_SWIGLU, AG_COMP_FINISH, AG_FP_Q8_HC, AG_HC_MIX, AG_MMA_Q8, AG_MMA_F16, AG_MMA_F32, AG_MMA_IQ2, AG_MMA_Q2, AG_QR_KV_NORM, AG_RMS_SCALE, AG_MMA_F16_SCALED,
    AG_FP_MOE_GATE_LUT, AG_FP_MOE_DOWN_LUT, AG_MOE_LUT_PREPARE, AG_FP_MOE_DOWN_LUT_PACKED, AG_FP_MOE_DOWN_LUT_SHUFFLE, AG_OP_COUNT
};
/* Serialize graph sequences that retain cached weight addresses between calls. */
void ds4_asahi_graph_lock(ds4_asahi *a);
void ds4_asahi_graph_unlock(ds4_asahi *a);
/* Only explicit batches defer completion. Flush before CPU readback; queued
 * commands retain their own arguments and pin referenced cached weights. */
bool ds4_asahi_batch_begin(ds4_asahi *a);
bool ds4_asahi_flush(ds4_asahi *a);
bool ds4_asahi_batch_end(ds4_asahi *a);
/* Optional host-wall-clock attribution; call within the graph lock. */
void ds4_asahi_profile_begin(ds4_asahi *a);
void ds4_asahi_profile_end(ds4_asahi *a, unsigned pos);
bool ds4_asahi_buffer_alloc(ds4_asahi *a, ds4_asahi_buffer *b, uint64_t bytes);
void ds4_asahi_buffer_free(ds4_asahi *a, ds4_asahi_buffer *b);
bool ds4_asahi_dispatch(ds4_asahi *a, enum ds4_asahi_op op,
                       const ds4_asahi_args *args, uint32_t threads);
/* With scales=0, inputs are FP32 (the inference path, as in Metal).
 * Nonzero scales selects packed int8 inputs for the legacy diagnostic tests. */
bool ds4_asahi_matvec_device(ds4_asahi *a, uint32_t type, uint64_t offset,
                            uint32_t cols, uint32_t rows, uint64_t x,
                            uint64_t scales, uint64_t out);
bool ds4_asahi_matvec_pair_device(ds4_asahi *a, uint32_t type,
                            uint64_t gate_offset, uint64_t up_offset,
                            uint32_t cols, uint32_t rows, uint64_t x,
                            uint64_t scales, uint64_t out, float clamp,
                            uint64_t route_weights, unsigned expert);
bool ds4_asahi_matvec_grouped_device(ds4_asahi *a, uint64_t offset,
                            uint32_t cols, uint32_t rows_per_group, unsigned groups,
                            uint64_t x, uint64_t scales, uint64_t out);
/* Two independent projections sharing an input; optional APE on output 2. */
bool ds4_asahi_project_pair_device(ds4_asahi *a, unsigned type,
    const uint64_t offsets[2], unsigned cols, const unsigned rows[2],
    uint64_t x, const uint64_t out[2], uint64_t ape, unsigned ape_type);
bool ds4_asahi_matmul_device(ds4_asahi *a,unsigned type,uint64_t offset,
    unsigned cols,unsigned rows,unsigned tokens,uint64_t x,unsigned x_stride,
    uint64_t out,unsigned out_stride);
bool ds4_asahi_matmul_scaled_device(ds4_asahi *a,uint64_t offset,
    unsigned cols,unsigned rows,unsigned tokens,uint64_t x,unsigned x_stride,
    uint64_t out,unsigned out_stride,uint64_t scales);
typedef struct {uint64_t part[3][6];} ds4_asahi_expert_offsets;
/* Six selected slots per token; outputs retain expert slots. */
bool ds4_asahi_moe_batch_device(ds4_asahi *a,const ds4_asahi_expert_offsets *offsets,
    unsigned tokens,unsigned cols,unsigned hidden,unsigned rows,unsigned stride,
    uint64_t x,uint64_t mid,uint64_t out,uint64_t route_weights,float clamp);
bool ds4_asahi_matvec_hc_device(ds4_asahi *a,uint64_t offset,unsigned cols,unsigned rows,
    uint64_t x,uint64_t residual,uint64_t split,uint64_t out);
void ds4_asahi_note_decode(ds4_asahi *a);
/* Describe routed tensor ranges once, then count actual selected routes.
 * Cache hotness decays every 16 tokens, matching Metal's route policy. */
bool ds4_asahi_expert_layout(ds4_asahi *a, unsigned layer,
                             const uint64_t offsets[3], const uint64_t bytes[3]);
void ds4_asahi_note_routes(ds4_asahi *a, unsigned layer, const int ids[6]);
/* Six IQ2 gate/up experts and fused Q2 down/sum, with FP32 activations.
 * Offsets are gate/up/down x six selected slots in routing order. Ready
 * gate/up slots run during SSD reads; down retains the six-slot sum order. */
bool ds4_asahi_moe_device(ds4_asahi *a, const uint64_t offsets[3][6],
                         unsigned cols, unsigned hidden, unsigned rows,
                         uint64_t x, uint64_t mid, uint64_t out,
                         uint64_t route_weights, float clamp);
/* Weight addresses remain valid until the next weight request. */
uint64_t ds4_asahi_weight(ds4_asahi *a, uint64_t offset, uint64_t bytes);
ds4_asahi *ds4_asahi_open(int model_fd, uint64_t model_bytes, uint64_t cache_bytes,
                         char *err, size_t errlen);
void ds4_asahi_close(ds4_asahi *a);
const char *ds4_asahi_error(const ds4_asahi *a);
uint32_t ds4_asahi_payload_version(const ds4_asahi *a);
bool ds4_asahi_matvec(ds4_asahi *a, uint32_t type, uint64_t offset,
                      uint32_t cols, uint32_t rows, const float *x, float *out);
/* x contains exact int8 values represented as floats; scales has cols/32
 * entries for Q8_0 or cols/256 entries for IQ2_XXS/Q2_K. */
bool ds4_asahi_matvec_quantized(ds4_asahi *a, uint32_t type, uint64_t offset,
                      uint32_t cols, uint32_t rows, const float *x,
                      const float *scales, float *out);
bool ds4_asahi_prefetch(ds4_asahi *a, uint32_t type, uint64_t offset,
                        uint32_t cols, uint32_t rows);
bool ds4_asahi_prefetch_selected(ds4_asahi *a, unsigned layer, const int ids[6]);
bool ds4_asahi_prefetch_range(ds4_asahi *a, uint64_t offset, uint64_t bytes);
/* Prefill: read all experts of a layer ahead and hold them until
 * ds4_asahi_release_layer(layer); a no-op when the cache lacks room. */
bool ds4_asahi_prefetch_layer(ds4_asahi *a, unsigned layer);
void ds4_asahi_release_layer(ds4_asahi *a, unsigned layer);
/* Scheduling hint only; consumers still acquire/pin the weights normally. */
bool ds4_asahi_cached(ds4_asahi *a, uint32_t type, uint64_t offset,
                      uint32_t cols, uint32_t rows);
void ds4_asahi_stats(ds4_asahi *a);
#endif
