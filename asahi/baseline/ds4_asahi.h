#ifndef DS4_ASAHI_H
#define DS4_ASAHI_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct ds4_asahi ds4_asahi;
typedef struct { uint32_t handle; uint64_t va, bytes; uint8_t *cpu; } ds4_asahi_buffer;
typedef struct { uint64_t p[12]; uint32_t n[12]; float f[8]; } ds4_asahi_args;
enum ds4_asahi_op {
    AG_FILL, AG_COPY, AG_ADD, AG_EMBED, AG_RMS, AG_QUANT, AG_MAT_SMALL,
    AG_HC_SPLIT, AG_HC_PRE, AG_HC_POST, AG_HC_HEAD, AG_SWIGLU, AG_ROUTE,
    AG_ROPE, AG_KV_QUANT, AG_KV_STORE, AG_INDEX_QAT, AG_COMP_UPDATE,
    AG_COMP_POOL, AG_COMP_ROLL, AG_INDEX_SCORE, AG_INDEX_SELECT,
    AG_ATTN_SCORE, AG_ATTN_SOFTMAX, AG_ATTN_VALUE, AG_ARGMAX, AG_SAMPLE_INIT, AG_SAMPLE_SORT,
    AG_SAMPLE_PROBS, AG_SAMPLE_PICK, AG_OP_COUNT
};
/* Serialize graph sequences that retain cached weight addresses between calls. */
void ds4_asahi_graph_lock(ds4_asahi *a);
void ds4_asahi_graph_unlock(ds4_asahi *a);
/* Optional host-wall-clock attribution; call within the graph lock. */
void ds4_asahi_profile_begin(ds4_asahi *a);
void ds4_asahi_profile_end(ds4_asahi *a, unsigned pos);
bool ds4_asahi_buffer_alloc(ds4_asahi *a, ds4_asahi_buffer *b, uint64_t bytes);
void ds4_asahi_buffer_free(ds4_asahi *a, ds4_asahi_buffer *b);
bool ds4_asahi_dispatch(ds4_asahi *a, enum ds4_asahi_op op,
                       const ds4_asahi_args *args, uint32_t threads);
bool ds4_asahi_matvec_device(ds4_asahi *a, uint32_t type, uint64_t offset,
                            uint32_t cols, uint32_t rows, uint64_t x,
                            uint64_t scales, uint64_t out);
/* Weight addresses remain valid until the next weight request. */
uint64_t ds4_asahi_weight(ds4_asahi *a, uint64_t offset, uint64_t bytes);
ds4_asahi *ds4_asahi_open(int model_fd, uint64_t model_bytes, uint64_t cache_bytes,
                         char *err, size_t errlen);
void ds4_asahi_close(ds4_asahi *a);
const char *ds4_asahi_error(const ds4_asahi *a);
bool ds4_asahi_matvec(ds4_asahi *a, uint32_t type, uint64_t offset,
                      uint32_t cols, uint32_t rows, const float *x, float *out);
/* x contains exact int8 values represented as floats; scales has cols/32
 * entries for Q8_0 or cols/256 entries for IQ2_XXS/Q2_K. */
bool ds4_asahi_matvec_quantized(ds4_asahi *a, uint32_t type, uint64_t offset,
                      uint32_t cols, uint32_t rows, const float *x,
                      const float *scales, float *out);
bool ds4_asahi_prefetch(ds4_asahi *a, uint32_t type, uint64_t offset,
                        uint32_t cols, uint32_t rows);
void ds4_asahi_stats(ds4_asahi *a);
#endif
