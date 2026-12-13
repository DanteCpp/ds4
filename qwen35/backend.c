/* Compile the experimental dispatches with DwarfStar's private pipeline cache,
 * command ring, shader loader and allocator. No second Vulkan context. */
#include "../ds4_vulkan.c"
#include "backend.h"

static bool tiled, mixed;

unsigned q35_init(void) {
    if (!ds4_gpu_init()) return 0;
    unsigned wave = g_vk.subgroup.subgroupSize;
    fprintf(stderr, "Qwen3.5 Vulkan: %s, subgroup %u\n", g_vk.props.deviceName, wave);
    if (g_vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        (wave != 32 && wave != 64))
        return 0;
    const char *opt = getenv("DS4_Q35_GEMM");
    bool vega = g_vk.props.vendorID == 0x1002 && wave == 64;
    tiled = (opt ? atoi(opt) != 0 : vega) && vk_smem_ok(8320);
    mixed = tiled && (opt ? atoi(opt) == 2 : vega) && vk_smem_ok(16640) &&
            g_vk.props.limits.maxComputeWorkGroupInvocations >= 256 &&
            g_vk.props.limits.maxComputeWorkGroupSize[0] >= 256;
    return wave;
}

unsigned q35_default_batch(void) {
    return mixed ? 256 : 32;
}

addr q35_address(ds4_gpu_tensor *t) {
    return t->address;
}

static void launch_opt(const char *shader, const void *pc, uint32_t bytes, unsigned x, unsigned y, unsigned z,
                       const uint32_t *spec, int no_barrier) {
    if (!vk_dispatch_core(shader, pc, bytes, x, y, z, NULL, spec, NULL, 0, NULL, 0, no_barrier)) {
        fprintf(stderr, "ds4: dispatch failed for %s\n", shader);
        exit(1);
    }
}
static void launch(const char *shader, const void *pc, uint32_t bytes, unsigned x, unsigned y, unsigned z,
                   const uint32_t *spec) {
    launch_opt(shader, pc, bytes, x, y, z, spec, 0);
}

static void mat_dispatch(Mat p, unsigned type, int no_barrier) {
    if (tiled && p.x && !p.ids && p.count >= 24 && (type == 8 || (type >= 12 && type <= 15))) {
        uint32_t spec[] = {type, 0, 0};
        bool wide = mixed && p.count >= 96;
        unsigned side = wide ? 128 : 64;
        launch_opt(wide ? "qwen35_mixed" : "qwen35_gemm", &p, sizeof p,
                   (p.rows + side - 1) / side, (p.count + side - 1) / side, 1, spec, no_barrier);
        return;
    }
    if (g_vk.subgroup.subgroupSize == 64 && p.x && !p.ids && p.count <= 4 &&
        type >= 12 && type <= 15 && (p.cols & 255u) == 0u) {
        unsigned nr = 4;
        unsigned groups = (p.rows + nr - 1) / nr;
        uint32_t spec[] = {type, nr, p.count};
        launch_opt("qwen35_mm4", &p, sizeof p, groups > 65535 ? 65535 : groups, 1,
                   (groups + 65534) / 65535, spec, no_barrier);
        return;
    }
    unsigned tile = p.count >= 4 ? 8 : p.count;
    uint32_t spec[] = {type, g_vk.subgroup.subgroupSize, tile};
    launch_opt("qwen35_mm", &p, sizeof p, p.rows > 65535 ? 65535 : p.rows, (p.count + tile - 1) / tile,
               (p.rows + 65534) / 65535, spec, no_barrier);
}
void q35_mat(Mat p, unsigned type) { mat_dispatch(p, type, 0); }
void q35_mat_nb(Mat p, unsigned type) { mat_dispatch(p, type, 1); }
bool q35_swiglu_mat(Mat p, unsigned type) {
    if (g_vk.subgroup.subgroupSize != 64 || !p.x || !p.ids || p.count == 0 || p.count > 4 ||
        type < 12 || type > 15 || (p.cols & 255u) != 0u)
        return false;
    unsigned nr = 2;
    unsigned groups = (p.rows + nr - 1) / nr;
    uint32_t spec[] = {type, 8u | nr, p.count};
    launch("qwen35_mm4", &p, sizeof p, groups > 65535 ? 65535 : groups, 1,
           (groups + 65534) / 65535, spec);
    return true;
}
void q35_op(unsigned mode, Op p, unsigned groups) {
    uint32_t spec[] = {mode, g_vk.subgroup.subgroupSize, 0};
    launch_opt("qwen35_ops", &p, sizeof p, groups, p.count, 1, spec, 0);
}
void q35_op_nb(unsigned mode, Op p, unsigned groups) {
    uint32_t spec[] = {mode, g_vk.subgroup.subgroupSize, 0};
    launch_opt("qwen35_ops", &p, sizeof p, groups, p.count, 1, spec, 1);
}
void q35_gdn(Gdn p, unsigned groups, unsigned tokens) {
    launch("qwen_gdn", &p, sizeof p, groups, tokens, 1, NULL);
}
void q35_scan(Scan p) {
    unsigned wave = g_vk.subgroup.subgroupSize;
    uint32_t spec[] = {0, wave, 0};
    launch(wave == 64 ? "qwen35_scan64" : "qwen35_scan", &p, sizeof p,
           wave == 64 ? 16 : 128, 32, 1, spec);
}

void q35_select(addr scores, addr partial, addr result, unsigned vocab, addr gather) {
    // Every first-pass workgroup needs at least one valid logit. An empty
    // group's sentinel would be indistinguishable from a nonfinite score.
    unsigned wave = g_vk.subgroup.subgroupSize;
    unsigned groups = (vocab + wave - 1) / wave;
    if (groups > ARGMAX_GROUPS) groups = ARGMAX_GROUPS;
    q35_op(ARGMAX, (Op){scores, 0, partial, 0, vocab, 0, 1}, groups);
    q35_op(ARGMAX_FINAL, (Op){scores, partial, result, gather, vocab, groups, 1}, 1);
}

void q35_attention(Op p, addr scores) {
    if (!scores || g_vk.subgroup.subgroupSize != 64 ||
        g_vk.props.limits.maxComputeWorkGroupInvocations < 512 ||
        g_vk.props.limits.maxComputeWorkGroupSize[0] < 512 || !vk_smem_ok(16384)) {
        q35_op(ATTN, p, 16);
        return;
    }
    if (p.count > 4 && p.pos + p.count > 16) {
        struct {
            addr q, k, v, out, scores;
            uint32_t pos, count, stride, pad;
        } pc = {p.x, p.w, p.z, p.y, 0, p.pos, p.count, 0, 0};
        launch("qwen35_attention", &pc, sizeof pc, (p.count + 15) / 16, 4, 1, (uint32_t[]){5, 512, 0});
        return;
    }
    if (p.pos + p.count <= 64 || p.count > 4) {
        q35_op(ATTN, p, 16);
        return;
    }
    // If a multi-token verify batch straddles position 64, keep the <=63 prefix
    // on online softmax so every verified token matches single-token reduction order.
    if (p.pos < 64 && p.pos + p.count > 64) {
        unsigned pre = 64 - p.pos;
        Op p0 = p;
        p0.count = pre;
        q35_op(ATTN, p0, 16);
        p.x += pre * 8192 * sizeof(float);
        p.y += pre * 4096 * sizeof(float);
        p.pos += pre;
        p.count -= pre;
    }
    unsigned stride = (p.pos + p.count + 63) & ~63u;
    struct {
        addr q, k, v, out, scores;
        uint32_t pos, count, stride, pad;
    } pc = {p.x, p.w, p.z, p.y, scores, p.pos, p.count, stride, 0};
    launch("qwen35_attention", &pc, sizeof pc, stride / 64, 1, 8, (uint32_t[]){3, 64, p.count});
    launch("qwen35_attention", &pc, sizeof pc, 16 * p.count, 1, 1, (uint32_t[]){4, 64, 0});
}
