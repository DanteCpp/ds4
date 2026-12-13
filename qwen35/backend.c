/* Compile the experimental dispatches with DwarfStar's private pipeline cache,
 * command ring, shader loader and allocator. No second Vulkan context. */
#include "../ds4_vulkan.c"
#include "backend.h"

unsigned q35_init(void) {
    if (!ds4_gpu_init()) return 0;
    unsigned wave = g_vk.subgroup.subgroupSize;
    fprintf(stderr, "Qwen3.5 Vulkan: %s, subgroup %u\n", g_vk.props.deviceName, wave);
    if (g_vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        (wave != 32 && wave != 64))
        return 0;
    return wave;
}

addr q35_address(ds4_gpu_tensor *t) {
    return t->address;
}

static void launch(const char *shader, const void *pc, uint32_t bytes, unsigned x, unsigned y, unsigned z,
                   const uint32_t *spec) {
    if (!vk_dispatch_impl(shader, pc, bytes, x, y, z, NULL, spec)) {
        fprintf(stderr, "ds4: dispatch failed for %s\n", shader);
        exit(1);
    }
}

void q35_mat(Mat p, unsigned type) {
    unsigned tile = p.count >= 4 ? 8 : p.count;
    uint32_t spec[] = {type, g_vk.subgroup.subgroupSize, tile};
    launch("qwen35_mm", &p, sizeof p, p.rows > 65535 ? 65535 : p.rows, (p.count + tile - 1) / tile,
           (p.rows + 65534) / 65535, spec);
}
void q35_op(unsigned mode, Op p, unsigned groups) {
    uint32_t spec[] = {mode, g_vk.subgroup.subgroupSize, 0};
    launch("qwen35_ops", &p, sizeof p, groups, p.count, 1, spec);
}
void q35_gdn(Gdn p, unsigned groups, unsigned tokens) {
    launch("qwen_gdn", &p, sizeof p, groups, tokens, 1, NULL);
}
void q35_scan(Scan p) {
    uint32_t spec[] = {0, g_vk.subgroup.subgroupSize, 0};
    launch("qwen35_scan", &p, sizeof p, 128, 32, 1, spec);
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
