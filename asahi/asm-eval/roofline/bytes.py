import json, re, collections
d = json.load(open('tensors.json'))
fam = collections.Counter(); total = 0
def family(n, t):
    if 'exps' in n:
        return 'routed IQ2 gate/up' if t['type'] == 'IQ2_XXS' else 'routed Q2_K down'
    if 'shexp' in n: return 'shared expert Q8'
    if n == 'output.weight': return 'output head Q8'
    if 'attn_q_b' in n and 'indexer' not in n or 'attn_output' in n or 'attn_q_a.' in n or 'attn_kv.' in n: return 'attention Q8 (q_a,kv,q_b,out_a,out_b)'
    if 'compressor_gate' in n or 'compressor_kv' in n: return 'compressor F16'
    if 'indexer.attn_q_b' in n or 'indexer.proj' in n: return 'indexer F16'
    if 'ffn_gate_inp' in n: return 'router F16'
    if 'hc_' in n and '_fn' in n or n == 'output_hc_fn.weight': return 'HC fn F16'
    if n == 'token_embd.weight': return 'embedding row'
    if 'tid2eid' in n: return 'hash table row'
    return 'norms/bias/misc'
for t in d['tensors']:
    n = t['name']; b = t['bytes']; f = family(n, t)
    if 'exps' in n: b = b * 6 // 256
    if n == 'token_embd.weight': b = 4096 * 2
    if 'tid2eid' in n: b = 6 * 4
    fam[f] += b; total += b
for f, b in sorted(fam.items(), key=lambda x: -x[1]):
    print("%-40s %10.2f MB %6.1f%%  floor@400 %6.2f ms  @350 %6.2f ms" % (f, b/1e6, 100*b/total, b/400e9*1e3, b/350e9*1e3))
print("TOTAL %.2f MB = %.3f GiB ; floor @409.6 %.2f ms, @400 %.2f ms, @350 %.2f ms, @300 %.2f ms" % (total/1e6, total/2**30, total/409.6e9*1e3, total/400e9*1e3, total/350e9*1e3, total/300e9*1e3))
