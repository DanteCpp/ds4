#!/usr/bin/env bash
# End-to-end parity check using a local trusted Huihui i1-Q4_K_M file.
set -euo pipefail
runner=$(cd "$(dirname "$0")/.." && pwd)/ds4-qwen35
file=${1:?pass the 4B or 9B GGUF}
work=$(mktemp -d "$PWD/qwen35-test.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
prompt="Count from one to ten, separated by commas."
run() {
    local tag=$1
    shift
    "$runner" -m "$file" -p "$prompt" -n 16 --logits "$work/$tag" "$@" > "$work/$tag.txt"
    test -s "$work/$tag"
}
run resident --batch 32
run incremental --batch 1
run streamed --batch 8 --stream-weights
for mode in incremental streamed; do
    cmp "$work/resident.txt" "$work/$mode.txt"
    cmp "$work/resident" "$work/$mode"
done
if [[ -n ${2:-} ]]; then
    # Cover pair acceptance, forced rejection and the odd final token.
    run mtp --mtp "$2"
    run rollback --batch 1 --mtp "$2" --mtp-rows 1
    for mode in mtp rollback; do
        cmp "$work/resident.txt" "$work/$mode.txt"
        cmp "$work/resident" "$work/$mode"
    done
    # Multi-batch prefill, mixed acceptance, then a different prompt on
    # the same state allocation. All target distributions must match.
    printf '%s\n' 'Explain why B-trees reduce disk reads. Include a numerical example.' \
        'What is the capital of Italy? Reply with one word.' > "$work/prompts"
    compare_lines() {
        local tag=$1
        shift
        "$runner" -m "$file" --stdin -n 33 --batch 13 --logits "$work/$tag" "$@" \
            < "$work/prompts" > "$work/$tag.txt"
    }
    compare_lines plain
    compare_lines speculative --mtp "$2"
    cmp "$work/plain" "$work/speculative"
    cmp "$work/plain.txt" "$work/speculative.txt"
    # Exercise the wide projection, partial query tiles and split KV. The
    # prediction schedule can change, but the verified logits must not.
    passage=$(printf 'A B-tree keeps related keys together in a page. %.0s' {1..15})
    for mode in direct paired; do
        options=()
        if [[ $mode == paired ]]; then options=(--mtp "$2"); fi
        "$runner" -m "$file" -p "$passage Explain the benefit in two sentences." \
            -n 33 --batch 256 --logits "$work/$mode" "${options[@]}" > "$work/$mode.txt"
    done
    cmp "$work/direct" "$work/paired"
    cmp "$work/direct.txt" "$work/paired.txt"
    echo "MTP verification and rollback logits match."
fi
# A second request in one process must see no state from the first.
printf '%s\n' "$prompt" "$prompt" | "$runner" -m "$file" --stdin -n 16 --logits "$work/warm" > "$work/warm.txt"
cat "$work/resident" "$work/resident" | cmp - "$work/warm"
cat "$work/resident.txt" "$work/resident.txt" | cmp - "$work/warm.txt"
if "$runner" -m "$file" -p "$prompt" --check --ctx 8 2>"$work/err"; then
    echo "oversized prompt accepted" >&2
    exit 1
fi
grep -q 'exceed --ctx' "$work/err"
"$runner" -m "$file" -p 'What is the capital of France? Reply with one word.' -n 6 | grep -Fx Paris
echo "Qwen3.5 resident, incremental and streamed logits match."
