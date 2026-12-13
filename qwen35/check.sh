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
