#!/usr/bin/env bash
# Repeat two independent prompts on one resident allocation. No prefix reuse.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
prompts() {
    python3 - "$root/README.md" <<'PY'
import pathlib, sys
text = ' '.join(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").split())
prompt = ("Read this passage for background. <passage> " + text[:10468] +
          " </passage> Now ignore the passage and count from one to nine in English words separated by commas. Output only the list.")
for _ in range(2):
    print(prompt.encode()[:1900].decode())
    print(prompt)
PY
}
if [[ ${1:-} == --prompts ]]; then
    prompts
    exit
fi
model=${1:?Usage: bench.sh MODEL [MTP]}
args=()
if [[ -n ${2:-} ]]; then args=(--mtp "$2"); fi
prompts | "$root/ds4-qwen35" -m "$model" --ctx 8192 --batch 256 --stdin -n 25 "${args[@]}"
