#!/bin/bash
# Rebuild Slayer v9 (64K) from scratch. Needs: the v8 corpus (../slayer-v8-64k/code/v8_build.py), python with
# tokenizers, pyarrow, huggingface_hub, and this repo checked out (the trainer is Ania/tok64k/code/train.py).
# Expected result: tokenizer.json sha256 1136fd931182af24... (see manifests/tokenizer_manifest.json).
set -euo pipefail
V8_CORPUS=${1:?path to the v8 corpus dir}
WORK=${2:?work dir}
REPO=$(git rev-parse --show-toplevel)
python "$(dirname "$0")/math_extra.py" fetch "$WORK"
python "$(dirname "$0")/math_extra.py" corpus "$V8_CORPUS" "$WORK"
# trainer at commit c196bb99 (Ania/tok64k/code/train.py; later commits change comments only)
cd "$REPO/Ania/tok64k/code"
TOK_CORPUS="$WORK/v9_corpus" TOK_OUT="$WORK/out" python train.py --name slayer-v9-64k \
    --regex clean-lines-d3 --no-nfc --nfd-frac 0.2 --superwords 16384 --stage2-every 1 \
    --budget 2.3e9 --mix pl=.30,en=.24,code=.23,math=.08,agent=.15
sha256sum "$WORK/out/slayer-v9-64k.json"
