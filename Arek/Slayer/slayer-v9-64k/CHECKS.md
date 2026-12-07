# Slayer v9 (64K) = build v9-math8-pl30, tokenizer.json sha256 1136fd931182af24…

## Files in this folder
- `tokenizer.json`: the tokenizer (65 536 = 65 280 BPE + 256 added).
- `manifests/tokenizer_manifest.json`: trainer arguments, regexes, sample per domain (from train.py).
- `manifests/corpus_manifest.json`: domain files with sha256; pl/en/code/agent = v8 files (same sha256), math = v8 math + FineMath 00042–00043.
- `code/math_extra.py`, `code/build_v9.sh`: how to rebuild (trainer = `Ania/tok64k/code/train.py` @ c196bb99).
- `llamacpp/slayer-pretypes-d3.patch`: one extra pre-type `slayer-clean-lines-d3`; apply on llama.cpp c0bdc415 after `Ania/tok64k/llamacpp/slayer-pretypes.patch`.
- `checks/`: raw outputs below.

## bench2 (Ania's held-out set, `code/bench.py --bench bench2`), bytes/token
| tokenizer | PL | EN | CODE | AGENT | unreachable | longest B | inject hits | MB/s (1 core) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Slayer v8 | 4.569 | 5.249 | 4.149 | 3.667 | 74 | 41 | 0/268 | 2.86 |
| v9 (7cede60c, arm C of the model screen) | 4.767 | 5.604 | 4.023 | 4.697 | 0 | 32 | 0/268 | 3.27 |
| **Slayer v9 (1136fd93)** | **4.773** | 5.569 | 4.027 | **4.702** | **0** | 32 | 0/268 | 3.23 |

Caveat: bench2 numbers for the v9 family were seen during development (before the selection rule was fixed), so they are not a clean final test; the clean final tests are FineMath 50, WildChat 10 and the agent sessions (test_ood).

## crosscheck (independent re-count, `code/crosscheck.py`, corpus sample 124 MB of the v9 corpus)
| tokenizer | PL macro | EN macro | code | agent macro | never used on the sample | dead by definition (invalid UTF-8 bytes) |
|---|---:|---:|---:|---:|---:|---:|
| Slayer v8 | 4.569 | 5.249 | 4.149 | 3.667 | 1902 | 13 |
| v9 (7cede60c) | 4.767 | 5.604 | 4.023 | 4.697 | 2001 | 13 |
| Slayer v9 | 4.773 | 5.569 | 4.027 | 4.702 | 1790 | 13 |

Bytes/token match bench.py exactly. "Never used" = not produced on that 124 MB sample (rare words and pieces that superwords usually absorb), not unreachable: bench.py finds 0 unreachable tokens.

## llama.cpp (Ania's `code/llamacpp_parity.py`, HF vs llama-tokenize, token by token)
- 422/422 identical: 13 bench files × 18 docs (PL, EN, code, math, agent) + 200 fuzz strings.
- 1 special-token probe differs only because `llama-tokenize` parses special-token text by default (`<|im_start|>` in plain text becomes id 65283); with `--no-parse-special` it is identical. Applications should tokenize user text with parse_special = false.
- NFD input: llama.cpp ignores the HF normalizer; on the probe sentence both give 27 tokens.
