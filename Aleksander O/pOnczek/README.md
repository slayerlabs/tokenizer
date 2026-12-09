# pOnczek v3 — Bilingual PL/EN + EU + Code + Math + Agent Tokenizers (32K / 64K / 128K)

**Author:** Aleksander Ogrodzki (SlayerLab)

`pOnczek-v3` upgrades the SuperBPE cross-digit architecture from `v1`/`v2` with:
- **Right-to-left 3-digit grouping** (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`) for cleaner numbers, prices, and math,
- **Multi-newline + leading-space grouping** (`[^\S\r\n]{0,16}[\r\n]{1,16}`) for paragraphs, code blocks, and LaTeX,
- **Tighter `max_token_length = 32`** + balanced Stage 1 / Stage 2 SuperBPE split on a **1,600 MB** corpus (`PL 41%`, `EN 20%`, `Code 19%`, `Agent 9%`, `Math 7%`, `EU 2%`, `Struct 2%`).

## Files in this directory

- `tokenizer.json` — **main (`pOnczek-v3-64k`, 65,536 vocab)**
- `tokenizer-v3-32k.json` — `pOnczek-v3-32k` (32,768 vocab)
- `tokenizer-v3-64k.json` — `pOnczek-v3-64k` (65,536 vocab)
- `tokenizer-v3-128k.json` — `pOnczek-v3-128k` (131,072 vocab)
- `tokenizer-v2-64k.json`, `tokenizer-v1-64k.json`, `tokenizer-96k.json`, `tokenizer-128k.json` — archived previous releases
- `code/` & `results/` — reproducible training & 7-axis OOD evaluation scripts (`bench_v3_pr.py`, `ponczek_v3_pr_bench.json`)

---

## 7-Axis OOD Benchmark (BPT = Bytes/Token, higher = better)

**Methodology & Zero-Overlap Note:** Evaluated on held-out OOD shards (`FineWeb-2 PL`, `FineWeb-Edu EN`, `FineWeb-2 DE/FR/ES`, `FineMath-4+`, production Python `slayer1b`, real agent sessions, and OOD structured formats: MCP JSON-RPC, YAML, TOML, XML, stack traces). All tokenizers are measured with the exact same script (`code/bench_v3_pr.py`, `add_special_tokens=False`). Note: compression (BPT) measures token efficiency, not downstream model quality by itself.

| Tokenizer | Vocab | PL | EN | KOD | PRIMARY | EU | MAT | CHAT | STRUCT | SCORE7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **pOnczek-v3-128k** | 131,072 | 5.556 | **6.027** | **4.060** | **5.215** | **3.734** | **4.898** | **5.393** | **3.407** | **4.725** |
| v9.1-128k | 131,072 | **5.688** | 6.009 | 3.915 | 5.204 | 3.192 | 4.892 | 4.993 | 3.155 | 4.549 |
| **pOnczek-v3-64k (main)** | 65,536 | 4.891 | 5.427 | 3.762 | **4.693** | 3.360 | 4.486 | 4.759 | **3.214** | **4.271** |
| v9.1-64k | 65,536 | **4.988** | **5.448** | 3.641 | **4.693** | 2.948 | **4.503** | 4.356 | 2.955 | 4.120 |
| pOnczek-v2-64k | 65,536 | 4.773 | 5.443 | **3.790** | 4.669 | **3.551** | 4.388 | 4.723 | 3.185 | 4.265 |
| pOnczek-v1-64k | 65,536 | 4.844 | 5.412 | 3.788 | 4.681 | 3.006 | 4.073 | **4.820** | 3.165 | 4.158 |
| ania_tok64k | 65,536 | 4.923 | 5.160 | 3.520 | 4.534 | 2.916 | 3.855 | 4.116 | 2.514 | 3.858 |
| arek_v8 | 65,536 | 4.740 | 5.150 | 3.442 | 4.444 | 2.907 | 3.950 | 3.628 | 2.752 | 3.796 |
| **pOnczek-v3-32k** | 32,768 | **4.261** | **4.820** | **3.455** | **4.179** | **3.050** | **4.038** | **4.130** | **2.951** | **3.815** |
| Bielik-v3 (APT4) | 32,000 | 4.246 | 2.845 | 1.814 | 2.968 | 2.372 | 2.286 | 2.583 | 1.559 | 2.529 |

## Hygiene & Safety

- **100% lossless UTF-8 roundtrip** verified across Polish diacritics, digits, Python indentation, JSON, and DE/FR/ES (`pOnczek-v3-32k`, `pOnczek-v3-64k`, `pOnczek-v3-128k`).
- Exact power-of-two vocab sizes (`32,768`, `65,536`, `131,072`) with reserved special tokens (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, tool/FIM tokens).
