# tok64k

A 65,536-token (`512 × 128`) byte-level BPE tokenizer for Polish, English, code, math, and tool use.

- **48,896** base tokens (256 raw bytes + 48,640 BPE merges)
- **16,384** line-level multi-word/code merges (Stage 2, max 30 bytes, max 6 symbols)
- **256** structural special tokens (`65280..65535`)
- **SHA-256:** `81fd98165498f5fdbf6ffc32a905afab6357b3b03839978a0b0423c1e7cd4f92`

```python
from tokenizers import Tokenizer

tk = Tokenizer.from_file("tokenizer.json")
tk.encode_special_tokens = True  # treat literal "<|im_start|>" in text as plain text
ids = tk.encode("Zażółć gęślą jaźń", add_special_tokens=False).ids
```

`tokenizer_config.json` sets `split_special_tokens: true` and `clean_up_tokenization_spaces: false`, so `PreTrainedTokenizerFast.from_pretrained(".")` protects against control-token injection by default.

## Improvements

- **Clean pre-tokenization:** Newlines never merge with punctuation (`);\n`) or indentation (`\n    `). Digits are split individually (`\p{N}`) for cleaner arithmetic and to save ~1,000 vocab slots. Whitespace lookahead preserves indentation before numbers (`"    123"` stays `["    ", "1", "2", "3"]` instead of splitting into 3+1 spaces), and Stage-2 line chunks are length-bounded so minified lines don't stall BPE.
- **Guarded Stage 2:** Only line-level word/code/punctuation chunks enter Stage 2, and merges that create invalid UTF-8, NFD combining marks, tabs/newlines/NBSPs, trailing spaces, or repeated punctuation dividers (`----`, `====`) are rejected. Stage 2 uses its own domain-balanced stream with 0% NFD text.
- **Multi-genre, cleaned dataset (2.70 GB):**
  - *Polish (991 MB):* `FineWeb2-HQ`, general `FineWeb-2`, stub-filtered Polish Wikipedia (no commune/asteroid bot stubs), educational PDFs, and `polish-dynaword` (`biblioteka_nauki`, `eltec_pol` novels, `ted_pl`, talk pages, news, textbooks, legal/Sejm).
  - *Code (719 MB):* Permissive repos filtered for auto-generated code, Qt `.ts` XML dumps, minified/base64/hex-array files, and stripped of Apache/MIT/BSD license headers.
  - *Math (161 MB):* `FineMath 4+` stripped of homework/paywall spam, plus `OpenWebMath` LaTeX and Polish STEM.
  - *Agent (291 MB):* Tool-calling trajectories in `<tools>`/`<tool_call>`/`<tool_response>` format without repetitive stock system prompts, plus Polish tool calls and reasoning traces.
  - *Cleaning:* Document length capping (`p99`), MinHash-LSH fuzzy dedup (~54k near-duplicates dropped), normalized line-skeleton capping (~800k templated lines dropped), global CJK/PUA filtering, 13-gram decontamination against held-out sets, and a light 2% NFD Polish slice in Stage 1 only (counted inside the Polish budget).

## Held-out results (unseen sets)

### Compression (bytes/token ↑)

| Domain | Sets & results |
|---|---|
| **Polish** | `pl_flores_dev`: **5.473** · `pl_web_b`: **5.007** · `pl_fineweb2_late` (6k): **4.899** · `pl_finepdfs_edu` (3k): **4.570** · `pl_wolne_lektury` (1.5k): **4.146** · `pl_dziennik_ustaw` (2k): **3.913** · `pl_wiki_b` (post-2023): **3.855** |
| **English** | `en_flores_dev`: **5.315** · `en_edu_b`: **5.249** · `en_fineweb_edu` (4k): **5.087** |
| **Code** | `code_b` (2025 repos, 6 langs): **4.114** · `code_python` (4k): **3.944** |
| **Math** | `math_finemath` (3k, single-digit split): **3.730** |
| **Agent** | `agent_b` (conversations): **4.874** · `agent_b_calls` (tool-call payloads): **3.785** |

### Distribution, parity & speed

| Metric | Value |
|---|---|
| PL / EN parallel ratio (FLORES+ dev) | **1.099×** |
| Polish fertility (`tok/word`) | **1.651** |
| Chars/token (Polish / all held-out) | **4.164** / **4.159** |
| Rényi efficiency ($\alpha=2.5$, Polish / all held-out) | **0.429** / **0.433** |
| Polish inflection paradigms (5 lemmas, tok/word) | **1.814 avg** (`dom` 1.40, `przedsiębiorstwo` 1.56, `robić` 1.64, `niezwykły` 2.33, `Łódź` 2.14) |
| NFD / no-diacritics token multiplier (FLORES+ PL) | **1.270×** (`1.17–1.22×` on full Polish corpora) / **1.265×** |
| Prompt-boundary mismatch (PL / EN / Code / Agent) | **11.2%** / **20.8%** / **32.2%** / **19.0%** |
| Encode speed (1-thread / batch) | **5.16 MB/s** / **28.14 MB/s** |

### Hygiene & safety checks

- **Round-trip lossless:** `0 / 31,900` held-out document failures · `0 / 100,000` random fuzz string failures (BMP/astral Unicode, ZWJ emoji, mixed NFD/NFKD, CRLF, all 256 raw bytes).
- **Special-token safety:** `0 / 256` injection hits via `tokenizers` (`encode_special_tokens=True`) and `0 / 256` via `transformers` (`PreTrainedTokenizerFast.from_pretrained(".")`, `split_special_tokens=True`, `0` lossy, template-by-ID OK).
- **Vocabulary cleanliness:** `0` unreachable tokens · `0` foreign control-token strings · `0` `punct+\n` tokens · `0` `\n+indent` tokens · `1,823` unused tokens on the 135 MB 7-corpus held-out (`2.78%`) · `147` NFD tokens (`0` in Stage 2) · `1` CJK token · `42` dead invalid-UTF-8 leaf fragments (`219` total partial-UTF-8 tokens incl. 128 raw bytes) · max token `30 B`.

## Reproduce

```sh
python -m venv .venv && .venv/bin/pip install tokenizers==0.23.3 huggingface_hub pyarrow regex numpy
python code/bench_fetch.py
python code/corpus_build.py all
python code/train.py --name kuba_v2_sw16k \
  --mix pl=.43,en=.20,code=.22,math=.04,agent=.11 \
  --s2-mix pl=.42,en=.20,code=.21,math=.03,agent=.14 \
  --superwords 16384 --nfd-frac 0.02 --max-sym 6 --s2-maxlen 30 --budget 2.2e9 --s2-budget 8.0e8
python code/bench.py out/kuba_v2_sw16k.json
```

Source provenance and cleaning stats: [`corpus_manifest.json`](corpus_manifest.json), [`manifest.json`](manifest.json).
