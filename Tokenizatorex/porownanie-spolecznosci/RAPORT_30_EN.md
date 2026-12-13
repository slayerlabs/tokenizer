# The 30 previously unmeasured community tokenizers, measured with our own independent reader

Measurement date: 2026-12-13. Library `tokenizers` 0.23.3, Python 3.12.10, laptop, CPU only.
Texts and metrics are identical to the 67 tokenizers in `RAPORT.md` (same bytes, SHA-256 manifest in `teksty.json` checked before measuring; unchanged `skrypty/pomiar.py` procedure). Tokenizer files were verified by SHA-256 against `zrodla.json`. The only difference: these files use their authors' own formats, which `tokenizers` cannot load, so we wrote our own reader (`skrypty/czytnik_wlasny.py`; format descriptions in `FORMATY_30.md`). The reader only reads the authors' JSON; no author code was run.

## Summary

- **Measured: 30/30 files.** All 30 are byte-level BPE (256-byte base); they differ in merge encoding, pre-tokenization and vocabulary size.
- **Round-trip: 100.0% of main-set documents for all 30** (0 lost/changed bytes on the main set). One declared exception: `ola/polish_bpe_8k` NFC-normalizes, so on BZP it restores 795/800 notices (the other 29 restore 800/800).
- **Up-to-32k group:** best of the new ones is `Arek/32000/slayer-v2`, PL dynaword 4.23 (place 6/45). Above it are only tokenizers already in `RAPORT.md`.
- **64k group:** `Arek/64000/slayer-v2` PL dynaword 4.59 (place 7/23); `maciej/hplt-pl-64k-pl` 4.51 (place 12/23) — mid-field among the 64k tokenizers of `RAPORT.md` (best there: Ania-tokv2-F3-clT 4.82).
- **96k+ group:** `Arek/512000/slayer-v2` PL dynaword 5.35 (place 3/28), behind Slayer-v10-256k-PP (5.82) and pOnczek-v4-128k (5.38) — but with 512k tokens, 2–4x the rest of the group, so this is mostly a vocabulary-size effect.
- **All 30 are strongly Polish-oriented:** EN 1,35–4,57 bytes/token (mixed 32k tokenizers reach ~4.8–4.9), Python code 1,19–3,68. PL/EN token ratio (FLORES) is 0.61–0.85 — Polish costs fewer tokens than English, the reverse of mixed tokenizers (~1.1–1.2).

Places in the tables are among all 97 tokenizers (67 from `RAPORT.md` + these 30), within the same vocabulary-size groups as the original report (<=33k, 33–70k “64k”, >70k “96k+”), ranked by PL dynaword (9).

## How the reader was verified against the authors' own definitions

The reader reconstructs, per file, each token's bytes, the ranked BPE merge list, pre-tokenization (where the file states it), normalization and special tokens, then builds a standard `tokenizers` object and hands it to the unchanged measurement procedure. Checks: (1) KasiaMP's file contains a worked example — reproduced exactly, 25/25 token ids; (2) an independent naive BPE implementation in the tests matches the reader on the no-pre-tokenization families (Jakub K., KasiaMP, ola `diverse`, ppuzio v1); (3) every file's merges are asserted to be concatenations of their parts with consecutive ids, and vocabulary sizes match the declared ones; (4) exact round-trip on PL/EN/code texts. Not proven: for files that state no pre-tokenization we assumed none (whole text) — indicated by merges ending in a space and, for KasiaMP, confirmed by the author's example. Arek v2 files describe their pattern only in words (“cl100k regex + full digit runs”); we used the standard cl100k pattern with `\p{N}+` instead of `\p{N}{1,3}`. Sensitivity measured on Arek/32000/slayer-v2: with `{1,3}` PL dynaword moves from 4.23 to 4.20 (−0.9%), EN/Python by <0.2% — conclusions unchanged. Special-token ids: maciej's are preserved; patryk's and ola-8k's specials sit mid-vocabulary in the originals and `tokenizers` places them at the end (regular-token ids shift by 1 or 5; the tokenization itself is unchanged, and the measurement corpora contain no `<|…|>` strings).

## Up to 32k

| place* | tokenizer | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6/45 | Arek/32000/slayer-v2 | 32 000 | 4,23 | 4,83 | 2,88 | 2,63 | 2,39 | 4,58 |
| 7/45 | Arek/32000/slayer-v1 | 32 000 | 4,21 | 4,87 | 2,90 | 2,68 | 2,41 | 4,52 |
| 8/45 | maciej/tokenizers/hplt-pl-32k-gpt2 | 32 000 | 4,21 | 4,91 | 2,74 | 2,14 | 1,92 | 4,60 |
| 10/45 | maciej/tokenizers/hplt-pl-32k-pl | 32 000 | 4,18 | 4,90 | 2,73 | 2,13 | 1,92 | 4,58 |
| 13/45 | patryk/polish_bpe_vocab | 16 000 | 3,97 | 4,32 | 2,51 | 2,23 | 2,03 | 3,90 |
| 18/45 | maciej/tokenizers/hplt-pl-16k-pl | 16 000 | 3,81 | 4,36 | 2,50 | 2,00 | 1,84 | 4,16 |
| 21/45 | maciej/tokenizers/hplt-pl-8k-pl | 8 000 | 3,42 | 3,85 | 2,26 | 1,60 | 1,49 | 3,65 |
| 23/45 | ola/polish_bpe_8k | 8 000 | 3,22 | 3,66 | 2,17 | 2,03 | 1,84 | 3,09 |
| 25/45 | Arek/15000/lektury-fast | 15 000 | 3,02 | 3,57 | 1,92 | 1,91 | 1,80 | 2,96 |
| 27/45 | Arek/8192/lektury-fast | 8 192 | 2,81 | 3,27 | 1,85 | 1,86 | 1,76 | 2,78 |
| 28/45 | ppuzio/tokenizers/v1-ogniem-10k | 10 000 | 2,73 | 3,13 | 1,83 | 1,77 | 1,63 | 2,57 |
| 31/45 | Arek/4096/lektury-fast | 4 096 | 2,55 | 2,90 | 1,74 | 1,77 | 1,64 | 2,47 |
| 32/45 | ola/quo_vadis_tokenizer_4k | 4 096 | 2,48 | 2,80 | 1,69 | 1,36 | 1,28 | 2,36 |
| 33/45 | KasiaMP/wyniki/tokenizer_z_boilerplate | 2 256 | 2,38 | 2,60 | 1,61 | 1,32 | 1,25 | 2,37 |
| 34/45 | Arek/2048/lektury-naive | 2 048 | 2,31 | 2,53 | 1,58 | 1,70 | 1,59 | 2,24 |
| 35/45 | Arek/2048/lektury-fast | 2 048 | 2,31 | 2,59 | 1,63 | 1,70 | 1,57 | 2,26 |
| 37/45 | JakubK/tokenizer_merges | 1 256 | 2,11 | 2,32 | 1,51 | 1,27 | 1,21 | 2,02 |
| 38/45 | Arek/1024/lektury-fast | 1 024 | 2,07 | 2,28 | 1,53 | 1,61 | 1,52 | 2,02 |
| 39/45 | Arek/1024/lektury-naive | 1 024 | 2,06 | 2,22 | 1,49 | 1,59 | 1,53 | 1,98 |
| 41/45 | ola/diverse_tokenizer | 512 | 1,81 | 1,91 | 1,38 | 1,22 | 1,19 | 1,80 |
| 42/45 | Arek/512/lektury-fast | 512 | 1,76 | 1,89 | 1,40 | 1,49 | 1,43 | 1,74 |
| 43/45 | ola/quo_vadis_tokenizer | 512 | 1,74 | 1,87 | 1,35 | 1,19 | 1,15 | 1,71 |
| 44/45 | Arek/512/lektury-naive | 512 | 1,74 | 1,86 | 1,39 | 1,49 | 1,43 | 1,70 |

| tokenizer | exact round-trip (main set) | digits per token | NFD penalty | PL/EN tokens (FLORES) |
|---|---:|---:|---:|---:|
| Arek/32000/slayer-v2 | 100,0% | 1,88 | +63,2% | 0,676 |
| Arek/32000/slayer-v1 | 100,0% | 1,74 | +63,7% | 0,673 |
| maciej/tokenizers/hplt-pl-32k-gpt2 | 100,0% | 1,73 | +64,4% | 0,633 |
| maciej/tokenizers/hplt-pl-32k-pl | 100,0% | 1,54 | +64,3% | 0,632 |
| patryk/polish_bpe_vocab | 100,0% | 1,70 | +56,1% | 0,659 |
| maciej/tokenizers/hplt-pl-16k-pl | 100,0% | 1,43 | +56,5% | 0,647 |
| maciej/tokenizers/hplt-pl-8k-pl | 100,0% | 1,23 | +48,2% | 0,664 |
| ola/polish_bpe_8k | 100,0% | 1,17 | +0,0% | 0,671 |
| Arek/15000/lektury-fast | 100,0% | 1,01 | +44,7% | 0,610 |
| Arek/8192/lektury-fast | 100,0% | 1,01 | +40,1% | 0,639 |
| ppuzio/tokenizers/v1-ogniem-10k | 100,0% | 1,00 | +40,5% | 0,661 |
| Arek/4096/lektury-fast | 100,0% | 1,00 | +33,8% | 0,678 |
| ola/quo_vadis_tokenizer_4k | 100,0% | 1,00 | +33,7% | 0,685 |
| KasiaMP/wyniki/tokenizer_z_boilerplate | 100,0% | 1,00 | +31,7% | 0,699 |
| Arek/2048/lektury-naive | 100,0% | 1,00 | +28,5% | 0,709 |
| Arek/2048/lektury-fast | 100,0% | 1,00 | +28,4% | 0,712 |
| JakubK/tokenizer_merges | 100,0% | 1,00 | +25,3% | 0,739 |
| Arek/1024/lektury-fast | 100,0% | 1,00 | +23,1% | 0,762 |
| Arek/1024/lektury-naive | 100,0% | 1,00 | +23,5% | 0,760 |
| ola/diverse_tokenizer | 100,0% | 1,02 | +20,3% | 0,818 |
| Arek/512/lektury-fast | 100,0% | 1,00 | +17,3% | 0,839 |
| ola/quo_vadis_tokenizer | 100,0% | 1,00 | +17,9% | 0,820 |
| Arek/512/lektury-naive | 100,0% | 1,00 | +18,6% | 0,845 |

## 64k

| place* | tokenizer | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 7/23 | Arek/64000/slayer-v2 | 64 000 | 4,59 | 5,30 | 3,27 | 2,90 | 2,57 | 4,99 |
| 10/23 | Arek/64000/slayer-v1 | 64 000 | 4,55 | 5,35 | 3,28 | 2,93 | 2,58 | 4,90 |
| 12/23 | maciej/tokenizers/hplt-pl-64k-pl | 64 000 | 4,51 | 5,38 | 3,00 | 2,42 | 2,14 | 4,93 |

| tokenizer | exact round-trip (main set) | digits per token | NFD penalty | PL/EN tokens (FLORES) |
|---|---:|---:|---:|---:|
| Arek/64000/slayer-v2 | 100,0% | 2,14 | +51,0% | 0,698 |
| Arek/64000/slayer-v1 | 100,0% | 1,90 | +51,5% | 0,694 |
| maciej/tokenizers/hplt-pl-64k-pl | 100,0% | 1,60 | +71,6% | 0,631 |

## 96k and more

| place* | tokenizer | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3/28 | Arek/512000/slayer-v2 | 512 000 | 5,35 | 6,23 | 4,57 | 3,68 | 3,29 | 5,46 |
| 8/28 | Arek/256000/slayer-v2 | 256 000 | 5,18 | 6,03 | 4,15 | 3,46 | 3,11 | 5,38 |
| 21/28 | Arek/128000/slayer-v2 | 128 000 | 4,92 | 5,72 | 3,70 | 3,21 | 2,86 | 5,24 |
| 24/28 | Arek/115200/slayer-v2 | 115 200 | 4,88 | 5,67 | 3,63 | 3,18 | 2,84 | 5,21 |

| tokenizer | exact round-trip (main set) | digits per token | NFD penalty | PL/EN tokens (FLORES) |
|---|---:|---:|---:|---:|
| Arek/512000/slayer-v2 | 100,0% | 2,63 | +48,8% | 0,831 |
| Arek/256000/slayer-v2 | 100,0% | 2,46 | +51,9% | 0,779 |
| Arek/128000/slayer-v2 | 100,0% | 2,40 | +51,3% | 0,732 |
| Arek/115200/slayer-v2 | 100,0% | 2,38 | +54,9% | 0,726 |

\* Place among all tokenizers of the group (67 + 30) by PL dynaword (9). Tables show only the 30 new ones.

## Limitations

- Still compression and technical features only; no model was trained.
- Our reader could differ from an author's encoder where the file does not state pre-tokenization or states it only verbally (Arek v2); see the sensitivity note above. Elsewhere, agreement is supported by KasiaMP's example (1/1), the independent test BPE, merge/vocabulary consistency in every file, and 100% main-set round-trip.
- Same small samples as `RAPORT.md` (~130 KB per dynaword domain); differences below 1–2% are not decisive. Dynaword is a public training set, so the PL dynaword column may favour tokenizers trained on it; PL FLORES does not.
- The “96k+” group is internally uneven (115k–512k tokens); read places together with the vocab column.

