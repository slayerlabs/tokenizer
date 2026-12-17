# Community tokenizers for Slayer: an independent measurement on identical texts

Measured 2026-12-12 with `tokenizers` 0.23.3 on a laptop CPU. **75 tokenizer files measured**
(PR #36–#44 candidates, official Slayer v9.1/v9.2/v10/v11.1, pOnczek v4, our TOKENIZATOREX 2.2.1, older folders on `main`, and 8 PiotrSty HF contest entries from `wyniki_hf.json`, revisions from leaderboard.json);
**30 files not measured** because they are not in the `tokenizers` library format and would need the author's own code, which we did not run.
The full report is in Polish: `RAPORT.md`. Numbers use a decimal comma.

This measures **compression and technical properties only**. No model was trained; nothing here says which tokenizer gives a better model.

## Method

- Every tokenizer receives **byte-identical input** (SHA-256 of each corpus in `teksty.json`, verified before measuring), same script, `add_special_tokens=False`.
- **Bytes per token** = UTF-8 bytes of the original text / tokens (higher = fewer tokens).
- Texts with a clear licence: 9 domains of `SlayerLab/polish-dynaword` (official documents, CC BY / CC BY-SA, EU reuse policy), the 1004 FLORES/SIB-200
  sentences in Polish and the same sentences in English (CC BY-SA 4.0), CPython 3.12.10 sources in Python and C (PSF-2.0).
  BZP procurement notices (our own extracted file) are used for counting only and are not published.
- Also measured: exact round-trip (`decode(encode(x)) == x`), bytes lost after decode, share of raw-byte tokens (no tokenizer here has `<unk>`),
  digit splitting on 3000 random numbers, NFD penalty on Polish, PL/EN token ratio on parallel sentences.
- **A larger vocabulary naturally gives more bytes per token**, so results are grouped by vocabulary size. Do not compare across groups.
- Small samples (about 130 KB per domain): differences below 1–2% are not meaningful. Part of the candidates trained on polish-dynaword,
  so the FLORES column is the cleaner one.

## Results (bytes per token; bold = best in table; `*` = tokenizer drops bytes)

### Vocabulary up to 32k

| tokenizer | source | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP notices |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TOKENIZATOREX-2.2-32k | ours (HF) | 32 000 | **4,58** | **5,35** | 2,71 | 1,77 | 1,61 | **5,00** |
| TOKENIZATOREX-2.2-24k | ours (HF) | 24 000 | 4,37 | 5,02 | 2,61 | 1,73 | 1,58 | 4,69 |
| slayer-tokenizer-superbpe-32k | PR #39 — contest entry (HF, revision from leaderboard.json) | 32 732 | 4,27 | 4,87 | **4,99** | 2,50 | 2,11 | 4,68 |
| Slayer-v10-32k-PP | HF SlayerLab | 32 768 | 4,20 | 4,77 | 4,90 | 3,90 | **3,37** | 4,46 |
| pOnczek-v3-32k | PR #41 | 32 768 | 4,16 | 4,50 | 4,83 | **3,97** | 3,28 | 4,41 |
| TOKENIZATOREX-2.2-16k | ours (HF) | 16 000 | 4,01 | 4,58 | 2,43 | 1,66 | 1,54 | 4,30 |

### Vocabulary 64k

| tokenizer | source | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP notices |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ania-tokv2-F3-clT | PR #44 | 65 536 | **4,82** | 5,57 | 5,60 | 4,13 | 3,48 | 4,84 |
| slayer-tokenizer-superbpe-64k | PR #39 — contest entry (HF, revision from leaderboard.json) | 63 964 | 4,79 | **5,61** | 5,60 | 3,26 | 2,69 | **5,30** |
| pOnczek-v3-64k | PR #41 | 65 536 | 4,74 | 5,23 | 5,47 | 4,32 | 3,51 | 5,04 |
| Slayer-v9.2-64k | HF SlayerLab | 65 536 | 4,64 | 5,32 | 5,51 | 4,27 | 3,64 | 5,08 |
| Ania-tokv2-F0-cl | PR #44 | 65 536 | 4,59 | 5,15 | 5,34 | 4,16 | 3,52 | 4,62 |
| pOnczek-v1-64k | PR #36 | 65 536 | 4,59 | 5,21 | 5,45 | 4,26 | 3,45 | 4,90 |
| Slayer-v9.1-64k | HF SlayerLab | 65 536 | 4,57 | 5,25 | 5,48 | 4,26 | 3,64 | 5,01 |
| pOnczek-v2-64k | PR #40 | 65 536 | 4,55 | 5,11 | 5,49 | 4,29 | 3,46 | 4,83 |
| Slayer-v11.1-64k-PP | HF SlayerLab | 65 536 | 4,50 | 5,18 | 5,29 | **4,45** | **4,06** | 4,60 |
| Slayer-v9-64k-Arek | PR #37 | 65 536 | 4,50 | 5,22 | 5,43 | 4,12 | 3,51 | 4,75 |
| Kuba-tok64k | PR #38 | 65 536 | 4,48 | 5,44 | 5,29 | 4,07 | 3,49 | 4,79 |
| GregA-v6.0c-64k | PR #42 | 65 536 | 4,43 | 4,98 | 5,20 | 4,21 | 3,60 | 4,57 |
| Slayer-v11.1-64k-BPE | HF SlayerLab | 65 536 | 4,42 | 5,07 | 5,20 | 4,38 | 3,99 | 4,56 |
| Aciciapla-v0.2-64k | PR #43 | 65 536 | 4,39 | 5,34 | 5,15 | 4,00 | 3,26 | 4,65 |
| Ania-tokv2-F2-kur40dr | PR #44 | 65 536 | 4,22 | 4,64 | **6,17** | 4,20 | 3,49 | 4,30 |
| Ania-tokv2-F1-cl | PR #44 | 65 536 | 4,19 | 4,62 | 6,14 | 4,09 | 3,41 | 4,18 |
| Aciciapla-v0.2-64k-ns | PR #43 | 65 536 | 4,06 | 4,91 | 4,48 | 3,58 | 3,09 | 4,34 |

| tokenizer | model | normalizer | special tokens | exact round-trip | round-trip vs NFC | bytes lost/changed | raw-byte tokens | digits per token | NFD penalty | PL/EN tokens (FLORES) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ania-tokv2-F3-clT | Unigram/PathPiece | none | 256 | 100,0% | 100,0% | 0,00% | 0,34% | 2,60 | +77,1% | 1,138 |
| slayer-tokenizer-superbpe-64k | BPE | none | 0 | 100,0% | 100,0% | 0,00% | 0,88% | 2,04 | +77,2% | 1,130 |
| pOnczek-v3-64k | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,34% | 2,30 | +9,7% | 1,184 |
| Slayer-v9.2-64k | BPE | NFC | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,60 | +0,0% | 1,172 |
| Ania-tokv2-F0-cl | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,24% | 2,60 | +70,0% | 1,173 |
| pOnczek-v1-64k | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,33% | 2,30 | +9,3% | 1,185 |
| Slayer-v9.1-64k | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,60 | +9,0% | 1,182 |
| pOnczek-v2-64k | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,30 | +9,5% | 1,216 |
| Slayer-v11.1-64k-PP | Unigram/PathPiece | none | 256 | 100,0% | 100,0% | 0,00% | 0,40% | 1,96 | +23,3% | 1,156 |
| Slayer-v9-64k-Arek | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,26% | 2,60 | +8,9% | 1,178 |
| Kuba-tok64k | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,76% | 1,00 | +26,2% | 1,101 |
| GregA-v6.0c-64k | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,36% | 2,60 | +56,4% | 1,183 |
| Slayer-v11.1-64k-BPE | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,39% | 1,96 | +24,6% | 1,162 |
| Aciciapla-v0.2-64k | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,25% | 1,00 | +8,5% | 1,091 |
| Ania-tokv2-F2-kur40dr | Unigram/PathPiece | none | 256 | 100,0% | 100,0% | 0,00% | 0,32% | 2,60 | +59,6% | 1,506 |
| Ania-tokv2-F1-cl | Unigram/PathPiece | none | 256 | 100,0% | 100,0% | 0,00% | 0,32% | 2,60 | +59,4% | 1,503 |
| Aciciapla-v0.2-64k-ns | BPE | none | 256 | 100,0% | 100,0% | 0,00% | 0,19% | 1,00 | +21,0% | 1,033 |

### Vocabulary 96k and above

| tokenizer | source | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP notices |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HIP-tokenizer | PR #39 — contest entry (HF, revision from leaderboard.json) | 262 089 | **6,05** | **7,26** | 6,82 | 4,22 | 3,57 | – |
| HIP-BEAT-256k | PR #39 — contest entry (HF, revision from leaderboard.json) | 262 144 | 6,03 | 7,20 | **6,93** | 4,32 | 3,66 | **6,65** |
| slayer-tokenizer-superbpe-256k | PR #39 — contest entry (HF, revision from leaderboard.json) | 262 089 | 5,93 | 7,16 | 6,73 | 4,11 | 3,50 | 6,58 |
| Slayer-v10-256k-PP | HF SlayerLab | 262 144 | 5,82 | 7,02 | 6,67 | 4,76 | 4,20 | 6,29 |
| HIP-tokenizer-128k | PR #39 — contest entry (HF, revision from leaderboard.json) | 131 017 | 5,51 | 6,52 | 6,25 | 3,96 | 3,38 | – |
| HIP-BEAT | PR #39 — contest entry (HF, revision from leaderboard.json) | 131 072 | 5,42 | 6,41 | 6,11 | 3,66 | 3,04 | 5,66 |
| slayer-tokenizer-superbpe-128k | PR #39 — contest entry (HF, revision from leaderboard.json) | 131 017 | 5,40 | 6,41 | 6,15 | 3,85 | 3,32 | 6,01 |
| pOnczek-v4-128k | HF SlayerLab | 131 072 | 5,38 | 6,22 | 6,02 | **4,94** | 3,92 | 5,77 |
| Slayer-v10-128k-PP | HF SlayerLab | 131 072 | 5,32 | 6,26 | 6,12 | 4,52 | 3,92 | 5,72 |
| pOnczek-v3-128k | PR #41 | 131 072 | 5,31 | 6,01 | 6,11 | 4,61 | 3,72 | 5,68 |
| Hipek-256k* | PR #39 — old class version (NFKC) | 256 000 | 5,18 | 5,89 | 5,02 | 3,65 | 3,12 | 5,40 |
| pOnczek-v1-128k | PR #36 | 131 072 | 5,16 | 6,01 | 6,10 | 4,54 | 3,63 | 5,51 |
| Slayer-v9.1-128k | HF SlayerLab | 131 072 | 5,13 | 6,06 | 6,08 | 4,52 | 3,93 | 5,62 |
| Hipek-200k* | PR #39 — old class version (NFKC) | 200 000 | 5,09 | 5,77 | 4,98 | 3,56 | 3,04 | 5,33 |
| Slayer-v11.1-128k-PP | HF SlayerLab | 131 072 | 5,01 | 5,86 | 5,82 | 4,74 | **4,31** | 5,07 |
| GregA-v6.0c-128k | PR #42 | 131 072 | 4,98 | 5,74 | 5,79 | 4,46 | 3,86 | 5,14 |
| pOnczek-v1-96k | PR #36 | 98 304 | 4,93 | 5,69 | 5,83 | 4,42 | 3,56 | 5,29 |
| Slayer-v11.1-128k-BPE | HF SlayerLab | 131 072 | 4,92 | 5,76 | 5,74 | 4,67 | 4,24 | 5,03 |
| Hipek-128k* | PR #39 — old class version (NFKC) | 128 000 | 4,88 | 5,52 | 4,90 | 3,43 | 2,87 | 5,19 |
| Slayer-v11.1-96k-PP | HF SlayerLab | 98 304 | 4,81 | 5,57 | 5,61 | 4,63 | 4,22 | 4,91 |
| Aciciapla-v0.2-128k | PR #43 | 131 072 | 4,81 | 6,04 | 5,74 | 4,29 | 3,48 | 5,06 |
| Slayer-v11.1-96k-BPE | HF SlayerLab | 98 304 | 4,72 | 5,47 | 5,53 | 4,55 | 4,15 | 4,87 |
| Aciciapla-v0.2-128k-ns | PR #43 | 131 072 | 4,34 | 5,37 | 4,72 | 3,71 | 3,22 | 4,63 |

Technical tables for all groups and the older `main` folders: `tabele.md`, `wyniki.json`.

## Correction after the authors' comments

- **Hipek (PiotrSty, PR #39):** we first measured the old version from the `PiotrS/Hipek` catalogue (NFKC, labelled "old class version" above):
  exact round-trip 80,1% on the main set, 1,51% of bytes lost/changed and NFD penalty +0,0%.
  The tables now also include the PiotrSty HF contest entries (8 files, revisions from leaderboard.json): all have the newline token `Ċ`,
  exact round-trip 100,0% on the main set and 0,00% of bytes lost/changed, but no normalizer, so the NFD penalty is
  +65,7%…+99,6% instead of 0,0% for the old version. In Polish (PL dynaword) the new 128k have 5,40–5,51
  vs old Hipek-128k 4,88; the new 256k 5,93–6,05 vs 5,18.
  For `HIP-tokenizer` and `HIP-tokenizer-128k` the BZP column is a dash (encoding error on 7 BZP documents; details in `RAPORT_HF_HIPEK.md`).
- **GregA v6.0c (PR #42):** this is a what-if analysis, not a result for the author's file. The author file without a normalizer has an NFD penalty of
  +56,4% (64k) and +57,2% (128k); a copy of the file with an added NFC normalizer
  (in memory only, author file unchanged) has an NFD penalty of +0,0% / +0,0%
  at the same vocabulary size. Token counts on already-NFC texts do not change. Details: `RAPORT_HF_HIPEK.md`.

## What each author's tokenizer does best

- **pOnczek (PR #36, #40, #41):** v3-128k is the best PR-candidate file in the 96k+ group (HF entries excluded; PL 5,31, EN 6,11); v3-64k is third in Polish in the combined 64k group
  and the best PR candidate on Python; v3-32k has the best Python at 32k. 100% round-trip, low NFD penalty. Note: the shipped pre-tokenizer has no digit rule
  although PR #41 describes right-to-left 3-digit grouping (`1234567` → `12345¦67`).
- **Slayer v9-64k by Arek (PR #37):** very predictable splitting (digits always in threes from the right, a year is always 2 tokens), 100% round-trip,
  NFD penalty +8,9%; clearly better than v8 on the same texts.
- **Kuba tok64k (PR #38):** third-best Polish FLORES in the combined 64k group (5,44, behind HF superbpe-64k and Ania F3), balanced PL/EN (1,101), single-digit tokens by design.
- **Old Hipek from `PiotrS/Hipek` (PR #39, NFKC):** NFD penalty 0% (NFKC) confirmed and a very balanced PL/EN ratio. Issue: the vocabulary has no newline token, so `tokenizers` silently drops `\n`
  (round-trip 80,1%, 1,51% of bytes lost); its compression figures are therefore slightly inflated and code results are not comparable. The PiotrSty HF contest entries have the newline token and exact round-trip 100,0% on the main set (see Correction below).
- **GregA v6.0c (PR #42):** best C code among PR candidates in both groups (3,60 / 3,86), consistent digit grouping; trades some Polish for code versus v5.2.
- **Aciciapla v0.2 (PR #43):** superword variants have high Polish FLORES and the lowest NFD penalty among non-normalising 64k tokenizers; `-ns` variants have the most balanced PL/EN
  ratio at 64k and the fewest raw-byte tokens, with lower compression, exactly as the author states. All four are lossless.
- **Ania tokv2 (PR #44):** F3-clT has the highest Polish compression in the whole 64k group (4,82), 4,9% above her own plain-BPE control F0;
  F1/F2 have the highest English compression at 64k (6,17). Weak spot: NFD penalty of +59–77%.
- **Official:** v9.2-64k is best on BZP at 64k among the original files with 0% NFD penalty (HF superbpe-64k is higher, 5,30); v11.1 is best on C code (and on Python at 64k); v10-256k has the highest compression among officials (largest vocabulary), while in the combined tables HF HIP-tokenizer (6,05) and HIP-BEAT-256k (6,03) are higher in Polish.

## Our TOKENIZATOREX 2.2.1, honestly

A Polish-only tokenizer with a deliberately small vocabulary (16k–32k). In the up-to-32k group it is first in Polish (4,58 dynaword, 5,35 FLORES)
and roughly matches 64k tokenizers there (v9.1: 4,57). It does **not** beat 128k tokenizers and is not expected to. In English (2,71) and code (1,77)
it is about twice as bad as any mixed tokenizer, including same-size ones. Its exact round-trip is 96,6% because it folds Unicode spaces and applies NFC;
every candidate except old Hipek has 100%.

## Verification

- A second, independent script (`skrypty/kontrola.py`: `transformers.PreTrainedTokenizerFast`, one document at a time, texts re-read from the raw sources)
  reproduced bytes, token counts and round-trip counts in **35/35** tokenizer × corpus pairs (5 tokenizers, 7 corpora).
- Token counts match the published PR #45 measurement in **104/104** shared tokenizer × corpus pairs.

## Limitations

Compression only; small samples; code is Python and C from one project; English is FLORES only; no agent sessions, JSON, maths or llama.cpp parity;
possible training-data overlap with polish-dynaword; special-token injection not tested.
