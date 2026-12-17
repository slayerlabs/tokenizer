# Hugging Face: PiotrSty tokenizers (contest submission) measured with the same procedure + GregA and NFC (what-if)

Measured 2026-12-13 with `tokenizers` 0.23.3, Python 3.12.10, on a laptop CPU.
Texts and measures are identical to `RAPORT.md` and `RAPORT_30.md`: byte-identical input (SHA-256 in `teksty.json`, checked before
measuring; unchanged `skrypty/pomiar.py:measure`), `add_special_tokens=False`. Measured: **8 files from HF** (below), added to the
previous 97 measurement entries (67 + 30; in rankings the duplicate HF copy `pOnczek-v3-128k-HF` of the same file is counted once,
as in `RAPORT.md`, so rankings cover 104 unique files: 46 + 24 + 34).

This measures **compression and technical properties only**. No model was trained.

## In short

- **The new files fix the main flaw of the old `PiotrS/Hipek` catalogue (PR #39):** all 8 HF tokenizers contain the newline token `Ċ`
  (the ByteLevel character for byte 0x0A), and exact round-trip on the main set is **100.0%** for each (old Hipek: 80.1%, 1.51% of bytes
  lost/changed on the main set).
- **Polish compression is clearly higher than the old Hipek of similar size.** New 128k: PL dynaword 5.40–5.51
  vs old Hipek-128k 4.88; new 256k: 5.93–6.05 vs old Hipek-256k 5.18.
  On PL FLORES (no newlines, so no inflation for old Hipek): new 128k 6.41–6.52 vs 5.52;
  new 256k 7.16–7.26 vs 5.89.
- **Places in size groups (by PL dynaword, among 97+8):** in 96k+ first is `HIP-tokenizer` (6.05, place 1/34),
  second `HIP-BEAT-256k` (6.03); the 0.3% gap is below the 1–2% meaningfulness threshold used here.
  In 64k `slayer-tokenizer-superbpe-64k` has 4.79 (place 2/24; first there is Ania-tokv2-F3-clT 4.82),
  and on PL FLORES superbpe-64k 5.61 is first in the 64k group. Up to 32k superbpe-32k has 4.27 (place 5/46).
- **Two exceptions to "lossless" appear only on BZP** (additional set, 800 notices): superbpe (4 files) reproduce 793/800 documents —
  in 7 documents an astral-plane private-use character U+100000/U+100001 comes back as U+FFFD; `HIP-tokenizer` and `HIP-tokenizer-128k`
  do not encode those 7 documents at all (library error for a missing `unk_id`), so their full measurement with BZP does not exist and the
  BZP column below is a dash (they were measured with `--bez-bzp`; the error is recorded in `wyniki_hf.json`). HIP-BEAT and HIP-BEAT-256k have BZP 800/800.
- **All 256 single-character ByteLevel byte tokens occur only in both HIP-BEAT files (256/256).** The other six have 238/256
  (superbpe 32k/64k) or 240/256 (superbpe 128k/256k, HIP-tokenizer, HIP-tokenizer-128k); bytes 192, 193 and 242–255 are missing
  (superbpe 32k/64k additionally 238 and 241). Token `Ċ` (byte 10) is present in all eight.
- **The NFD penalty is the reverse of old Hipek:** the new files have no normalizer, so Polish text in NFD costs +65.7% to +99.6% more
  tokens (old Hipek with NFKC: 0.0%). They are exact w.r.t. NFD though: decode after NFD returns NFD for 1004/1004 PL sentences.
- **GregA NFC (what-if, section below):** adding an NFC normalizer to a copy of GregA v6.0c files brings the NFD penalty from +56.4% / +57.2%
  to 0.0% without changing vocabulary size; token counts on already-NFC texts do not change. The author's exact "23 instead of 39" example
  cannot be reproduced from his comment because the comment does not give the test sentence — an explicitly adopted sentence is used below.

## Sources: contest Space and revisions

Contest Space: `SlayerLab/slayer-of-tokenizers-leaderboard`. File `leaderboard.json`:
- URL (pinned Space revision): https://huggingface.co/spaces/SlayerLab/slayer-of-tokenizers-leaderboard/resolve/f094a741fbaef48605cca26f1792ed5165f6a934/data/leaderboard.json
- URL (main): https://huggingface.co/spaces/SlayerLab/slayer-of-tokenizers-leaderboard/resolve/main/data/leaderboard.json
- Space revision (commit): `f094a741fbaef48605cca26f1792ed5165f6a934`
- SHA-256 of `leaderboard.json`: `654a829b4d20425344daef195fe73d9fd849f74545fa3b3c829da58dfa7a841e` (179,964 bytes)

For each of the 8 repos the revision comes from `leaderboard.json` (field `revision`); in all eight it equals the current HF commit
on the download date (2026-12-13) — marked in `zrodla_hf.json` (`zgodna_z_aktualnym`). Only `tokenizer.json` and `tokenizer_config.json`
were downloaded (no `special_tokens_map.json` exists in any of the eight repos); no weights, no HF tokens.
Full revisions, URLs and SHA-256 of every file: `zrodla_hf.json` (script `skrypty/pobierz_hf.py`).

## Results: 8 HF tokenizers

Bytes per token (higher = fewer tokens). Place by "PL dynaword (9)" in the vocabulary group, among 97+8 (duplicate HF excluded, see above).
A dash in BZP = the full measurement failed when encoding BZP (message in `wyniki_hf.json`, field `bzp_blad_kodowania`).

| place | tokenizer | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5/46 | slayer-tokenizer-superbpe-32k | 32,732 | 4.27 | 4.87 | 4.99 | 2.50 | 2.11 | 4.68 |
| 2/24 | slayer-tokenizer-superbpe-64k | 63,964 | 4.79 | 5.61 | 5.60 | 3.26 | 2.69 | 5.30 |
| 1/34 | HIP-tokenizer | 262,089 | 6.05 | 7.26 | 6.82 | 4.22 | 3.57 | – |
| 2/34 | HIP-BEAT-256k | 262,144 | 6.03 | 7.20 | 6.93 | 4.32 | 3.66 | 6.65 |
| 3/34 | slayer-tokenizer-superbpe-256k | 262,089 | 5.93 | 7.16 | 6.73 | 4.11 | 3.50 | 6.58 |
| 5/34 | HIP-tokenizer-128k | 131,017 | 5.51 | 6.52 | 6.25 | 3.96 | 3.38 | – |
| 6/34 | HIP-BEAT | 131,072 | 5.42 | 6.41 | 6.11 | 3.66 | 3.04 | 5.66 |
| 7/34 | slayer-tokenizer-superbpe-128k | 131,017 | 5.40 | 6.41 | 6.15 | 3.85 | 3.32 | 6.01 |

| tokenizer | model | normalizer | special tok. | exact round-trip | vs NFC | bytes lost/changed | raw-byte tok. | digits/token | NFD penalty | PL/EN tokens | ByteLevel byte tokens (of 256) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| slayer-tokenizer-superbpe-32k | BPE | none | 0 | 100.0% | 100.0% | 0.00% | 0.93% | 1.77 | +65.7% | 1.160 | 238/256 |
| slayer-tokenizer-superbpe-64k | BPE | none | 0 | 100.0% | 100.0% | 0.00% | 0.88% | 2.04 | +77.2% | 1.130 | 238/256 |
| HIP-tokenizer | Unigram/PathPiece | none | 0 | 100.0% | 100.0% | 0.00% | 0.35% | 2.42 | +88.3% | 1.063 | 240/256 |
| HIP-BEAT-256k | Unigram/PathPiece | none | 0 | 100.0% | 100.0% | 0.00% | 0.36% | 2.36 | +99.6% | 1.090 | 256/256 |
| slayer-tokenizer-superbpe-256k | BPE | none | 0 | 100.0% | 100.0% | 0.00% | 0.35% | 2.32 | +87.9% | 1.063 | 240/256 |
| HIP-tokenizer-128k | Unigram/PathPiece | none | 0 | 100.0% | 100.0% | 0.00% | 0.57% | 2.61 | +90.4% | 1.085 | 240/256 |
| HIP-BEAT | Unigram/PathPiece | none | 0 | 100.0% | 100.0% | 0.00% | 0.72% | 2.42 | +75.2% | 1.078 | 256/256 |
| slayer-tokenizer-superbpe-128k | BPE | none | 0 | 100.0% | 100.0% | 0.00% | 0.56% | 2.32 | +89.5% | 1.087 | 240/256 |

Notes: on BZP (outside the main set) superbpe reproduces 793/800 and HIP-BEAT 800/800; HIP-tokenizer/-128k fail to encode the 7 BZP
documents containing U+100000. All 8 files have 0 added/special tokens in `tokenizer.json`. Code is the weakest column of these tokenizers
relative to group leaders (e.g. Python: superbpe-64k 3.26 vs Slayer-v11.1-64k-PP 4.45).

### Digits

| tokenizer | 2024 | 1234567 | 1234567890 | 1 234 567,89 zł | 2024-01-19 | years 1900–2099 | random 4/7/10/12 digits (mean tokens) |
|---|---|---|---|---|---|---|---|
| slayer-tokenizer-superbpe-32k | `20¦24` | `12¦3¦45¦67` | `12¦3¦45¦6¦78¦90` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2.25 / 3.93 / 5.56 / 6.64 |
| slayer-tokenizer-superbpe-64k | `20¦24` | `123¦45¦67` | `123¦45¦6¦78¦90` | `1¦␣¦234¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2.07 / 3.41 / 4.72 / 5.66 |
| slayer-tokenizer-superbpe-128k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1.98 / 3.00 / 4.25 / 5.06 |
| slayer-tokenizer-superbpe-256k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1.97 / 2.99 / 4.23 / 5.05 |
| HIP-tokenizer | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1.97 / 2.98 / 3.95 / 4.33 |
| HIP-tokenizer-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣56¦7,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1.98 / 2.99 / 3.96 / 4.00 |
| HIP-BEAT | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1.97 / 2.98 / 3.96 / 4.33 |
| HIP-BEAT-256k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1.98 / 2.98 / 3.95 / 4.40 |

Digit splitting is statistical (BPE/Unigram), not a fixed grouping rule as in Slayer/GregA; years 1900–2099 are usually 1–2 tokens.

## Comparison with old PiotrS/Hipek

Old catalogue from PR #39 (`PiotrS/Hipek/`, NFKC version) vs the new HF files submitted to the contest.
`HIP-tokenizer` has vocabulary 262,089 in the leaderboard (256K class) although its name carries no size.

| tokenizer | file / source | vocab | PL dynaword (9) | PL FLORES | EN FLORES | exact round-trip | bytes lost/changed | NFD penalty |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Hipek-128k | old PiotrS/Hipek | 128,000 | 4.88 | 5.52 | 4.90 | 80.1% | 1.51% | +0.0% |
| slayer-tokenizer-superbpe-128k | HF PiotrSty | 131,017 | 5.40 | 6.41 | 6.15 | 100.0% | 0.00% | +89.5% |
| HIP-tokenizer-128k | HF PiotrSty | 131,017 | 5.51 | 6.52 | 6.25 | 100.0% | 0.00% | +90.4% |
| HIP-BEAT | HF PiotrSty | 131,072 | 5.42 | 6.41 | 6.11 | 100.0% | 0.00% | +75.2% |
| Hipek-200k | old PiotrS/Hipek | 200,000 | 5.09 | 5.77 | 4.98 | 80.1% | 1.51% | +0.0% |
| Hipek-256k | old PiotrS/Hipek | 256,000 | 5.18 | 5.89 | 5.02 | 80.1% | 1.51% | +0.0% |
| slayer-tokenizer-superbpe-256k | HF PiotrSty | 262,089 | 5.93 | 7.16 | 6.73 | 100.0% | 0.00% | +87.9% |
| HIP-tokenizer | HF PiotrSty | 262,089 | 6.05 | 7.26 | 6.82 | 100.0% | 0.00% | +88.3% |
| HIP-BEAT-256k | HF PiotrSty | 262,144 | 6.03 | 7.20 | 6.93 | 100.0% | 0.00% | +99.6% |

Old Hipek: exact round-trip 80.1% on the main set because its vocabulary has no newline token; its compression
figures outside FLORES are therefore slightly inflated (not corrected here, as in `RAPORT.md`). The new files have `Ċ`, 100.0% exact
round-trip and 0.00% bytes lost on the main set — except BZP details above. None of the new files has a normalizer, so the NFD penalty is
high (+65.7%…+99.6%) instead of old NFKC 0.0%. Model-probe (BPB) claims from PR #39 are not tested here, as in `RAPORT.md`.

## GregA v6.0c and NFC normalization (what-if analysis)

This is not a result for GregA's published file. The author files (`GregA-v6.0c-64k`, `-128k`, no normalizer) were measured as in
`RAPORT.md`; separately, in-memory copies with an added `NFC` normalizer were measured (`skrypty/grega_nfc.py`, copy written only to a
temporary directory; author-file SHA-256 before/after recorded in `wyniki_grega_nfc.json`).

| tokenizer | variant | PL FLORES tokens (original) | PL FLORES tokens in NFD | NFD penalty | decode(NFD) returns NFD | returns NFC | adopted sentence: NFC → NFD (this variant) |
|---|---|---:|---:|---:|---:|---:|---|
| GregA-v6.0c-64k | author file (no normalizer) | 29,511 | 46,159 | +56.4% | 1004/1004 | 17/1004 | 20 → 40 |
| GregA-v6.0c-64k | copy + NFC (in memory) | 29,511 | 29,511 | +0.0% | 17/1004 | 1004/1004 | 20 → 20 |
| GregA-v6.0c-128k | author file (no normalizer) | 25,593 | 40,229 | +57.2% | 1004/1004 | 17/1004 | 18 → 36 |
| GregA-v6.0c-128k | copy + NFC (in memory) | 25,593 | 25,593 | +0.0% | 17/1004 | 1004/1004 | 18 → 18 |

- Author's example: GregA's comment in PR #42 (2026-12-13,
  https://github.com/slayerlabs/tokenizer/pull/42#issuecomment-7670252168) says a test sentence in NFD gives, with an NFC normalizer,
  the same 23 tokens as in NFC, instead of 39. **The comment does not give the sentence**, so the exact 23 vs 39 example cannot be
  reproduced from the comment.
- Adopted test sentence (explicit): "Zażółć gęślą jaźń. ŻÓŁW, Łódź, źdźbło" — the `nfc_polish` edge case from the author's code in the same PR
  (`GregA/code/checks_v6.py`, branch `grega-v6` @41b38f60146ab208aa7e0b2f8f8d63e0c021b258). On it: 64k counts 20 tokens in NFC,
  40 in NFD without a normalizer and 20 in NFD with the NFC copy; 128k respectively 18, 36 and 18. The mechanism from the comment
  (NFC removes the NFD penalty) holds, but 23/39 is not a reproduction of the author's example.
- Corpus scale (PL FLORES in NFD): without a normalizer +56.4% (64k) and +57.2% (128k), as in `RAPORT.md`; with the NFC copy +0.0% in both.
  Vocabulary size does not change. Token counts on already-NFC texts (the whole main set: 0 non-NFC documents) are identical in both
  variants. The only token difference is on BZP (5 non-NFC documents): the NFC copy has
  207 (64k) and
  178 (128k) fewer tokens there, and exact BZP
  round-trip drops from 800/800 to 795/800 because those 5 documents come back in NFC instead of original NFD
  (round-trip vs NFC(x) stays 800/800) — with the NFC copy, decode(NFD) returns NFC for 1004/1004 PL sentences (NFD only for 17
  diacritic-free ones), inversely to the unnormalized file. llama.cpp behaviour (author's stated reason for shipping no normalizer)
  was not tested here; only the `tokenizers` library was measured.

## Limitations

Compression and technical properties only; no model was trained, so nothing here speaks to model probes/BPB. Small samples: differences
below 1–2% are not meaningful (e.g. HIP-tokenizer vs HIP-BEAT-256k: 0.3%). Code is Python and C from one project; no agent sessions/JSON.
Training-data overlap with the public dynaword sample is unknown (PL FLORES is cleaner). HIP-tokenizer/-128k have an empty BZP column due
to the encoding error on 7 documents (above). llama.cpp parity was not checked.

## Reproduce

```
python -I skrypty/pobierz_hf.py
python -I skrypty/pomiar_hf.py
python -I skrypty/grega_nfc.py
python -I skrypty/raport_hf.py
python tests/test_hf_grega.py
python tests/test_czytnik_wlasny.py
```

Files: `wyniki_hf.json`, `wyniki_grega_nfc.json`, `zrodla_hf.json`.

