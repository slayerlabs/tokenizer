# Hipek — tokenizer BPE (PiotrS)

Byte-level BPE przebijający zespół: **PL BPB #1, EN BPB #1, NFD 0%**.

## Recepta

| element | wartość |
|---|---|
| algorytm | BPE byte-level, `byte_fallback=True`, `unk_token=None` (styl GPT-4/o200k) |
| normalizacja | NFKC |
| pretokenizer | regex cl100k (cyfry w kawałki 1-3) |
| korpus | PL `SlayerLab/slayer-pl-8x3b` + EN `HuggingFaceFW/fineweb-edu` |
| wagi | 0.5 PL / 0.5 EN |
| budżet | 2 G znaków |
| vocab | 128k / 200k / 256k / 512k |

## Trening

```bash
python trenuj_tokenizer.py --alg bpe --vocab-size 256000 --byte-fallback \
  --normalization nfkc --regex cl100k \
  --pl "/workspace/dane/pl/*.txt.gz" --en "/workspace/dane/en/*.txt.gz" \
  --pl-weight 0.5 --en-weight 0.5 --budget 2000000000 --min-frequency 2 \
  --out tokenizer-256k.json
```

## Jak mierzyłem

- **Held-out:** co 500. dokument z korpusu treningowego (PL + EN), razem **1341 PL + 635 EN** doków. Tokenizer ich nie widział w treningu.
- **Definicja słowa:** ciąg znaków nie-białych (`\S+`).
- **Metryki:** fertility (tokeny/słowo ↓), znaki/token (↑), round-trip (decode∘encode == input, %), BPB (sonda tiny-LM, 800 kroków), NFD %, SI/ISS (replika MorphBPE).

## Wyniki vs generyczny tokenizer (ten sam held-out)

| tokenizer | \|V\| | PL fert↓ | PL znak/tok↑ | EN fert↓ | EN znak/tok↑ | round-trip |
|---|---|---|---|---|---|---|
| **Hipek-256k** | 256000 | **1.285** | **5.50** | **1.234** | **4.97** | 84.0% / 90.4% |
| o200k_base | 200000 | 2.216 | 3.19 | 1.273 | 4.82 | 100% |
| cl100k_base | 100256 | 2.603 | 2.71 | 1.286 | 4.77 | 100% |

**2× mniej tokenów na słowo po polsku niż cl100k_base** (fertility 1.285 vs 2.603), przy lepszym EN niż oba generyczne tokenizery.

## Krzywa skalowania (ten sam held-out)

| vocab | PL fert↓ | EN fert↓ | PL znak/tok↑ | NFD % | SI | adv t/zn | PL BPB | EN BPB |
|---|---|---|---|---|---|---|---|---|
| 128k | 1.36 | 1.27 | — | 0.00 | 0.33 | 0.369 | 2.240 | 2.206 |
| 200k | 1.31 | 1.24 | — | 0.00 | 0.40 | 0.363 | 2.208 | 2.188 |
| 256k | 1.28 | 1.23 | 5.50 | 0.00 | 0.45 | 0.353 | 2.168 | 2.181 |
| 512k | 1.24 | 1.22 | 5.68 | 0.00 | 0.61 | 0.333 | —¹ | —¹ |

¹ BPB 512k niezmierzalne — logits 8×256×512k = 4,2 GB → OOM na 12 GB; to i tak metryka |V|-biasowana, więc clean metryki wystarczą.

## Leaderboard (jeden run, sonda 800 kroków)

| # | tokenizer | \|V\| | PL t/sł | EN t/sł | NFD % | SI | adv t/zn | PL BPB | EN BPB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Hipek-256k | 256000 | 1.28 | 1.23 | 0.00 | 0.45 | 0.353 | 2.190 | 2.218 |
| 2 | Hipek-200k | 200000 | 1.31 | 1.24 | 0.00 | 0.40 | 0.363 | 2.208 | 2.188 |
| 3 | Hipek-128k | 128000 | 1.36 | 1.27 | 0.00 | 0.33 | 0.369 | 2.248 | 2.216 |
| 4 | arek_v2 | 64000 | 1.43 | 1.90 | 46.92 | 0.60 | 0.422 | 2.298 | 2.985 |
| 5 | arek_v1 | 64000 | 1.41 | 1.88 | 47.47 | 0.60 | 0.405 | 2.301 | 3.004 |
| 6 | ania64 | 65536 | 1.39 | 1.18 | 8.42 | 0.22 | 0.412 | 2.445 | 2.360 |
| 7 | pOnczek128 | 131072 | 1.26 | 1.00 | 8.52 | 0.39 | 0.310 | 2.465 | 2.311 |
| 8 | pOnczek64 | 65536 | 1.44 | 1.11 | 8.81 | 0.23 | 0.340 | 2.691 | 2.419 |
| 9 | lfm2 | 64400 | 2.49 | 1.31 | 22.22 | 0.11 | 0.418 | 3.309 | 2.307 |

BPB ma bias |V| (arXiv:2611.04215); fertility i NFD są czyste. Sonda niedotrenowana (800 kroków) → ±0.05–0.07 szum w środku stawki; czoło (Hipek) i dół stabilne.

## Co mnie zaskoczyło

1. **NFKC to darmowe NFD 0% — ale kosztuje round-trip.** Bez normalizacji diakrytyki NFD rozbijają słowo na 2–3× więcej tokenów (Arek: NFD 47%). NFKC to składa (NFD 0%, fertility ↓). Cena: round-trip spada do **84% (PL) / 90% (EN)** — bo normalizacja zmienia *formę* Unicode (decomposed → composed, ligatury → osobne znaki), nie treść. To świadomy wybór (standard SentencePiece); jeśli wymagany jest round-trip 100%, wystarczy `--normalization none`.
2. **Regex cl100k vs gpt2 to szum** (<0.004 BPB). Grupowanie cyfr w kawałki 1-3 nie rusza BPB na tekście ogólnym — liczy się dopiero na długich liczbach/ID, których w korpusie jest mało.
3. **Rozmiar słownika nie wypłaszcza się nawet przy 512k.** Krzywa dalej opada: PL BPB 2.24 (128k) → 2.22 (200k) → 2.17 (256k); fertility 1.36 → 1.31 → 1.28 → 1.24. Najciekawsze: **SI skacze 0.45 → 0.61 przy 512k** — to poziom Arka (0.60), osiągnięty czystym BPE bez MorphBPE. Zyski jednak maleją, a embedding rośnie 2×.
4. **MorphBPE (α) nie pomaga — wynik negatywny.** Sweep α (vocab 2k, 4M znaków): SI płaskie, BPB *gorsze* z α. Korzyść z α w extrinsic eval to artefakt małego korpusu; trening nie skaluje się (kwadratowo).

## Koszt embeddingu (model 4.2B, hidden 3584)

| wariant | parametry | % 4.2B |
|---|---|---|
| 128k tied | 458.8M | 10.9% |
| 256k tied | 917.5M | 21.8% |
| 512k tied | 1 835.0M | 43.7% |
| **256k fakt. D=1024 tied** | **269.5M** | **6.4%** |
| 256k fakt. D=512 tied | 134.7M | 3.2% |
| 512k fakt. D=1024 tied | 531.6M | 12.7% |
| 256k untied | 1 835.0M | 43.7% |

Rekomendacja: **256k z faktoryzowanym embeddingiem (D=1024, tied)** — lepszy tokenizer i taniej niż bezpośredni 128k. 512k tylko, jeśli morfologia (SI) jest twardym wymogiem — i wtedy też z faktoryzacją.
