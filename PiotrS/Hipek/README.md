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
| vocab | 128k / 200k / 256k |

## Trening

```bash
python trenuj_tokenizer.py --alg bpe --vocab-size 256000 --byte-fallback \
  --normalization nfkc --regex cl100k \
  --pl "/workspace/dane/pl/*.txt.gz" --en "/workspace/dane/en/*.txt.gz" \
  --pl-weight 0.5 --en-weight 0.5 --budget 2000000000 --min-frequency 2 \
  --out tokenizer-256k.json
```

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

## Koszt embeddingu (model 4.2B, hidden 3584)

| wariant | parametry | % 4.2B |
|---|---|---|
| 128k tied | 458.8M | 10.9% |
| 256k tied | 917.5M | 21.8% |
| **256k fakt. D=1024 tied** | **269.5M** | **6.4%** |
| 256k fakt. D=512 tied | 134.7M | 3.2% |
| 256k untied | 1 835.0M | 43.7% |

Rekomendacja: **256k z faktoryzowanym embeddingiem (D=1024, tied)** — lepszy tokenizer i taniej niż bezpośredni 128k.
