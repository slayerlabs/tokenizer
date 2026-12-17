### Słownik do 32k

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TOKENIZATOREX-2.2-32k | nasz (HF) | 32 000 | **4,58** | **5,35** | 2,71 | 1,77 | 1,61 | **5,00** |
| TOKENIZATOREX-2.2-24k | nasz (HF) | 24 000 | 4,37 | 5,02 | 2,61 | 1,73 | 1,58 | 4,69 |
| ppuzio/tokenizers/dynaword-32k-220mb | main | 32 000 | 4,37 | 4,82 | 2,68 | 2,53 | 2,29 | 4,44 |
| ppuzio/tokenizers/dynaword-32k | main | 32 000 | 4,31 | 4,70 | 2,63 | 2,53 | 2,27 | 4,18 |
| slayer-tokenizer-superbpe-32k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 32 732 | 4,27 | 4,87 | **4,99** | 2,50 | 2,11 | 4,68 |
| KasiaMP/wyniki/tokenizer32k | main | 32 768 | 4,25 | 4,83 | 3,01 | 2,56 | 2,28 | 4,61 |
| Slayer-v10-32k-PP | HF SlayerLab | 32 768 | 4,20 | 4,77 | 4,90 | 3,90 | **3,37** | 4,46 |
| pOnczek-v3-32k | PR #41 | 32 768 | 4,16 | 4,50 | 4,83 | **3,97** | 3,28 | 4,41 |
| TOKENIZATOREX-2.2-16k | nasz (HF) | 16 000 | 4,01 | 4,58 | 2,43 | 1,66 | 1,54 | 4,30 |
| dawidm/vocabs/wikinews_16000 | main | 16 000 | 3,96 | 4,17 | 2,36 | 2,24 | 2,04 | 3,91 |
| ppuzio/tokenizers/dynaword-14k-220mb | main | 14 000 | 3,89 | 4,19 | 2,44 | 2,19 | 2,04 | 4,02 |
| ppuzio/tokenizers/dynaword-14k | main | 14 000 | 3,88 | 4,11 | 2,36 | 2,28 | 2,08 | 3,77 |
| dawidm/vocabs/wikinews-pretok_16000 | main | 16 000 | 3,83 | 4,28 | 2,49 | 2,20 | 1,96 | 3,83 |
| ppuzio/tokenizers/dynaword-10k | main | 10 000 | 3,69 | 3,87 | 2,28 | 2,17 | 1,95 | 3,59 |
| Kuba | main | 14 000 | 3,54 | 4,12 | 2,50 | 1,62 | 1,46 | 3,43 |
| Janek | main | 8 192 | 3,35 | 3,79 | 2,38 | 1,97 | 1,80 | 3,43 |
| dawidm/vocabs/wikinews_5000 | main | 5 000 | 3,16 | 3,30 | 2,05 | 1,97 | 1,81 | 3,12 |
| dawidm/vocabs/syzyfowe-prace_16000 | main | 16 000 | 2,93 | 3,35 | 1,85 | 1,85 | 1,74 | 2,77 |
| dawidm/vocabs/syzyfowe-prace-pretok_5000 | main | 5 000 | 2,62 | 3,00 | 1,76 | 1,63 | 1,55 | 2,58 |
| dawidm/vocabs/syzyfowe-prace_5000 | main | 5 000 | 2,61 | 2,95 | 1,75 | 1,71 | 1,64 | 2,50 |
| dawidm/vocabs/dynaword-100-novels-pretok_1500 | main | 1 500 | 2,28 | 2,53 | 1,63 | 1,38 | 1,30 | 2,22 |
| dawidm/PollockBPE | main | 12 288 | 1,96 | 2,00 | 4,17 | 3,50 | 2,86 | 1,92 |
| Konrad | main | 456 | 1,65 | 1,73 | 1,29 | 1,20 | 1,16 | 1,66 |

| tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TOKENIZATOREX-2.2-32k | BPE | NFC + zamiana spacji Unicode | 1 | 96,6% | 96,6% | 0,12% | 0,98% | 2,60 | +0,0% | 0,572 |
| TOKENIZATOREX-2.2-24k | BPE | NFC + zamiana spacji Unicode | 1 | 96,6% | 96,6% | 0,12% | 0,94% | 2,60 | +0,0% | 0,589 |
| ppuzio/tokenizers/dynaword-32k-220mb | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,76% | 1,87 | +64,6% | 0,630 |
| ppuzio/tokenizers/dynaword-32k | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,94% | 1,82 | +62,8% | 0,634 |
| slayer-tokenizer-superbpe-32k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,93% | 1,77 | +65,7% | 1,160 |
| KasiaMP/wyniki/tokenizer32k | BPE | brak | 200 | 100,0% | 100,0% | 0,00% | 0,97% | 1,72 | +62,2% | 0,706 |
| Slayer-v10-32k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,46% | 1,70 | +63,5% | 1,161 |
| pOnczek-v3-32k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,49% | 2,22 | +9,8% | 1,213 |
| TOKENIZATOREX-2.2-16k | BPE | NFC + zamiana spacji Unicode | 1 | 96,6% | 96,6% | 0,12% | 0,94% | 2,60 | +0,0% | 0,600 |
| dawidm/vocabs/wikinews_16000 | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,81% | 1,63 | +57,3% | 0,639 |
| ppuzio/tokenizers/dynaword-14k-220mb | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,76% | 1,70 | +54,2% | 0,659 |
| ppuzio/tokenizers/dynaword-14k | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,91% | 1,67 | +53,0% | 0,651 |
| dawidm/vocabs/wikinews-pretok_16000 | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,84% | 1,72 | +55,8% | 0,659 |
| ppuzio/tokenizers/dynaword-10k | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,88% | 1,62 | +49,0% | 0,666 |
| Kuba | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,82% | 1,79 | +52,6% | 0,686 |
| Janek | BPE | NFC | 7 | 100,0% | 100,0% | 0,00% | 0,79% | 1,69 | +0,0% | 0,711 |
| dawidm/vocabs/wikinews_5000 | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,85% | 1,41 | +42,2% | 0,701 |
| dawidm/vocabs/syzyfowe-prace_16000 | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 1,48% | 1,03 | +41,8% | 0,627 |
| dawidm/vocabs/syzyfowe-prace-pretok_5000 | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 1,46% | 1,01 | +35,6% | 0,663 |
| dawidm/vocabs/syzyfowe-prace_5000 | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 1,46% | 1,00 | +35,2% | 0,673 |
| dawidm/vocabs/dynaword-100-novels-pretok_1500 | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 1,20% | 1,00 | +27,6% | 0,731 |
| dawidm/PollockBPE | BPE | brak | 3 | 100,0% | 100,0% | 0,00% | 1,14% | 1,67 | +12,4% | 2,368 |
| Konrad | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 1,19% | 1,00 | +14,5% | 0,845 |

### Słownik 64k

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ania-tokv2-F3-clT | PR #44 | 65 536 | **4,82** | 5,57 | 5,60 | 4,13 | 3,48 | 4,84 |
| slayer-tokenizer-superbpe-64k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 63 964 | 4,79 | **5,61** | 5,60 | 3,26 | 2,69 | **5,30** |
| pOnczek-v3-64k | PR #41 | 65 536 | 4,74 | 5,23 | 5,47 | 4,32 | 3,51 | 5,04 |
| ppuzio/tokenizers/dynaword-64k-220mb | main | 64 000 | 4,72 | 5,33 | 3,01 | 2,78 | 2,51 | 4,78 |
| Slayer-v9.2-64k | HF SlayerLab | 65 536 | 4,64 | 5,32 | 5,51 | 4,27 | 3,64 | 5,08 |
| GregA/published/v5.2/GregA-v5.2-64k | main | 65 536 | 4,63 | 5,29 | 5,36 | 4,04 | 3,32 | 4,83 |
| Ania-tokv2-F0-cl | PR #44 | 65 536 | 4,59 | 5,15 | 5,34 | 4,16 | 3,52 | 4,62 |
| pOnczek-v1-64k | PR #36 | 65 536 | 4,59 | 5,21 | 5,45 | 4,26 | 3,45 | 4,90 |
| Slayer-v9.1-64k | HF SlayerLab | 65 536 | 4,57 | 5,25 | 5,48 | 4,26 | 3,64 | 5,01 |
| pOnczek-v2-64k | PR #40 | 65 536 | 4,55 | 5,11 | 5,49 | 4,29 | 3,46 | 4,83 |
| Slayer-v11.1-64k-PP | HF SlayerLab | 65 536 | 4,50 | 5,18 | 5,29 | **4,45** | **4,06** | 4,60 |
| Slayer-v9-64k-Arek | PR #37 | 65 536 | 4,50 | 5,22 | 5,43 | 4,12 | 3,51 | 4,75 |
| Kuba-tok64k | PR #38 | 65 536 | 4,48 | 5,44 | 5,29 | 4,07 | 3,49 | 4,79 |
| Ania/tok64k | main | 65 536 | 4,45 | 5,33 | 5,21 | 4,02 | 3,44 | 4,71 |
| GregA-v6.0c-64k | PR #42 | 65 536 | 4,43 | 4,98 | 5,20 | 4,21 | 3,60 | 4,57 |
| Slayer-v11.1-64k-BPE | HF SlayerLab | 65 536 | 4,42 | 5,07 | 5,20 | 4,38 | 3,99 | 4,56 |
| Aciciapla-v0.2-64k | PR #43 | 65 536 | 4,39 | 5,34 | 5,15 | 4,00 | 3,26 | 4,65 |
| Arek/Slayer/slayer-v8-64k | main | 65 536 | 4,39 | 4,96 | 5,18 | 4,10 | 3,64 | 4,72 |
| Ania-tokv2-F2-kur40dr | PR #44 | 65 536 | 4,22 | 4,64 | **6,17** | 4,20 | 3,49 | 4,30 |
| Ania-tokv2-F1-cl | PR #44 | 65 536 | 4,19 | 4,62 | 6,14 | 4,09 | 3,41 | 4,18 |
| Aciciapla-v0.2-64k-ns | PR #43 | 65 536 | 4,06 | 4,91 | 4,48 | 3,58 | 3,09 | 4,34 |

| tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ania-tokv2-F3-clT | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,34% | 2,60 | +77,1% | 1,138 |
| slayer-tokenizer-superbpe-64k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,88% | 2,04 | +77,2% | 1,130 |
| pOnczek-v3-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,34% | 2,30 | +9,7% | 1,184 |
| ppuzio/tokenizers/dynaword-64k-220mb | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,70% | 2,22 | +73,1% | 0,639 |
| Slayer-v9.2-64k | BPE | NFC | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,60 | +0,0% | 1,172 |
| GregA/published/v5.2/GregA-v5.2-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,62% | 2,60 | +52,2% | 1,148 |
| Ania-tokv2-F0-cl | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,24% | 2,60 | +70,0% | 1,173 |
| pOnczek-v1-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,33% | 2,30 | +9,3% | 1,185 |
| Slayer-v9.1-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,60 | +9,0% | 1,182 |
| pOnczek-v2-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,30 | +9,5% | 1,216 |
| Slayer-v11.1-64k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,40% | 1,96 | +23,3% | 1,156 |
| Slayer-v9-64k-Arek | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,26% | 2,60 | +8,9% | 1,178 |
| Kuba-tok64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,76% | 1,00 | +26,2% | 1,101 |
| Ania/tok64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,25% | 1,00 | +8,9% | 1,105 |
| GregA-v6.0c-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,36% | 2,60 | +56,4% | 1,183 |
| Slayer-v11.1-64k-BPE | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,39% | 1,96 | +24,6% | 1,162 |
| Aciciapla-v0.2-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,25% | 1,00 | +8,5% | 1,091 |
| Arek/Slayer/slayer-v8-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,24% | 2,57 | +8,6% | 1,180 |
| Ania-tokv2-F2-kur40dr | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,32% | 2,60 | +59,6% | 1,506 |
| Ania-tokv2-F1-cl | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,32% | 2,60 | +59,4% | 1,503 |
| Aciciapla-v0.2-64k-ns | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,19% | 1,00 | +21,0% | 1,033 |

### Słownik 96k i więcej

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HIP-tokenizer | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 262 089 | **6,05** | **7,26** | 6,82 | 4,22 | 3,57 | – |
| HIP-BEAT-256k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 262 144 | 6,03 | 7,20 | **6,93** | 4,32 | 3,66 | **6,65** |
| slayer-tokenizer-superbpe-256k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 262 089 | 5,93 | 7,16 | 6,73 | 4,11 | 3,50 | 6,58 |
| Slayer-v10-256k-PP | HF SlayerLab | 262 144 | 5,82 | 7,02 | 6,67 | 4,76 | 4,20 | 6,29 |
| HIP-tokenizer-128k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 131 017 | 5,51 | 6,52 | 6,25 | 3,96 | 3,38 | – |
| HIP-BEAT | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 131 072 | 5,42 | 6,41 | 6,11 | 3,66 | 3,04 | 5,66 |
| slayer-tokenizer-superbpe-128k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 131 017 | 5,40 | 6,41 | 6,15 | 3,85 | 3,32 | 6,01 |
| pOnczek-v4-128k | HF SlayerLab | 131 072 | 5,38 | 6,22 | 6,02 | **4,94** | 3,92 | 5,77 |
| Slayer-v10-128k-PP | HF SlayerLab | 131 072 | 5,32 | 6,26 | 6,12 | 4,52 | 3,92 | 5,72 |
| pOnczek-v3-128k | PR #41 | 131 072 | 5,31 | 6,01 | 6,11 | 4,61 | 3,72 | 5,68 |
| Ania/tok64k/tokenizer-200k | main | 200 704 | 5,21 | 6,50 | 6,07 | 4,37 | 3,73 | 5,44 |
| GregA/published/v5.2/GregA-v5.2-128k | main | 131 072 | 5,20 | 6,09 | 5,98 | 4,30 | 3,48 | 5,36 |
| Hipek-256k* | PR #39 — stara wersja z zajęć (NFKC) | 256 000 | 5,18 | 5,89 | 5,02 | 3,65 | 3,12 | 5,40 |
| pOnczek-v1-128k | PR #36 | 131 072 | 5,16 | 6,01 | 6,10 | 4,54 | 3,63 | 5,51 |
| Slayer-v9.1-128k | HF SlayerLab | 131 072 | 5,13 | 6,06 | 6,08 | 4,52 | 3,93 | 5,62 |
| Hipek-200k* | PR #39 — stara wersja z zajęć (NFKC) | 200 000 | 5,09 | 5,77 | 4,98 | 3,56 | 3,04 | 5,33 |
| Ania/tok64k/tokenizer-160k | main | 163 840 | 5,08 | 6,30 | 5,94 | 4,32 | 3,69 | 5,31 |
| Slayer-v11.1-128k-PP | HF SlayerLab | 131 072 | 5,01 | 5,86 | 5,82 | 4,74 | **4,31** | 5,07 |
| GregA-v6.0c-128k | PR #42 | 131 072 | 4,98 | 5,74 | 5,79 | 4,46 | 3,86 | 5,14 |
| ppuzio/tokenizers/dynaword-128k-g220mb-l50mb | main | 128 000 | 4,96 | 5,76 | 3,40 | 3,12 | 2,76 | 4,86 |
| Ania/tok64k/tokenizer-128k | main | 131 072 | 4,94 | 6,07 | 5,78 | 4,25 | 3,61 | 5,16 |
| ppuzio/tokenizers/dynaword-128k-g500mb-l50mb | main | 128 000 | 4,94 | 5,77 | 3,35 | 3,07 | 2,74 | 4,82 |
| pOnczek-v1-96k | PR #36 | 98 304 | 4,93 | 5,69 | 5,83 | 4,42 | 3,56 | 5,29 |
| Slayer-v11.1-128k-BPE | HF SlayerLab | 131 072 | 4,92 | 5,76 | 5,74 | 4,67 | 4,24 | 5,03 |
| ppuzio/tokenizers/dynaword-128k-gfull-l50mb | main | 128 000 | 4,89 | 5,76 | 3,28 | 2,94 | 2,60 | 4,77 |
| Hipek-128k* | PR #39 — stara wersja z zajęć (NFKC) | 128 000 | 4,88 | 5,52 | 4,90 | 3,43 | 2,87 | 5,19 |
| Slayer-v11.1-96k-PP | HF SlayerLab | 98 304 | 4,81 | 5,57 | 5,61 | 4,63 | 4,22 | 4,91 |
| Aciciapla-v0.2-128k | PR #43 | 131 072 | 4,81 | 6,04 | 5,74 | 4,29 | 3,48 | 5,06 |
| Slayer-v11.1-96k-BPE | HF SlayerLab | 98 304 | 4,72 | 5,47 | 5,53 | 4,55 | 4,15 | 4,87 |
| Aciciapla-v0.2-128k-ns | PR #43 | 131 072 | 4,34 | 5,37 | 4,72 | 3,71 | 3,22 | 4,63 |

| tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HIP-tokenizer | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,35% | 2,42 | +88,3% | 1,063 |
| HIP-BEAT-256k | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,36% | 2,36 | +99,6% | 1,090 |
| slayer-tokenizer-superbpe-256k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,35% | 2,32 | +87,9% | 1,063 |
| Slayer-v10-256k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,07% | 2,39 | +73,8% | 1,075 |
| HIP-tokenizer-128k | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,57% | 2,61 | +90,4% | 1,085 |
| HIP-BEAT | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,72% | 2,42 | +75,2% | 1,078 |
| slayer-tokenizer-superbpe-128k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,56% | 2,32 | +89,5% | 1,087 |
| pOnczek-v4-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,23% | 2,31 | +8,5% | 1,097 |
| Slayer-v10-128k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,16% | 2,33 | +75,5% | 1,107 |
| pOnczek-v3-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,21% | 2,31 | +9,4% | 1,151 |
| Ania/tok64k/tokenizer-200k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,10% | 1,00 | +7,4% | 1,057 |
| GregA/published/v5.2/GregA-v5.2-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,40% | 2,60 | +57,9% | 1,111 |
| Hipek-256k | BPE | NFKC | 1 | 80,1% | 80,1% | 1,51% | 0,32% | 2,60 | +0,0% | 0,965 |
| pOnczek-v1-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,19% | 2,31 | +9,3% | 1,148 |
| Slayer-v9.1-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,15% | 2,60 | +8,1% | 1,136 |
| Hipek-200k | BPE | NFKC | 1 | 80,1% | 80,1% | 1,51% | 0,44% | 2,60 | +0,0% | 0,977 |
| Ania/tok64k/tokenizer-160k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,12% | 1,00 | +7,8% | 1,068 |
| Slayer-v11.1-128k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,24% | 2,36 | +24,0% | 1,123 |
| GregA-v6.0c-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,22% | 2,60 | +57,2% | 1,141 |
| ppuzio/tokenizers/dynaword-128k-g220mb-l50mb | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,50% | 2,36 | +68,8% | 0,669 |
| Ania/tok64k/tokenizer-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,14% | 1,00 | +7,9% | 1,079 |
| ppuzio/tokenizers/dynaword-128k-g500mb-l50mb | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,55% | 2,35 | +68,9% | 0,658 |
| pOnczek-v1-96k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,23% | 2,30 | +9,4% | 1,160 |
| Slayer-v11.1-128k-BPE | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,23% | 2,36 | +25,4% | 1,128 |
| ppuzio/tokenizers/dynaword-128k-gfull-l50mb | BPE | brak | 1 | 100,0% | 100,0% | 0,00% | 0,65% | 2,21 | +68,6% | 0,646 |
| Hipek-128k | BPE | NFKC | 1 | 80,1% | 80,1% | 1,51% | 0,59% | 2,56 | +0,0% | 1,004 |
| Slayer-v11.1-96k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,31% | 2,33 | +23,9% | 1,139 |
| Aciciapla-v0.2-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,16% | 1,00 | +8,1% | 1,075 |
| Slayer-v11.1-96k-BPE | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,30% | 2,33 | +25,4% | 1,144 |
| Aciciapla-v0.2-128k-ns | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,10% | 1,00 | +22,7% | 0,995 |

### Cyfry

| tokenizer | 2024 | 1234567 | 1234567890 | 1 234 567,89 zł | 2024-01-19 | rok 1900–2099 (tokeny) | losowe liczby: 4 / 7 / 10 / 12 cyfr (śr. tokenów) |
|---|---|---|---|---|---|---|---|
| pOnczek-v1-64k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,28 / 5,14 |
| pOnczek-v1-96k | `2024` | `1234567` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,27 / 5,14 |
| pOnczek-v1-128k | `2024` | `1234567` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,27 / 5,14 |
| pOnczek-v2-64k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,99 / 3,00 / 4,28 / 5,12 |
| pOnczek-v3-32k | `2¦024` | `12345¦67` | `123456¦7890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 2,00 / 3,12 / 4,40 / 5,32 |
| pOnczek-v3-64k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,26 / 5,12 |
| pOnczek-v3-128k | `2024` | `1234567` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,24 / 5,11 |
| Slayer-v9-64k-Arek | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Kuba-tok64k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Hipek-128k | `202¦4` | `123¦456¦7` | `123¦456¦789¦0` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,01 / 3,04 / 4,06 / 4,11 |
| Hipek-200k | `202¦4` | `123¦456¦7` | `123¦456¦789¦0` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Hipek-256k | `202¦4` | `123¦456¦7` | `123¦456¦789¦0` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| GregA-v6.0c-64k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| GregA-v6.0c-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Aciciapla-v0.2-64k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Aciciapla-v0.2-64k-ns | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Aciciapla-v0.2-128k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Aciciapla-v0.2-128k-ns | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Ania-tokv2-F0-cl | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Ania-tokv2-F1-cl | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Ania-tokv2-F2-kur40dr | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Ania-tokv2-F3-clT | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v9.1-64k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v9.1-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v9.2-64k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v10-32k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2–3 | 2,71 / 4,33 / 5,96 / 6,92 |
| Slayer-v10-128k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,86 |
| Slayer-v10-256k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,63 |
| Slayer-v11.1-64k-BPE | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣5¦67¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2–3 | 2,43 / 3,74 / 5,02 / 5,93 |
| Slayer-v11.1-64k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2–3 | 2,43 / 3,74 / 5,02 / 5,93 |
| Slayer-v11.1-96k-BPE | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣5¦67¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,82 |
| Slayer-v11.1-96k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,82 |
| Slayer-v11.1-128k-BPE | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣5¦67¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,72 |
| Slayer-v11.1-128k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,72 |
| pOnczek-v4-128k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,99 / 3,00 / 4,26 / 5,07 |
| TOKENIZATOREX-2.2-16k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| TOKENIZATOREX-2.2-24k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| TOKENIZATOREX-2.2-32k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Ania/tok64k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Ania/tok64k/tokenizer-128k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Ania/tok64k/tokenizer-160k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Ania/tok64k/tokenizer-200k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Arek/Slayer/slayer-v8-64k | `202¦4` | `123¦456¦7` | `123¦456¦789¦0` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,02 / 3,03 / 4,04 / 4,06 |
| GregA/published/v5.2/GregA-v5.2-64k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| GregA/published/v5.2/GregA-v5.2-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Janek | `2¦02¦4` | `12¦34¦56¦7` | `12¦34¦56¦7¦8¦90` | `1¦␣¦23¦4¦␣¦56¦7¦,¦89¦␣zł` | `2¦02¦4¦-¦01¦-¦19` | 2–3 | 2,40 / 4,12 / 5,78 / 6,93 |
| KasiaMP/wyniki/tokenizer32k | `202¦4` | `123¦45¦6¦7` | `123¦45¦6¦78¦9¦0` | `1¦␣¦234¦␣¦5¦67¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,72 / 4,38 / 6,07 / 6,77 |
| Konrad | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦z¦ł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Kuba | `202¦4` | `123¦45¦67` | `123¦45¦6¦78¦90` | `1¦␣¦23¦4¦␣¦56¦7¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2–3 | 2,30 / 3,87 / 5,47 / 6,54 |
| dawidm/PollockBPE | `20¦24` | `123¦45¦67` | `123¦45¦6¦78¦90` | `1¦2¦34¦5¦67¦,¦89¦z¦ł` | `20¦24¦-¦01¦-¦19` | 1–2 | 2,54 / 4,16 / 5,82 / 6,96 |
| dawidm/vocabs/dynaword-100-novels-pretok_1500 | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦z¦ł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| dawidm/vocabs/syzyfowe-prace-pretok_5000 | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦z¦ł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 3–4 | 3,97 / 6,94 / 9,94 / 11,89 |
| dawidm/vocabs/syzyfowe-prace_16000 | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦z¦ł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 3–4 | 3,90 / 6,81 / 9,75 / 11,68 |
| dawidm/vocabs/syzyfowe-prace_5000 | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦z¦ł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| dawidm/vocabs/wikinews-pretok_16000 | `2024` | `123¦45¦67` | `123¦45¦6¦78¦90` | `1¦23¦4¦56¦7¦,¦89¦zł` | `2024¦-¦01¦-¦19` | 1–2 | 2,36 / 4,04 / 5,65 / 6,83 |
| dawidm/vocabs/wikinews_16000 | `2024` | `123¦45¦67` | `123¦45¦67¦8¦90` | `1¦23¦4¦56¦7¦,8¦9¦zł` | `2024¦-0¦1¦-19` | 1–3 | 2,67 / 4,25 / 5,90 / 7,06 |
| dawidm/vocabs/wikinews_5000 | `2024` | `12¦3¦45¦6¦7` | `12¦3¦45¦6¦7¦8¦90` | `1¦23¦4¦5¦6¦7¦,8¦9¦zł` | `2024¦-0¦1¦-19` | 1–3 | 3,02 / 4,94 / 6,85 / 8,15 |
| ppuzio/tokenizers/dynaword-10k | `20¦24` | `12¦3¦45¦67` | `12¦3¦45¦6¦78¦90` | `1¦␣23¦4¦␣5¦67¦,¦89¦␣zł` | `20¦24¦-¦01¦-¦19` | 1–3 | 2,61 / 4,28 / 5,92 / 7,08 |
| ppuzio/tokenizers/dynaword-14k | `20¦24` | `12¦3¦45¦67` | `12¦3¦45¦6¦78¦90` | `1¦␣23¦4¦␣5¦67¦,¦89¦␣zł` | `20¦24¦-¦01¦-¦19` | 1–2 | 2,50 / 4,16 / 5,80 / 6,96 |
| ppuzio/tokenizers/dynaword-14k-220mb | `20¦24` | `12¦3¦45¦67` | `12¦3¦45¦67¦89¦0` | `1¦␣23¦4¦␣5¦67¦,¦89¦␣zł` | `20¦24¦-¦01¦-¦19` | 1–2 | 2,42 / 4,07 / 5,74 / 6,90 |
| ppuzio/tokenizers/dynaword-32k | `2024` | `12¦345¦67` | `12¦345¦6¦78¦90` | `1¦␣234¦␣5¦67¦,¦89¦␣zł` | `2024¦-¦01¦-¦19` | 1–2 | 2,28 / 3,84 / 5,34 / 6,42 |
| ppuzio/tokenizers/dynaword-32k-220mb | `2024` | `123¦45¦67` | `123¦45¦67¦89¦0` | `1¦␣234¦␣5¦67¦,¦89¦␣zł` | `2024¦-¦01¦-¦19` | 1–2 | 2,27 / 3,74 / 5,22 / 6,23 |
| ppuzio/tokenizers/dynaword-64k-220mb | `2024` | `123¦45¦67` | `123¦45¦67¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2024¦-¦01¦-¦19` | 1–2 | 1,98 / 3,13 / 4,38 / 5,22 |
| ppuzio/tokenizers/dynaword-128k-g220mb-l50mb | `2024` | `12¦345¦67` | `12¦345¦678¦90` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2024¦-¦01¦-¦19` | 1–2 | 1,91 / 2,95 / 4,18 / 4,95 |
| ppuzio/tokenizers/dynaword-128k-g500mb-l50mb | `2024` | `123¦45¦67` | `123¦45¦67¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2024¦-¦01¦-¦19` | 1–2 | 1,90 / 2,98 / 4,17 / 4,98 |
| ppuzio/tokenizers/dynaword-128k-gfull-l50mb | `2024` | `123¦45¦67` | `123¦45¦678¦90` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2024¦-¦01¦-¦19` | 1–2 | 1,94 / 3,11 / 4,45 / 5,24 |
| slayer-tokenizer-superbpe-32k | `20¦24` | `12¦3¦45¦67` | `12¦3¦45¦6¦78¦90` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2,25 / 3,93 / 5,56 / 6,64 |
| slayer-tokenizer-superbpe-64k | `20¦24` | `123¦45¦67` | `123¦45¦6¦78¦90` | `1¦␣¦234¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2,07 / 3,41 / 4,72 / 5,66 |
| slayer-tokenizer-superbpe-128k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 3,00 / 4,25 / 5,06 |
| slayer-tokenizer-superbpe-256k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,99 / 4,23 / 5,05 |
| HIP-tokenizer | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,98 / 3,95 / 4,33 |
| HIP-tokenizer-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣56¦7,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 3,96 / 4,00 |
| HIP-BEAT | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,98 / 3,96 / 4,33 |
| HIP-BEAT-256k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 2,98 / 3,95 / 4,40 |

### Niezmierzone

| plik (main) | autor | powód |
|---|---|---|
| `Arek/32000/slayer-v1.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/32000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/64000/slayer-v1.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/64000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/115200/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/128000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/256000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/512000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/15000/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/8192/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/4096/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/2048/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/2048/lektury-naive.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/1024/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/1024/lektury-naive.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/512/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/512/lektury-naive.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Jakub K./tokenizer_merges.json` | Jakub K. | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 1 column 10) |
| `KasiaMP/wyniki/tokenizer z boilerplate.json` | KasiaMP | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 12) |
| `maciej/tokenizers/hplt-pl-8k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-16k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-32k-gpt2.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-32k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-64k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `ola/diverse_tokenizer.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 4) |
| `ola/polish_bpe_8k.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 7) |
| `ola/quo_vadis_tokenizer.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 4) |
| `ola/quo_vadis_tokenizer_4k.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 7) |
| `patryk/polish_bpe_vocab.json` | patryk | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 15) |
| `ppuzio/tokenizers/v1-ogniem-10k/tokenizer.json` | ppuzio | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 9) |
