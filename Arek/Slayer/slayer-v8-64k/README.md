# Slayer v8 — tokenizer 64k dla polskiego, angielskiego, kodu i pracy agentowej

**Slayer v8** to następna generacja po SlayerTok v7. Wewnętrzna nazwa buildu to **v9d**. Plik
[`tokenizer.json`](tokenizer.json) jest standardowym byte-level BPE dla biblioteki Hugging Face `tokenizers`:
56k scaleń w obrębie słów, 8k „superwordów” (krótkich ciągów słów) i 256 tokenów strukturalnych, razem 65 536.

- **sha256:** `42fd68001620360a229ab58b06ec2036b67ade70b7becacb64643122e3d67ec0`
- **Pełny rekord** (kod budowy, manifesty korpusu, wszystkie warianty razem z porażkami, testy):
  [fabryka-experiments #60](https://github.com/Fabryka-AI/fabryka-experiments/pull/60),
  `projects/tokenizer/tokenizer-v9-superword-hygiene/`

> Wszystkie liczby poniżej mówią, **jak oszczędnie** tokenizer koduje tekst. Nie mówią, **jak dobry** będzie model.
> To sprawdzi dopiero trening porównawczy (v7 vs v8, bity na bajt), którego jeszcze nie zrobiliśmy.

## Wyniki: bajty na token (↑ lepiej)

Pliki testowe nie były czytane przy budowie.

**Względem SlayerTok v7** (całe pliki testowe):

| | **Slayer v8** | SlayerTok v7 | zmiana |
|---|---:|---:|---:|
| polski: Dziennik Ustaw | **4,150** | 4,032 | +2,9% |
| polski: PDF-y edukacyjne | **4,433** | 4,381 | +1,2% |
| polski: web (FineWeb-2) | **4,790** | 4,683 | +2,3% |
| polski: Wolne Lektury | **3,986** | 3,968 | +0,5% |
| polski: FLORES | **4,991** | 4,896 | +1,9% |
| angielski: FineWeb-Edu | **5,113** | 4,601 | +11% |
| angielski: FLORES | **5,222** | 4,686 | +11% |
| matematyka: FineMath | **3,844** | 3,474 | +11% |
| kod (10 języków) | **3,704** | 3,591 | +3,1% |
| agent (wywołania narzędzi, JSON, diffy) | **4,149** | 3,819 | +8,6% |

**Względem innych tokenizerów** (polskie korpusy na próbce 1 500 dokumentów z pliku, dlatego liczby v8 różnią się
nieco od tabeli wyżej; FLORES, kod i agent jak wyżej):

| | **Slayer v8** (64k) | Bielik APT4 (32k) | Llama-3 (128k) | Qwen2.5 (152k) | Gemma-3 (262k) | LFM3 (125k) |
|---|---:|---:|---:|---:|---:|---:|
| polski: Dziennik Ustaw | **4,12** | 3,36 | 2,62 | 2,57 | 2,77 | 2,92 |
| polski: PDF-y edukacyjne | **4,45** | 3,76 | 2,81 | 2,89 | 3,32 | 3,14 |
| polski: web | **4,86** | 4,34 | 2,90 | 3,02 | 3,53 | 3,23 |
| polski: Wolne Lektury | **3,99** | 3,62 | 2,71 | 2,82 | 3,12 | 2,95 |
| polski: FLORES | **4,99** | 4,74 | 2,92 | 3,08 | 3,65 | 3,33 |
| angielski: FLORES | **5,22** | 2,94 | 4,91 | 4,83 | 4,85 | 4,84 |
| kod (10 języków) | 3,70 | 1,83 | **3,95** | 3,90 | 3,27 | 3,62 |
| agent | **4,15** | 2,31 | 4,01 | 3,88 | 3,70 | 3,90 |

- **Polski** to najmocniejsza strona: o 5% lepiej niż polski APT4 na FLORES i o 10–23% lepiej na prawdziwych tekstach
  (prawo, PDF-y), przy słowniku 2–4× mniejszym niż duże modele.
- **Angielski i agent** są częściowo podbite przez superwordy. Tokenizery bez superwordów (Llama, Qwen) nie grają w
  tę samą grę. Na agencie część zysku to schematy narzędzi wspólne dla danych i testu.
- **Kod:** Llama-3 i Qwen2.5 są nadal lepsze.

## Higiena i bezpieczeństwo

| | Slayer v8 | SlayerTok v7 |
|---|---|---|
| odwracalność `decode(encode(x)) == x` na 100k losowych napisów | 0 błędów | 0 błędów |
| odwracalność: wszystkie 256 pojedynczych bajtów i tekst z CRLF | 0 błędów | nie mierzone |
| polski z rozłożonymi ogonkami (NFD, np. z PDF-ów i z Maca): ile więcej tokenów, FLORES | **+8,7%** | +65% |
| najdłuższy token | **41 B** | 128 B |
| napisy obcych tokenów sterujących w słowniku (`<\|endoftext\|>` itp.) | **0** | 0 |
| powtarzalność: dwie budowy z manifestu | ten sam sha256 | brak manifestu |

**Tokeny sterujące — kontrakt dla potoku.** Każdy tokenizer (sprawdziliśmy 11) zamienia napis tokenu sterującego w
zwykłym tekście, np. `<|im_start|>` na stronie www, w prawdziwy token. Plik tokenizera tego nie zablokuje. Dlatego:

- tekst niezaufany (dokumenty, tura użytkownika, wyniki narzędzi) koduj z rozdzielaniem tokenów specjalnych;
- tokeny sterujące wstawia szablon czatu **po ID**, nigdy z tekstu.

```python
from tokenizers import Tokenizer

tk = Tokenizer.from_file("tokenizer.json")
tk.encode_special_tokens = True          # tekst niezaufany: "<|im_start|>" zostaje zwykłymi znakami
ids = tk.encode(text, add_special_tokens=False).ids
```

W `transformers`: `PreTrainedTokenizerFast(tokenizer_file="tokenizer.json", split_special_tokens=True)`.
Przed tokenizacją normalizuj tekst do NFC (`unicodedata.normalize("NFC", text)`).

## Jak powstał

- **Trener:** baza 56k scaleń w obrębie słów (rustbpe), potem 8k scaleń ciągów do 4 słów (`tokenizers` BpeTrainer,
  wzorowane na SuperBPE, Liu i in., arXiv 2503.13423). Superwordy łączą tylko zwykłe słowa: nie przechodzą przez
  interpunkcję, cyfry ani kod.
- **Pre-tokenizacja:** regex w stylu o200k z `\p{M}` (litera razem z ogonkiem), cyfry po 1–3, ciągi białych znaków do
  32, interpunkcja do 8 znaków.
- **Korpus (~2,4 GB, każdy plik przypięty do rewizji w manifeście):**

| domena | źródło | licencja |
|---|---|---|
| polski | FineWeb-2 `pol_Latn` | ODC-By |
| angielski | FineWeb-Edu | ODC-By |
| kod | github-code-clean, tylko licencje permisywne (MIT, Apache-2.0, BSD, ISC, CC0, Unlicense) | permisywne |
| matematyka | FineMath 4+ | ODC-By |
| agent | Glaive function-calling v2, SWE-Gym, Nemotron-Agentic, diffy CommitPackFT | Apache-2.0, MIT, CC BY 4.0 |

- **Czyszczenie:** NFC; dodatkowo 20% polskich dokumentów drugi raz w zapisie NFD (stąd odporność na rozłożone
  ogonki); usunięte dosłowne napisy obcych tokenów sterujących (np. 225 tys. `<|endoftext|>` w Glaive); 5 dokumentów
  pokrywających się z plikami testowymi wycięte po skanie 13-gramów.
- **Tokeny strukturalne (256):** m.in. `<|im_start|>`, `<|im_end|>`, `<|eot|>`, `<|think_start|>`,
  `<|tool_call_start|>`, `<|tool_result_start|>`, `<|untrusted_start|>`, `<|fim_prefix|>` i 240 zarezerwowanych.

## Jak odtworzyć

Wszystko potrzebne jest w tym katalogu: [`code/`](code/) (budowa i testy, z eksporterem rustbpe → HF z v7) i
[`manifests/`](manifests/) (przypięty korpus: rewizje, pliki, sumy; lista wykluczeń po skanie 13-gramów).

```sh
cd code
python v8_build.py fetch && python v8_build.py fetch_agent          # korpus z przypiętych rewizji
AGENT=1 EXCLUDE=1 CLEAN=1 CAP=8 WS_CAP=32 NFD_FRAC=0.2 VOCAB=57344 NAME=v9base56c python v8_build.py train
AGENT=1 EXCLUDE=1 CLEAN=1 CAP=8 WS_CAP=32 NFD_FRAC=0.2 PRETOK=wordrun python v9_build.py v9base56c.json v9d
```

Wynik powinien mieć sha256 `42fd6800…` (dwie niezależne budowy dały ten sam plik). Budowa trwa ok. 2 min (baza) i
5 min (superwordy) na CPU stacji roboczej.

- **Pomiar kompresji:** `code/tokbench.py` (ścieżki do plików testowych i porównywanych tokenizerów ustaw na górze
  pliku).
- **Tokeny sterujące:** `python code/v8_special_test.py tokenizer.json` musi zakończyć się `SPECIAL-TEST-OK`.
- **Drugi, niezależny pomiar:** `bench_metrics.py` i `build_agent_bench.py` w `fabryka-experiments`
  (`projects/tokenizer/tokenizer-v7-bpe-rustbpe/code/`).

## Co dalej (do ulepszenia)

- **Kod:** dogonić Llamę-3 i Qwen2.5 (3,70 wobec 3,95 i 3,90) bez straty polskiego.
- **Test modelu:** dwa małe modele, v7 vs v8, porównane w bitach na bajt. Tylko to pokaże, czy lepszy tokenizer daje
  lepszy model.

Autor: Arkadiusz Słota — Fabryka AI SlayerLab.
