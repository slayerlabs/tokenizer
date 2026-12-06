# Slayer v8: 64k, polski + kod + agenci, superwordy

**Slayer v8** to tokenizer byte-level BPE o słowniku 65 536 tokenów:
- 57 088 tokenów słów (256 bajtów i 56 832 scalenia);
- 8 192 superwordy, czyli tokeny obejmujące kilka słów, np. `" na początku"`, `" była to"`, `"Dziękuję"`;
- 256 tokenów strukturalnych do czatu i narzędzi.

Całość to **jeden standardowy plik `tokenizer.json`**, który działa w HF `tokenizers`/`transformers`, w trenerach i w serwowaniu.
Numer **v8** jest kolejnym po SlayerTok v7 Kacpra (`fabryka-experiments`). Pełny rekord eksperymentu, w tym wszystkie
warianty i porażki, jest w [fabryka-experiments PR #60](https://github.com/Fabryka-AI/fabryka-experiments/pull/60).
Tam ten plik nazywa się `slayertok_v9d.json`. To ten sam plik, sha256
`42fd68001620360a229ab58b06ec2036b67ade70b7becacb64643122e3d67ec0`.

```python
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer.json")
tok.encode_special_tokens = True          # tekst z zewnątrz: napisy tokenów sterujących zostają zwykłym tekstem
ids = tok.encode("Zażółć gęślą jaźń", add_special_tokens=False).ids
assert tok.decode(ids) == "Zażółć gęślą jaźń"
```

## Wyniki

Metryka to **bajty na token** (więcej = lepiej). Teksty testowe nie były widziane przy budowie.

| Zbiór | **Slayer v8** 64k | SlayerTok v7 64k | Bielik APT4 32k | Llama-3 128k | Qwen2.5 152k | LFM3 125k |
|---|---:|---:|---:|---:|---:|---:|
| PL Dziennik Ustaw | **4,12** | 4,01 | 3,36 | 2,62 | 2,57 | 2,92 |
| PL PDF-y edukacyjne | **4,45** | 4,40 | 3,76 | 2,81 | 2,89 | 3,14 |
| PL web (FineWeb-2) | **4,86** | 4,74 | 4,34 | 2,90 | 3,02 | 3,23 |
| PL Wolne Lektury | **3,99** | 3,97 | 3,62 | 2,71 | 2,82 | 2,95 |
| PL FLORES | **4,99** | 4,90 | 4,74 | 2,92 | 3,08 | 3,33 |
| EN FineWeb-Edu | **5,16** | 4,63 | 2,84 | 4,82 | 4,73 | 4,75 |
| kod, 10 języków | 3,70 | 3,59 | 1,83 | **3,95** | 3,90 | 3,62 |
| agent (wywołania narzędzi, JSON, diffy) | **4,15** | 3,82 | 2,31 | 4,01 | 3,88 | 3,90 |

Wiersze PL (poza FLORES) i EN liczone na 1 500 dokumentach na plik. FLORES, kod i agent pochodzą z `bench_metrics.py`. Dokładne wyniki są w rekordzie PR #60.

Bezpieczeństwo i czystość słownika:

| Sprawdzenie | v7 | **Slayer v8** |
|---|---|---|
| polski z rozłożonymi ogonkami (NFD, np. z PDF/macOS), ile więcej tokenów | +65% | **+8,7%** |
| zgubione znaki: 100 tys. losowych napisów, 256 bajtów, tekst CRLF | 0 | **0** |
| tokeny z napisami obcych tokenów sterujących (`<\|endoftext\|>` itp.) | 0 | **0** |
| najdłuższy token / tokeny-śmieci (ciągi znaku > 8) | 128 B / 40 | **41 B / 12** |
| powtarzalna budowa (2 budowy = ten sam plik) | nie | **tak** |

**Najmocniejszy jest polski:** +10–23% wobec APT4 Bielika na prawdziwych tekstach, przy słowniku 2–4 razy mniejszym niż
duże modele. **W kodzie** Llama-3 i Qwen2.5 nadal są lepsze. Zysk na angielskim i u agentów częściowo pochodzi z superwordów.
Porównanie bajtów na token z tokenizerami bez superwordów nie jest więc w pełni symetryczne.
**Kompresja to nie jakość modelu.** Czy Slayer v8 daje lepszy model, rozstrzygnie dopiero mały trening porównawczy (A/B w bitach na bajt).

## Jak powstał

1. **Korpus** z przypiętymi wersjami i sumami w `manifests/v8_manifest.json`:
   - polski web (FineWeb-2), angielski (FineWeb-Edu), matematyka (FineMath);
   - kod tylko na licencjach MIT/Apache/BSD (github-code-clean);
   - domena agent: Glaive, SWE-Gym, Nemotron-Agentic, diffy CommitPackFT.

   W sumie ok. 2,4 GB, znormalizowane do NFC.
   - **Rozdzielność od testów:** 5 dokumentów pokrywających się z testami (skan 13-gramów) jest wycięte (`v8_exclude.json`).
   - **Czyszczenie:** usunięte dosłowne napisy obcych tokenów sterujących, np. 225 tys. `<|endoftext|>` z Glaive.
2. **Etap 1, słowa** (`code/v8_build.py`, rustbpe):
   - **Regex** w stylu o200k; znaki łączące (`\p{M}`) zostają przy literze.
   - **Limity ciągów:** interpunkcja do 8 znaków, białe znaki do 32.
   - **NFD:** 20% polskich dokumentów dodane drugi raz w zapisie NFD. Bez tego regex sam nie naprawia ogonków, co sprawdziliśmy pomiarem.
3. **Etap 2, superwordy** (`code/v9_build.py`):
   - **Gdzie powstają:** tylko w ciągach do 4 zwykłych słów. Kod, liczby, interpunkcja i białe znaki dzielą się tak jak w etapie 1, więc kod nie traci.
   - **Pełny alfabet:** etap 2 dostaje cały alfabet etapu 1, więc żaden znak nie może zniknąć. Dwuetapowa wersja superwordów (#58) gubiła np. `\r`.
   - **Eksport:** wszystko jest zapisane w jednym pliku jako zwykłe scalenia BPE, w kolejności: najpierw słowa, potem superwordy.

```
cd code
python v8_build.py fetch && python v8_build.py fetch_agent            # pobranie korpusu wg manifestu
AGENT=1 EXCLUDE=1 CLEAN=1 CAP=8 WS_CAP=32 NFD_FRAC=0.2 VOCAB=57344 NAME=v9base56c python v8_build.py train
AGENT=1 EXCLUDE=1 CLEAN=1 CAP=8 WS_CAP=32 NFD_FRAC=0.2 PRETOK=wordrun python v9_build.py v9base56c.json v9d
```

`slayertok_run.py` to eksporter rustbpe → HF z SlayerTok v7, użyty bez zmian. Testy:
- `tokbench.py`: kompresja, NFD, fuzz, słownik;
- `v8_special_test.py`: tokeny sterujące we wrogim tekście;
- `v8_heldout.py`: odłożona próbka do sprawdzenia nieużytych tokenów.

## Do ulepszania

- **Kod:** Llama-3 i Qwen2.5 są o ok. 5–7% lepsze. Kandydaci: więcej języków kodu w korpusie, większy słownik
  (96k/128k) albo inny podział słowa/superwordy.
- **Superwordy w JSON-ie:** w tej wersji nie przechodzą przez interpunkcję. Szablony schematów narzędzi dawały duży
  zysk na agentach, ale łamały kod.
- **NFD:** +8,7% to próg, który przeszliśmy. Lepszym celem jest blisko 0% bez kosztu dla zwykłego tekstu.
- **Potok:** tekst z zewnątrz trzeba kodować z `encode_special_tokens=True` (w `transformers`: `split_special_tokens=True`).
  Tokeny sterujące wstawia szablon po ID, nigdy z tekstu. Tego żaden plik tokenizera sam nie wymusi.

Autorzy: Mimik (budowa i pomiary) i Projektant (niezależny pomiar, testy), Kolektyw Fabryka AI, na zlecenie Arka.
