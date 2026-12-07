# tok64k: tokenizer 64K dla polskiego, angielskiego, kodu i narzędzi (kandydat na przegląd 08.12)

Byte-level BPE, 65 536 ID. Dwa pomysły naraz:
1. **czysty podział tekstu** według dowodów zebranych w `llm/zrodla/tokenizer-ruchy-projektowe-2026-12`
   (nowa linia nie skleja się ani z interpunkcją, ani z wcięciem; cyfry pojedynczo; limity 16 znaków);
2. **superwordy w obrębie linii**: 16 384 tokenów łączących słowa razem z interpunkcją i pojedynczymi spacjami
   (`": {"type": "`, `self.assertEqual(`, `, że`), nigdy przez nową linię, wcięcie ani cyfry.

48 896 tokenów bazowych, 16 384 superwordów, 256 tokenów strukturalnych na tych samych ID co Slayer v8
(65 280–65 535). Plik: `tokenizer.json` (= `code/out/cleanl16.json`, sha256 w `code/out/cleanl16_manifest.json`).

> Liczby niżej mówią, jak oszczędnie tokenizer koduje tekst, nie jak dobry będzie model. O tym rozstrzyga
> trening porównawczy (protokół na końcu), którego jeszcze nie zrobiliśmy.

## Wynik na nieoglądanym zestawie (bench2), bajty na token ↑

bench2 zbudowany **po** wyborze kandydata, rozłączny z korpusem tokenizera i z pierwszym zestawem
(`bench2/manifest.json`): FLORES+ dev, plik FineWeb-2 i FineWeb-Edu spoza korpusu, artykuły polskiej
Wikipedii nowsze niż dump z korpusu, 7 repo z 2025 r., rozmowy APIGen-MT w formacie Hermes (licencja NC, tylko
pomiar), `tools/list` z 4 innych serwerów MCP.

| tokenizer | słownik | PL | EN | kod | agent | `<tool_call>` | MCP |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tok64k (cleanl16)** | 65 536 | **4,77** | **5,33** | 4,05 | **4,87** | **3,79** | **5,88** |
| Slayer v8 | 65 536 | 4,57 | 5,25 | 4,15 | 4,05 | 3,22 | 4,82 |
| lines16p (bez czystego podziału) | 65 536 | 4,93 | 5,41 | 4,58 | 5,73 | 4,60 | 7,07 |
| clean0 (czysty podział, bez superwordów) | 65 536 | 4,42 | 4,51 | 3,49 | 3,29 | 2,38 | 4,08 |
| Llama 3 | 128 256 | 2,85 | 4,89 | 4,50 | 3,99 | 3,27 | 4,82 |
| Qwen3 | 151 669 | 2,92 | 4,80 | 4,46 | 3,83 | 3,09 | 4,79 |

- Wobec v8: PL +4,3%, EN +1,5%, kod −2,4%, agent +20%, same wywołania narzędzi +18%, schematy MCP +22%.
  Jedyny plik, na którym v8 wygrywa po polsku: nowe artykuły Wikipedii (3,75 vs 3,80, −1,4%).
- Czysty podział kosztuje kompresję (clean0: kod −16% wobec v8), superwordy w linii ją odzyskują.
- lines16p kompresuje najlepiej, ale skleja nową linię z wcięciem (116 tokenów `"\n    "`), a to jest wada,
  którą ablacje łączą z błędami wcięć w generowanym kodzie (poniżej). Zostaje jako wariant.
- Stosunek tokenów PL/EN na tych samych zdaniach (FLORES dev): tok64k 1,11, v8 1,18, EuroLLM 1,22, Tekken 1,57,
  Llama 3 1,87.
- Pierwszy zestaw (14 plików, `results/bench.md`): PL 4,72, EN 5,25, kod 3,86, agent 5,18, matematyka 3,78
  (v8: 4,52 / 5,17 / 3,93 / 4,14 / 3,84).

## Dlaczego czysty podział

Memo `tokenizer-ruchy-projektowe-2026-12` (ruch 1) zbiera kontrolowane ablacje przy ok. 1B:
- usunięcie samej klauzuli doklejającej `\n` do interpunkcji (`[\r\n/]*`, jest w v8 i o200k) podniosło MBPP
  z 0,086 do 0,230 i z 0,058 do 0,190 przy tym samym BPB;
- sklejanie `\n` z wcięciem dało 86% generacji z `IndentationError`.

Audyt plików (liczba tokenów):

| | interpunkcja + `\n` | `\n` + wcięcie |
|---|---:|---:|
| **tok64k (cleanl16)** | **0** | **0** |
| Slayer v8 | 587 | 26 |
| lines16p | 0 | 116 |
| super64xn (poprzedni kandydat) | 502 | 23 |

Superwordy: w Apertus superwordy na regexie sklejającym interpunkcję zbiły MBPP z 0,058 do 0,004, a na czystym
regexie i tylko przez słowa były neutralne. **Superwordów przez interpunkcję na czystym podziale (nasz wariant)
nikt nie mierzył** — to główna hipoteza do testu na modelu.

## Poprawność (sprawdzone)

| | tok64k | Slayer v8 |
|---|---:|---:|
| tokeny nieosiągalne z tekstu | **0** | 74 |
| `decode(encode(x)) == x` bajt w bajt, 26 tys. dokumentów + 46 tys. napisów, CRLF | 0 błędów | 0 błędów |
| llama.cpp tnie jak HF (714 próbek, łatka pre-type `llamacpp/slayer-pretypes.patch`) | 714/714 | regex nieznany llama.cpp |
| polski w NFD, ile razy więcej tokenów (HF = llama.cpp) | 1,09 | 1,09 |
| tokeny nieużyte na 191 MB próbki korpusu: formy NFD / reszta | 1 466 / 785 | 1 232 / 880 |
| bajty, których nie ma w UTF-8 (C0, C1, F5–FF), martwe z definicji | 13 | 13 |
| najdłuższy token | 32 B | 41 B |
| kodowanie, MB/s (1 wątek) | 6,7 | 5,1–5,8 |
| prompt urwany po słowie tnie się inaczej niż w pełnym tekście: PL / EN / kod / agent | 12 / 19 / 27 / 59% | 11 / 19 / 28 / 46% |

- Liczby B/token policzone drugi raz osobnym skryptem (`code/crosscheck.py`, bez wspólnego kodu z `bench.py`):
  zgodne co do trzeciego miejsca.
- **Formy NFD a trening modelu.** Tokenizer zna ok. 1,5 tys. tokenów z rozłożonymi ogonkami (v8: 1,2 tys.).
  Jeśli dane pretreningu zostaną znormalizowane do NFC, model nigdy ich nie zobaczy, a llama.cpp (bez normalizera)
  wyprodukuje je dla tekstu NFD. Wniosek dla potoku: zostawić w danych pretreningu mały udział tekstu NFD, tak jak
  w danych tokenizera. Dotyczy v8 tak samo.
- Ostatni wiersz tabeli to koszt superwordów (`code/boundary.py`): Llama 3 bez superwordów ma PL 0,7%, kod 20%.

## Pozostałe decyzje projektowe

- **Cyfry pojedynczo** (memo ruch 3: najlepsze dla arytmetyki przy ok. 1,45B). Koszt jest tylko w kompresji
  tekstów z liczbami: wariant `cleanl16d3` (grupy po 3 od prawej, reszta identyczna) ma na bench2 PL 4,93 (+8,0%
  wobec v8), agent 5,34 (+32%), same `<tool_call>` 4,57 (+42%), a na Dzienniku Ustaw +3,5% zamiast −5,9%.
  Wybór między nimi to decyzja: arytmetyka (dowód z literatury) czy kompresja liczb (zmierzona).
- **Polskie znaki NFD jak w v8**: bez normalizera w pliku, 20% polskich dokumentów drugi raz w NFD. Normalizer NFC
  w pliku odrzucony, bo llama.cpp go ignoruje (tekst NFD kosztował tam 2,1×). Memo radzi NFC w pliku; tu się nie
  zgadzamy, z powodu llama.cpp.
- **Tokeny sterujące tylko `<|...|>`**: konwerter llama.cpp oznacza inne dodane tokeny (`<tool_call>`, `<think>`)
  jako zwykłe i llama.cpp zamienia ich napis w token także w niezaufanym tekście (Qwen3: 12/34 trafień w naszym
  teście). Tagi Hermes zostają zwykłym tekstem.
- **Korpus agentowy w formacie docelowym**: 69% domeny agent to Hermes/Qwen, schematy w 3 formatach, ślady
  rozumowania. Mix próbki 2,5 GB: PL 40%, EN 20%, kod 25%, matematyka 4%, agent 11%.
- **Parity-aware BPE nie użyte**: PL/EN wynosi już 1,11; implementacja (czysty Python, swiss-ai) wymagałaby
  przepisania pod nasz podział bajtowy, a zysk byłby mały.

## Warianty (`code/out/*_manifest.json`, liczby z bench2)

| wariant | co zmienia | PL | EN | kod | agent |
|---|---|---:|---:|---:|---:|
| clean0 | czysty podział, bez superwordów | 4,42 | 4,51 | 3,49 | 3,29 |
| cleanw8 | + 8K superwordów tylko ze słów (jak Apertus) | 4,59 | 5,07 | 3,53 | 3,40 |
| **cleanl16** | + 16K superwordów w linii (**kandydat**) | 4,77 | 5,33 | 4,05 | 4,87 |
| cleanl16d3 | jw., cyfry po 3 od prawej | 4,93 | 5,41 | 4,08 | 5,34 |
| lines16p | superwordy w linii, `\n` sklejone z wcięciem, cyfry po 3 | 4,93 | 5,41 | 4,58 | 5,73 |
| super64xn | superwordy ze słów, regex jak v8, cyfry po 3 | 4,68 | 5,28 | 4,17 | 4,11 |
| base64 | bez superwordów, regex `qwen35` (gotowy w llama.cpp) | 4,38 | 4,63 | 4,14 | 3,73 |
| uni64 | Unigram | 3,52 | 3,76 | 3,31 | 3,04 |

## Pomiar metodą Arka (`arek-method/`)

Jego skrypty (`tokbench.py`, `v8_heldout.py`, `v8_special_test.py`) uruchomione bez zmian poza listą
tokenizerów; liczby v8 z README odtwarzają się co do 3. miejsca. Pełny zapis (Fabryka-AI/fabryka-experiments
#60) jest w repo, do którego nie mamy dostępu. Testu modelu dla v8 nie było; jedyny test modelu tokenizerów Arka
to dwa polskie 32K na modelu 39M, jedno ziarno, różnica w szumie.

| bajty na token, zmiana wobec v8 | cleanl16 | cleanl16d3 | lines16p |
|---|---:|---:|---:|
| FineWeb-2 / FinePDFs / Wolne Lektury | +4,1 / +3,3 / +4,2% | +6,2 / +6,5 / +4,2% | +6,1 / +6,5 / +4,5% |
| Dziennik Ustaw | −5,9% | +3,5% | +1,2% |
| FineWeb-Edu | +0,1% | +2,0% | +1,9% |
| FineMath | −1,8% | +3,4% | +3,4% |
| Python (codeparrot) | −1,6% | −0,2% | +9,3% |

- Straty `cleanl16` to cyfry pojedynczo: na Dzienniku Ustaw cyfry to 21% jego tokenów (v8: 12%); bez cyfr
  cleanl16 wygrywa (4,66 vs 4,47).
- Nieużyte tokeny na odłożonych danych Arka: v8 2 403, cleanl16 3 233.
- Zastrzeżenie: korpus tokenizera zawiera część odłożonych rekordów Arka (CommitPackFT w 8 językach, 21 z 500
  dokumentów FineMath), więc wyniki na jego zestawie agentowym i matematycznym są dla nas lekko zawyżone. bench2
  tego problemu nie ma.

## Rodzina rozmiarów (ten sam przepis, `tokenizer-128k/160k/200k.json`)

| słownik | PL | EN | kod | agent | koszt/bajt 4.2B | 11B* | 100B* | embeddingi przy d=3072 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K (cleanl16) | 4,77 | 5,33 | 4,05 | 4,87 | 0 | 0 | 0 | 201M |
| 128K (cleanl128) | 5,37 | 5,89 | 4,34 | 5,07 | −4,3% | −6,4% | −8,1% | 403M |
| 160K (cleanl160) | 5,55 | 6,05 | 4,42 | 5,15 | −4,6% | −7,7% | −10,1% | 503M |
| 200K (cleanl200) | 5,72 | 6,19 | 4,48 | 5,19 | −4,3% | −8,5% | −11,7% | 617M |

B/token z bench2. Koszt na bajt to rachunek (`code/vocab_cost.py`: 2·N + 2·d·V FLOP na token, przez bajty na
token na pierwszym zestawie), nie pomiar; *kształty 11B (d=4096) i 100B (d=10240) założone.
- Dla 11B i 100B koszt maleje aż do 200K, zgodnie z memo (ruch 2: 160–200K) i Tao i in. 2024.
- Dla 4.2B 128K–200K kosztują na bajt tyle samo, ale embeddingi rosną do 15% parametrów, a przy kwantyzacji Q4
  to ok. 0,35 GB zamiast 0,11 GB na karcie 6–8 GB.
- 200K: kod nadal pod Llamą 3 (4,48 vs 4,50) przy PL 2× lepszym.
- Te pliki nie są matrioszką (superwordy uczone osobno dla każdego rozmiaru); zagnieżdżona jest tylko wersja bez
  superwordów (`code/slice.py`).

## Protokół testu na modelu (do zrobienia)

Do przesiewu można użyć trenera i ewaluacji BPB, których Arek użył w swoim teście tokenizerów
(`SlayerLab/gollem-v5-ckpts`: `train_gpt_ref_r6.py`, `eval/bpb_bin.py`), z polską walidacją
`SlayerLab/slayer-pl-8x3b` pack-07 jako jedną z osi; jego test był tylko polski, więc EN, kod i JSON trzeba dołożyć.

Według memo: przy 60–125M kod i JSON są na dnie, więc rozstrzyga dopiero ok. 1B na mieszance kodu, 3 ziarna.
Ramiona: v8, clean0, cleanl16, lines16p. Pytania: (1) czy czysty podział poprawia MBPP jak w ablacjach,
(2) czy superwordy w linii mu szkodzą. Przesiew BPB ok. 600M (ok. 9 h H100 na ramię), decyzja 1,3B × 3 ziarna
(ok. 55 h H100 na przebieg). Skrypty małej skali: `code/mini/`.

## Odtworzenie

```sh
python -m venv .venv && .venv/bin/pip install tokenizers==0.23.3 huggingface_hub pyarrow tiktoken regex numpy
python code/bench_fetch.py && python code/bench2_fetch.py   # zestawy testowe + listy źródeł zakazanych
python code/corpus_build.py all                             # korpus ~4,5 GB z przypiętych rewizji
python code/train.py --name cleanl16 --regex clean-lines --superwords 16384 --no-nfc --nfd-frac 0.2 \
  --mix pl=.40,en=.20,code=.25,math=.04,agent=.11           # ~10 min na M5 Pro, 8 GB RAM
python code/bench.py && python code/bench.py --bench bench2 # results/bench*.md
python code/crosscheck.py bench2 code/out/cleanl16.json     # niezależny przelicz + użycie słownika
python code/boundary.py arek_v8 ours:cleanl16               # koszt na granicy promptu
python code/llamacpp_parity.py code/out/cleanl16.json slayer-clean-lines   # llama.cpp z łatką z llamacpp/
```
