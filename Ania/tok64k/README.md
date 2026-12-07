# tok64k: tokenizer 64K dla polskiego, angielskiego, kodu i wywołań narzędzi

Plik `tokenizer.json` to byte-level BPE na 65 536 tokenów, w formacie biblioteki Hugging Face `tokenizers`.
Ten sam przepis w większych rozmiarach: `tokenizer-128k.json`, `tokenizer-160k.json`, `tokenizer-200k.json`.

```python
from tokenizers import Tokenizer
tk = Tokenizer.from_file("tokenizer.json")
tk.encode_special_tokens = True            # napis "<|im_start|>" w tekście zostaje zwykłym tekstem
ids = tk.encode("Zażółć gęślą jaźń", add_special_tokens=False).ids
```

Tokeny sterujące (`<|im_start|>`, `<|im_end|>`, `<|tool_call_start|>` i inne) mają te same ID co w Slayer v8
Arka (`../Arek/Slayer/slayer-v8-64k`), czyli 65 280–65 535.

> Wszystkie liczby niżej mówią, ile tekstu mieści się w jednym tokenie. Nie mówią, czy model będzie lepszy:
> tego nie sprawdzaliśmy, bo wymaga to wytrenowania modeli (sposób na końcu).

## Wynik

Miara: **bajty na token**, czyli ile bajtów tekstu przypada średnio na jeden token. Więcej = krótsze sekwencje.
Teksty testowe nie były użyte przy budowie tokenizera ani przy wyborze wariantu: tłumaczenia FLORES+ (dev),
polska Wikipedia z artykułów nowszych niż te w danych, FineWeb-2 i FineWeb-Edu z plików spoza danych, kod z 7 repozytoriów
z 2025 r., rozmowy z wywołaniami narzędzi w formacie Hermes/Qwen (APIGen-MT) oraz opisy narzędzi z 4 serwerów MCP.
Źródła z wersjami: `bench2/manifest.json`.

| tokenizer | słownik | polski | angielski | kod | rozmowy z narzędziami | samo wywołanie narzędzia | opisy narzędzi MCP |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tok64k** | 64K | **4,77** | **5,33** | 4,05 | **4,94** | **3,79** | **5,88** |
| Slayer v8 | 64K | 4,57 | 5,25 | 4,15 | 4,12 | 3,22 | 4,82 |
| Llama 3 | 128K | 2,85 | 4,89 | 4,50 | 3,87 | 3,27 | 4,82 |
| Qwen3 | 152K | 2,92 | 4,80 | 4,46 | 3,60 | 3,09 | 4,79 |
| tok200k (ten sam przepis) | 200K | 5,72 | 6,19 | 4,48 | | | |

- Wobec Slayer v8: polski +4%, angielski +1,5%, kod −2%, wywołanie narzędzia +18%, opisy narzędzi +22%.
- Ten sam polski tekst i jego angielskie tłumaczenie: polski kosztuje 1,11× tyle tokenów co angielski
  (Slayer v8 1,18×, Llama 3 1,87×).
- Pełne tabele dla 20 tokenizerów, plik po pliku: `results/bench2.md` (ten zestaw) i `results/bench.md`
  (zestaw z plikami testowymi Arka; tam polski +3 do +4%, Dziennik Ustaw −6%, kod i matematyka −2%,
  bo liczby są tu cięte na pojedyncze cyfry).

## Jak jest zbudowany i dlaczego

**1. Nowa linia jest osobnym tokenem.** Nie skleja się ani z interpunkcją przed nią (`);\n`), ani z wcięciem
po niej (`\n    `). Takich tokenów jest tu 0, w Slayer v8 587 i 26. W kontrolowanych eksperymentach na modelach
ok. 1B uczonych na kodzie samo usunięcie sklejania interpunkcji z nową linią podniosło wynik w MBPP z 0,086 do
0,230, a sklejanie nowej linii z wcięciem dało 86% wygenerowanych programów z błędem wcięcia
([Meister, wrzesień 2026](https://cimeister.github.io/blog/code_tokenizer_ablations/);
[Swiss AI, Apertus](https://github.com/swiss-ai/apertus-tokenizer-development/blob/main/DEVELOPMENT_RECORD.md), §3.2).

**2. Tokeny wielowyrazowe w obrębie linii.** 16 384 z 65 536 tokenów może obejmować kilka słów razem
z interpunkcją i pojedynczymi spacjami, np. `": {"type": "`, `self.assertEqual(`, `, że`. Nigdy nie
przechodzą przez nową linię, wcięcie ani cyfry. To odzyskuje kompresję, którą kosztuje punkt 1: bez nich ten
tokenizer miałby kod 3,49 i polski 4,42. Wcześniejsze prace sprawdzały na modelach tylko tokeny wielowyrazowe
złożone z samych słów; wariantu z interpunkcją nikt nie mierzył.

**3. Liczby cięte na pojedyncze cyfry**, jak w Qwen3 i Mistralu. W porównaniu Hugging Face na modelach Llama
ok. 1,45B różniących się tylko tokenizerem pojedyncze cyfry dały najlepszą arytmetykę, np. średnia trafność
w działaniach na liczbach 4-cyfrowych 0,18 wobec 0,06 dla grup po 3 od prawej
([From Digits to Decisions](https://huggingface.co/spaces/huggingface/number-tokenization-blog)). Koszt: dłuższe
sekwencje w tekstach pełnych liczb. Wariant z grupami po 3 cyfry od prawej (`1·234·567`) miałby polski 4,93
i wywołania narzędzi 4,57.

**4. Polskie litery w obu zapisach Unicode.** Litera „ą” bywa zapisana jako jeden znak (NFC) albo jako „a” plus
osobny ogonek (NFD, np. tekst skopiowany z PDF-a na Macu). Tokenizer nie ma normalizacji w pliku, bo llama.cpp
jej nie stosuje: ten sam tokenizer z normalizacją dał na zdaniu w NFD 23 tokeny w Hugging Face i 48 w llama.cpp.
Zamiast tego 20% polskich dokumentów było w danych drugi raz w zapisie NFD, jak w Slayer v8. Tekst NFD kosztuje
1,09× więcej tokenów, tak samo w każdym programie. **Uwaga dla treningu modelu:** zostawcie w danych pretreningu
trochę tekstu w NFD, inaczej ok. 1,5 tys. takich tokenów nie zostanie wytrenowanych.

**5. Dane tokenizera** (2,5 GB): polski 40% (FineWeb-2, Wikipedia, PDF-y, teksty urzędowe), angielski 20%,
kod 25% (wiele języków, tylko licencje permisywne), matematyka 4%, wywołania narzędzi i ślady rozumowania 11%
(w większości w formacie Hermes/Qwen). Źródła, wersje i licencje: `corpus/manifest.json`.

## Sprawdzone

| | tok64k | Slayer v8 |
|---|---:|---:|
| tokeny, których nie da się uzyskać z żadnego tekstu | 0 | 74 |
| `decode(encode(x)) == x` bajt w bajt (26 tys. dokumentów + 46 tys. losowych napisów) | 0 błędów | 0 błędów |
| napis tokenu sterującego w tekście (z `encode_special_tokens=True`) zamieniony w token | 0 / 268 | 0 / 268 |
| najdłuższy token | 32 B | 41 B |
| llama.cpp tnie tekst tak samo jak Hugging Face (714 próbek) | tak, z łatką | regex nieobsługiwany |

- **llama.cpp:** podział tekstu tego tokenizera nie jest wbudowany w llama.cpp. Łatka dodająca go
  (kilkanaście linii) jest w `llamacpp/slayer-pretypes.patch`; nazwa typu w GGUF: `slayer-clean-lines`.
- **Koszt tokenów wielowyrazowych:** gdy prompt kończy się w środku takiego tokenu, model dostaje podział, którego
  rzadko widział w treningu. Odsetek miejsc, w których prompt urwany po słowie dzieli się inaczej niż ten sam
  tekst w całości: polski 12%, angielski 19%, kod 27%, rozmowy z narzędziami 59% (Slayer v8: 11, 19, 28, 46%).
  Pomaga „token healing” w programie generującym (`code/boundary.py`).
- Liczby z tabeli wyników policzone drugi raz osobnym skryptem (`code/crosscheck.py`): zgodne.

## Pomiar skryptami Arka

Skrypty z `../Arek/Slayer/slayer-v8-64k/code` uruchomione bez zmian (poza listą tokenizerów) dają dla Slayer v8
dokładnie liczby z jego README. Wyniki dla tego tokenizera: `arek-method/`. Na jego plikach testowych wygrywamy
na polskim z sieci, PDF-ach i lekturach (+3 do +4%), przegrywamy na Dzienniku Ustaw (−6%) oraz o 1–2% na kodzie
i matematyce. Powód to cyfry cięte pojedynczo: na Dzienniku Ustaw cyfry to 21% tokenów; bez liczenia cyfr
wygrywamy także tam. Część plików testowych Arka (diffy CommitPackFT, 21 z 500 dokumentów FineMath) trafiła do
naszych danych, więc na nich nasze wyniki są lekko zawyżone; zestaw z tabeli wyników tego problemu nie ma.

## Rozmiary (ten sam przepis)

| słownik | polski | angielski | kod | narzędzia (średnia 3 zestawów) | obliczenia na bajt tekstu: 4B / 11B / 100B |
|---|---:|---:|---:|---:|---:|
| 64K | 4,77 | 5,33 | 4,05 | 4,87 | 0 / 0 / 0 |
| 128K | 5,37 | 5,89 | 4,34 | 5,07 | −4% / −6% / −8% |
| 160K | 5,55 | 6,05 | 4,42 | 5,15 | −5% / −8% / −10% |
| 200K | 5,72 | 6,19 | 4,48 | 5,19 | −4% / −9% / −12% |

Ostatnia kolumna to rachunek, nie pomiar: większy słownik daje mniej tokenów na ten sam tekst, ale droższą
ostatnią warstwę modelu (`code/vocab_cost.py`; kształty modeli 11B i 100B przyjęte). Dla modeli 11B i 100B
większy słownik się opłaca aż do 200K; dla ok. 4B koszt od 128K jest płaski, a rośnie pamięć na embeddingi.

## Czego nie wiemy i jak to sprawdzić

Nie wiemy, czy którykolwiek z tych tokenizerów daje lepszy model. Żeby to sprawdzić, trzeba wytrenować kilka
modeli ok. 1B na mieszance z kodem, różniących się tylko tokenizerem, po 3 ziarna, i porównać MBPP, poprawność
wywołań narzędzi, arytmetykę i polski. Przy mniejszych modelach (60–125M) kod i JSON są za słabe, żeby coś
rozróżnić. Skrypty do małej skali: `code/mini/`.

## Jak odtworzyć

```sh
python -m venv .venv && .venv/bin/pip install tokenizers==0.23.3 huggingface_hub pyarrow tiktoken regex numpy
python code/bench_fetch.py && python code/bench2_fetch.py   # teksty testowe + listy źródeł wykluczonych z danych
python code/corpus_build.py all                             # dane tokenizera ~4,5 GB z przypiętych wersji
python code/train.py --name cleanl16 --regex clean-lines --superwords 16384 --no-nfc --nfd-frac 0.2 \
  --mix pl=.40,en=.20,code=.25,math=.04,agent=.11           # ok. 10 min, 8 GB RAM
python code/bench.py --bench bench2                         # results/bench2.md
python code/llamacpp_parity.py code/out/cleanl16.json slayer-clean-lines   # wymaga llama.cpp z łatką
```
