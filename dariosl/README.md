# dariosl: Aciciapla v0.2

Tokenizery byte-level BPE dla polskiego, angielskiego i kodu. Aciciapla v0.2 to dwuetapowy SuperBPE (etap 1: zwykłe BPE,
etap 2: "superwords", czyli tokeny sklejające kilka słów z jednej linii) w dwóch rozmiarach, 64k i 128k, oraz bliźniacza
para `-ns` bez superwords. Polski to 42% bazowej mieszanki treningowej (stąd "P42"). To same tokenizery, bez modelu.

## Pliki na Hugging Face

| nazwa | słownik | superwords | preset llama.cpp |
|---|---:|---|---|
| [aciciapla-pl-en-code-64k](https://huggingface.co/DarioSL/aciciapla-pl-en-code-64k) | 65 536 | tak | `superbpe` |
| [aciciapla-pl-en-code-128k](https://huggingface.co/DarioSL/aciciapla-pl-en-code-128k) | 131 072 | tak | `superbpe` |
| [aciciapla-pl-en-code-64k-ns](https://huggingface.co/DarioSL/aciciapla-pl-en-code-64k-ns) | 65 536 | nie | `seed-coder` |
| [aciciapla-pl-en-code-128k-ns](https://huggingface.co/DarioSL/aciciapla-pl-en-code-128k-ns) | 131 072 | nie | `seed-coder` |

Te same pliki (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `training_config.json`) leżą w
[`published/`](published/), bajt w bajt tak jak na Hugging Face; `SHA256SUMS` w każdym katalogu obejmuje pliki obecne
tutaj. Karty modeli (README) są tylko na Hugging Face. Ostatnie 256 ID to tokeny specjalne (te same ID w 64k i 128k,
brak szablonu czatu). 64k jest prefiksem 128k: te same ID i merge'e na początku listy.

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("DarioSL/aciciapla-pl-en-code-64k")
# albo z tego repozytorium:
tok = AutoTokenizer.from_pretrained("dariosl/published/aciciapla-pl-en-code-64k")
```

BOS i EOS nie są dodawane automatycznie. Dla niezaufanego tekstu użyj `split_special_tokens=True` (w
`tokenizer_config.json` jest domyślnie włączone), żeby tekst `<|eot|>` nie stał się tokenem kontrolnym.

## Który wybrać

- **64k / 128k (z superwords):** lepsza kompresja, mniej tokenów na ten sam tekst.
- **-ns (bez superwords):** lepszy model w naszym teście 30M, ale gorsza kompresja (dłuższe sekwencje).

## Najważniejsze liczby

Zbiór poza dystrybucją (OOD, źródła z 2026, 464 dokumenty PL, 786 EN, 432 kodu), razem (ALL). B/tok = bajty UTF-8 na
token (więcej = lepiej). EBPB_full = szacunkowa liczba bitów na bajt przy pełnym słowniku (mniej = lepiej). Parity PL/EN =
tokeny PL / tokeny EN na FLORES-200 i Belebele (bliżej 1 = równiej). Wszystkie cztery przechodzą round-trip bez straty
(lossless).

| wariant | B/tok | EBPB_full | parity PL/EN | lossless |
|---|---:|---:|---:|---|
| 64k | 3,860 | 4,145 | 1,095 | tak |
| 128k | 4,188 | 4,059 | 1,077 | tak |
| 64k-ns | 3,588 | 4,459 | 1,030 | tak |
| 128k-ns | 3,804 | 4,469 | 0,990 | tak |

Test modelu 30M parametrów (BPB na publicznych zbiorach, równe wagi domen, 3 ziarna, mniej = lepiej). Model trenowany
tylko z plikami 64k; pliki 128k nie były osobno trenowane na 30M:

| plik | BPB (średnia z 3 ziaren) |
|---|---:|
| P42, oryginalny pre-tokenizer | 1,2604 |
| 64k, plik opublikowany (pre-tokenizer `superbpe`) | 1,2597 |
| 64k-ns, ta sama liczba kroków | 1,2347 |
| 64k-ns, te same bajty | 1,2116 |

Różnica 0,0007 między dwoma pierwszymi wierszami jest mniejsza niż rozrzut między ziarnami (ok. 0,011), więc podmiana
pre-tokenizera nie ma mierzalnego wpływu na jakość modelu.

## Zgodność z llama.cpp

Pre-tokenizer plików z superwords jest identyczny z wbudowanym presetem `superbpe`, a plików `-ns` z presetem
`seed-coder`. Na 439 tekstach testowych wynik jest identyczny z niezmodyfikowanym llama.cpp (439/439), bez zmian w C++.
Konwerter `convert_hf_to_gguf.py` rozpoznaje tokenizer po hashu (`chkhsh`), więc osoba konwertująca model dopisuje jedną
linię w `get_vocab_base_pre`:

| wariant | preset | chkhsh |
|---|---|---|
| 64k | `superbpe` | `d1f54c94e02f3703520b97a634bab7638a587b7429e26b930574c7e65f829c3a` |
| 128k | `superbpe` | `3fa53e4e2efd8456ac63b3ef7ebe4ab833ae9d7f462356c56b734e2c6a8ceaf2` |
| 64k-ns | `seed-coder` | `361d1d629e95e5f1242d6c1f3fd7b6447a1775efb18a3f48875ae4acc6722bdc` |
| 128k-ns | `seed-coder` | `df00fdcb846dda8028b52ad5ce0341da7632c8c953ad40ec611ff241016f896a` |

Słowniki z superwords trenowano z drobniejszym regexem (w stylu o200k, z izolacją nowej linii), a w opublikowanym pliku
podmieniono sam `pre_tokenizer` na blok presetu `superbpe` (słownik i merge'e bez zmian). Robi to
[`code/tools/reship_pretokenizer.py`](code/tools/reship_pretokenizer.py); zgodność z llama.cpp sprawdza
[`code/tools/llamacpp_parity.py`](code/tools/llamacpp_parity.py).

## Decyzje projektowe

- Cyfry są pojedynczymi tokenami (jedna cyfra = jeden token), słownik nie ma tokenów wielocyfrowych.
- Nowa linia jest izolowana: 0 tokenów sklejających nową linię z innym znakiem.
- Superword ma co najwyżej 8 tokenów bazowych i nie obejmuje nowych linii ani cyfr.
- Tokenów kontrolnych nie da się wstrzyknąć z tekstu w trybie `split_special_tokens`.
- Bez normalizera. Do treningu dodano 20% polskich dokumentów w formie NFD.
- Brak tokenu `unk`: każdy bajt ma własny token. Podróż w obie strony bez strat na wszystkich danych testowych.

## Ograniczenia

- Liczby to nasze własne pomiary. Przedziały ufności zakładają niezależność dokumentów, więc są optymistyczne.
- Długa liczba kosztuje jeden token na cyfrę.
- Brak normalizatora NFC. W wariantach `-ns` tekst w NFD kosztuje ok. 14% więcej tokenów niż ten sam tekst w NFC (nasza
  bramka dopuszczała 10%, więc ta bramka nie przechodzi). Normalizuj wejście do NFC.
- Superwords kosztują BPB modelu przy małej skali (test 30M i 125M, w 125M różnica do poprzedniej wersji mieści się w
  rozrzucie między ziarnami). Kompresja nie oznacza lepszego modelu.
- Test 30M obejmuje tylko pliki 64k i tylko ten rozmiar modelu.
- Brak szablonu czatu; zestaw tokenów specjalnych jest propozycją.
- Na kodzie z ciągami tabulatorów opublikowany pre-tokenizer dzieli nieco inaczej niż ten użyty w treningu (HumanEval i
  MBPP są niższe niż z oryginalnym pre-tokenizerem).
- Zestawy EU, CHAT i NOTATION w mierze deweloperskiej pochodzą z tych samych źródeł co pule treningowe (rozłączne
  dokumenty), więc średni zysk z tej miary jest górną granicą.

## Jak odtworzyć

Kod, testy, konfiguracje, siatki treningowe i manifesty danych są w [`code/`](code/). Z katalogu `dariosl/`:

```bash
uv run --project code pytest code/tests -q          # testy (bez pobierania danych)
```

Wariant P42 (z superwords) pochodzi z siatki `code/remote/grid_r5.json`, bliźniak `-ns` (P42sc, preset `seed-coder`) z
`code/remote/grid_r6.json`; 128k jest zagnieżdżone w 64k (pole `nest_from` w siatce). Orkiestrator pobiera dane według
manifestów, buduje warianty, liczy bramki i raportuje:

```bash
cd code
GRID=remote/grid_r5.json remote/run_v02.sh        # P42 i pozostałe warianty rundy 5
GRID=remote/grid_r6.json remote/run_v02.sh        # P42_sc, P42_sc_128k, P42_ns_128k
```

Uwagi: maszyna CPU z min. 64 GB RAM (zalecane 256) i ok. 100 GB dysku; wersje pakietów przypięte w
`code/remote/requirements.txt` i `code/uv.lock`. Siatki odwołują się do tokenizera odniesienia v0.1 (`ref/v01`), którego
tu nie ma; `remote/pack.sh` pakuje go z katalogu wskazanego zmienną `V01_DIR`. Test modelu 30M (`code/model_ab/`:
trening, BPB, rozłączność, korpus) jest dołączony bez skryptów uruchamiających wynajęty sprzęt.

## Czego tu nie ma

- Danych treningowych ani ewaluacyjnych (są tylko manifesty z rewizjami i sumami SHA-256 w `code/data/`).
- Logów treningu i wyników pośrednich oraz wag modeli.
- Skryptów do uruchamiania zdalnych maszyn.

## Licencja

MIT (tokenizery i kod, `code/LICENSE`).
