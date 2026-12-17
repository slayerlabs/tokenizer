# Tokenizery na śladach pracy agentów — pakiet wyników

Ten folder zawiera liczby, wykresy i kod pomiaru. Nie zawiera śladów.
Ślady zostały na komputerze, na którym powstały.

## Co jest w folderze

- `writeup.md` — opis metody, prywatności, zbioru i wyników.
- `wyniki/ranking.csv` — 81 tokenizerów: klasa, słownik, bajty na token
  z przedziałem ufności, znaki na token, wynik dla każdego podzbioru
  i podtypu, dokładny powrót oraz koszt z głowicą słownika.
  Kolumny końcowe dają ten sam wynik dla postaci „natywny”
  i dla wersji bez deduplikacji.
- `wyniki/zgodnosc.csv` — miejsce na tablicy i miejsce na śladach,
  awans, rho Spearmana i przedział dla każdej klasy i wariantu.
- `wyniki/pary.csv`, `wyniki/rozrzut_segmentow.csv` — porównania par, kroki słownika
  i rozrzut w segmentach (sekcja „Co działa, a co nie”, skrypt `kod/co_dziala.py`).
- `wyniki/powrot_przyczyny.csv` — które znaki są w tekstach odtworzonych z błędem (same liczby).
- `wyniki/tokab.csv` — trzy tokenizery z ablacji TOK-AB-250M z sumami SHA-256;
  B i C są poza rankingiem 81.
- `wyniki/statystyki_zbioru.json` — liczby zbioru (sesje, segmenty, bajty)
  i skróty SHA-256 plików wyników. Bez identyfikatorów sesji i bez treści.
- `wyniki/strony_w_oknie.csv` — ile stron polskiego tekstu mieści okno 8K–1M
  dla wybranych tokenizerów; `wyniki/strona_bajty.json` — bajty na stronę.
- `wyniki/odpornosc_rho.csv`, `wyniki/odpornosc_miejsca.csv` — zgodność i miejsca bez EN-BENCH
  oraz przy równej wadze sesji; `wyniki/tkx_profil.csv` — TOKENIZATOREX jako procent najlepszego w klasie;
  `wyniki/zrodla_podtypy.csv` — rodzaje tekstu w każdym źródle.
- `LICENSES.md` i `wyniki/licencje.csv` — licencje kodu, wyników, źródeł i 81 tokenizerów.
- `viz/` — 12 wykresów, każdy jako PNG i SVG, z danymi w `viz/dane/`:
  1. rankingi w klasach,
  2. mapa cieplna tokenizerów × segmenty (skrócona; pełna: `02b_mapa_ciepla_pelna`),
  3. zmiana miejsca tablica → ślady,
  4. polska proza wobec JSON-a wywołań,
  5. rozmiar słownika wobec wyniku i kosztu,
  6. dokładny powrót,
  7. zbiór w liczbach,
  8. strony polskiego tekstu w oknie 128K,
  9. odporność na dobór źródeł,
  10. źródła i rodzaje tekstu,
  11. profil TOKENIZATOREX,
  12. algorytm i rozmiar słownika.
- `kod/` — `mierz.py` (pomiar), `przelicz.py` (niezależne przeliczenie),
  `tabele.py` (tabele CSV/JSON), `strony.py` (strony w oknie),
  `odpornosc.py` (dobór źródeł), `wykresy.py` (wykresy PNG/SVG),
  `licencje.py` (kontrola licencji)
  oraz `requirements.txt`.

## Jak uruchomić

Wymagania: Python 3.12 (na tej wersji liczyliśmy). Komendy uruchamiaj
z tego folderu. `ŚCIEŻKA/leaderboard.json` to wyniki tablicy:
plik `data/leaderboard.json` ze Space `SlayerLab/slayer-of-tokenizers-leaderboard`. Opis zmierzonych tokenizerów jest w `tokenizery.json`,
a ich pliki trzeba pobrać samemu do folderu `hf_cache`.

```bash
pip install -r kod/requirements.txt
```

Zbiór wejściowy to plik JSONL: jedna linia = jedna sesja. Każda sesja ma
pole `segmenty[]`. Każdy segment ma pola `tekst` i `natywny` oraz etykiety
`rola`, `podtyp` i `jezyk`; sesja ma etykietę `podzbior`.

1. Tokenizacja (każdy unikalny tekst kodowany raz na tokenizer):

   ```bash
   python kod/mierz.py tokenizuj --zbior ZBIOR.jsonl --wyniki WYNIKI \
       --tokenizery tokenizery.json --tablica ŚCIEŻKA/leaderboard.json
   ```

   Plik `tokenizery.json` opisuje tokenizery: nazwa, klasa, rozmiar
   słownika, pliki w lokalnym cache’u i sposób wczytania.
   Tokenizery pobieraj offline, w przypiętych rewizjach.

2. Miary, przedziały ufności i zgodność z tablicą (bez ponownej tokenizacji):

   ```bash
   python kod/mierz.py licz --zbior ZBIOR.jsonl --wyniki WYNIKI \
       --tokenizery tokenizery.json --tablica ŚCIEŻKA/leaderboard.json
   ```

   Powstaje plik `wyniki_dedup.json` w katalogu wyników.

3. Niezależne przeliczenie wybranych tokenizerów segment po segmencie:

   ```bash
   python kod/przelicz.py --zbior ZBIOR.jsonl \
       --wyniki WYNIKI/wyniki_dedup.json --tokenizery NAZWA1 NAZWA2 --opis tokenizery.json
   ```

4. Tabele CSV i statystyki zbioru:

   ```bash
   python kod/tabele.py --wyniki-dedup WYNIKI/wyniki_dedup.json \
       --wyniki-bezdedup WYNIKI_BEZ_DEDUP/wyniki_bezdedup.json \
       --tablica ŚCIEŻKA/leaderboard.json --wyjscie wyniki
   ```

5. Wykresy. Z liczb, które są w tym folderze, jedną komendą:

   ```bash
   python kod/wykresy.py
   ```

   Po własnym pomiarze, gdy w `wyniki/` są już wszystkie pliki z kroków 4 i 6–8:

   ```bash
   python kod/wykresy.py --przygotuj WYNIKI/wyniki_dedup.json
   ```

6. Strony w oknie (bajty na stronę z własnego polskiego korpusu JSONL):

   ```bash
   python kod/strony.py korpus POLSKI_KORPUS.jsonl --wyjscie wyniki/strona_bajty.json
   python kod/strony.py tabela --wyniki WYNIKI/wyniki_dedup.json \
       --strona wyniki/strona_bajty.json --wyjscie wyniki
   ```

7. Porównania par i kroki słownika (nazwy par są wpisane na początku skryptu):

   ```bash
   python kod/co_dziala.py --zbior ZBIOR.jsonl --wyniki WYNIKI \
       --tokenizery tokenizery.json --cel WYNIKI/co_dziala.json
   ```

   Skrypt wymaga też wyników dwóch tokenizerów z `wyniki/tokab.csv`. Dopisz je do swojej
   kopii `tokenizery.json` z podaną rewizją i sumą SHA-256.

8. Odporność na dobór źródeł i profil TOKENIZATOREX:

   ```bash
   python kod/odpornosc.py --zbior ZBIOR.jsonl --wyniki WYNIKI \
       --tokenizery tokenizery.json --tablica ŚCIEŻKA/leaderboard.json --wyjscie wyniki
   ```

9. Kontrola, czy każdy tokenizer z rankingu ma wpis o licencji:

   ```bash
   python kod/licencje.py
   ```

Publikuj tylko liczby i skróty SHA-256. Nie publikuj treści śladów.
