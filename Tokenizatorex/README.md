# TOKENIZATOREX 2.2.1 obok tokenizerów SlayerLab: kompresja na tych samych tekstach

Porównanie samej kompresji (bez trenowania modeli, na CPU) jednym skryptem na tych samych tekstach:
**Slayer v9.1 / v9.2 / v11.1 / v10 i pOnczek v4** kontra nasz **TOKENIZATOREX 2.2.1** (16k / 24k / 32k).
Wynik w skrócie: **po polsku TOKENIZATOREX 2.2-32k jest blisko v9.1/v9.2-64k przy słowniku o połowę mniejszym,
po angielsku i w kodzie przegrywa mniej więcej dwukrotnie**, a tokenizery 128k są wyraźnie lepsze na każdym tekście.
Do tego kilka konkretnych przypadków cięcia liczb, które mogą się przydać zespołowi (niżej, [Obserwacje](#obserwacje-dla-zespołu)).

TOKENIZATOREX jest od 12.12.2026 publiczny na Hugging Face (Apache-2.0):
[tokenizatorex-2.2-16k](https://huggingface.co/SlayerLab/tokenizatorex-2.2-16k) ·
[tokenizatorex-2.2-24k](https://huggingface.co/SlayerLab/tokenizatorex-2.2-24k) ·
[tokenizatorex-2.2-32k](https://huggingface.co/SlayerLab/tokenizatorex-2.2-32k). Tokenizerów tu nie kopiujemy, są tylko linki.

**Nasza perspektywa, żeby było widać stronniczość:** TOKENIZATOREX to polski BPE robiony pod model ok. 150M, który czyta
ogłoszenia o zamówieniach publicznych (BZP). Małe słowniki (16k–32k) są celowe: przy d_model 768 i wspólnej macierzy wejścia
i wyjścia słownik 32k to 24,6 mln parametrów, 64k to 50,3 mln, 128k to 100,7 mln. To nie jest tokenizer ogólny PL+EN+kod
i wyniki to pokazują. Ogłoszenia BZP to nasza dziedzina, więc ten korpus z założenia nam sprzyja.

## Co porównujemy

Pliki `tokenizer.json` pobrane z Hugging Face 11–12.12.2026. SHA-256 policzone na plikach, którymi mierzyliśmy;
12.12.2026 sprawdziliśmy, że pliki z podanych rewizji mają te same sumy (pełne sumy w `wyniki/pomiar.json`).

| tokenizer | słownik | SHA-256 (początek) | rewizja HF |
|---|---:|---|---|
| [SlayerLab/slayer-tokenizer-v9.1-64k](https://huggingface.co/SlayerLab/slayer-tokenizer-v9.1-64k) | 65 536 | `1088a860` | `f5e47e09015bf48878fa2c76e754376d47080692` |
| [SlayerLab/slayer-tokenizer-v9.2-64k](https://huggingface.co/SlayerLab/slayer-tokenizer-v9.2-64k) | 65 536 | `d5dd92cf` | `577d29b0818c507c0cb90484f2dbb0c0cedb98bd` |
| [SlayerLab/slayer-tokenizer-v11.1-64k-bpe](https://huggingface.co/SlayerLab/slayer-tokenizer-v11.1-64k-bpe) | 65 536 | `049e7419` | `31dd183da9b2d9962c407c57ae37e0f15387517b` |
| [SlayerLab/slayer-tokenizer-v10-128k-pathpiece](https://huggingface.co/SlayerLab/slayer-tokenizer-v10-128k-pathpiece) | 131 072 | `d111d5af` | `f9cabd23bad6a234dd8fdf437a4b965a0ec50116` |
| [SlayerLab/pOnczek-v4-128k](https://huggingface.co/SlayerLab/pOnczek-v4-128k) | 131 072 | `357d2ea3` | `9286983853f906edeb1e0c51f446069aebf9eaa9` |
| [SlayerLab/tokenizatorex-2.2-32k](https://huggingface.co/SlayerLab/tokenizatorex-2.2-32k) | 32 000 | `8b5282f4` | `91a3e21c0b650e09afa7da3294e4e0a1222a7547` |
| [SlayerLab/tokenizatorex-2.2-24k](https://huggingface.co/SlayerLab/tokenizatorex-2.2-24k) | 24 000 | `2bd5df7a` | `b8df5858c8f8a2e74e5f6b3e8da8ded6da58f16d` |
| [SlayerLab/tokenizatorex-2.2-16k](https://huggingface.co/SlayerLab/tokenizatorex-2.2-16k) | 16 000 | `0398d991` | `61756ddc659ec658a68f847e7c6fb348ee1ad2d9` |
| TOKENIZATOREX V0-32k (nasza poprzednia wersja, tylko punkt odniesienia, nieopublikowana) | 32 063 | `2660069a` | — |

W pierwszej rundzie (11.12, [niżej](#runda-1-1112-tokenizatorex-v0-na-tle-szerszej-rodziny-slayerlab)) były jeszcze
v11.1-64k-pathpiece (`044aea780fff0259c578b062a98dcedf9226d6f0`), v11.1-128k-bpe (`97d6f76918575522ed694b1d0b622c95a890cca5`)
i v11.1-128k-pathpiece (`44aa2cbb3b5835c8e8f80cc363fae7603f0603b3`); sumy tych plików w `wyniki/runda1_sha256.txt`.

## Teksty i metoda

- **Miara:** bajty UTF-8 na token (więcej = mniej tokenów). Kodowanie biblioteką `tokenizers` 0.23.3, `add_special_tokens=False`.
- **PL ogółem:** suma bajtów / suma tokenów po 13 korpusach: 12 domen z [SlayerLab/polish-dynaword](https://huggingface.co/datasets/SlayerLab/polish-dynaword)
  (Biblioteka Nauki, Dziennik Ustaw, EUR-Lex, Global Voices, gov.pl, parliamentary, plwiki talk, komisje sejmowe, `ted_pl`,
  Wikinews, Wikipedia, Wolne Lektury; 6–204 dokumentów i 127–149 KB na domenę, 644 dokumenty) i SIB-200 `pol_Latn` (204 zdania).
  Kolumna „Dziennik Ustaw” to jedna z tych domen.
- **BZP:** 800 ogłoszeń o zamówieniu z Biuletynu Zamówień Publicznych (2024–2025), 17,5 MB tekstu.
- **EN:** SIB-200 / FLORES `eng_Latn` (204 zdania).
- **Kod:** 7 plików Pythona (48 KB) z publicznego repo [adgr3/tokenizatorex](https://github.com/adgr3/tokenizatorex/tree/4afe4f85548e510b5ab43ec5aa61aafc4fd8c3e2)
  (commit `4afe4f8`). Mało i z polskimi nazwami i komentarzami, więc liczby dla kodu są orientacyjne.
- **Kara NFD:** o ile więcej tokenów, gdy pierwsze 50 ogłoszeń BZP podamy w NFD zamiast w oryginale.
- **Round-trip:** ile z tych 50 ogłoszeń wraca z `decode(encode(x))` bajt w bajt.
- **Nieużyte tokeny:** odsetek słownika, który nie wystąpił ani razu na BZP + 13 korpusach PL + EN (bez kodu).

Skrypt: [`pomiar.py`](pomiar.py), wynik: [`wyniki/pomiar.json`](wyniki/pomiar.json), tabela niżej wygenerowana przez
[`tabela.py`](tabela.py). Listy tekstów (ID i SHA-256 każdego tekstu, bez samych tekstów): [`probki/`](probki/).

## Wyniki

Bajty na token, więcej = lepiej (oprócz kary NFD i nieużytych tokenów).

| tokenizer | słownik | BZP | PL ogółem (13) | Dziennik Ustaw | EN | kod Python | kara NFD | round-trip (50 BZP) | nieużyte tokeny* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TOKENIZATOREX 2.2-32k | 32 000 | 5,00 | 4,51 | 4,15 | 2,72 | 1,80 | 0% | 45/50 | 11,9% |
| TOKENIZATOREX 2.2-24k | 24 000 | 4,69 | 4,30 | 3,99 | 2,63 | 1,76 | 0% | 45/50 | 7,5% |
| TOKENIZATOREX 2.2-16k | 16 000 | 4,30 | 3,95 | 3,73 | 2,44 | 1,70 | 0% | 45/50 | 3,8% |
| (TOKENIZATOREX V0-32k, poprzednia wersja) | 32 063 | 5,35 | 4,59 | 4,03 | 2,73 | 2,00 | +62% | 50/50 | 13,3% |
| Slayer v9.1-64k | 65 536 | 5,01 | 4,56 | 4,03 | 5,62 | 3,44 | +7% | 50/50 | 51,9% |
| Slayer v9.2-64k | 65 536 | 5,08 | 4,63 | 4,08 | 5,64 | 3,45 | 0% | 49/50 | 50,7% |
| Slayer v11.1-64k BPE | 65 536 | 4,56 | 4,40 | 3,86 | 5,33 | 3,47 | +20% | 50/50 | 55,6% |
| Slayer v10-128k PathPiece | 131 072 | 5,72 | 5,29 | 4,47 | 6,21 | 3,73 | +60% | 50/50 | 60,9% |
| pOnczek v4-128k | 131 072 | 5,77 | 5,34 | 4,73 | 6,14 | 4,10 | +8% | 50/50 | 59,8% |

\* Liczone na tekstach oceny, nie treningowych. Większy słownik naturalnie ma więcej nieużytych tokenów na takiej próbce.

Czasów kodowania nie podajemy: są w `wyniki/pomiar.json`, ale z jednego laptopa i przy równoległym obciążeniu.

## Co z tego wynika

- **Polski przy tym samym budżecie parametrów.** TOKENIZATOREX 2.2-32k daje po polsku 4,51 B/token wobec 4,56 (v9.1) i 4,63 (v9.2),
  czyli o 1–2,5% mniej, ze słownikiem o połowę mniejszym. Na BZP 5,00 wobec 5,01 / 5,08. Od v11.1-64k BPE jest lepszy
  i na BZP (5,00 wobec 4,56), i po polsku ogółem (4,51 wobec 4,40). Tokenizery 128k (v10, pOnczek v4) są po polsku wyraźnie
  przed wszystkimi (5,29–5,34).
- **Angielski i kod: przegrywamy ok. 2×.** EN 2,72 wobec 5,33–6,21, kod 1,80 wobec 3,44–4,10. To cena słownika uczonego
  tylko na polskim. TOKENIZATOREX nie nadaje się do modeli mieszanych PL/EN/kod.
- **Koszt embeddingu** (d_model 768, wspólna macierz): 16k 12,3 mln, 24k 18,4 mln, 32k 24,6 mln, 64k 50,3 mln, 128k 100,7 mln
  parametrów. Dla modelu ok. 150M to waży więcej niż różnica w kompresji, dla 1B dużo mniej.
- **2.2 jest gorszy od naszego V0 na BZP:** 5,00 wobec 5,35 B/token, czyli **+6,9% tokenów** (3 503 083 wobec 3 277 281).
  Płacimy to za grupowanie cyfr po 3 i normalizację NFC/spacji. Nie pokazaliśmy jeszcze, że to pomaga modelowi.

## Obserwacje dla zespołu

Krótkie, stałe ciągi, więc nic tu nie mówi o statystyce, to tylko konkretne przypadki. Podział sprawdzony ponownie
12.12.2026 skryptem [`proby.py`](proby.py) na plikach z tabeli wyżej (`␣` = spacja). Możemy nie znać zamierzonego kompromisu,
poprawki mile widziane.

1. **Kwota z odstępami tysięcy, `1 234 567,89 zł`** (standardowy polski zapis kwot; w BZP bardzo częsty). Wszystkie tokenizery
   SlayerLab z tabeli dają 8 tokenów, TOKENIZATOREX 2.2: 6 (`1|␣234|␣567|,|89|␣zł`).
   - **v11.1-64k BPE:** `1|␣23|4|␣5|67|,|89|␣zł`. Pre-tokenizer tnie dobrze (`1|␣234|␣567|,|89|␣zł`), ale w słowniku BPE jest tylko
     71 z 1000 tokenów „spacja + trzy cyfry” (nie ma `␣234` ani `␣567`, są wszystkie 100 „spacja + dwie cyfry”), więc grupy
     rozpadają się w środku (`␣23|4`, `␣5|67`).
   - **v10-128k PathPiece:** `1|␣23|4|␣56|7|,|89|␣zł`. Tu pre-tokenizer zostawia `␣234␣567,89␣zł` jako jeden kawałek
     (gałąź ze spacją przed liczbą działa tylko, gdy dalej idą kolejne cyfry bez odstępu), a model PathPiece wybiera podział w środku grup.
   - **v9.1 / v9.2:** `1|␣|234|␣|567|,|89|␣zł` — grupy całe, ale każda spacja osobnym tokenem. Pre-tokenizer v9.2 jest ten sam co v10;
     różnica bierze się z modelu (BPE vs PathPiece).
   - **pOnczek v4:** `1|␣|234|␣|567|,|89|␣zł`.
   - Ciągłe cyfry (`1234567` → `1|234|567`) są w porządku w v9.1, v9.2, v10 i v11.1.
2. **pOnczek v4 a grupowanie cyfr.** Karta modelu (rewizja `9286983`) opisuje grupy po maks. 3 cyfry od prawej
   (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`), ale pre-tokenizer w `tokenizer.json` (SHA `357d2ea3…`, zgodny z sumą z karty) tej reguły nie ma:
   `1234567` → `12345|67`, `1234567890` → jeden token, `w 1999 roku` → `w|␣1999␣roku`.
3. **Samotna spacja przed liczbą w v9.1:** `w 1999 roku` → `w|␣|1|999|␣roku` (5 tokenów); v9.2, v10, v11.1: `w|␣1|999|␣roku` (4).
4. **Round-trip na 50 ogłoszeniach BZP:** v9.1, v11.1, v10 i pOnczek 50/50 bajt w bajt, v9.2 49/50 (normalizacja NFC; 50/50 po NFC).
   TOKENIZATOREX 2.2.1 45/50, bo normalizuje NFC i zamienia spacje Unicode (NBSP itd.) na zwykłe — to znane i opisane ograniczenie.

## Gdzie TOKENIZATOREX przegrywa i znane wady

- **Angielski i kod** ok. 2× gorzej niż każdy tokenizer SlayerLab (tabela wyżej).
- **Gorszy od naszego V0 na BZP o 6,9% tokenów** (5,00 wobec 5,35 B/token). Nasza własna bramka (+6% wobec V0) nie jest spełniona.
- **Nieużyte („martwe”) tokeny:** 11,9% (32k) / 7,5% (24k) / 3,8% (16k) słownika nie pojawia się na tekstach oceny,
  głównie rzadkie wymuszone grupy trzech cyfr.
- **Brak PAD/BOS/EOS:** jest tylko jeden token specjalny `<|endoftext|>`. Dodanie innych wymaga powiększenia embeddingu.
- **Bez bezstratności bajt w bajt:** `decode(encode(x))` zwraca tekst po NFC i z jednolitymi spacjami (45/50 wyżej).
- **Jakość modelu niezmierzona.** Mamy tylko kompresję. Jedyny pomiar na modelu (3 ziarna, na naszej dziedzinie) dotyczył
  starszej wersji i nie przenosi się na 2.2.

## Runda 1 (11.12): TOKENIZATOREX V0 na tle szerszej rodziny SlayerLab

Wcześniejszy, jednorazowy pomiar innym skryptem (nie dołączamy go, bo czyta nasze lokalne dane); surowe liczby:
[`wyniki/runda1_por_tok.json`](wyniki/runda1_por_tok.json). Inne teksty niż w rundzie 2: „średnia z 15 dziedzin PL” to średnia
z B/token 12 domen dynaword + 150 pierwszych ogłoszeń BZP z tej samej próbki + te 150 ogłoszeń jako JSON (pola wyciągnięte przez nas)
+ 175 stron prasy z ok. 1900 r. (tekst wzorcowy OCR); EN to te same 204 zdania SIB-200; kod to 60 plików Pythona z naszego
niepublicznego repo (0,93 MB). Kara NFD liczona tu na 40 dokumentach gov.pl.

| | TKX V0 | v9.2 | v11.1 BPE | v11.1 PP | v11.1 BPE | v11.1 PP | v10 PP | pOnczek v4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| słownik | 32k | 64k | 64k | 64k | 128k | 128k | 128k | 128k |
| średnia z 15 dziedzin PL | 4,58 | 4,61 | 4,36 | 4,45 | 4,85 | 4,94 | 5,30 | 5,32 |
| ogłoszenia BZP (150) | 5,33 | 5,05 | 4,53 | 4,57 | 5,00 | 5,04 | 5,69 | 5,74 |
| BZP jako JSON | 3,21 | 3,79 | 3,44 | 3,55 | 3,78 | 3,90 | 4,55 | 4,50 |
| prasa ok. 1900 r. (OCR) | 4,22 | 4,19 | 4,02 | 4,13 | 4,42 | 4,54 | 4,76 | 4,71 |
| EN | 2,73 | 5,64 | 5,33 | 5,43 | 5,88 | 5,95 | 6,21 | 6,14 |
| Python | 2,40 | 3,46 | 3,56 | 3,66 | 3,84 | 3,96 | 3,79 | 4,13 |
| kara NFD (40 dok. gov.pl) | +66% | 0% | +23% | +22% | +24% | +23% | +65% | +8% |

Przy okazji: dekodowanie PathPiece tego samego słownika v11.1-64k daje ok. 2% więcej bajtów na token niż BPE (4,45 wobec 4,36),
bez nowego treningu.

## Ograniczenia

- Tylko kompresja. Nic tu nie mówi, z którym tokenizerem model będzie lepszy.
- Próbki dynaword mogą się pokrywać z danymi treningowymi którejś strony; nie sprawdzaliśmy.
- EN to tylko 204 zdania SIB-200, kod to mały zbiór z polskimi nazwami.
- BZP to nasza dziedzina i z założenia sprzyja TOKENIZATOREX.
- Twierdzeń z kart SlayerLab (MorphScore, zgodność silników, szybkość C++) nie sprawdzaliśmy; mierzyliśmy tylko pliki `tokenizer.json`.

## Jak odtworzyć

```bash
pip install tokenizers datasets
# 1. tokenizery: pobierz tokenizer.json z rewizji z tabeli i sprawdź SHA-256 (pełne sumy w wyniki/pomiar.json)
# 2. teksty dynaword i SIB-200 z list ID (sprawdza SHA-256 każdego tekstu):
python probki/zbuduj_probki.py --out probki/dane
# 3. kod: git clone https://github.com/adgr3/tokenizatorex && git -C tokenizatorex checkout 4afe4f8
# 4. BZP: patrz probki/README.md
python pomiar.py --out wyniki/pomiar.json --bzp probki/dane/bzp_800.jsonl \
    --pl-dir probki/dane/polish --sib-dir probki/dane/sib200 --code-dir tokenizatorex \
    --tokenizers tokenizatorex-2.2-32k=sciezka/tokenizer.json slayer-v9.2-64k=sciezka/tokenizer.json ...
python tabela.py wyniki/pomiar.json
python proby.py v11.1=sciezka/tokenizer.json ...
```

## Pliki

| plik | co to |
|---|---|
| `pomiar.py` | pomiar: bajty/token, tokeny/słowo, próby, NFD, OCR, round-trip, nieużyte tokeny, SHA-256 |
| `tabela.py` | tabela z wyników |
| `proby.py` | podział krótkich ciągów: pre-tokenizer i tokeny końcowe |
| `wyniki/pomiar.json` | wynik rundy 2 (9 tokenizerów) |
| `wyniki/runda1_por_tok.json`, `wyniki/runda1_sha256.txt` | liczby i sumy plików rundy 1 |
| `probki/` | listy tekstów: ogłoszenia BZP (numery), dynaword (ID), SIB-200 (`index_id`), pliki kodu; skrypt odtwarzający |
