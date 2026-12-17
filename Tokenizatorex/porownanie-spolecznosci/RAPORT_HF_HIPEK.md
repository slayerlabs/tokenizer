# Hugging Face: tokenizery PiotrSty (zgłoszenie konkursowe) zmierzone tą samą procedurą + GregA a NFC (co by było)

Data pomiaru: 2026-12-13. Biblioteka `tokenizers` 0.23.3, Python 3.12.10, laptop, sam procesor.
Teksty i miary identyczne jak w `RAPORT.md` i `RAPORT_30.md`: te same bajty (SHA-256 w `teksty.json` sprawdzane przed pomiarem,
`skrypty/pomiar.py:measure` niezmieniony), `add_special_tokens=False`. Zmierzone: **8 plików z HF** (poniżej), doliczonych do
wcześniejszych 97 wpisów pomiarowych (67 + 30; w rankingach duplikat HF tego samego pliku `pOnczek-v3-128k-HF` liczony raz,
jak w `RAPORT.md`, więc rankingi obejmują 104 unikalne pliki: 46 + 24 + 34).

To jest pomiar **samej kompresji i cech technicznych**. Nie trenowaliśmy żadnego modelu.

## W skrócie

- **Nowe pliki naprawiają główną wadę starego katalogu `PiotrS/Hipek` (PR #39):** we wszystkich 8 tokenizerach HF jest token nowej
  linii `Ċ` (znak bajtu 0x0A w alfabecie ByteLevel), a round-trip dokładny na zestawie głównym to **100,0%** każdego z nich
  (stary Hipek: 80,1%, 1,51% bajtów zgubionych/zmienionych na zestawie głównym). Liczby są w tabelach niżej i w `wyniki_hf.json`.
- **Kompresja po polsku jest wyraźnie wyższa niż starego Hipka o podobnym rozmiarze.** Nowe 128k: PL dynaword 5,40–5,51
  wobec starego Hipek-128k 4,88; nowe 256k: 5,93–6,05 wobec starego Hipek-256k 5,18.
  Na PL FLORES (bez nowych linii, więc bez zawyżenia starego Hipka): nowe 128k 6,41–6,52 wobec 5,52;
  nowe 256k 7,16–7,26 wobec 5,89.
- **Miejsca w grupach (wg PL dynaword, wśród 97+8):** w 96k+ najlepszy jest `HIP-tokenizer` (6,05, miejsce 1/34),
  drugi `HIP-BEAT-256k` (6,03); różnica 0,3% jest poniżej progu 1–2% przyjmowanego za rozstrzygający, więc tych dwóch nie rozróżnia.
  W 64k `slayer-tokenizer-superbpe-64k` ma 4,79 (miejsce 2/24; pierwszy jest Ania-tokv2-F3-clT 4,82),
  a na PL FLORES superbpe-64k 5,61 jest pierwszy w grupie 64k. W do 32k superbpe-32k ma 4,27 (miejsce 5/46).
- **Dwa wyjątki od „lossless" widać dopiero na BZP** (zestaw dodatkowy, 800 ogłoszeń): superbpe (4 pliki) odtwarzają 793/800 dokumentów —
  w 7 dokumentach znak spoza BMP U+100000/U+100001 wraca jako U+FFFD; `HIP-tokenizer` i `HIP-tokenizer-128k` w ogóle nie kodują tych
  7 dokumentów (błąd biblioteki o brakującym `unk_id`), więc dla nich pełny pomiar z BZP nie istnieje i niżej kolumna BZP ma kreskę
  (zmierzono je procedurą z `--bez-bzp`, błąd jest zapisany w `wyniki_hf.json`). HIP-BEAT i HIP-BEAT-256k mają BZP 800/800.
- **Pełne 256 tokenów bajtowych ByteLevel jako pojedyncze znaki mają tylko oba HIP-BEAT (256/256).** Pozostałe sześć ma 238/256
  (superbpe 32k/64k) albo 240/256 (superbpe 128k/256k, HIP-tokenizer, HIP-tokenizer-128k); brakuje im tych samych bajtów
  192, 193 i 242–255 (superbpe 32k/64k dodatkowo 238 i 241). Token `Ċ` (bajt 10) jest obecny we wszystkich ośmiu.
- **Kara NFD jest odwrotna niż w starym Hipku:** nowe pliki nie mają normalizacji, więc polski tekst w NFD kosztuje o +65,7% do +99,6%
  więcej tokenów (stary Hipek z NFKC: 0,0%). Są natomiast dokładne względem NFD: decode po NFD wraca jako NFD w 1004/1004 zdaniach PL.
- **GregA NFC (co by było, sekcja niżej):** dodanie normalizatora NFC do kopii plików GregA v6.0c ściąga karę NFD z +56,4% / +57,2%
  do 0,0% bez zmiany rozmiaru słownika; na tekstach już w NFC liczby tokenów się nie zmieniają. Dokładnego przykładu autora „23 zamiast 39"
  nie da się odtworzyć z jego komentarza, bo komentarz nie podaje treści zdania — przyjęto jawnie inne zdanie (z kodu autora), podane niżej.

## Źródła: Space konkursu i rewizje

Space konkursu: `SlayerLab/slayer-of-tokenizers-leaderboard`. Plik `leaderboard.json`:
- URL (przypięta rewizja Space): https://huggingface.co/spaces/SlayerLab/slayer-of-tokenizers-leaderboard/resolve/f094a741fbaef48605cca26f1792ed5165f6a934/data/leaderboard.json
- URL (main): https://huggingface.co/spaces/SlayerLab/slayer-of-tokenizers-leaderboard/resolve/main/data/leaderboard.json
- rewizja Space (commit): `f094a741fbaef48605cca26f1792ed5165f6a934`
- SHA-256 pliku `leaderboard.json`: `654a829b4d20425344daef195fe73d9fd849f74545fa3b3c829da58dfa7a841e` (179 964 bajtów)

Dla każdego z 8 repo rewizja pochodzi z `leaderboard.json` (pole `revision`); we wszystkich ośmiu jest równa aktualnemu
commitowi HF w dniu pobrania (2026-12-13) — zaznaczone w `zrodla_hf.json` polem `zgodna_z_aktualnym`. Pobrano wyłącznie
`tokenizer.json` i `tokenizer_config.json` (pliku `special_tokens_map.json` nie ma w żadnym z ośmiu repo); wag nie pobierano,
tokenów HF nie używano. Pełne rewizje, adresy URL i SHA-256 każdego pliku: `zrodla_hf.json` (skrypt `skrypty/pobierz_hf.py`).

| repo HF | rewizja (12 znaków; pełna w `zrodla_hf.json`) | SHA-256 `tokenizer.json` (12 znaków) | słownik wg leaderboard.json |
|---|---|---|---:|
| `PiotrSty/slayer-tokenizer-superbpe-32k` | be24624c75d4 | 08a2489cd97b | 32 732 |
| `PiotrSty/slayer-tokenizer-superbpe-64k` | 913f2a7f147b | 9758987b13ba | 63 964 |
| `PiotrSty/slayer-tokenizer-superbpe-128k` | e4b2bf8933fa | 00dfc9e47527 | 131 017 |
| `PiotrSty/slayer-tokenizer-superbpe-256k` | dd16e2217577 | 8f9279ee3b90 | 262 089 |
| `PiotrSty/HIP-tokenizer` | 20b448b04f11 | 8376a7d7cff8 | 262 089 |
| `PiotrSty/HIP-tokenizer-128k` | 7b7615c8afb7 | 92430158af94 | 131 017 |
| `PiotrSty/HIP-BEAT` | bce377f4ecdf | 32303b4d21c2 | 131 072 |
| `PiotrSty/HIP-BEAT-256k` | 4a9e511ca996 | 0cd799d761e1 | 262 144 |

## Wyniki: 8 tokenizerów HF

Bajty na token (więcej = mniej tokenów). Miejsce wg „PL dynaword (9)" w grupie słownika, wśród 97+8 (bez duplikatu HF, patrz wyżej).
Kreska w kolumnie BZP = pełny pomiar padł na kodowaniu BZP (komunikat w `wyniki_hf.json`, pole `bzp_blad_kodowania`).

| miejsce | tokenizer | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5/46 | slayer-tokenizer-superbpe-32k | 32 732 | 4,27 | 4,87 | 4,99 | 2,50 | 2,11 | 4,68 |
| 2/24 | slayer-tokenizer-superbpe-64k | 63 964 | 4,79 | 5,61 | 5,60 | 3,26 | 2,69 | 5,30 |
| 1/34 | HIP-tokenizer | 262 089 | 6,05 | 7,26 | 6,82 | 4,22 | 3,57 | – |
| 2/34 | HIP-BEAT-256k | 262 144 | 6,03 | 7,20 | 6,93 | 4,32 | 3,66 | 6,65 |
| 3/34 | slayer-tokenizer-superbpe-256k | 262 089 | 5,93 | 7,16 | 6,73 | 4,11 | 3,50 | 6,58 |
| 5/34 | HIP-tokenizer-128k | 131 017 | 5,51 | 6,52 | 6,25 | 3,96 | 3,38 | – |
| 6/34 | HIP-BEAT | 131 072 | 5,42 | 6,41 | 6,11 | 3,66 | 3,04 | 5,66 |
| 7/34 | slayer-tokenizer-superbpe-128k | 131 017 | 5,40 | 6,41 | 6,15 | 3,85 | 3,32 | 6,01 |

| tokenizer | model | normalizacja | tokeny spec. | round-trip dokładny | po NFC | bajty zgub./zmien. | tokeny-bajty | cyfr/token | kara NFD | tokeny PL/EN | tokeny bajtowe ByteLevel (z 256) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| slayer-tokenizer-superbpe-32k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,93% | 1,77 | +65,7% | 1,160 | 238/256 |
| slayer-tokenizer-superbpe-64k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,88% | 2,04 | +77,2% | 1,130 | 238/256 |
| HIP-tokenizer | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,35% | 2,42 | +88,3% | 1,063 | 240/256 |
| HIP-BEAT-256k | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,36% | 2,36 | +99,6% | 1,090 | 256/256 |
| slayer-tokenizer-superbpe-256k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,35% | 2,32 | +87,9% | 1,063 | 240/256 |
| HIP-tokenizer-128k | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,57% | 2,61 | +90,4% | 1,085 | 240/256 |
| HIP-BEAT | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,72% | 2,42 | +75,2% | 1,078 | 256/256 |
| slayer-tokenizer-superbpe-128k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,56% | 2,32 | +89,5% | 1,087 | 240/256 |

Uwagi do tabeli technicznej:
- Podobnie jak w `RAPORT.md`: „bajty zgubione/zmienione" i round-trip liczą zestaw główny. Na BZP (poza zestawem głównym):
  superbpe 793/800, HIP-BEAT 800/800; HIP-tokenizer/-128k nie kodują 7 dokumentów BZP ze znakiem U+100000.
- Znaki U+100000/U+100001 występują w BZP w 7 dokumentach (indeksy 130, 435, 598, 625, 686, 740, 778). Dla superbpe kodowanie
  ich nie przerywa, ale decode zwraca U+FFFD w miejscu tych znaków (pierwsza różnica w `wyniki_hf.json`). Dla HIP-tokenizer/-128k
  ten sam znak kończy się błędem `Encountered an unknown token but unk_id is missing`, bo bajt 0xF4 nie jest tokenem w słowniku
  i model Unigram nie ma `unk_id`. HIP-BEAT ma bajt 0xF4 jako token, więc koduje te dokumenty poprawnie.
- Tokeny specjalne: wszystkie 8 plików ma 0 tokenów dodanych/specjalnych w `tokenizer.json`.
- Kod jest najsłabszą kolumną tych tokenizerów względem liderów grup (przykład: Python superbpe-64k 3,26
  wobec 4,45 dla Slayer-v11.1-64k-PP; superbpe-256k 4,11 wobec 4,94 dla pOnczek-v4-128k).

### Cyfry

| tokenizer | 2024 | 1234567 | 1234567890 | 1 234 567,89 zł | 2024-01-19 | rok 1900–2099 | losowe 4/7/10/12 cyfr (śr. tokenów) |
|---|---|---|---|---|---|---|---|
| slayer-tokenizer-superbpe-32k | `20¦24` | `12¦3¦45¦67` | `12¦3¦45¦6¦78¦90` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2,25 / 3,93 / 5,56 / 6,64 |
| slayer-tokenizer-superbpe-64k | `20¦24` | `123¦45¦67` | `123¦45¦6¦78¦90` | `1¦␣¦234¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2,07 / 3,41 / 4,72 / 5,66 |
| slayer-tokenizer-superbpe-128k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 3,00 / 4,25 / 5,06 |
| slayer-tokenizer-superbpe-256k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,99 / 4,23 / 5,05 |
| HIP-tokenizer | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,98 / 3,95 / 4,33 |
| HIP-tokenizer-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣56¦7,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 3,96 / 4,00 |
| HIP-BEAT | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,98 / 3,96 / 4,33 |
| HIP-BEAT-256k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 2,98 / 3,95 / 4,40 |

Podział liczb nie jest regułą grupowania jak u Slayera/GregA: w próbach widać grupy statystyczne BPE/Unigram
(szczegóły prób są w `wyniki_hf.json`). Lata 1900–2099 to zwykle 1–2 tokeny (kolumna wyżej).

## Porównanie ze starym PiotrS/Hipek

Stary katalog z PR #39 (`PiotrS/Hipek/`, wersja NFKC z zajęć) vs nowe pliki HF zgłoszone do konkursu. „HIP-tokenizer" w leaderboardzie
ma słownik 262 089 (klasa 256K), choć nazwa rozmiaru nie niesie.

| tokenizer | plik / źródło | słownik | PL dynaword (9) | PL FLORES | EN FLORES | round-trip dokładny | bajty zgub./zmien. | kara NFD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Hipek-128k | stary PiotrS/Hipek | 128 000 | 4,88 | 5,52 | 4,90 | 80,1% | 1,51% | +0,0% |
| slayer-tokenizer-superbpe-128k | HF PiotrSty | 131 017 | 5,40 | 6,41 | 6,15 | 100,0% | 0,00% | +89,5% |
| HIP-tokenizer-128k | HF PiotrSty | 131 017 | 5,51 | 6,52 | 6,25 | 100,0% | 0,00% | +90,4% |
| HIP-BEAT | HF PiotrSty | 131 072 | 5,42 | 6,41 | 6,11 | 100,0% | 0,00% | +75,2% |
| Hipek-200k | stary PiotrS/Hipek | 200 000 | 5,09 | 5,77 | 4,98 | 80,1% | 1,51% | +0,0% |
| Hipek-256k | stary PiotrS/Hipek | 256 000 | 5,18 | 5,89 | 5,02 | 80,1% | 1,51% | +0,0% |
| slayer-tokenizer-superbpe-256k | HF PiotrSty | 262 089 | 5,93 | 7,16 | 6,73 | 100,0% | 0,00% | +87,9% |
| HIP-tokenizer | HF PiotrSty | 262 089 | 6,05 | 7,26 | 6,82 | 100,0% | 0,00% | +88,3% |
| HIP-BEAT-256k | HF PiotrSty | 262 144 | 6,03 | 7,20 | 6,93 | 100,0% | 0,00% | +99,6% |

- Stary Hipek: round-trip 80,1% na zestawie głównym, bo w słowniku nie ma tokenu nowej linii; liczby kompresji
  poza FLORES są przez to lekko zawyżone (opisane w `RAPORT.md`, nie korygowano ich).
- Nowe pliki: `Ċ` jest obecny we wszystkich, round-trip na zestawie głównym 100,0%, bajtów zgubionych 0,00% — z wyjątkiem BZP
  opisanym wyżej (superbpe 793/800, HIP-tokenizer/-128k błąd kodowania 7 dokumentów). Normalizacji nie ma żaden z nowych,
  więc kara NFD jest wysoka (+65,7%…+99,6%) zamiast 0,0% starego NFKC.
- Twierdzeń o sondzie modelowej (BPB) z PR #39 ten pomiar nie sprawdza — tak jak w `RAPORT.md` mierzona jest kompresja,
  nie jakość modelu.

## GregA v6.0c a normalizacja NFC (analiza „co by było")

To nie jest wynik opublikowanego pliku GregA. Plik autora (`GregA-v6.0c-64k`, `-128k`, bez normalizatora) zmierzono jak w `RAPORT.md`;
osobno zmierzono kopie tych samych plików w pamięci z dodanym normalizatorem `NFC` (`skrypty/grega_nfc.py`, zapis kopii tylko do
katalogu tymczasowego; SHA-256 pliku autora przed i po pomiarze zgodne, zapisane w `wyniki_grega_nfc.json`).

| tokenizer | wariant | tokeny PL FLORES (oryginał) | tokeny PL FLORES w NFD | kara NFD | decode(NFD) wraca jako NFD | jako NFC | zdanie przyjęte: NFC → NFD (tym wariantem) |
|---|---|---:|---:|---:|---:|---:|---|
| GregA-v6.0c-64k | plik autora (bez normalizatora) | 29 511 | 46 159 | +56,4% | 1004/1004 | 17/1004 | 20 → 40 |
| GregA-v6.0c-64k | kopia + NFC (w pamięci) | 29 511 | 29 511 | +0,0% | 17/1004 | 1004/1004 | 20 → 20 |
| GregA-v6.0c-128k | plik autora (bez normalizatora) | 25 593 | 40 229 | +57,2% | 1004/1004 | 17/1004 | 18 → 36 |
| GregA-v6.0c-128k | kopia + NFC (w pamięci) | 25 593 | 25 593 | +0,0% | 17/1004 | 1004/1004 | 18 → 18 |

- Przykład autora: komentarz GregA w PR #42 z 2026-12-13 (https://github.com/slayerlabs/tokenizer/pull/42#issuecomment-7670252168)
  mówi, że zdanie testowe w NFD daje z normalizatorem NFC te same 23 tokeny co w NFC, zamiast 39. **Treści zdania komentarz nie podaje**,
  więc dokładnego przykładu 23 vs 39 nie da się odtworzyć z komentarza.
- Przyjęte zdanie testowe (jawnie): „Zażółć gęślą jaźń. ŻÓŁW, Łódź, źdźbło" — przypadek brzegowy `nfc_polish` z kodu autora
  w tym samym PR (`GregA/code/checks_v6.py`, gałąź `grega-v6` @41b38f60146ab208aa7e0b2f8f8d63e0c021b258).
  Na nim: 64k liczy 20 tokenów w NFC, 40 w NFD bez normalizatora i 20 w NFD z kopią NFC; 128k odpowiednio 18, 36 i 18.
  Mechanizm z komentarza (NFC ściąga karę NFD do zera) zachodzi, ale liczby 23/39 nie są odtworzeniem przykładu autora.
- Skala korpusu (PL FLORES w NFD): bez normalizatora +56,4% (64k) i +57,2% (128k) — tak jak w `RAPORT.md`; kopia z NFC: +0,0% w obu.
  Rozmiar słownika się nie zmienia (64k: 65 536, 128k: 131 072 w obu wariantach).
- Cena zmiany semantyki: z kopią NFC decode(NFD) wraca jako NFC (1004/1004), a jako NFD tylko w 17 zdaniach bez znaków diakrytycznych;
  bez normalizatora jest odwrotnie (jako NFD 1004/1004). Na tekstach już w NFC (cały zestaw główny: 0 dokumentów spoza NFC)
  liczby tokenów obu wariantów są identyczne. Jedyna różnica w tokenach jest na BZP: 5 dokumentów spoza NFC,
  kopia NFC ma tam o 207 (64k) i
  178 (128k) tokenów mniej,
  a round-trip dokładny BZP spada z 800/800 do 795/800, bo te 5 dokumentów wraca w NFC zamiast w oryginalnym NFD
  (round-trip wobec NFC(x) pozostaje 800/800). To jest właśnie profil tokenizerów z normalizacją NFC (np. Slayer-v9.2-64k w `RAPORT.md`).
- Uzasadnienie autora, dlaczego plik nie ma normalizatora (upstream llama.cpp nie wykonuje go dla BPE; w jego łatce do llama.cpp
  NFC to jedna linia) — przytaczane za komentarzem i `DESIGN.md` PR #42. Tu mierzona jest tylko biblioteka `tokenizers`;
  zgodności z llama.cpp nie sprawdzaliśmy.

## Ograniczenia

- Tylko kompresja i cechy techniczne; nie trenowaliśmy żadnego modelu, więc o sondach/BPB nic tu nie wynika.
- Małe próbki (ok. 130 KB na domenę dynaword): różnice poniżej 1–2% nie są rozstrzygające (np. HIP-tokenizer wobec HIP-BEAT-256k: 0,3%).
- Kod to Python i C z jednego projektu (CPython). Brak m.in. sesji agentowych/JSON, pod które część tych tokenizerów była robiona.
- Nie wiemy, które teksty testowe były w danych treningowych poszczególnych tokenizerów (dynaword jest publiczny); PL FLORES jest od tego wolniejszy.
- HIP-tokenizer i HIP-tokenizer-128k: kolumna BZP pusta z powodu błędu kodowania 7 dokumentów (opis wyżej); pozostałe korpusy zmierzono pełni.
- Zgodności z llama.cpp nie sprawdzaliśmy (dotyczy też uwagi GregA o normalizatorze).

## Jak odtworzyć

```
python -I skrypty/pobierz_hf.py       # zrodla_hf.json + tokenizery/ (rewizje z leaderboard.json)
python -I skrypty/pomiar_hf.py        # wyniki_hf.json (niezmieniony pomiar.measure)
python -I skrypty/grega_nfc.py        # wyniki_grega_nfc.json (kopia GregA + NFC, plik autora nietknięty)
python -I skrypty/raport_hf.py        # RAPORT_HF_HIPEK.md, RAPORT_HF_HIPEK_EN.md
python tests/test_hf_grega.py         # testy tego kroku
python tests/test_czytnik_wlasny.py   # testy z TOK-30
```

Pliki: `wyniki_hf.json`, `wyniki_grega_nfc.json`, `zrodla_hf.json`.

