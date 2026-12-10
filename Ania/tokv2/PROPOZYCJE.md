# Propozycje: jak z przycinania zrobić dobry tokenizer

Wnioski z [tokv2](README.md). Pierwsza część dotyczy metody (także tokenizera `kurcontko/tokenizer-128k-pl-en-kod-v2`, który idzie tym samym kierunkiem), druga to konkretne poprawki dla kurcontko.

## 1. Metoda: co poprawić, zanim zbuduje się kolejną wersję

1. **Świadomie wybrać korpus do liczenia użyć.** To najmocniejsza dźwignia tej metody: słownik idzie dokładnie za jego proporcjami (64% EN → angielski +13,6%, polski −9,4%). Najlepiej proporcje danych modelu, sprawdzone po zbudowaniu korpusu, nie tylko zapisane w konfiguracji.
2. **Porównywać z BPE zbudowanym na tych samych danych.** Inaczej nie wiadomo, czy wynik daje metoda, czy dane. W tokv2 zwykłe BPE na naszych danych przegrało z Slayer v9.2 we wszystkich domenach.
3. **Doklejać spację do pierwszej grupy cyfr** (` 1|999` zamiast ` |1|999`), jak w Slayer v9.x. Oszczędza ok. 2% tokenów polskiego tekstu.
4. **Dodać do danych kopie części polskich dokumentów w NFD** (albo normalizować NFC przed tokenizerem w całym potoku). Bez tego tekst z macOS i PDF-ów kosztuje więcej tokenów.
5. **Ograniczyć niespójne cięcie tego samego słowa.** Kodowanie najmniejszą liczbą tokenów częściej tnie to samo słowo różnie (3,6% vs 2,0% w BPE); to najpewniej koszt, który widać w BPB polskiego i angielskiego. Pomysł do sprawdzenia: remisy rozstrzygać tak, jak cięłoby BPE.
6. **Zapisywać wyniki tokenów tak, żeby przetrwały float32** albo dostarczyć własne rozstrzyganie remisów w llama.cpp, i sprawdzać zgodność HF ↔ llama.cpp token w token na finalnym pliku.
7. **Rozstrzygać na modelu, nie na kompresji:** ten sam przepis, te same bajty, co najmniej 3 ziarna, porównanie z BPE z punktu 2 i z najlepszym tokenizerem labu.

Czego się spodziewamy po tych poprawkach: wyraźnie lepiej w kodzie (to już widać), w polskim i angielskim mniej więcej na równi z BPE. Czy lepiej, pokaże dopiero test modelu.

## 2. Tokenizer kurcontko (`tokenizer-128k-pl-en-kod-v2`): co zmierzyliśmy i co proponujemy

Pomiary na tekstach Multilingual Tokenizer Leaderboard i na 140 MB próbce FineWeb-2 PL, FineWeb-Edu i github-code-clean.

**Mocne strony:** bezstratny bez normalizacji (każdy tekst wraca bajt w bajt), najlepsza kompresja angielskiego (+4,5% wobec Slayer v9.1-128K na FineWeb-Edu).

| problem | pomiar | propozycja |
|---|---|---|
| szablony w danych | na pliku `code/dockerfile` +58% bajtów na token: 35% bajtów to tokeny ≥20 B z szablonów obrazów Docker; bez tego pliku przewaga w kodzie nad v9.1 spada z +5,2% do +2,5%, a na github-code-clean jest −3,5%; 3 144 tokenów nie wystąpiło ani w próbce, ani na benchu | deduplikacja danych przed przycinaniem |
| przewaga w polskim | na benchu +3,4% wobec v9.1, na FineWeb-2 PL +0,6% (zysk głównie z szablonów Wikipedii i newsów) | jak wyżej |
| tokeny przez spację | 5 716 tokenów kończy się spacją obok tokenów ze spacją z przodu; tekst urwany po słowie tnie się inaczej niż w całości w 22% / 31% / 55% przypadków (PL / EN / kod; Slayer v9.1: 16% / 21% / 39%) | spacja tylko z przodu tokenu albo limit słów w kawałku |
| cyfry | liczby do 3 cyfr sklejają się z interpunkcją: `123-456-789` → `·123\|-45\|6-7\|89` | izolować cyfry jak liczby ≥4 cyfr |
| llama.cpp / GGUF | wyniki tokenów po zapisie we float32 zapadają się do 2 wartości, więc remisy rozstrzygają się inaczej niż w HF; ścieżka Unigram w llama.cpp zakłada SentencePiece | wyniki odporne na float32 albo łatka do llama.cpp + test zgodności |
| niepełne znaki | 385 tokenów z niepełnym znakiem UTF-8 | chronić pojedyncze znaki przy przycinaniu |
| tokeny specjalne | 3 tokeny specjalne, bez rezerwy | blok 256 specjalnych jak w Slayer (19 nazwanych, 237 wolnych), żeby nowy znacznik nie zmieniał rozmiaru słownika i żeby tokenizery labu były wymienne |
| szybkość | kodowanie ok. 2× wolniejsze niż BPE | — (cecha metody, u nas tak samo) |

Chętnie porównamy obie wersje na tych samych danych i tym samym teście modelu.
