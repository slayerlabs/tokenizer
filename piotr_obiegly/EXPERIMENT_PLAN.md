# Plan eksperymentów — polski BPE z dodatkiem Web3

Status: pytania i kierunki hipotez zaakceptowane przed treningiem i pomiarami jakości.
Data ustalenia planu: 2026-12-04. Wyniki pozytywne, zerowe i przeciwne hipotezie
raportujemy według tych samych zasad.

## Dane i porównanie A/B

- Dane pochodzą z `data/corpus_train.jsonl` oraz `data/corpus_test.jsonl`.
  Wersje źródeł, licencje, autorzy, rozmiary i sumy kontrolne są zachowane
  w rekordach i `data/corpus_manifest.json`.
- A — tokenizer ogólny: Wikipedia i Wikinews.
- B — tokenizer mieszany: ten sam rdzeń tekstów ogólnych, z częścią uzupełniającą
  zastąpioną dokumentacją Ethereum.
- Wyrównujemy budżet wejściowych bajtów UTF-8: około 55 MB na wariant,
  razem z separatorami dokumentów. W B wykorzystujemy dostępny trening Ethereum
  (około 2,274 MB) zamiast porównywalnej liczby bajtów tekstów ogólnych.
  Do wyrównania wolno przyciąć koniec ostatniego dokumentu treningowego na granicy
  poprawnego UTF-8; dopuszczalna różnica wynosi do 3 bajtów i jest raportowana.
  Nie powielamy dokumentów Ethereum w celu sztucznego zwiększenia udziału domeny.
- Całe dokumenty testowe pozostają poza oboma treningami. Ich treścią nie dobieramy
  słownika, hiperparametrów ani zestawu terminów. Dokładne duplikaty są usuwane;
  nie deklarujemy pełnego usuwania podobnych fragmentów i parafraz.
- Ten sam algorytm, rozstrzyganie remisów, sposób przetwarzania dokumentów,
  seed 42 i rozmiar słownika po obu stronach porównania.
- Rozmiary słownika: 512, 1 024, 2 048, 4 096, z uwzględnieniem 256 tokenów
  bazowych. Rozpiętość 8× pozwala zbadać małe słowniki przy zachowaniu prostej
  implementacji i ograniczeniu kosztu treningu. Nie zakładamy, że największy
  z nich będzie optymalny. Rekomendacja będzie dotyczyć wyłącznie tego zakresu.
- Aktualizacja planu z 2026-12-04: pierwotny zakres 1 000–16 000 był wstępny.
  Zmniejszono go po pomiarach samego czasu i decyzji o zachowaniu prostego kodu,
  przed oceną jakości na teście. Konfiguracja wykonawcza: `experiment_config.json`.
- Zgodnie z preferencją użytkownika pozostajemy przy prostej implementacji
  `train_bpe` z `working.py`, takiej jak w przykładzie warsztatowym. Optymalizacja
  aktualizacji liczników nie jest warunkiem przeprowadzenia zadania.
- Dla A i B wystarczy po jednym treningu do największego wybranego słownika.
  Po zakończeniu pobieramy prefiksy zwróconych reguł dla czterech rozmiarów:
  wcześniejsze reguły BPE są prefiksem późniejszych. Nie wymaga to przebudowy
  `train_bpe` ani zapisywania punktów kontrolnych wewnątrz pętli treningowej.
  Otrzymamy osiem artefaktów bez ośmiu treningów rozpoczynanych od zera.
- Główny punkt porównania hipotez: słownik 4 096. Pokazujemy również pozostałe
  rozmiary, bez wybierania po fakcie tylko najkorzystniejszego wyniku.

### Przygotowane wejścia A/B

Skrypt `prepare_ab.py` zapisuje gotowy tekst do `data/train_A.txt` i `data/train_B.txt`.
Oba pliki mają dokładnie 54 998 923 bajty UTF-8 razem z separatorami. Rdzeń to
28 811 pełnych dokumentów ogólnych (52 724 489 bajtów), identycznych i w tej samej
kolejności w obu wariantach. Różnią się wyłącznie końcowym dodatkiem:
2 274 432 bajty dalszych tekstów ogólnych w A albo tyle samo bajtów 192 dokumentów
Ethereum w B. Do wyrównania przycięto koniec jednego dokumentu w A; B zawiera pełne
dokumenty Ethereum. Sam tekst dokumentów, bez separatorów, przekracza 54,9 MB
w każdym wariancie.

Liczby dokumentów są różne: A ma 30 155, B ma 29 003. Kontrolujemy budżet bajtów,
nie liczbę dokumentów ani słów. Teksty źródeł ogólnych mogą same dotyczyć blockchaina.
`data/ab_manifest.json` zawiera rozmiary i sumy kontrolne, a `data/ab_documents.jsonl`
przechowuje źródła, licencje, autorów i zakres wykorzystania każdego dokumentu.
Sprawdzono rozłączność z 1 285 dokumentami testowymi po ID i pełnym tekście oraz
powtarzalność generowania plików. Jest to przygotowanie danych, bez oceny H1/H2.

## Pytanie 1: czy dodatek Ethereum pomaga na nowych tekstach Web3?

**Pytanie:** Czy dodatek dokumentacji Ethereum zmniejsza liczbę tokenów potrzebnych
do zapisania nowych polskich tekstów Web3?

**H1:** B osiągnie niższą fertility niż A na odłożonych dokumentach Ethereum.

**Pomiar:**

1. Kodujemy identyczne dokumenty testowe Ethereum oboma tokenizerami.
2. Słowo operacyjnie oznacza fragment rozdzielony białymi znakami: `text.split()`.
   Jest to umowna jednostka pomiaru, nie pełna definicja językoznawcza słowa.
3. Główna fertility to suma tokenów / suma słów. Compression ratio to suma bajtów
   UTF-8 / suma tokenów; większa wartość oznacza mniej tokenów na tę samą treść.
4. Względna poprawa wynosi `100 * (F_A - F_B) / F_A`. Wartość ujemna oznacza pogorszenie.
5. Osobno przedstawiamy wyniki dla testowej Wikipedii i Wikinews, aby ocenić koszt
   specjalizacji. Nie utożsamiamy tych dwóch źródeł z całą polszczyzną.
6. Obliczamy 95% przedziały z 2 000 sparowanych replik bootstrapu dokumentów,
   seed 42. Jednostką losowania jest dokument, a nie pojedynczy token.

Za wsparcie H1 uznajemy dodatnią poprawę przy 4 096 tokenów i przedział po dodatniej
stronie zera. Przedział obejmujący zero oznacza wynik nierozstrzygający;
przedział ujemny wskazuje efekt przeciwny. Mały test Ethereum ogranicza siłę
uogólnienia niezależnie od uzyskanej liczby.

## Pytanie 2: czy dodatek zmienia koszt wariantów wielkości liter?

**Pytanie:** Czy dodatek Ethereum zmienia wrażliwość tokenizera na wielkość liter
w terminach Web3?

**H2:** B silniej premiuje z góry ustaloną pisownię referencyjną niż A, czyli zwiększa
średnią liczbę dodatkowych tokenów dla innych wariantów wielkości liter.

**Pomiar:**

1. Przed treningiem zamrażamy listę terminów i kontekstów w `data/case_probes.json`.
   Pisownia referencyjna jest konwencją tego eksperymentu, nie wynikiem pomiaru modelu.
2. Tworzymy unikalne warianty `lower`, `upper`, `title` oraz referencyjny. Ten sam
   wariant występujący pod dwiema nazwami liczymy raz. Używamy terminów ASCII,
   więc każda zamiana zachowuje liczbę bajtów UTF-8.
3. Każdy wariant umieszczamy w identycznych polskich ramach zdaniowych. Liczymy
   tokeny całego zdania, aby uwzględnić naturalne granice i spacje.
4. Kara wariantu to `tokeny(zdanie z wariantem) - tokeny(zdanie referencyjne)`.
   Może być zerowa albo ujemna. Nie dzielimy jej przez liczbę słów lub znaków.
5. Najpierw uśredniamy po kontekstach i wariantach danego terminu, potem po terminach.
   W ten sposób terminy mają równą wagę pomimo różnej liczby unikalnych wariantów.
6. Główny efekt to różnica `średnia kara B - średnia kara A` przy słowniku 4 096.
   Raportujemy 95% przedział z 2 000 sparowanych replik bootstrapu terminów, seed 42.

Dodatni efekt i dodatni przedział wspierają H2. Zero lub efekt ujemny również
stanowią pełnoprawny wynik. To kontrolowane próby syntetyczne, odrębne od pomiaru
fertility na naturalnych dokumentach w pytaniu 1.

## Pozostałe wymagane wyniki

- Fertility i bajty/token dla czterech rozmiarów słownika, na tym samym teście.
- Histogram długości tokenów w bajtach. Token nie musi samodzielnie stanowić
  poprawnego znaku UTF-8; całe zakodowane dokumenty muszą odtwarzać się dokładnie.
- Porównanie z `cl100k_base` i/lub `o200k_base` na tych samych dokumentach.
- Pliki `merges` i `vocab`, instrukcja uruchomienia i krótki raport z ograniczeniami.
- Rekomendacja rozmiaru słownika oparta na pomiarach. Szybkość przygotowania
  tokenizera mierzymy osobno od jakości i czasu jego używania.

## Pilotaż wydajności implementacji referencyjnej

Wyniki `benchmark_bpe.py` zapisujemy w `results/benchmark_reference.json` razem
z wersją Pythona i sumami kontrolnymi kodu oraz danych. W pilotażu z 2026-12-04
50 scaleń zajęło około 0,754 s dla 100 kB, 3,837 s dla 500 kB i 6,927 s dla 1 MB.
250 scaleń na 100 kB zajęło około 2,861 s. Nie są to wyniki eksperymentów H1/H2.
Pomiar `benchmark_bpe.py --full --merges 5` na wejściach A/B po 54 998 923 bajty
dał 47,171 s dla A i 47,088 s dla B. Wyniki i sumy kontrolne są w
`results/benchmark_full.json`. Średnia początkowych iteracji to około 9,43 s/scalenie.
Przy słowniku 4 096 wykonujemy 3 840 scaleń. Gdyby początkowe tempo pozostawało
stałe, jeden wariant zająłby około 10 godzin. To jedynie orientacyjny rachunek:
sekwencja skraca się po scaleniach i nie znamy rzeczywistego czasu pełnego treningu.

Pozostajemy przy wersji z `working.py`, akceptując długi trening. Wybrany zakres
512–4 096 jest kompromisem czasu i czytelności, nie wynikiem pomiarów jakości.
Zachowujemy budżet około 55 MB na wariant oraz oba zaakceptowane pytania badawcze.
