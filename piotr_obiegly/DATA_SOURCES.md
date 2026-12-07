# Źródła, licencje i przekształcenia danych

Ten plik opisuje pochodzenie danych użytych w eksperymencie. Korpusów i pełnych rekordów nie dołączono do repozytorium; odtwarza je `python run_experiment.py --prepare`. W `data/` pozostawiono małe manifesty, statystyki i definicję prób H2. Oznaczenia licencji dotyczą poszczególnych rekordów i materiałów źródłowych; nie nadają jednej wspólnej licencji całemu projektowi.

## Wikipedia PL i Wikinews PL

- Zbiór: [SlayerLab/polish-dynaword](https://huggingface.co/datasets/SlayerLab/polish-dynaword/tree/v0.2.6), wersja **v0.2.6**.
- Pliki źródłowe: `data/wikipedia/wikipedia.parquet` i `data/wikinews/wikinews.parquet` w tej wersji zbioru.
- Rekordy zawierają pola `id`, `source`, `author`, `license`, oczyszczony `text` i `text_sha256`; zachowano też dostępne daty i metadane oryginału.
- W Wikipedii oznaczenia obejmują **CC-BY-SA-3.0**, **CC-BY-SA-4.0** oraz ich złożone zapisy. Autorstwo rekordów wskazuje współtwórców Wikipedii i stronę źródłową.
- W Wikinews przeważają oznaczenia **CC-BY-2.5**, **CC-BY-4.0** i złożone zapisy, również z wariantami krajowymi lub innymi licencjami. Pełne wartości pozostawiono w rekordach; rozkłady są w `data/wikinews_stats.json`.
- Opisy wskazanych rodzin licencji: [Creative Commons BY 2.5](https://creativecommons.org/licenses/by/2.5/), [BY 4.0](https://creativecommons.org/licenses/by/4.0/), [BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), [BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Konkretne oznaczenie należy odczytać z danego rekordu.

## Dokumentacja Ethereum PL

- Repozytorium: [ethereum/ethereum-org-website](https://github.com/ethereum/ethereum-org-website/tree/003088abda046e0efd476b4f137c5903bd06d5d1/public/content/translations/pl).
- Commit: **003088abda046e0efd476b4f137c5903bd06d5d1**.
- Zakres: wybrane polskie dokumenty tematyczne w `public/content/translations/pl/`; dokładną listę tematów zawiera `corpus_sources.py`.
- W rekordach zachowano autorów lub współtwórców ethereum.org, odsyłacze do historii konkretnego pliku, źródła z metadanych, stronę i rewizję.
- Oznaczenie treści: **CC-BY-4.0**; źródło domyślnych zasad dla treści niebędących kodem: [ethereum.org Terms of Use](https://ethereum.org/terms-of-use/). Skrypt odrzuca napotkane odmienne jawne oznaczenie licencji do osobnego sprawdzenia.

## Zmiany względem źródeł

`prepare_corpus.py` i `corpus_sources.py` usuwają pozostałości znaczników wiki, przypisów i mediów; z Markdownu wybierają tekst, pomijając frontmatter, obrazy, adresy odsyłaczy i bloki kodu. Zachowują tekst odsyłaczy oraz kod inline. Stosują filtr polskich tekstów Ethereum, Unicode NFC, końce linii LF i ujednolicenie białych znaków. Deduplikacja dotyczy identycznego oczyszczonego tekstu, nie wszystkich podobnych fragmentów.

Podział całych dokumentów opiera się na hashu treści i seedzie 42. Do A/B wybrano równy budżet bajtów; jeden dokument ogólny w A przycięto na granicy UTF-8. Podczas przygotowania danych powstaje `data/ab_documents.jsonl` z rolami dokumentów, wykorzystaną długością, autorstwem i licencją. Generowane `data/corpus_train.jsonl` oraz `data/corpus_test.jsonl` zachowują pełne rekordy po czyszczeniu; `train_A.txt` i `train_B.txt` są połączonymi tekstami do treningu. Są to pliki lokalne, wyłączone ze śledzenia w Git.

## Tokenizery odniesienia OpenAI

- Implementacja: [openai/tiktoken](https://github.com/openai/tiktoken), używana wersja **0.13.0**. Dołączona licencja pakietu: `third_party/TIKTOKEN_LICENSE.txt`.
- Pliki rang: [cl100k_base](https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken) oraz [o200k_base](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken).
- Plików rang nie dołączono do repozytorium. Tiktoken pobiera je przy pierwszym pomiarze i przechowuje w swoim lokalnym cache. Jeżeli użytkownik udostępni obie tabele w `data/tiktoken_cache/`, skrypt uruchomieniowy sprawdzi ich SHA-256 i użyje tego katalogu, o ile nie ustawiono własnego `TIKTOKEN_CACHE_DIR`.

Osiem własnych tokenizerów jest w `artifacts/` (po `merges.json` i `vocab.json` na wariant). Ich rozmiary, ID, reguły i sumy kontrolne zostały zweryfikowane podczas oceny.
