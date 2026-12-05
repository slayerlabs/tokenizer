# Polski BPE: eksperyment A/B z dodatkiem Web3

Bajtowy BPE w czystym Pythonie. Porównuję tokenizer ogólny (**A**, Wikipedia i Wikinews) z wariantem, w którym około 4,14% budżetu danych zastępuje polska dokumentacja Ethereum (**B**). Każdy wariant ma słowniki 512, 1024, 2048 i 4096 tokenów.

**Przy 4096 B zużywa na nowych tekstach Ethereum o 5,40% mniej tokenów**, kosztem 1,09% więcej tokenów na tekstach ogólnych. Drugi eksperyment dotyczy wielkości liter w terminach Web3.

- [Raport końcowy](REPORT.md) - korpus, metryki, H1/H2, porównanie OpenAI i ograniczenia.
- [Plan eksperymentu](EXPERIMENT_PLAN.md) - hipotezy i protokół zapisane przed oceną.
- [Źródła i licencje danych](DATA_SOURCES.md).
- [Surowe wyniki i sumy kontrolne](results/evaluation/evaluation.json).

## Szybka kontrola gotowych tokenizerów

Z katalogu `piotr_obiegly/`, używając **Pythona 3.13**:

```bash
python run_experiment.py --check
```

Ta kontrola nie potrzebuje dodatkowych pakietów, sieci ani korpusów. Sprawdza osiem tokenizerów: rozmiary, reguły, prefiksy, odtworzenie przykładowego tekstu i zgodność zapisanego pochodzenia. Jeżeli dane są już dostępne lokalnie, sprawdza też sumy wejść treningowych. Nie odtwarza całej oceny na 1285 dokumentach.

Przykład użycia w Pythonie, bez dodatkowych zależności:

```python
from working import load_tokenizer, encode, decode

merges, vocab = load_tokenizer("artifacts/B_4096")
text = "Ethereum i polska dokumentacja Web3."
ids = encode(text, merges)
assert decode(ids, vocab) == text
print(ids)
```

## Odtworzenie pomiarów

Repo zawiera kod, gotowe tokenizery, raport, wykresy, wyniki i małe manifesty. **Korpusy oraz pliki słowników OpenAI są pobierane lokalnie**, zamiast być przechowywane w Git.

Instalacja środowiska:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-all.txt
```

Pierwsze odtworzenie, z pobraniem i przygotowaniem danych:

```bash
python run_experiment.py --prepare
```

Komenda pobiera wersjonowane źródła, czyści i dzieli dokumenty, buduje wejścia A/B, a następnie ocenia dołączone tokenizery. Przy zgodnych danych wykorzystuje istniejące artefakty. Jeżeli odtworzone wejścia różnią się od zapisanych sum, przerywa, aby nie przypisywać dawnych tokenizerów nowym danym. Pobranie źródeł może zająć znacznie więcej czasu i miejsca niż sam lekki katalog repozytorium. Tiktoken przy pierwszym użyciu pobiera swoje pliki rang; klucz API nie jest potrzebny.

Kolejne oceny, gdy korpusy są już lokalnie:

```bash
python run_experiment.py
```

Aktualizowane pomiary, bootstrap i wykresy trafiają do `results/evaluation/`, a obrazy raportu do `report_assets/`. Końcowy, redagowany `REPORT.md` pozostaje osobnym plikiem. Wyniki na całym odłożonym teście uzyskano z 1285 dokumentów, w tym 23 Ethereum; seed 42, sparowany bootstrap, 2000 replik, 95% CI.

## Pozostałe polecenia

| Cel | Komenda |
|---|---|
| Ponowny trening A/B i ocena, z lokalnymi danymi | `python run_experiment.py --retrain` |
| Pobranie źródeł, trening od nowa i ocena | `python run_experiment.py --prepare --retrain` |
| Sam trening; poprawne istniejące artefakty są wykorzystywane ponownie | `python train_ab.py` |
| Ponowny trening tylko B | `python train_ab.py --variants B --force` |
| Ponowny pomiar wyłącznie tokenizerów OpenAI, z lokalnymi danymi | `python run_experiment.py --baselines-only` |
| Testy skryptu treningu na małych danych | `python -m unittest discover -s tests -v` |

Pierwotne treningi trwały **5,18 h dla A** i **4,88 h dla B**, według logu autora. `--retrain` i `--force` powtarzają trening i zastępują artefakty. Prosta pętla `working.train_bpe` nie pokazuje postępu; po komunikacie startowym może przez kilka godzin nie wypisywać nowych linii. Brakujące mniejsze słowniki odtwarza się z największego, bez ponownego treningu.

Na Macu można zapobiec usypianiu z bezczynności:

```bash
caffeinate -i python run_experiment.py --retrain
```

Zostaw terminal otwarty i pokrywę podniesioną.

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `working.py` | Podstawowy warsztatowy BPE: trening, encode/decode, zapis i odczyt |
| `train_ab.py`, `run_experiment.py` | Trening lub sprawdzenie A/B i uruchomienie eksperymentu |
| `evaluate_bpe.py` | Metryki, H1/H2, bootstrap, porównanie OpenAI i wykresy |
| `prepare_corpus.py`, `corpus_sources.py`, `prepare_ab.py` | Pobieranie i przetwarzanie źródeł oraz budowa A/B |
| `artifacts/` | Osiem tokenizerów, każdy z `merges.json` i `vocab.json` |
| `data/` | Małe manifesty, statystyki i definicja prób H2; korpusy generowane lokalnie |
| `results/evaluation/` | JSON i CSV pomiarów, wykresy, automatyczne podsumowanie |
| `REPORT.md`, `report_assets/` | Końcowy raport i jego obrazy |
| `tests/` | Małe testy treningu, ponownego użycia, prefiksów i kontroli bez korpusów |

`results/training_runs.json` opisuje ostatnie użycie skryptu treningowego. `training_seconds: null` oznacza ponowne wykorzystanie tokenizerów, nie pomiar ich pierwotnego treningu. Pochodzenie, wersje, rozmiary i sumy danych są w manifestach; korpusy i pełne metadane dokumentów powstają lokalnie po `--prepare` i są wyłączone w `.gitignore`.

---

**Autor: Piotr Obiegły** · [LinkedIn](https://www.linkedin.com/in/piotr-obiegly/)

Podstawowy tokenizer w `working.py` powstał w około 95% ręcznie, według szacunku autora. Pozostałe prace korzystały ze znacznego wsparcia AI. Szczegółowa deklaracja znajduje się na końcu raportu.
