# data/

W gicie jest TYLKO opis danych (manifest), nigdy same dane.

## Manifest

Plik `manifest.example.json` pokazuje format. Dla kazdego zrodla zapisujemy:

- `repo_id` - identyfikator zbioru na Hugging Face (organizacja/nazwa),
- `revision` - dokladny commit zbioru (nie "main", bo "main" sie zmienia),
- `files` - lista plikow z sumami `sha256` (suma kontrolna: jedna zmiana bajtu zmienia sume),
- `share_pct` - jaki udzial w mieszance treningowej ma to zrodlo,
- `license` - licencja zbioru (wpisujemy po sprawdzeniu u zrodla; "do sprawdzenia" jest uczciwa wartoscia).

Dzieki temu ktokolwiek odtworzy dokladnie ten sam korpus i sprawdzi, ze pliki sa te same.

## Zasady

1. Dane pobieramy do `data/raw/` (ignorowane przez git: `data/raw/`, `*.parquet`, `artifacts/`).
2. Po pobraniu liczymy `sha256` i porownujemy z manifestem. Rozbieznosc = stop.
3. Zestawy testowe (np. FLORES) NIE wchodza do danych treningowych tokenizera.
   Wpisujemy je w `excluded_from_training`.
4. Prawdziwy manifest to `data/manifest.json` (tworzony przy badaniu); przyklad jest tylko wzorem.
5. Pobieranie wymaga opcjonalnej biblioteki: `uv sync --extra data`.
