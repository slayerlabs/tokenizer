# Próbki tekstów

Samych tekstów tu nie ma, są listy, z których da się je odtworzyć, i SHA-256 każdego tekstu (UTF-8), żeby sprawdzić,
czy odtworzony tekst jest ten sam. Kolejność wierszy = kolejność dokumentów w pomiarze (ważna: testy NFD, OCR
i round-trip biorą pierwsze 50 ogłoszeń BZP).

| plik | korpus | co jest w wierszu |
|---|---|---|
| `bzp_800.tsv` | 800 ogłoszeń o zamówieniu z BZP | numer ogłoszenia, data publikacji, liczba bajtów, SHA-256 tekstu |
| `dynaword_probki.tsv` | 12 domen [SlayerLab/polish-dynaword](https://huggingface.co/datasets/SlayerLab/polish-dynaword), 644 dokumenty | domena, `id` dokumentu, liczba znaków i bajtów, SHA-256 |
| `sib200_index_id.tsv` | [Davlan/sib200](https://huggingface.co/datasets/Davlan/sib200), split `test`, `pol_Latn` i `eng_Latn` (po 204 zdania) | `index_id`, SHA-256 |
| `kod_pliki.tsv` | 7 plików Pythona z [adgr3/tokenizatorex@4afe4f8](https://github.com/adgr3/tokenizatorex/tree/4afe4f85548e510b5ab43ec5aa61aafc4fd8c3e2) | nazwa, bajty, SHA-256 |

## polish-dynaword i SIB-200

`python zbuduj_probki.py --out dane` pobiera strumieniowo tylko potrzebne dokumenty (rewizja zbioru
`49a1df6ead40ccad3972310be63f0eb4c37a57a3`), z każdego bierze pierwsze 20 000 znaków (tak samo jak przy budowie próbki)
i sprawdza SHA-256. Sprawdzone 12.12.2026: 644/644 dokumentów dynaword i 408/408 zdań SIB-200 zgodnych.

Próbka dynaword powstała tak: z pliku parquet każdej domeny brane są kolejne dokumenty, aż próbka ma ok. 120 000 znaków.

## BZP

Ogłoszenia o zamówieniu z e-Zamówień (BZP, 2024–2025). Ogłoszenia są publiczne, ale nasz tekst nie jest surową treścią
z serwisu: to treść HTML ogłoszenia zamieniona na zwykły tekst naszym ekstraktorem, z danymi kontaktowymi zamienionymi
na znaczniki (`<EMAIL>`, `<TEL>`, `<OSOBA>` itd.). Z samych numerów ogłoszeń nie odtworzy się więc tekstu bajt w bajt;
SHA-256 w `bzp_800.tsv` pozwala sprawdzić, czy ma się nasz plik. Plik (17,5 MB, JSONL z polem `text`) możemy udostępnić
na prośbę.
