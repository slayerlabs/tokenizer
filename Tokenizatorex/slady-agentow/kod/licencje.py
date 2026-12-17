"""Sprawdza, czy kazdy tokenizer z ranking.csv ma wpis o licencji. Brak licencji = "nieznana", bez zgadywania.

  python kod/licencje.py
"""
import collections
import csv
import sys
from pathlib import Path

W = Path(__file__).resolve().parent.parent / "wyniki"


def czytaj(n):
    with open(W / n, encoding="utf-8") as f:
        return list(csv.DictReader(f))


L = {w["nazwa"]: w["licencja"].strip() for w in czytaj("licencje.csv")}
R = [w["nazwa"] for w in czytaj("ranking.csv")]
braki = [n for n in R if not L.get(n)]
for k, v in collections.Counter(L[n] for n in R if n not in braki).most_common():
    print(v, k)
print("BRAK WPISU:", braki) if braki else print("OK:", len(R), "tokenizerow ma wpis o licencji")
sys.exit(bool(braki))
