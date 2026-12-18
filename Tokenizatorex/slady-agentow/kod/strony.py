"""Ile stron polskiego tekstu mieści okno modelu (tabela strony_w_oknie.csv).

Strona = 1800 znaków ze spacjami. Bajty na stronę: średnia liczba bajtów UTF-8
w kolejnych, pełnych oknach po 1800 znaków publicznego polskiego tekstu
(plik JSONL z polem "text", dokumenty sklejone znakiem nowej linii).
Bajty na token: grupa „kombinacja:polska proza” z wyników pomiaru.
Wzór: strony = okno_tokenów × bajty_na_token / bajty_na_stronę, do pełnych stron.

  python kod/strony.py korpus ŚCIEŻKA/wikipedia.jsonl --wyjscie wyniki/strona_bajty.json
  python kod/strony.py tabela --wyniki wyniki/wyniki_dedup.json --wyjscie pr/wyniki
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRUPA = "kombinacja:polska proza"
ZNAKOW_NA_STRONE = 1800
OKNA = (("8K", 8192), ("32K", 32768), ("128K", 131072), ("512K", 524288), ("1M", 1048576))
KLASY = ("32K", "64K", "128K", "256K", "poza")
STALE = (  # (powod, test nazwy)
    ("TOKENIZATOREX", lambda n: n.startswith("tokenizatorex-")),
    ("Slayer1B", lambda n: n.startswith("Slayer1B-")),
    ("GregA", lambda n: n in ("grega-v5.2-64k", "grega-v5.2-128k",
                              "grega-multi-v6.0c-64k", "grega-multi-v6.0c-128k")),
    ("Bielik 7B v0.1", lambda n: n == "bielik-7b-v0.1"),
    ("Bielik 1.5B v3.0 (APT4)", lambda n: n == "bielik-1.5b-v3.0"),
)


def pelne_strony(x):
    """Zaokrąglenie do pełnych stron (połówki w górę, bez zaokrąglenia bankowego)."""
    return int(math.floor(x + 0.5))


def bajty_na_strone(sciezka, znakow=ZNAKOW_NA_STRONE):
    """Średnia liczba bajtów UTF-8 na okno `znakow` znaków polskiego korpusu."""
    surowe = Path(sciezka).read_bytes()
    teksty = [json.loads(w)["text"] for w in surowe.decode("utf-8").splitlines() if w.strip()]
    ciag = "\n".join(teksty)
    okna = [ciag[i:i + znakow] for i in range(0, len(ciag) - znakow + 1, znakow)]
    bajty = [len(o.encode("utf-8")) for o in okna]
    return {
        "zrodlo": "polska Wikipedia (plik wikipedia.jsonl z korpusu pomiarowego)",
        "sha256_pliku": hashlib.sha256(surowe).hexdigest(),
        "dokumenty": len(teksty),
        "znaki_razem": len(ciag),
        "bajty_razem": len(ciag.encode("utf-8")),
        "znakow_na_strone": znakow,
        "okna_pelne": len(okna),
        "bajty_na_strone": statistics.fmean(bajty),
        "odchylenie_okien": statistics.pstdev(bajty),
        "bajty_na_znak": len(ciag.encode("utf-8")) / len(ciag),
    }


def wybierz(tokenizery):
    """Zwraca listę (nazwa, powody) w kolejności: klasa, bajty/token malejąco."""
    wart = {n: v["grupy"][GRUPA]["bajty_na_token"] for n, v in tokenizery.items()}
    powody = {}
    for n in tokenizery:
        for etykieta, test in STALE:
            if test(n):
                powody.setdefault(n, []).append(etykieta)
    for klasa in KLASY:
        w_klasie = sorted((n for n, v in tokenizery.items() if v["klasa"] == klasa),
                          key=lambda n: (-wart[n], n))
        for n in w_klasie[:3]:
            powody.setdefault(n, []).append(f"najlepsze 3 w klasie {klasa}")
        for n in w_klasie[-3:]:
            powody.setdefault(n, []).append(f"najsłabsze 3 w klasie {klasa}")
    kolej = {k: i for i, k in enumerate(KLASY)}
    nazwy = sorted(powody, key=lambda n: (kolej[tokenizery[n]["klasa"]], -wart[n], n))
    return [(n, powody[n]) for n in nazwy]


def buduj_wiersze(tokenizery, bajty_strona):
    wiersze = []
    for nazwa, powody in wybierz(tokenizery):
        bpt = tokenizery[nazwa]["grupy"][GRUPA]["bajty_na_token"]
        w = {"nazwa": nazwa, "klasa": tokenizery[nazwa]["klasa"], "nasz": bool(tokenizery[nazwa]["nasz"]),
             "powody": "; ".join(powody), "bajty_na_token_polska_proza": bpt}
        for etykieta, tokeny in OKNA:
            w["strony_" + etykieta] = pelne_strony(tokeny * bpt / bajty_strona)
        wiersze.append(w)
    return wiersze


def zapisz_csv(sciezka, wiersze):
    kolumny = ["nazwa", "klasa", "nasz", "powody", "bajty_na_token_polska_proza"] + \
              ["strony_" + e for e, _ in OKNA]
    with open(sciezka, "w", encoding="utf-8", newline="") as f:
        zap = csv.writer(f, lineterminator="\n")
        zap.writerow(kolumny)
        for w in wiersze:
            zap.writerow([w["nazwa"], w["klasa"], "tak" if w["nasz"] else "nie", w["powody"],
                          f"{w['bajty_na_token_polska_proza']:.6f}"] + [w["strony_" + e] for e, _ in OKNA])


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("korpus", help="policz bajty na stronę z polskiego korpusu JSONL")
    k.add_argument("jsonl")
    k.add_argument("--wyjscie", required=True)
    t = sub.add_parser("tabela", help="policz tabelę stron w oknie")
    t.add_argument("--wyniki", default=str(ROOT / "wyniki" / "wyniki_dedup.json"))
    t.add_argument("--strona", default=str(ROOT / "wyniki" / "strona_bajty.json"))
    t.add_argument("--wyjscie", default=str(ROOT / "pr" / "wyniki"))
    a = ap.parse_args(argv)
    if a.cmd == "korpus":
        w = bajty_na_strone(a.jsonl)
        Path(a.wyjscie).write_text(json.dumps(w, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"bajty na stronę: {w['bajty_na_strone']:.2f} ({w['okna_pelne']} okien, {w['znaki_razem']} znaków)")
        return 0
    wyniki = json.loads(Path(a.wyniki).read_text(encoding="utf-8"))
    strona = json.loads(Path(a.strona).read_text(encoding="utf-8"))
    wiersze = buduj_wiersze(wyniki["postacie"]["tekst"]["tokenizery"], strona["bajty_na_strone"])
    wyj = Path(a.wyjscie)
    wyj.mkdir(parents=True, exist_ok=True)
    zapisz_csv(wyj / "strony_w_oknie.csv", wiersze)
    print(f"strony_w_oknie.csv: {len(wiersze)} wierszy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
