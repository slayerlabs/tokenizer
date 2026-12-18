"""Tabele wynikow z plikow wynikow mierz.py -> ranking.csv, zgodnosc.csv, statystyki_zbioru.json.

Wejscie: wyniki_dedup.json (wersja glowna) oraz wyniki_bezdedup.json (bez deduplikacji),
kazdy z postaciami "tekst" i "natywny". Wyjscie nie zawiera identyfikatorow sesji
ani tresci sladow - tylko liczby juz zagregowane w plikach wynikow.

  python kod/tabele.py
  python kod/tabele.py --wyjscie pr/wyniki
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KOLEJNOSC_KLAS = ("32K", "64K", "128K", "256K", "poza")
WARIANTY = (("dedup-tekst", "dedup", "tekst"), ("dedup-natywny", "dedup", "natywny"),
            ("bezdedup-tekst", "bezdedup", "tekst"), ("bezdedup-natywny", "bezdedup", "natywny"))


def sha256_pliku(sciezka):
    h = hashlib.sha256()
    with open(sciezka, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def fmt(x, miejsc=6):
    return "" if x is None else f"{float(x):.{miejsc}f}"


def fmt_miejsce(x):
    v = float(x)
    return str(int(v)) if v == int(v) else fmt(v, 1)


def slug(nazwa_grupy):
    return re.sub(r"[^A-Za-z0-9]+", "_", nazwa_grupy).strip("_")


def bpt(tokenizer, grupa):
    g = tokenizer.get("grupy", {}).get(grupa)
    return None if g is None else g.get("bajty_na_token")


def kolumny_grup(tokenizery):
    """Grupy podzbior/podtyp/kombinacja obecne w wynikach, w kolejnosci wystapienia w danych."""
    prefiksy = ("podzbior:", "podtyp:", "kombinacja:", "rola:", "jezyk:")
    znalezione = []
    for wpis in tokenizery:
        for g in wpis.get("grupy", {}):
            if g.startswith(prefiksy) and g not in znalezione:
                znalezione.append(g)
    porzadek = {"podzbior:": 0, "podtyp:": 1, "kombinacja:": 2, "rola:": 3, "jezyk:": 4}
    return sorted(znalezione, key=lambda g: (porzadek[g.split(":", 1)[0] + ":"], znalezione.index(g)))


def miejsca_w_klasie(tokenizery):
    """miejsce[g] = {nazwa: miejsce} wg bajty/token calosci (tekst/dedup), malejaco."""
    wynik = {}
    for klasa in KOLEJNOSC_KLAS:
        nazwy = [n for n, w in tokenizery.items() if w.get("klasa") == klasa]
        nazwy.sort(key=lambda n: (-(bpt(tokenizery[n], "calosc") or 0.0), n))
        wynik[klasa] = {n: i + 1 for i, n in enumerate(nazwy)}
    return wynik
def buduj_ranking(dedup, bezdedup):
    """Wiersze ranking.csv: jeden tokenizer = jeden wiersz, wersja glowna = dedup/tekst."""
    glowne = dedup["postacie"]["tekst"]["tokenizery"]
    grupy = kolumny_grup(glowne.values())
    miejsca = miejsca_w_klasie(glowne)

    def wpis(wynik, postac, nazwa):
        return wynik.get("postacie", {}).get(postac, {}).get("tokenizery", {}).get(nazwa, {})

    kolumny = ["nazwa", "klasa", "slownik", "nasz", "miejsce_w_klasie",
               "bajty_na_token", "ci95_dolny", "ci95_gorny", "znaki_na_token", "tokeny",
               "powrot_dokladny", "koszt_usd", "koszt_usd_z_glowica"] + \
              ["bajty_na_token_" + slug(g) for g in grupy]
    kolumny += ["bajty_na_token_natywny", "powrot_natywny",
                "bajty_na_token_bezdedup_tekst", "bajty_na_token_bezdedup_natywny"]
    wiersze = []
    for nazwa in sorted(glowne):
        w = glowne[nazwa]
        cal = w.get("grupy", {}).get("calosc", {})
        ci = cal.get("ci95") or [None, None]
        nat = wpis(dedup, "natywny", nazwa).get("grupy", {}).get("calosc", {})
        bez_t = wpis(bezdedup, "tekst", nazwa)
        bez_n = wpis(bezdedup, "natywny", nazwa)
        wiersz = {
            "nazwa": nazwa, "klasa": w.get("klasa", ""), "slownik": w.get("slownik", ""),
            "nasz": "1" if w.get("nasz") else "0",
            "miejsce_w_klasie": miejsca.get(w.get("klasa"), {}).get(nazwa, ""),
            "bajty_na_token": fmt(cal.get("bajty_na_token")),
            "ci95_dolny": fmt(ci[0]), "ci95_gorny": fmt(ci[1]),
            "znaki_na_token": fmt(cal.get("znaki_na_token")),
            "tokeny": cal.get("tokeny", ""), "powrot_dokladny": fmt(cal.get("powrot_dokladny")),
            "koszt_usd": fmt(w.get("koszt_usd")), "koszt_usd_z_glowica": fmt(w.get("koszt_usd_z_glowica")),
            "bajty_na_token_natywny": fmt(nat.get("bajty_na_token")),
            "powrot_natywny": fmt(nat.get("powrot_dokladny")),
            "bajty_na_token_bezdedup_tekst": fmt(bpt(bez_t, "calosc")),
            "bajty_na_token_bezdedup_natywny": fmt(bpt(bez_n, "calosc")),
        }
        for g in grupy:
            wiersz["bajty_na_token_" + slug(g)] = fmt(bpt(w, g))
        wiersze.append(wiersz)
    kolejnosc = {k: i for i, k in enumerate(KOLEJNOSC_KLAS)}
    wiersze.sort(key=lambda r: (kolejnosc.get(r["klasa"], 99), int(r["miejsce_w_klasie"] or 0), r["nazwa"]))
    return kolumny, wiersze


def buduj_zgodnosc(wyniki):
    """Wiersze zgodnosc.csv: miejsce na tablicy i na sladach, per wariant i klasa."""
    kolumny = ["wariant", "klasa", "nazwa", "tablica", "slady", "miejsce_tablica",
               "miejsce_slady", "awans", "spearman_rho", "ci95_dolny", "ci95_gorny", "n_wspolnych"]
    wiersze = []
    for etykieta, wynik, postac in WARIANTY:
        zg = wyniki[wynik].get("postacie", {}).get(postac, {}).get("zgodnosc", {})
        for klasa in KOLEJNOSC_KLAS:
            if klasa not in zg:
                continue
            z = zg[klasa]
            ci = z.get("ci95") or [None, None]
            for t in sorted(z.get("tokenizery", []), key=lambda x: (x.get("miejsce_slady", 0), x.get("nazwa", ""))):
                wiersze.append({
                    "wariant": etykieta, "klasa": klasa, "nazwa": t.get("nazwa", ""),
                    "tablica": fmt(t.get("tablica")), "slady": fmt(t.get("slady")),
                    "miejsce_tablica": fmt_miejsce(t.get("miejsce_tablica", "")),
                    "miejsce_slady": fmt_miejsce(t.get("miejsce_slady", "")),
                    "awans": fmt_miejsce(t.get("awans", "")),
                    "spearman_rho": fmt(z.get("spearman")), "ci95_dolny": fmt(ci[0]),
                    "ci95_gorny": fmt(ci[1]), "n_wspolnych": z.get("n", ""),
                })
    return kolumny, wiersze
def podgrupy(grupy, prefiks):
    return {g[len(prefiks):]: v for g, v in sorted(grupy.items()) if g.startswith(prefiks)}


def buduj_statystyki(dedup, bezdedup, sciezki):
    """statystyki_zbioru.json: liczby i SHA-256 plikow wynikow, bez identyfikatorow sesji."""
    wyniki = {"dedup": dedup, "bezdedup": bezdedup}
    stat = {
        "sesje": dedup.get("sesje"), "losowania_bootstrap": dedup.get("losowania"),
        "segmenty_dedup": dedup.get("segmenty"), "segmenty_bezdedup": bezdedup.get("segmenty"),
        "brakujace_tokenizery": dedup.get("brakujace", []),
        "liczba_tokenizerow_zmierzonych": len(dedup.get("postacie", {}).get("tekst", {}).get("tokenizery", {})),
        "odciski_zbiorow": {"dedup": dedup.get("odcisk"), "bezdedup": bezdedup.get("odcisk")},
        "sha256_plikow_wynikow": {k: sha256_pliku(p) for k, p in sciezki.items() if p and Path(p).exists()},
        "klasy_tokenizerow": {},
        "warianty": {},
    }
    glowne = dedup.get("postacie", {}).get("tekst", {}).get("tokenizery", {})
    for w in glowne.values():
        stat["klasy_tokenizerow"][w.get("klasa", "?")] = stat["klasy_tokenizerow"].get(w.get("klasa", "?"), 0) + 1
    stat["klasy_tokenizerow"] = {k: stat["klasy_tokenizerow"][k] for k in KOLEJNOSC_KLAS
                                 if k in stat["klasy_tokenizerow"]}
    for etykieta, wynik_name, postac in WARIANTY:
        post = wyniki[wynik_name].get("postacie", {}).get(postac, {})
        grupy = post.get("grupy", {})
        stat["warianty"][etykieta] = {
            "calosc": grupy.get("calosc"), "podzbiory": podgrupy(grupy, "podzbior:"),
            "role": podgrupy(grupy, "rola:"), "podtypy": podgrupy(grupy, "podtyp:"),
            "jezyki": podgrupy(grupy, "jezyk:"), "kombinacje": podgrupy(grupy, "kombinacja:"),
            "zgodnosc_rho": {k: {"rho": v.get("spearman"), "ci95": v.get("ci95"), "n": v.get("n")}
                             for k, v in sorted(post.get("zgodnosc", {}).items())},
        }
    return stat


def zapisz_csv(sciezka, kolumny, wiersze):
    with open(sciezka, "w", encoding="utf-8", newline="") as f:
        pisarz = csv.DictWriter(f, fieldnames=kolumny, lineterminator="\n")
        pisarz.writeheader()
        pisarz.writerows(wiersze)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wyniki-dedup", default=str(ROOT / "wyniki" / "wyniki_dedup.json"))
    ap.add_argument("--wyniki-bezdedup", default=str(ROOT / "wyniki_bezdedup" / "wyniki_bezdedup.json"))
    ap.add_argument("--tablica", default=str(ROOT / "data" / "leaderboard.json"))
    ap.add_argument("--wyjscie", default=str(ROOT / "pr" / "wyniki"))
    a = ap.parse_args(argv)
    dedup = json.loads(Path(a.wyniki_dedup).read_text(encoding="utf-8"))
    bezdedup = json.loads(Path(a.wyniki_bezdedup).read_text(encoding="utf-8"))
    wyjscie = Path(a.wyjscie)
    wyjscie.mkdir(parents=True, exist_ok=True)
    kol_r, wiersze_r = buduj_ranking(dedup, bezdedup)
    kol_z, wiersze_z = buduj_zgodnosc({"dedup": dedup, "bezdedup": bezdedup})
    zapisz_csv(wyjscie / "ranking.csv", kol_r, wiersze_r)
    zapisz_csv(wyjscie / "zgodnosc.csv", kol_z, wiersze_z)
    sciezki = {"wyniki_dedup.json": a.wyniki_dedup, "wyniki_bezdedup.json": a.wyniki_bezdedup,
               "leaderboard.json": a.tablica}
    stat = buduj_statystyki(dedup, bezdedup, sciezki)
    (wyjscie / "statystyki_zbioru.json").write_text(
        json.dumps(stat, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"ranking.csv: {len(wiersze_r)} tokenizerow; zgodnosc.csv: {len(wiersze_z)} wierszy")
    return 0


if __name__ == "__main__":
    sys.exit(main())

