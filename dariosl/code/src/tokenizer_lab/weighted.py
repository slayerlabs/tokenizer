"""Benchmark wazony: z wynikow per domena jeden wynik + test odpornosci na wybor wag.

Wejscie (CSV albo JSON), kolumny:
    tokenizer, domena, bajty, tokeny            - surowe sumy (zalecane)
    dokument                                    - opcjonalnie, id dokumentu (do bootstrapu)
    bpt                                         - zamiast bajty+tokeny, gdy sa tylko gotowe B/tok

Dwie agregacje (opis: docs/benchmark-wazony.md):
    (a) srednia wazona B/tok            sum(w_d * B/tok_d)
    (b) wazone tokeny na bajt           C = sum(w_d * tok_d/bajt_d), wynik = 1/C
        (to jest wazona srednia harmoniczna B/tok; koszt mieszanki danych)

Wagi to udzialy BAJTOW domen w mieszance (nie dokumentow, nie tokenow).

Uzycie:
    uv run tokenizer-weighted --wyniki configs/wagi/przyklad_wyniki.csv \
        --wagi configs/wagi/kod-mocny.json --baza A [--json wynik.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- wczytanie

_ALIASY = {
    "tokenizer": "tokenizer",
    "domena": "domena",
    "bajty": "bajty",
    "bytes": "bajty",
    "tokeny": "tokeny",
    "tokens": "tokeny",
    "dokument": "dokument",
    "doc": "dokument",
    "bpt": "bpt",
    "b_na_tok": "bpt",
}


@dataclass
class Komorka:
    """Wynik jednego tokenizera w jednej domenie."""

    bajty: float = 0.0
    tokeny: float = 0.0
    surowe: bool = True  # False = tylko gotowe B/tok (bez bootstrapu)
    dokumenty: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def bpt(self) -> float:
        return self.bajty / self.tokeny


def _liczba(wartosc, nazwa: str) -> float:
    try:
        x = float(wartosc)
    except (TypeError, ValueError):
        raise ValueError(f"kolumna {nazwa!r}: oczekiwano liczby, jest {wartosc!r}") from None
    if x <= 0:
        raise ValueError(f"kolumna {nazwa!r}: wartosc musi byc dodatnia, jest {x}")
    return x


def wczytaj_wiersze(sciezka: Path) -> list[dict]:
    """Wczytuje CSV (linie zaczynajace sie od # sa pomijane) albo JSON (lista lub {"wyniki": [...]})."""
    tekst = sciezka.read_text(encoding="utf-8")
    if sciezka.suffix.lower() == ".json":
        dane = json.loads(tekst)
        surowe = dane["wyniki"] if isinstance(dane, dict) else dane
    else:
        linie = [l for l in tekst.splitlines() if l.strip() and not l.lstrip().startswith("#")]
        surowe = list(csv.DictReader(linie))
    wiersze = []
    for nr, w in enumerate(surowe, 1):
        wiersz = {}
        for k, v in w.items():
            klucz = _ALIASY.get(str(k).strip().lower())
            if klucz:
                wiersz[klucz] = v.strip() if isinstance(v, str) else v
        if "tokenizer" not in wiersz or "domena" not in wiersz:
            raise ValueError(f"wiersz {nr}: brak kolumny tokenizer lub domena")
        wiersze.append(wiersz)
    return wiersze


def zbuduj_tabele(wiersze: list[dict]) -> dict[str, dict[str, Komorka]]:
    """Sklada wiersze w tabele {tokenizer: {domena: Komorka}}; powtorzone wiersze sumuje."""
    tabela: dict[str, dict[str, Komorka]] = {}
    for nr, w in enumerate(wiersze, 1):
        kom = tabela.setdefault(str(w["tokenizer"]), {}).setdefault(str(w["domena"]), Komorka())
        if w.get("bajty") not in (None, "") and w.get("tokeny") not in (None, ""):
            b, t = _liczba(w["bajty"], "bajty"), _liczba(w["tokeny"], "tokeny")
            surowe = True
        elif w.get("bpt") not in (None, ""):
            b, t = _liczba(w["bpt"], "bpt"), 1.0  # pseudo-rekord: B/tok = bajty/1
            surowe = False
        else:
            raise ValueError(f"wiersz {nr}: potrzebne bajty+tokeny albo bpt")
        pusta = kom.bajty == 0
        if not pusta and kom.surowe != surowe:
            raise ValueError(f"wiersz {nr}: w jednej domenie nie mieszaj surowych sum i gotowego B/tok")
        if not pusta and not surowe:
            raise ValueError(f"wiersz {nr}: gotowe B/tok mozna podac tylko raz na (tokenizer, domena)")
        kom.surowe = surowe
        kom.bajty += b
        kom.tokeny += t
        if surowe and w.get("dokument") not in (None, ""):
            doc = str(w["dokument"])
            if doc in kom.dokumenty:
                raise ValueError(f"wiersz {nr}: dokument {doc!r} powtorzony w ({w['tokenizer']}, {w['domena']})")
            kom.dokumenty[doc] = (b, t)
    return tabela


def wczytaj_wagi(sciezka: Path) -> dict:
    dane = json.loads(sciezka.read_text(encoding="utf-8"))
    wagi = dane.get("wagi")
    if not isinstance(wagi, dict) or not wagi:
        raise ValueError(f"{sciezka}: brak pola 'wagi'")
    for d, w in wagi.items():
        if not isinstance(w, (int, float)) or w < 0:
            raise ValueError(f"{sciezka}: waga domeny {d!r} musi byc liczba >= 0")
    if sum(wagi.values()) <= 0:
        raise ValueError(f"{sciezka}: suma wag musi byc dodatnia")
    return dane


def normalizuj(wagi: dict[str, float]) -> dict[str, float]:
    s = sum(wagi.values())
    return {d: w / s for d, w in wagi.items()}


# ---------------------------------------------------------------- agregacja


def agreguj(bpt: dict[str, float], wagi: dict[str, float]) -> tuple[float, float]:
    """Zwraca (a, b): srednia wazona B/tok oraz 1 / (wazone tokeny na bajt).

    bpt: B/tok per domena; wagi: znormalizowane (suma 1) udzialy bajtow.
    """
    a = sum(w * bpt[d] for d, w in wagi.items())
    koszt = sum(w / bpt[d] for d, w in wagi.items())  # tokeny na bajt mieszanki
    return a, 1.0 / koszt


def _rankingi(wyniki: dict[str, float]) -> dict[str, int]:
    kolejnosc = sorted(wyniki, key=lambda t: -wyniki[t])
    return {t: i + 1 for i, t in enumerate(kolejnosc)}


def _przedzial(proby: list[float]) -> tuple[float, float]:
    s = sorted(proby)
    n = len(s)
    return s[int(0.025 * (n - 1))], s[int(round(0.975 * (n - 1)))]


def _werdykt(lo: float, hi: float) -> str:
    if lo > 0:
        return "lepszy"
    if hi < 0:
        return "gorszy"
    return "szum / brak wykrywalnej roznicy"


def sprawdz_zgodnosc(tabela, wagi: dict[str, float], baza: str) -> list[str]:
    """Rzuca ValueError przy niespojnych danych; zwraca liste ostrzezen."""
    if baza not in tabela:
        raise ValueError(f"baza {baza!r} nie wystepuje w wynikach (jest: {', '.join(sorted(tabela))})")
    ostrz = []
    aktywne = {d for d, w in wagi.items() if w > 0}
    for t, dom in tabela.items():
        brak = aktywne - set(dom)
        if brak:
            raise ValueError(f"tokenizer {t!r} nie ma wynikow dla domen z waga > 0: {', '.join(sorted(brak))}")
    wszystkie = set().union(*(set(d) for d in tabela.values()))
    bez_wagi = wszystkie - set(wagi)
    if bez_wagi:
        ostrz.append(f"domeny bez wagi w pliku wag (waga 0): {', '.join(sorted(bez_wagi))}")
    return ostrz


# ---------------------------------------------------------------- odpornosc


def dirichlet_wagi(rng: random.Random, alfy: list[float]) -> list[float]:
    g = [rng.gammavariate(a, 1.0) for a in alfy]
    s = sum(g)
    return [x / s for x in g]


def uklad_grup(wagi: dict[str, float], grupy: dict[str, list[str]] | None) -> tuple[list[str], list[int], list[float], list[str], list[float]]:
    """Zwraca (domeny, grupa_idx per domena, wagi_wewnatrz_grupy per domena, nazwy_grup, udzial_grupy_w_pliku).

    Bez pola "grupy": kazda domena jest wlasna grupa (stare zachowanie, z artefaktem liczby domen).
    """
    domeny = sorted(d for d, w in wagi.items() if w > 0)
    if not grupy:
        return domeny, list(range(len(domeny))), [1.0] * len(domeny), domeny, [wagi[d] for d in domeny]
    przypisanie: dict[str, str] = {}
    for g, lista in grupy.items():
        for d in lista:
            if d in przypisanie:
                raise ValueError(f"domena {d!r} jest w dwoch grupach: {przypisanie[d]!r} i {g!r}")
            przypisanie[d] = g
    brak = [d for d in domeny if d not in przypisanie]
    if brak:
        raise ValueError(f"domeny z waga > 0 bez grupy: {', '.join(brak)}")
    nazwy = sorted({przypisanie[d] for d in domeny})
    suma_g = {g: sum(wagi[d] for d in domeny if przypisanie[d] == g) for g in nazwy}
    return (
        domeny,
        [nazwy.index(przypisanie[d]) for d in domeny],
        [wagi[d] / suma_g[przypisanie[d]] for d in domeny],
        nazwy,
        [suma_g[g] for g in nazwy],
    )


def ostrzezenia_grup(wagi: dict[str, float], grupy: dict[str, list[str]] | None) -> list[str]:
    """Ostrzega o grupach, ktore po cichu nic nie wnosza: domeny spoza 'wagi' lub z waga 0 oraz puste grupy."""
    ostrz = []
    for g, lista in (grupy or {}).items():
        nieznane = [d for d in lista if d not in wagi]
        zerowe = [d for d in lista if d in wagi and wagi[d] <= 0]
        if nieznane:
            ostrz.append(f"grupa {g!r} wymienia domeny, ktorych nie ma w 'wagi' (pominiete): {', '.join(nieznane)}")
        if zerowe:
            ostrz.append(f"grupa {g!r} wymienia domeny z waga 0 (pominiete): {', '.join(zerowe)}")
        if not any(wagi.get(d, 0) > 0 for d in lista):
            ostrz.append(f"grupa {g!r} nie ma zadnej domeny z waga > 0: nie bierze udzialu w losowaniu Dirichleta")
    return ostrz


def odpornosc_dirichlet(
    bpt: dict[str, dict[str, float]],
    domeny: list[str],
    grupa_idx: list[int],
    wew: list[float],
    alfy: list[float],
    baza: str,
    prob: int,
    ziarno: int,
) -> dict:
    """Losuje wagi hierarchicznie i liczy, jak czesto kazdy tokenizer jest pierwszy.

    Dirichlet (alfy) losuje udzialy GRUP; wewnatrz grupy wagi zostaja takie jak w pliku (wew).
    Dzieki temu liczba domen w grupie (np. 10 jezykow kodu) nie zmienia oczekiwanego udzialu grupy.
    """
    rng = random.Random(ziarno)
    tok = sorted(bpt)
    pierwszy = {m: {t: 0 for t in tok} for m in ("a", "b")}
    lepszy_od_bazy = {m: {t: 0 for t in tok if t != baza} for m in ("a", "b")}
    odw = {t: [1.0 / bpt[t][d] for d in domeny] for t in tok}
    prosty = {t: [bpt[t][d] for d in domeny] for t in tok}
    for _ in range(prob):
        g = dirichlet_wagi(rng, alfy)
        w = [g[k] * x for k, x in zip(grupa_idx, wew)]
        wyn_a = {t: sum(wi * x for wi, x in zip(w, prosty[t])) for t in tok}
        wyn_b = {t: 1.0 / sum(wi * x for wi, x in zip(w, odw[t])) for t in tok}
        for m, wyn in (("a", wyn_a), ("b", wyn_b)):
            pierwszy[m][max(tok, key=lambda t: wyn[t])] += 1
            for t in lepszy_od_bazy[m]:
                lepszy_od_bazy[m][t] += wyn[t] > wyn[baza]
    return {
        "prob": prob,
        "ziarno": ziarno,
        "alfa_grup": alfy,
        "grupy": len(alfy),
        "pierwszy": {m: {t: n / prob for t, n in d.items()} for m, d in pierwszy.items()},
        "lepszy_od_bazy": {m: {t: n / prob for t, n in d.items()} for m, d in lepszy_od_bazy.items()},
    }


def bootstrap_dokumenty(
    tabela: dict[str, dict[str, Komorka]],
    wagi: dict[str, float],
    baza: str,
    prob: int,
    ziarno: int,
    punktowe: dict[str, dict[str, float]] | None = None,
) -> tuple[dict | None, list[str]]:
    """Sparowany bootstrap po dokumentach (te same dokumenty dla wszystkich tokenizerow).

    Wagi zostaja stale. Zwraca przedzialy 95% dla wyniku wzglednego wazonego (a, b)
    i dla wyniku wzglednego per domena.
    """
    ostrz = []
    aktywne = [d for d, w in wagi.items() if w > 0]
    tok = sorted(tabela)
    wspolne: dict[str, list[str]] = {}
    for d in aktywne:
        zbiory = [set(tabela[t][d].dokumenty) for t in tok]
        wsp = set.intersection(*zbiory)
        if not wsp:
            return None, ["bootstrap pominiety: brak wspolnych dokumentow we wszystkich tokenizerach w domenie " + d]
        if any(len(z) != len(wsp) for z in zbiory):
            ostrz.append(f"domena {d}: tokenizery maja rozne zbiory dokumentow, bootstrap na czesci wspolnej ({len(wsp)})")
        wspolne[d] = sorted(wsp)
    rng = random.Random(ziarno)
    dane = {
        d: {t: ([tabela[t][d].dokumenty[x][0] for x in wspolne[d]], [tabela[t][d].dokumenty[x][1] for x in wspolne[d]]) for t in tok}
        for d in aktywne
    }
    inne = [t for t in tok if t != baza]
    # lider i wicelider wg wyniku punktowego (osobno dla (a) i (b)) - do testu "czy 1. miejsce to nie szum"
    pary = {}
    if punktowe and len(tok) >= 2:
        for m in ("a", "b"):
            kol = sorted(tok, key=lambda t: -punktowe[t][m])
            pary[m] = (kol[0], kol[1])
    lider = {m: [] for m in pary}
    rel_a = {t: [] for t in inne}
    rel_b = {t: [] for t in inne}
    rel_dom = {t: {d: [] for d in aktywne} for t in inne}
    for _ in range(prob):
        bpt = {t: {} for t in tok}
        for d in aktywne:
            n = len(wspolne[d])
            idx = [rng.randrange(n) for _ in range(n)]
            for t in tok:
                bs, ts = dane[d][t]
                bpt[t][d] = sum(bs[i] for i in idx) / sum(ts[i] for i in idx)
        wyn = {t: agreguj(bpt[t], wagi) for t in tok}
        for m, (l1, l2) in pary.items():
            i = 0 if m == "a" else 1
            lider[m].append(wyn[l1][i] / wyn[l2][i] - 1)
        for t in inne:
            rel_a[t].append(wyn[t][0] / wyn[baza][0] - 1)
            rel_b[t].append(wyn[t][1] / wyn[baza][1] - 1)
            for d in aktywne:
                rel_dom[t][d].append(bpt[t][d] / bpt[baza][d] - 1)
    wynik = {"prob": prob, "ziarno": ziarno, "dokumentow": {d: len(v) for d, v in wspolne.items()}, "tokenizery": {}}
    for t in inne:
        wpis = {}
        for nazwa, proby in (("a", rel_a[t]), ("b", rel_b[t])):
            lo, hi = _przedzial(proby)
            wpis[nazwa] = {"roznica_proc": [100 * lo, 100 * hi], "werdykt": _werdykt(lo, hi)}
        wpis["domeny"] = {}
        for d in aktywne:
            lo, hi = _przedzial(rel_dom[t][d])
            wpis["domeny"][d] = {"roznica_proc": [100 * lo, 100 * hi], "werdykt": _werdykt(lo, hi)}
        wynik["tokenizery"][t] = wpis
    wynik["lider_vs_drugi"] = {}
    for m, (l1, l2) in pary.items():
        lo, hi = _przedzial(lider[m])
        wynik["lider_vs_drugi"][m] = {
            "lider": l1,
            "drugi": l2,
            "roznica_proc": [100 * lo, 100 * hi],
            "werdykt": _werdykt(lo, hi),
        }
    return wynik, ostrz


# ---------------------------------------------------------------- calosc


def analizuj(
    tabela: dict[str, dict[str, Komorka]],
    dane_wag: dict,
    baza: str,
    prob_dirichlet: int = 10_000,
    prob_bootstrap: int = 1_000,
    ziarno: int = 12345,
    alfa: float = 1.0,
    wokol_wag: float | None = None,
) -> dict:
    wagi_surowe = dict(dane_wag["wagi"])
    ostrz = sprawdz_zgodnosc(tabela, wagi_surowe, baza)
    if dane_wag.get("status") == "przyklad":
        ostrz.append(f"zestaw wag '{dane_wag.get('nazwa', '?')}' ma status 'przyklad': wagi sa ilustracyjne, nie decyzja zespolu")
    wagi_all = normalizuj({d: w for d, w in wagi_surowe.items() if w > 0})
    ostrz += ostrzezenia_grup(wagi_surowe, dane_wag.get("grupy"))
    domeny = sorted(wagi_all)
    tok = sorted(tabela)
    bpt = {t: {d: tabela[t][d].bpt for d in domeny} for t in tok}
    wyniki = {}
    for t in tok:
        a, b = agreguj(bpt[t], wagi_all)
        wyniki[t] = {"a": a, "b": b}
    rel_domen = {t: {d: bpt[t][d] / bpt[baza][d] for d in domeny} for t in tok}
    rank_a = _rankingi({t: wyniki[t]["a"] for t in tok})
    rank_b = _rankingi({t: wyniki[t]["b"] for t in tok})
    for t in tok:
        wyniki[t].update(
            rel_a=wyniki[t]["a"] / wyniki[baza]["a"],
            rel_b=wyniki[t]["b"] / wyniki[baza]["b"],
            ranga_a=rank_a[t],
            ranga_b=rank_b[t],
        )
    dom_d, grupa_idx, wew, nazwy_grup, udzialy = uklad_grup(wagi_all, dane_wag.get("grupy"))
    if not dane_wag.get("grupy"):
        ostrz.append("brak pola 'grupy' w pliku wag: Dirichlet losuje po pojedynczych domenach (grupy z wiekszą liczbą domen, np. kod, dostają większy oczekiwany udział)")
    if wokol_wag is not None:
        alfy = [wokol_wag * u for u in udzialy]
    else:
        alfy = [alfa] * len(nazwy_grup)
    dir_wynik = odpornosc_dirichlet(bpt, dom_d, grupa_idx, wew, alfy, baza, prob_dirichlet, ziarno)
    dir_wynik["nazwy_grup"] = nazwy_grup
    boot = None
    if all(k.surowe and k.dokumenty for t in tok for d, k in tabela[t].items() if d in wagi_all):
        boot, o = bootstrap_dokumenty(tabela, wagi_all, baza, prob_bootstrap, ziarno, wyniki)
        ostrz += o
    else:
        ostrz.append("brak danych per dokument: bootstrap pominiety, nie da sie ocenic szumu pomiarowego")
    return {
        "baza": baza,
        "wagi": {"nazwa": dane_wag.get("nazwa"), "status": dane_wag.get("status"), "znormalizowane": wagi_all},
        "bpt_per_domena": bpt,
        "wzgledne_per_domena": rel_domen,
        "wazone": wyniki,
        "dirichlet": dir_wynik,
        "bootstrap": boot,
        "ostrzezenia": ostrz,
    }


def rozne_rankingi(wynik: dict) -> bool:
    w = wynik["wazone"]
    return any(v["ranga_a"] != v["ranga_b"] for v in w.values())


def render_markdown(wynik: dict) -> str:
    baza = wynik["baza"]
    w = wynik["wazone"]
    tok = sorted(w, key=lambda t: w[t]["ranga_b"])
    out = []
    out.append(f"## Benchmark wazony (baza: {baza} = 1.000, wagi: {wynik['wagi']['nazwa']})\n")
    for o in wynik["ostrzezenia"]:
        out.append(f"> Uwaga: {o}")
    if wynik["ostrzezenia"]:
        out.append("")
    out.append("### Wynik wazony\n")
    out.append("| tokenizer | (a) B/tok sr. wazona | (a) wzgl. | (a) miejsce | (b) B/tok z kosztu | (b) wzgl. | (b) miejsce |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for t in tok:
        r = w[t]
        out.append(
            f"| {t} | {r['a']:.3f} | {r['rel_a']:.3f} | {r['ranga_a']} | {r['b']:.3f} | {r['rel_b']:.3f} | {r['ranga_b']} |"
        )
    out.append("")
    lv = (wynik["bootstrap"] or {}).get("lider_vs_drugi", {})
    if rozne_rankingi(wynik):
        out.append(
            "**Uwaga: (a) i (b) daja rozne rankingi.** Do decyzji o koszcie uzywaj (b) (tokeny na bajt)."
            + (" Miejsca 1-2 moga byc w granicach szumu, patrz nizej.\n" if lv else "\n")
        )
    for m in ("b", "a"):
        if m in lv:
            e = lv[m]
            tekst = "pierwsze miejsce potwierdzone" if e["werdykt"] == "lepszy" else "SZUM: pierwsze miejsce nie jest wykrywalnie lepsze od drugiego"
            out.append(
                f"Miejsca 1-2 wg ({m}): {e['lider']} vs {e['drugi']}, roznica [{e['roznica_proc'][0]:+.2f}; {e['roznica_proc'][1]:+.2f}] % "
                f"-> {tekst}."
            )
    if lv:
        out.append("")
    domeny = sorted(wynik["wagi"]["znormalizowane"])
    out.append("### Per domena (B/tok, w nawiasie wynik wzgledny do bazy)\n")
    out.append("| domena | waga | " + " | ".join(tok) + " |")
    out.append("|---|---:|" + "---:|" * len(tok))
    for d in domeny:
        kom = " | ".join(f"{wynik['bpt_per_domena'][t][d]:.3f} ({wynik['wzgledne_per_domena'][t][d]:.3f})" for t in tok)
        out.append(f"| {d} | {wynik['wagi']['znormalizowane'][d]:.3f} | {kom} |")
    out.append("")
    dr = wynik["dirichlet"]
    out.append(f"### Odpornosc na wybor wag (Dirichlet po {dr['grupy']} grupach: {', '.join(dr['nazwy_grup'])}; {dr['prob']} prob, ziarno {dr['ziarno']})\n")
    out.append("| tokenizer | pierwszy wg (a) | pierwszy wg (b) | lepszy od bazy wg (b) |")
    out.append("|---|---:|---:|---:|")
    for t in tok:
        lb = dr["lepszy_od_bazy"]["b"].get(t)
        out.append(
            f"| {t} | {100 * dr['pierwszy']['a'][t]:.1f}% | {100 * dr['pierwszy']['b'][t]:.1f}% | "
            + (f"{100 * lb:.1f}%" if lb is not None else "-")
            + " |"
        )
    out.append("")
    najczestszy = max(dr["pierwszy"]["b"], key=dr["pierwszy"]["b"].get)
    udzial = dr["pierwszy"]["b"][najczestszy]
    if udzial >= 0.95:
        out.append(f"Ranking odporny: {najczestszy} jest pierwszy w {100 * udzial:.1f}% losowych zestawow wag (prog 95%).\n")
    else:
        out.append(
            f"Ranking NIEodporny na wybor wag: najczesciej pierwszy jest {najczestszy} ({100 * udzial:.1f}%), "
            "wiec o zwyciezcy decyduje wybor wag, nie same tokenizery.\n"
        )
    b = wynik["bootstrap"]
    if b:
        out.append(f"### Bootstrap po dokumentach (przedzial 95%, {b['prob']} prob, ziarno {b['ziarno']})\n")
        out.append("Roznica wzgledem bazy w % (przedzial). Roznica uznana tylko, gdy przedzial nie obejmuje zera.\n")
        out.append("| tokenizer | (b) roznica % | (b) werdykt | (a) roznica % | (a) werdykt |")
        out.append("|---|---:|---|---:|---|")
        for t in tok:
            if t == baza:
                continue
            e = b["tokenizery"][t]
            out.append(
                f"| {t} | [{e['b']['roznica_proc'][0]:+.2f}; {e['b']['roznica_proc'][1]:+.2f}] | {e['b']['werdykt']} | "
                f"[{e['a']['roznica_proc'][0]:+.2f}; {e['a']['roznica_proc'][1]:+.2f}] | {e['a']['werdykt']} |"
            )
        out.append("")
        out.append("Per domena (werdykt wg przedzialu 95%):\n")
        out.append("| domena | " + " | ".join(t for t in tok if t != baza) + " |")
        out.append("|---|" + "---|" * (len(tok) - 1))
        for d in domeny:
            kom = []
            for t in tok:
                if t == baza:
                    continue
                e = b["tokenizery"][t]["domeny"][d]
                znak = {"lepszy": "lepszy", "gorszy": "gorszy"}.get(e["werdykt"], "szum")
                kom.append(f"{znak} [{e['roznica_proc'][0]:+.1f}; {e['roznica_proc'][1]:+.1f}]")
            out.append(f"| {d} | " + " | ".join(kom) + " |")
        out.append("")
    return "\n".join(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark wazony tokenizerow z testem odpornosci na wagi.")
    p.add_argument("--wyniki", type=Path, required=True, help="CSV lub JSON: tokenizer, domena, bajty, tokeny [, dokument]")
    p.add_argument("--wagi", type=Path, required=True, help="JSON z wagami, np. configs/wagi/kod-mocny.json")
    p.add_argument("--baza", required=True, help="tokenizer odniesienia (wynik wzgledny = 1.0)")
    p.add_argument("--json", type=Path, default=None, help="zapisz pelny wynik jako JSON")
    p.add_argument("--prob", type=int, default=10_000, help="liczba losowan Dirichleta")
    p.add_argument("--bootstrap", type=int, default=1_000, help="liczba prob bootstrapu")
    p.add_argument("--ziarno", type=int, default=12345)
    p.add_argument("--dirichlet-alfa", type=float, default=1.0, help="alfa symetryczna po GRUPACH z pola 'grupy' (1.0 = rownomiernie po sympleksie)")
    p.add_argument(
        "--dirichlet-wokol-wag",
        type=float,
        default=None,
        help="koncentracja K: losuj udzialy grup wokol zestawu z pliku (alfa_grupy = K * udzial grupy w pliku); mniejsze K = wiekszy rozrzut",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        tabela = zbuduj_tabele(wczytaj_wiersze(args.wyniki))
        dane_wag = wczytaj_wagi(args.wagi)
        wynik = analizuj(
            tabela,
            dane_wag,
            args.baza,
            prob_dirichlet=args.prob,
            prob_bootstrap=args.bootstrap,
            ziarno=args.ziarno,
            alfa=args.dirichlet_alfa,
            wokol_wag=args.dirichlet_wokol_wag,
        )
    except (ValueError, KeyError, OSError) as e:
        print(f"Blad: {e}", file=sys.stderr)
        return 2
    print(render_markdown(wynik))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(wynik, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"JSON: {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
