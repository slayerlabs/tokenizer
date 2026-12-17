"""Wykresy z wynikow pomiaru tokenizerow (plik z kod/mierz.py licz) + tablicy.

  python kod/wykresy.py --wyniki wyniki/wyniki_dedup.json --tablica data/leaderboard.json --wyjscie wykresy

Powstaje 8 wykresow (PNG 200 dpi i SVG): ranking w klasach, mapa cieplna wg
podtypu, slope tablica->slady, proza PL vs JSON, slownik vs koszt, round-trip
infografika zbioru oraz strony w oknie 128K. Puste dane pomijaja dany wykres (komunikat na ekranie),
reszta dziala dalej. Skrypt wypisuje tylko nazwy plikow i liczby.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strony  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

KLASY = ["32K", "64K", "128K", "256K", "poza"]
PODTYPY = ["proza", "kod", "json", "terminal", "md", "sciezki"]
K_NASZ = "#D55E00"   # vermillion (Okabe-Ito)
K_OBCY = "#0072B2"   # blue (Okabe-Ito)
KOLORY_GRUP = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]


def komunikat(txt):
    print(txt, flush=True)


def laduj(sciezka):
    try:
        return json.loads(Path(sciezka).read_text(encoding="utf-8"))
    except Exception:
        return None


def jest_liczba(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def wybierz_postac(wyniki, preferowana):
    postacie = wyniki.get("postacie") or {}
    for nazwa in [preferowana, "tekst", "natywny"] + sorted(postacie):
        p = postacie.get(nazwa)
        if p and (p.get("tokenizery") or {}):
            return nazwa, p
    return preferowana, None


def tok_z_caloscia(postac):
    """Lista tokenizerow z poprawna wartoscia calosci (bajty/token)."""
    out = []
    for nazwa, t in (postac.get("tokenizery") or {}).items():
        g = (t.get("grupy") or {}).get("calosc") or {}
        if jest_liczba(g.get("bajty_na_token")) and g["bajty_na_token"] > 0:
            out.append({"nazwa": nazwa, "klasa": t.get("klasa") or "poza",
                        "nasz": bool(t.get("nasz")), "slownik": t.get("slownik"),
                        "dane": t, "grupa": g})
    out.sort(key=lambda z: -z["grupa"]["bajty_na_token"])
    return out


def wart(tok, grupa, pole="bajty_na_token"):
    g = (tok["dane"].get("grupy") or {}).get(grupa) or {}
    v = g.get(pole)
    return v if jest_liczba(v) else None


def klasy_obecne(toki):
    znalezione = [k for k in KLASY if any(t["klasa"] == k for t in toki)]
    inne = sorted({t["klasa"] for t in toki} - set(KLASY))
    return znalezione + inne


def marginesy(fig, gora=1.0, dol=0.9):
    """Stale marginesy w calach, zeby wysokie rysunki nie mialy pustych pasow."""
    w = fig.get_figheight()
    fig.subplots_adjust(top=1 - gora / w, bottom=dol / w)


def stopka(fig, ctx):
    txt = (f"n = {ctx['sesje']} sesji | postać: {ctx['postac']} | "
           f"źródło: {ctx['zrodlo_wyniki']} (odcisk {ctx['odcisk']}) | "
           f"tablica: {ctx['zrodlo_tablica']}")
    fig.text(0.012, 0.008, txt, fontsize=9, color="#333333")


def zapisz(fig, wyjscie, nazwa):
    wyjscie.mkdir(parents=True, exist_ok=True)
    fig.savefig(wyjscie / (nazwa + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(wyjscie / (nazwa + ".svg"), bbox_inches="tight")
    plt.close(fig)
    komunikat(f"wykres {nazwa}: zapisano PNG i SVG")


def legenda_nasze(fig):
    fig.legend(handles=[Patch(facecolor=K_NASZ, label="nasz: TOKENIZATOREX 2.2 (T-)"),
                        Patch(facecolor=K_OBCY, label="pozostałe tokenizery")],
               loc="upper right", fontsize=10, framealpha=0.95)


def pokoloruj_etykiety(ax, toki):
    for lab, t in zip(ax.get_yticklabels(), toki):
        if t["nasz"]:
            lab.set_color(K_NASZ)
            lab.set_fontweight("bold")


def nowa_fig(wysokosc, szerokosc=12.0):
    plt.rcParams["font.family"] = "DejaVu Sans"
    return plt.subplots(figsize=(szerokosc, wysokosc))


def wykres_ranking(ctx, toki, wyjscie):
    klasy = [k for k in klasy_obecne(toki) if any(t["klasa"] == k for t in toki)]
    if not klasy:
        komunikat("pomijam wykres 01_ranking_klas: brak danych")
        return
    wysokosci = [max(1.7, 0.42 * sum(1 for t in toki if t["klasa"] == k)) for k in klasy]
    fig, osie = plt.subplots(len(klasy), 1, figsize=(12, 0.8 * sum(wysokosci) + 0.7 * len(klasy) + 1.2),
                             gridspec_kw={"height_ratios": wysokosci, "hspace": 0.2})
    marginesy(fig)
    fig.suptitle("Ranking: bajty/token (im więcej, tym lepiej)", fontsize=17, fontweight="bold", y=0.99)
    if len(klasy) == 1:
        osie = [osie]
    for ax, kl in zip(osie, klasy):
        grupa = sorted([t for t in toki if t["klasa"] == kl],
                       key=lambda z: -z["grupa"]["bajty_na_token"])
        y = range(len(grupa))
        wartosci = [t["grupa"]["bajty_na_token"] for t in grupa]
        kolory = [K_NASZ if t["nasz"] else K_OBCY for t in grupa]
        blot = []
        for t in grupa:
            ci = t["grupa"].get("ci95")
            if ci and jest_liczba(ci[0]) and jest_liczba(ci[1]) and ci[0] <= ci[1]:
                blot.append([max(0.0, t["grupa"]["bajty_na_token"] - ci[0]),
                             max(0.0, ci[1] - t["grupa"]["bajty_na_token"])])
            else:
                blot.append([0.0, 0.0])
        ax.barh(y, wartosci, color=kolory, edgecolor="black", linewidth=0.4,
                xerr=list(zip(*blot)) if blot else None, error_kw={"ecolor": "#333333", "capsize": 3})
        for yi, t in zip(y, grupa):
            ci = t["grupa"].get("ci95")
            koniec = ci[1] if ci and jest_liczba(ci[1]) else t["grupa"]["bajty_na_token"]
            ax.text(koniec + 0.03, yi, f"{t['grupa']['bajty_na_token']:.2f}",
                    va="center", fontsize=9)
        ax.set_yticks(list(y))
        ax.set_yticklabels([t["nazwa"] for t in grupa], fontsize=10)
        pokoloruj_etykiety(ax, grupa)
        ax.invert_yaxis()
        ax.set_title(f"Klasa {kl} (tokenizerów: {len(grupa)}, sesji: {ctx['sesje']})",
                     fontsize=13, loc="left", fontweight="bold")
        if kl == klasy[-1]:
            ax.set_xlabel("bajty/token [przedziały 95%]", fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    legenda_nasze(fig)
    stopka(fig, ctx)
    zapisz(fig, wyjscie, "01_ranking_klas")


def macierz_podtyp(toki):
    kolumny = [p for p in PODTYPY if any(wart(t, f"podtyp:{p}") is not None for t in toki)]
    for t in toki:
        for g in (t["dane"].get("grupy") or {}):
            if g.startswith("podtyp:") and g[7:] not in kolumny:
                kolumny.append(g[7:])
    kolumny.sort(key=lambda p: PODTYPY.index(p) if p in PODTYPY else 99)
    return kolumny


def wykres_heatmapa(ctx, toki, wyjscie):
    kolumny = macierz_podtyp(toki)
    if not kolumny or not toki:
        komunikat("pomijam wykres 02_mapa_ciepla: brak danych wg podtypu")
        return
    import numpy as np
    mac = np.array([[wart(t, f"podtyp:{p}") if wart(t, f"podtyp:{p}") is not None else np.nan
                     for p in kolumny] for t in toki], dtype=float)
    wys = 0.27 * len(toki) + 2.6
    fig, ax = nowa_fig(wys)
    marginesy(fig, gora=1.1, dol=1.3)
    fig.suptitle("Mapa cieplna: bajty/token wg rodzaju tekstu (podtyp segmentu)",
                 fontsize=15, fontweight="bold", y=1 - 0.35 / wys)
    cmap = plt.get_cmap("viridis").copy()
    cmap = cmap.with_extremes(bad="#DDDDDD")
    skonczone = mac[np.isfinite(mac)]
    im = ax.imshow(mac, aspect="auto", cmap=cmap,
                   vmin=float(skonczone.min()) if skonczone.size else None,
                   vmax=float(skonczone.max()) if skonczone.size else None)
    ax.set_xticks(range(len(kolumny)))
    ax.set_xticklabels(kolumny, rotation=30, ha="right", fontsize=11)
    ax.set_yticks(range(len(toki)))
    ax.set_yticklabels([t["nazwa"] for t in toki], fontsize=9)
    pokoloruj_etykiety(ax, toki)
    for i in range(len(toki)):
        for j in range(len(kolumny)):
            if math.isfinite(mac[i, j]):
                ax.text(j, i, f"{mac[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="black" if im.norm(mac[i, j]) > 0.6 else "white")
    fig.colorbar(im, ax=ax, label="bajty/token")
    ax.text(0.0, 1.015, "pomarańczowy napis = nasz tokenizer; szare pole = brak danych",
            transform=ax.transAxes, fontsize=10, color=K_NASZ, va="bottom")
    stopka(fig, ctx)
    zapisz(fig, wyjscie, "02_mapa_ciepla")


def rangi_desc(wartosci):
    """Rangi malejaco (1 = najwieksza wartosc), remisy ze srednia ranga."""
    kolejnosc = sorted(range(len(wartosci)), key=lambda i: -wartosci[i])
    rangi = [0.0] * len(wartosci)
    i = 0
    while i < len(kolejnosc):
        j = i
        while j + 1 < len(kolejnosc) and wartosci[kolejnosc[j + 1]] == wartosci[kolejnosc[i]]:
            j += 1
        srednia = (i + 1 + j + 1) / 2
        for k in range(i, j + 1):
            rangi[kolejnosc[k]] = srednia
        i = j + 1
    return rangi


def zgodnosc_z_tablicy(toki, tablica):
    """Odwzorowuje zgodnosc z mierz.py, gdy wyniki jej nie zawieraja."""
    if not tablica:
        return {}
    zestawy = (tablica.get("benchmark_sets") or {}).get("baseline") or []
    komorki = tablica.get("cells") or {}
    indeks = {t["nazwa"]: t for t in toki}
    wynik = {}
    for kl in klasy_obecne(toki):
        wsp = [t for t in toki if t["klasa"] == kl and zestawy and all(
            (komorki.get(z) or {}).get(t["nazwa"], {}).get("value") for z in zestawy)]
        if len(wsp) < 3:
            continue
        tab = [sum(komorki[z][t["nazwa"]]["value"] for z in zestawy) / len(zestawy) for t in wsp]
        sla = [t["grupa"]["bajty_na_token"] for t in wsp]
        rt, rs = rangi_desc(tab), rangi_desc(sla)
        wynik[kl] = {"n": len(wsp), "spearman": None,
                     "tokenizery": [{"nazwa": t["nazwa"], "miejsce_tablica": rt[i],
                                     "miejsce_slady": rs[i], "nasz": t["nasz"]}
                                    for i, t in enumerate(wsp)]}
    return wynik


def wykres_slope(ctx, toki, wyjscie):
    zgodnosc = ctx["postac_dane"].get("zgodnosc") or {}
    if not zgodnosc:
        zgodnosc = zgodnosc_z_tablicy(toki, ctx["tablica"])
    panele = []
    for kl in klasy_obecne(toki):
        z = zgodnosc.get(kl)
        if z and len(z.get("tokenizery") or []) >= 2:
            panele.append((kl, z))
    if not panele:
        komunikat("pomijam wykres 03_tablica_do_sladow: brak wspolnych tokenizerow z tablica")
        return
    naszy = {t["nazwa"]: t["nasz"] for t in toki}
    wysokosci = [max(2.2, 0.42 * len(z["tokenizery"])) for _, z in panele]
    fig, osie = plt.subplots(len(panele), 1, figsize=(12, 0.85 * sum(wysokosci) + 0.8 * len(panele) + 1.2),
                             gridspec_kw={"height_ratios": wysokosci, "hspace": 0.25})
    marginesy(fig)
    fig.suptitle("Tablica → ślady: zmiana miejsca w rankingu w klasie",
                 fontsize=16, fontweight="bold", y=0.99)
    if len(panele) == 1:
        osie = [osie]
    for ax, (kl, z) in zip(osie, panele):
        rho = z.get("spearman")
        dop = f", rho Spearmana = {rho:.2f}" if jest_liczba(rho) else ""
        ax.set_title(f"Klasa {kl} (wspólnych tokenizerów: {z.get('n', len(z['tokenizery']))}, sesji: {ctx['sesje']}{dop})",
                     fontsize=12, loc="left", fontweight="bold")
        for w in z["tokenizery"]:
            nasz = bool(w.get("nasz") or naszy.get(w["nazwa"]))
            ax.plot([0, 1], [w["miejsce_tablica"], w["miejsce_slady"]],
                    color=K_NASZ if nasz else K_OBCY, alpha=0.95 if nasz else 0.55,
                    linewidth=2.2 if nasz else 1.2, marker="o", markersize=4)
        for strona, pole in ((0, "miejsce_tablica"), (1, "miejsce_slady")):
            razem = {}
            for w in z["tokenizery"]:
                razem.setdefault(w[pole], []).append(w["nazwa"])
            for miejsce, nazwy in razem.items():
                nasz = any(naszy.get(n) for n in nazwy)
                ax.text(1.03 if strona else -0.03, miejsce, " = ".join(nazwy),
                        ha="left" if strona else "right", va="center",
                        fontsize=9 if len(nazwy) < 3 else 7.5,
                        color=K_NASZ if nasz else "#222222",
                        fontweight="bold" if nasz else "normal")
        ax.set_xlim(-0.8, 1.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Tablica (zestaw baseline)", "Ślady agentów"], fontsize=11)
        ax.set_ylabel("miejsce (1 = najlepsze)", fontsize=10)
        ax.invert_yaxis()
        ax.grid(axis="y", alpha=0.25)
    legenda_nasze(fig)
    stopka(fig, ctx)
    zapisz(fig, wyjscie, "03_tablica_do_sladow")


ETYKIETY_KANDYDACI = [(9, 9, "left", "bottom"), (-9, 9, "right", "bottom"),
                      (9, -9, "left", "top"), (-9, -9, "right", "top"),
                      (14, 0, "left", "center"), (-14, 0, "right", "center"),
                      (0, 14, "center", "bottom"), (0, -14, "center", "top"),
                      (16, 11, "left", "bottom"), (-16, 11, "right", "bottom"),
                      (16, -11, "left", "top"), (-16, -11, "right", "top"),
                      (0, 26, "center", "bottom"), (0, -26, "center", "top"),
                      (24, 22, "left", "bottom"), (-24, 22, "right", "bottom"),
                      (24, -22, "left", "top"), (-24, -22, "right", "top"),
                      (0, 42, "center", "bottom"), (0, -42, "center", "top")]


def krotka(nazwa):
    """Krotki podpis naszych tokenizerow; pelna nazwa jest w legendzie i tabelach."""
    return nazwa.replace("tokenizatorex-2.2-", "T-").replace("-lossless", "")


def promien(odleglosci=(14, 24, 38, 56, 78, 104)):
    """Przesuniecia podpisu w pikselach: coraz dalej, w osmiu kierunkach."""
    for d in odleglosci:
        for kx, ky in ((1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)):
            yield (kx * d, ky * d, "left" if kx > 0 else "right" if kx < 0 else "center",
                   "bottom" if ky > 0 else "top" if ky < 0 else "center")


def dopisz_etykiety(fig, ax, pozycje, przeszkody=()):
    """Dodaje etykiety (x, y, nazwa, kolor, czy_gruby) zachlannie, bez nakladania.

    Najpierw mierzy prostokaty napisow po jednym rysowaniu, potem dla kazdego
    punktu wybiera pierwsze dopuszczalne przesuniecie (w osi lub wolne miejsce).
    """
    if not pozycje:
        return
    # Tokenizery w tym samym punkcie dostaja jeden wspolny podpis.
    razem = {}
    for x, y, nazwa, kolor, gruby in pozycje:
        razem.setdefault((round(x, 2), round(y, 2)), []).append((x, y, nazwa, kolor, gruby))
    pozycje = [(g[0][0], g[0][1], " = ".join(dict.fromkeys(krotka(p[2]) for p in g)), g[0][3], g[0][4]) for g in razem.values()]
    # Dwa warianty o tym samym krotkim podpisie (np. 32k i 32k-lossless) podpisujemy raz.
    pozycje = list({p[2]: p for p in reversed(pozycje)}.values())[::-1]
    tymczasowe = []
    for x, y, nazwa, kolor, gruby in pozycje:
        tymczasowe.append(ax.annotate(nazwa, (x, y), xytext=(7, 7), textcoords="offset points",
                                       fontsize=8.5, color=kolor,
                                       fontweight="bold" if gruby else "normal"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    from matplotlib.transforms import Bbox
    bb_osi = ax.bbox
    osie_bb = Bbox.from_bounds(bb_osi.x0 + 6, bb_osi.y0 + 6, bb_osi.width - 12, bb_osi.height - 12)
    wymiary = []
    for txt in tymczasowe:
        bb = txt.get_window_extent(renderer)
        wymiary.append((bb.width, bb.height))
        txt.remove()
    zajete = []
    for x, y, *_ in list(przeszkody) + pozycje:
        kotwica0 = ax.transData.transform((x, y))
        zajete.append((kotwica0[0] - 7, kotwica0[1] - 7, kotwica0[0] + 7, kotwica0[1] + 7))
    for (x, y, nazwa, kolor, gruby), (szer, wys) in zip(pozycje, wymiary):
        kotwica = ax.transData.transform((x, y))
        wybrany = (14, 14, "left", "bottom")
        wybrany_prost = None
        for kandydat in promien():
            dx, dy, ha, va = kandydat
            tx, ty = kotwica[0] + dx, kotwica[1] + dy
            x0 = tx if ha == "left" else tx - szer if ha == "right" else tx - szer / 2
            y0 = ty if va == "bottom" else ty - wys if va == "top" else ty - wys / 2
            prost = (x0, y0, x0 + szer, y0 + wys)
            if prost[0] < osie_bb.x0 - 2 or prost[2] > osie_bb.x1 + 2 or \
                    prost[1] < osie_bb.y0 - 2 or prost[3] > osie_bb.y1 + 2:
                continue
            if any(prost[0] < r[2] + 2 and prost[2] > r[0] - 2 and
                   prost[1] < r[3] + 2 and prost[3] > r[1] - 2 for r in zajete):
                continue
            wybrany = kandydat
            wybrany_prost = prost
            break
        if wybrany_prost is None:
            dx, dy, ha, va = wybrany
            tx, ty = kotwica[0] + dx, kotwica[1] + dy
            x0 = tx if ha == "left" else tx - szer if ha == "right" else tx - szer / 2
            y0 = ty if va == "bottom" else ty - wys if va == "top" else ty - wys / 2
            wybrany_prost = (x0, y0, x0 + szer, y0 + wys)
        zajete.append(wybrany_prost)
        dx, dy, ha, va = wybrany
        # Przesuniecia licza sie w pikselach rysunku, a annotate chce punktow.
        skala = 72.0 / fig.dpi
        ax.annotate(nazwa, (x, y), xytext=(dx * skala, dy * skala), textcoords="offset points",
                    ha=ha, va=va, fontsize=8.5, color=kolor, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=kolor, linewidth=0.7, shrinkA=0, shrinkB=4),
                    fontweight="bold" if gruby else "normal")


ODNIESIENIA = {"Slayer1B-1.10-Instruct-08.12", "Qwen3.5-2B", "bielik-11b-v3.2", "gemma-4-E2B-it",
               "grega-multi-v6.0c-64k", "indor-tokenizer-64k-v2.4c", "pOnczek-v3-32k"}


def wykres_rozrzutu(ctx, toki, wyjscie):
    punkty = []
    for t in toki:
        x, y = wart(t, "kombinacja:json wywolan"), wart(t, "kombinacja:polska proza")
        if jest_liczba(x) and jest_liczba(y):
            punkty.append((t, x, y))
    if len(punkty) < 2:
        komunikat("pomijam wykres 04_proza_vs_json: brak danych proza PL / JSON")
        return
    fig, ax = nowa_fig(7.5)
    fig.suptitle("Polska proza vs JSON wywołań narzędzi (bajty/token)",
                 fontsize=15, fontweight="bold")
    xs = [p[1] for p in punkty]
    ys = [p[2] for p in punkty]
    m = min(min(xs), min(ys))
    M = max(max(xs), max(ys))
    ax.plot([m, M], [m, M], color="#888888", linestyle=":", linewidth=1.2,
            label="proza = JSON")
    ax.axhline(sorted(ys)[len(ys) // 2], color="#BBBBBB", linestyle="--", linewidth=0.8)
    ax.axvline(sorted(xs)[len(xs) // 2], color="#BBBBBB", linestyle="--", linewidth=0.8)
    for t, x, y in punkty:
        ax.scatter([x], [y], s=90, color=K_NASZ if t["nasz"] else K_OBCY,
                   edgecolors="black", linewidths=0.5, zorder=3)
    ax.margins(x=0.16, y=0.14)
    # Podpisujemy nasze, czolowke i punkty odniesienia; reszta jest w tabeli wynikow.
    czolo = {t["nazwa"] for t, _, _ in sorted(punkty, key=lambda p: -p[1])[:4]}
    czolo |= {t["nazwa"] for t, _, _ in sorted(punkty, key=lambda p: -p[2])[:4]}
    czolo |= ODNIESIENIA
    dopisz_etykiety(fig, ax, [(x, y, t["nazwa"], K_NASZ if t["nasz"] else "#222222", t["nasz"])
                              for t, x, y in punkty if t["nasz"] or t["nazwa"] in czolo],
                    przeszkody=[(x, y) for _, x, y in punkty])
    ax.set_xlabel("JSON wywołań narzędzi: bajty/token", fontsize=11)
    ax.set_ylabel("polska proza: bajty/token", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=10)
    legenda_nasze(fig)
    stopka(fig, ctx)
    zapisz(fig, wyjscie, "04_proza_vs_json")


def wykres_slownik_koszt(ctx, toki, wyjscie):
    dane = [t for t in toki if jest_liczba(t.get("slownik")) and t["slownik"] > 0]
    if len(dane) < 2:
        komunikat("pomijam wykres 05_slownik_i_koszt: brak rozmiarow slownika")
        return
    fig, osie = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Rozmiar słownika a skuteczność i koszt", fontsize=15, fontweight="bold")
    for ax in osie:
        ax.set_xscale("log")
        ax.set_xlabel("rozmiar słownika (skala logarytmiczna)", fontsize=11)
        ax.grid(alpha=0.25, which="both")
    for t in dane:
        osie[0].scatter([t["slownik"]], [t["grupa"]["bajty_na_token"]], s=80,
                        color=K_NASZ if t["nasz"] else K_OBCY, edgecolors="black", linewidths=0.5,
                        zorder=4 if t["nasz"] else 3)
    osie[0].set_ylabel("bajty/token na śladach", fontsize=11)
    osie[0].set_title(f"bajty/token wg wielkości słownika (sesji: {ctx['sesje']})", fontsize=12)
    osie[0].margins(x=0.18, y=0.14)
    dopisz_etykiety(fig, osie[0],
                    [(t["slownik"], t["grupa"]["bajty_na_token"], t["nazwa"], K_NASZ, True)
                     for t in dane if t["nasz"]],
                    przeszkody=[(t["slownik"], t["grupa"]["bajty_na_token"]) for t in dane])
    z_kosztem = [t for t in dane if jest_liczba(t["dane"].get("koszt_usd_z_glowica"))]
    osie[1].set_title("koszt z głowicą wg wielkości słownika", fontsize=12)
    if z_kosztem:
        for t in z_kosztem:
            osie[1].scatter([t["slownik"]], [t["dane"]["koszt_usd_z_glowica"]], s=80,
                            color=K_NASZ if t["nasz"] else K_OBCY, edgecolors="black", linewidths=0.5,
                        zorder=4 if t["nasz"] else 3)
        osie[1].margins(x=0.18, y=0.14)
        dopisz_etykiety(fig, osie[1],
                        [(t["slownik"], t["dane"]["koszt_usd_z_glowica"], t["nazwa"], K_NASZ, True)
                         for t in z_kosztem if t["nasz"]],
                        przeszkody=[(t["slownik"], t["dane"]["koszt_usd_z_glowica"]) for t in z_kosztem])
        osie[1].set_ylabel("koszt USD z głowicą (model 1B)", fontsize=11)
    else:
        osie[1].text(0.5, 0.5, "brak kosztu w wynikach", ha="center", va="center", fontsize=12)
        osie[1].set_ylabel("koszt USD z głowicą (model 1B)", fontsize=11)
    legenda_nasze(fig)
    stopka(fig, ctx)
    zapisz(fig, wyjscie, "05_slownik_i_koszt")


def blad_roundtrip(tok, grupa):
    v = wart(tok, grupa, "powrot_dokladny")
    return (1.0 - v) * 100 if jest_liczba(v) else None


def wykres_roundtrip(ctx, toki, wyjscie):
    kolumny = macierz_podtyp(toki)
    wiersze = []
    for t in toki:
        e = blad_roundtrip(t, "calosc")
        if jest_liczba(e):
            wiersze.append((t, e))
    if not wiersze:
        komunikat("pomijam wykres 06_roundtrip: brak danych round-trip")
        return
    wiersze.sort(key=lambda z: -z[1])
    bezbledne = sum(1 for _, e in wiersze if e == 0)
    if bezbledne < len(wiersze):
        wiersze = [w for w in wiersze if w[1] > 0]
    import numpy as np
    wys_panel = max(3.0, 0.38 * len(wiersze))
    fig, osie = plt.subplots(2, 1, figsize=(12, 2 * wys_panel + 2.2),
                             gridspec_kw={"hspace": 0.18})
    fig.suptitle("Round-trip: odsetek segmentów bez dokładnego odwzorowania",
                 fontsize=15, fontweight="bold", y=0.99)
    ax = osie[0]
    y = range(len(wiersze))
    ax.barh(y, [e for _, e in wiersze],
            color=[K_NASZ if t["nasz"] else K_OBCY for t, _ in wiersze],
            edgecolor="black", linewidth=0.4)
    for yi, (_, e) in zip(y, wiersze):
        ax.text(e + max(wiersze[0][1] * 0.01, 0.01), yi, f"{e:.2f}%", va="center", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels([t["nazwa"] for t, _ in wiersze], fontsize=10)
    pokoloruj_etykiety(ax, [t for t, _ in wiersze])
    ax.invert_yaxis()
    ax.set_title(f"A. Cały zbiór. Bezbłędnych tokenizerów, pominiętych na wykresie: {bezbledne}", fontsize=12, loc="left")
    ax.set_xlabel("odsetek błędów [%]", fontsize=10)
    ax.set_xlim(0, max(1.0, wiersze[0][1] * 1.18))
    ax.grid(axis="x", alpha=0.25)
    if kolumny:
        ax2 = osie[1]
        mac = np.array([[blad_roundtrip(t, f"podtyp:{p}") if blad_roundtrip(t, f"podtyp:{p}") is not None else np.nan
                         for p in kolumny] for t, _ in wiersze], dtype=float)
        cmap = plt.get_cmap("magma").copy()
        cmap = cmap.with_extremes(bad="#DDDDDD")
        skonczone = mac[np.isfinite(mac)]
        im = ax2.imshow(mac, aspect="auto", cmap=cmap,
                        vmin=0.0,
                        vmax=float(skonczone.max()) if skonczone.size and skonczone.max() > 0 else 1.0)
        ax2.set_xticks(range(len(kolumny)))
        ax2.set_xticklabels(kolumny, rotation=30, ha="right", fontsize=11)
        ax2.set_yticks(range(len(wiersze)))
        ax2.set_yticklabels([t["nazwa"] for t, _ in wiersze], fontsize=9)
        pokoloruj_etykiety(ax2, [t for t, _ in wiersze])
        for i in range(len(wiersze)):
            for j in range(len(kolumny)):
                if math.isfinite(mac[i, j]):
                    ax2.text(j, i, f"{mac[i, j]:.1f}%", ha="center", va="center", fontsize=8,
                             color="black" if im.norm(mac[i, j]) > 0.6 else "white")
        fig.colorbar(im, ax=ax2, label="odsetek błędów [%]")
        ax2.set_title("B. Błędy wg rodzaju tekstu (podtyp segmentu)", fontsize=12, loc="left")
    else:
        osie[1].axis("off")
        osie[1].text(0.5, 0.5, "brak podziału wg podtypu w wynikach", ha="center", va="center", fontsize=12)
    legenda_nasze(fig)
    stopka(fig, ctx)
    zapisz(fig, wyjscie, "06_roundtrip")


def pl(x, miejsc=2):
    return f"{x:.{miejsc}f}".replace(".", ",")


def dane_grupy(ctx, prefiks, pole):
    grupy = ctx["postac_dane"].get("grupy") or {}
    out = {}
    for g, v in grupy.items():
        if g.startswith(prefiks) and jest_liczba(v.get(pole)):
            out[g[len(prefiks):]] = v[pole]
    return out


def mini_slupki(ax, dane, tytul, kolor=K_OBCY):
    ax.set_title(tytul, fontsize=12, fontweight="bold", loc="left")
    if not dane:
        ax.text(0.5, 0.5, "brak danych", ha="center", va="center", fontsize=11)
        ax.axis("off")
        return
    suma = sum(dane.values()) or 1
    etykiety = sorted(dane, key=lambda k: -dane[k])
    wartosci = [100.0 * dane[k] / suma for k in etykiety]
    ax.barh(range(len(etykiety)), wartosci, color=kolor, edgecolor="black", linewidth=0.4)
    ax.set_yticks(range(len(etykiety)))
    ax.set_yticklabels(etykiety, fontsize=10)
    ax.invert_yaxis()
    for i, w in enumerate(wartosci):
        ax.text(w + 1, i, f"{pl(w, 1)}%", va="center", fontsize=10)
    ax.set_xlim(0, max(wartosci) * 1.35 if wartosci else 1)
    ax.set_xlabel("udział [%]", fontsize=10)
    ax.grid(axis="x", alpha=0.25)


def trzy_wnioski(ctx, toki):
    wnioski = []
    zgodnosc = ctx["postac_dane"].get("zgodnosc") or {}
    rho = {k: v["spearman"] for k, v in zgodnosc.items() if jest_liczba(v.get("spearman"))}
    if rho:
        wnioski.append("Zgodność kolejności z tablicą (rho Spearmana, 1 = ta sama kolejność): "
                       + ", ".join(f"{k} {pl(v)}" for k, v in rho.items()) + ".")
    najlepszy = max(toki, key=lambda t: t["grupa"]["bajty_na_token"])
    wnioski.append(f"Najlepszy bajty/token ogólnie: {najlepszy['nazwa']} "
                   f"({najlepszy['grupa']['bajty_na_token']:.2f}) w klasie {najlepszy['klasa']}.")
    nasi = [t for t in toki if t["nasz"]]
    obcy = [t for t in toki if not t["nasz"]]
    if nasi and obcy:
        bn, bo = max(nasi, key=lambda t: t["grupa"]["bajty_na_token"]), \
            max(obcy, key=lambda t: t["grupa"]["bajty_na_token"])
        wnioski.append(f"Najlepszy nasz: {bn['nazwa']} ({bn['grupa']['bajty_na_token']:.2f}); "
                       f"najlepszy z pozostałych: {bo['nazwa']} ({bo['grupa']['bajty_na_token']:.2f}).")
    elif nasi:
        bn = max(nasi, key=lambda t: t["grupa"]["bajty_na_token"])
        wnioski.append(f"Najlepszy nasz: {bn['nazwa']} ({bn['grupa']['bajty_na_token']:.2f}).")
    else:
        wnioski.append("Brak naszych tokenizerów w zmierzonych wynikach.")
    return wnioski


def wykres_infografika(ctx, toki, wyjscie):
    grupy = ctx["postac_dane"].get("grupy") or {}
    calosc = grupy.get("calosc") or {}
    if not toki or not calosc:
        komunikat("pomijam wykres 07_zbior_w_liczbach: brak danych zbiorczych")
        return
    fig = plt.figure(figsize=(12, 8.0))
    fig.suptitle("TOK-ŚLADY w liczbach", fontsize=20, fontweight="bold")
    ax0 = fig.add_axes([0.04, 0.80, 0.92, 0.15])
    ax0.axis("off")
    mb = (calosc.get("bajty") or 0) / 1_000_000
    linie = [f"Sesje: {ctx['sesje']}",
             f"Segmenty ({ctx['postac']}): {calosc.get('segmenty', '?')}",
             f"Rozmiar tekstu: {pl(mb)} MB",
             f"Zmierzone tokenizery: {len(toki)} (naszych: {sum(1 for t in toki if t['nasz'])})",
             f"Odcisk zbioru: {ctx['odcisk']}"]
    ax0.text(0.0, 1.0, "\n".join(linie), va="top", ha="left", fontsize=13, linespacing=1.7)
    # KONIEC_6A
    mini_slupki(fig.add_axes([0.10, 0.55, 0.24, 0.20]), dane_grupy(ctx, "rola:", "segmenty"),
                "Udział segmentów wg roli")
    mini_slupki(fig.add_axes([0.43, 0.55, 0.24, 0.20]), dane_grupy(ctx, "jezyk:", "bajty"),
                "Udział bajtów wg języka")
    mini_slupki(fig.add_axes([0.78, 0.55, 0.20, 0.20]), dane_grupy(ctx, "podzbior:", "sesje"),
                "Udział sesji wg podzbioru")
    axw = fig.add_axes([0.04, 0.09, 0.92, 0.40])
    axw.axis("off")
    import textwrap
    tekst = "\n\n".join(f"{i}. {textwrap.fill(w, width=102)}"
                        for i, w in enumerate(trzy_wnioski(ctx, toki), 1))
    axw.text(0.0, 1.0, "Trzy główne wnioski", fontsize=15, fontweight="bold", va="top")
    axw.text(0.0, 0.90, tekst, fontsize=12, va="top", ha="left", linespacing=1.6)
    stopka(fig, ctx)
    zapisz(fig, wyjscie, "07_zbior_w_liczbach")


def wykres_strony(ctx, toki, wyjscie):
    sciezka = ctx.get("strona_json")
    strona = laduj(sciezka) if sciezka else None
    if not strona or not jest_liczba(strona.get("bajty_na_strone")):
        komunikat("pomijam wykres 08_strony_w_oknie: brak pliku z bajtami na stronę")
        return
    tokenizery = ctx["postac_dane"].get("tokenizery") or {}
    try:
        wiersze = strony.buduj_wiersze(tokenizery, strona["bajty_na_strone"])
    except KeyError:
        komunikat("pomijam wykres 08_strony_w_oknie: brak grupy polskiej prozy w wynikach")
        return
    wiersze.sort(key=lambda w: (-w["strony_128K"], w["nazwa"]))
    n = len(wiersze)
    fig, ax = nowa_fig(max(4.0, 0.34 * n + 2.2))
    marginesy(fig, gora=1.0, dol=1.0)
    fig.suptitle("Ile stron polskiego tekstu mieści okno 128K tokenów", fontsize=17,
                 fontweight="bold", y=0.99)
    y = list(range(n))
    wartosci = [w["strony_128K"] for w in wiersze]
    ax.barh(y, wartosci, color=[K_NASZ if w["nasz"] else K_OBCY for w in wiersze],
            edgecolor="black", linewidth=0.4)
    for yi, v in zip(y, wartosci):
        ax.text(v + max(wartosci) * 0.008, yi, str(v), va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{w['nazwa']} ({w['klasa']})" for w in wiersze], fontsize=9)
    for lab, w in zip(ax.get_yticklabels(), wiersze):
        if w["nasz"]:
            lab.set_color(K_NASZ)
            lab.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(wartosci) * 1.08)
    ax.set_xlabel(f"strony po {strona['znakow_na_strone']} znaków (okno 131 072 tokeny, "
                  f"{pl(strona['bajty_na_strone'], 0)} bajtów na stronę)", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=K_NASZ, label="nasz: TOKENIZATOREX 2.2"),
                       Patch(facecolor=K_OBCY, label="pozostałe tokenizery")],
              loc="lower right", fontsize=10, framealpha=0.95)
    fig.text(0.012, 0.008,
             f"miara: bajty/token na polskiej prozie ze śladów (n = {ctx['sesje']} sesji, postać: {ctx['postac']}); "
             "tylko proza, w kodzie i JSON-ie ranking jest inny",
             fontsize=9, color="#333333")
    zapisz(fig, wyjscie, "08_strony_w_oknie")


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wyniki", required=True, help="plik wynikow z mierz.py licz (np. wyniki_dedup.json)")
    ap.add_argument("--tablica", default=None, help="plik tablicy (leaderboard.json)")
    ap.add_argument("--wyjscie", required=True, help="katalog wyjscowy na PNG i SVG")
    ap.add_argument("--postac", default="tekst", choices=["tekst", "natywny"],
                    help="postać śladów do wykresów (domyślnie tekst)")
    ap.add_argument("--strona", default=str(Path(__file__).resolve().parent.parent / "wyniki" / "strona_bajty.json"),
                    help="plik z bajtami na stronę (kod/strony.py korpus); domyślnie wyniki/strona_bajty.json")
    a = ap.parse_args(argv)
    wyniki = laduj(a.wyniki)
    if wyniki is None:
        komunikat(f"pomijam wszystkie wykresy: nieczytelny plik wynikow {Path(a.wyniki).name}")
        return 2
    tablica = laduj(a.tablica) if a.tablica else None
    if a.tablica and tablica is None:
        komunikat(f"uwaga: nieczytelna tablica {Path(a.tablica).name}; wykres slope moze odwolac sie do zgodnosci z wynikow")
    nazwa_postaci, postac = wybierz_postac(wyniki, a.postac)
    if postac is None:
        komunikat("pomijam wszystkie wykresy: brak tokenizerow w wynikach")
        return 0
    toki = tok_z_caloscia(postac)
    ctx = {"sesje": wyniki.get("sesje", "?"), "postac": nazwa_postaci, "postac_dane": postac,
           "odcisk": str(wyniki.get("odcisk", "?"))[:12],
           "zrodlo_wyniki": Path(a.wyniki).name,
           "zrodlo_tablica": Path(a.tablica).name if a.tablica else "brak",
           "tablica": tablica, "strona_json": a.strona}
    wyjscie = Path(a.wyjscie)
    wykres_ranking(ctx, toki, wyjscie)
    wykres_heatmapa(ctx, toki, wyjscie)
    wykres_slope(ctx, toki, wyjscie)
    wykres_rozrzutu(ctx, toki, wyjscie)
    wykres_slownik_koszt(ctx, toki, wyjscie)
    wykres_roundtrip(ctx, toki, wyjscie)
    wykres_infografika(ctx, toki, wyjscie)
    wykres_strony(ctx, toki, wyjscie)
    return 0


if __name__ == "__main__":
    sys.exit(main())
