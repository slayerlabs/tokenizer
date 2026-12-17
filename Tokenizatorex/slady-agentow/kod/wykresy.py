"""12 wykresow raportu. Kazdy rysowany wylacznie z pliku viz/dane/<nazwa>.csv, wiec liczby na wykresie = liczby w pliku.

  python kod/wykresy.py                      # rysuje wszystkie wykresy z viz/dane
  python kod/wykresy.py --tylko 03 09        # tylko wybrane
  python kod/wykresy.py --przygotuj WYNIKI/wyniki_dedup.json   # najpierw odtwarza viz/dane z wynikow pomiaru

Przygotowanie czyta tez wyniki/*.csv (ranking, zgodnosc, pary, odpornosc_*, tkx_profil, zrodla_podtypy, strony_w_oknie).
"""
import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from PIL import Image  # noqa: E402

PAKIET = Path(__file__).resolve().parent.parent
KLASY = ["32K", "64K", "128K", "256K", "poza"]
RODZAJE = ["proza", "kod", "json", "terminal", "md", "sciezki"]
OPIS = {"proza": "proza", "kod": "kod", "json": "JSON", "terminal": "terminal", "md": "markdown", "sciezki": "ścieżki",
        "calosc": "całość", "polska proza": "polska proza"}
NASZ, INNY, TEKST = "#D55E00", "#9DB4C8", "#222222"
SERIE = ["#222222", "#0072B2", "#E69F00", "#009E73"]
DPI = 190
TKX = ("tokenizatorex-2.2-32k", "tokenizatorex-2.2-64k-lossless", "tokenizatorex-2.2-128k-lossless")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEKST, "axes.edgecolor": "#888888",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "grid.color": "#DDDDDD", "grid.linewidth": 0.7, "svg.hashsalt": "tok-slady"})


def pl(x, m=2):
    return f"{x:.{m}f}".replace(".", ",")


def tys(n):
    return f"{int(n):,}".replace(",", " ")


def liczba(v):
    try:
        return float(v)
    except ValueError:
        return v


def czytaj(p):
    with open(p, encoding="utf-8") as f:
        return [{k: liczba(v) for k, v in w.items()} for w in csv.DictReader(f)]


def pisz(p, wiersze):
    with open(p, "w", encoding="utf-8", newline="") as f:
        d = csv.DictWriter(f, list(wiersze[0]), lineterminator="\n")
        d.writeheader()
        d.writerows({k: (f"{v:.6f}".rstrip("0").rstrip(".") if isinstance(v, float) else v) for k, v in w.items()}
                    for w in wiersze)


# ---------- dane ----------
def przygotuj(wyniki, katalog):
    w = json.loads(Path(wyniki).read_text(encoding="utf-8"))["postacie"]["tekst"]
    tok, grupy, W = w["tokenizery"], w["grupy"], PAKIET / "wyniki"
    R = sorted(czytaj(W / "ranking.csv"), key=lambda r: (KLASY.index(r["klasa"]), r["miejsce_w_klasie"]))
    D = {}

    def wez(r, *k):
        return {"nazwa": r["nazwa"], "klasa": r["klasa"], "nasz": int(r["nasz"]), **{x: r[x] for x in k}}

    D["01_ranking_klas"] = [wez(r, "bajty_na_token", "ci95_dolny", "ci95_gorny") for r in R]
    D["02_mapa_ciepla"] = [{"nazwa": "(liczba segmentów)", "klasa": "", "nasz": 0, "calosc": grupy["calosc"]["segmenty"],
                            **{p: grupy["podtyp:" + p]["segmenty"] for p in RODZAJE}}] + [
        {**wez(r), "calosc": r["bajty_na_token"], **{p: r["bajty_na_token_podtyp_" + p] for p in RODZAJE}}
        for r in sorted(R, key=lambda r: -r["bajty_na_token"])]
    nasz = {r["nazwa"]: int(r["nasz"]) for r in R}
    D["03_tablica_do_sladow"] = [
        {"klasa": z["klasa"], "nazwa": z["nazwa"], "nasz": nasz[z["nazwa"]], "miejsce_tablica": z["miejsce_tablica"],
         "miejsce_slady": z["miejsce_slady"], "rho": z["spearman_rho"], "n": int(z["n_wspolnych"])}
        for z in czytaj(W / "zgodnosc.csv") if z["wariant"] == "dedup-tekst"]
    D["04_proza_vs_json"] = [{**wez(r), "json_wywolan": r["bajty_na_token_kombinacja_json_wywolan"],
                              "polska_proza": r["bajty_na_token_kombinacja_polska_proza"]} for r in R]
    D["05_slownik_i_koszt"] = [wez(r, "slownik", "bajty_na_token", "koszt_usd_z_glowica") for r in R]
    klucze = [("calosc", "calosc")] + [(p, "podtyp:" + p) for p in RODZAJE]
    D["06_roundtrip"] = [{**wez(r), **{g: 100 * (1 - tok[r["nazwa"]]["grupy"][k]["powrot_dokladny"]) for g, k in klucze}}
                         for r in sorted(R, key=lambda r: r["powrot_dokladny"])]
    zb = []
    for wym, naz in (("podzbior", "podzbiór"), ("rola", "rola"), ("jezyk", "język")):
        for g, v in grupy.items():
            if g.startswith(wym + ":") and v["bajty"] >= 0.0005 * grupy["calosc"]["bajty"]:
                zb.append({"wymiar": naz, "kategoria": g.split(":")[1], **{m: v[m] for m in ("sesje", "segmenty", "bajty")},
                           **{"procent_" + m: 100 * v[m] / grupy["calosc"][m] for m in ("sesje", "segmenty", "bajty")}})
    D["07_zbior_w_liczbach"] = zb
    D["08_strony_w_oknie"] = [{"nazwa": r["nazwa"], "klasa": r["klasa"], "nasz": int(r["nasz"] == "tak"),
                               "strony_128K": int(r["strony_128K"])} for r in czytaj(W / "strony_w_oknie.csv")]
    D["09_odpornosc"] = [{"miara": "rho", "wariant": r["wariant"], "klasa": r["klasa"], "nazwa": "", "wartosc": r["rho"],
                          "ci95_dolny": r["ci95_dolny"], "ci95_gorny": r["ci95_gorny"], "z": int(r["n"])}
                         for r in czytaj(W / "odpornosc_rho.csv")] + [
        {"miara": "miejsce", "wariant": r["wariant"], "klasa": r["klasa"], "nazwa": r["nazwa"], "wartosc": int(r["miejsce"]),
         "ci95_dolny": "", "ci95_gorny": "", "z": int(r["z"])} for r in czytaj(W / "odpornosc_miejsca.csv") if r["nazwa"] in TKX]
    D["10_zrodla"] = czytaj(W / "zrodla_podtypy.csv")
    D["11_tokenizatorex_profil"] = czytaj(W / "tkx_profil.csv")
    P = [p for p in czytaj(W / "pary.csv") if "PathPiece - BPE" in p["porownanie"] or "SuperBPE v11.1 - BPE" in p["porownanie"]]
    rodziny = (("slayer v10 PathPiece", "slayer-tokenizer-v10-{}k-pathpiece"), ("slayer v11.1 BPE", "slayer-tokenizer-v11.1-{}k-bpe"),
               ("pOnczek v3", "pOnczek-v3-{}k"), ("TOKENIZATOREX 2.2", "tokenizatorex-2.2-{}k-lossless"))
    D["12_algorytm_i_slownik"] = [
        {"czesc": "algorytm", "seria": p["porownanie"].replace("ablacja 250M: SuperBPE v11.1 - BPE v10", "32K: SuperBPE v11.1 - BPE v10"),
         "x": p["grupa"], "wartosc": p["roznica_procent"], "ci95_dolny": 100 * p["ci95_dolny"] / p["B_bajty_na_token"],
         "ci95_gorny": 100 * p["ci95_gorny"] / p["B_bajty_na_token"]} for p in P] + [
        {"czesc": "slownik", "seria": s, "x": r["slownik"], "wartosc": r["bajty_na_token"],
         "ci95_dolny": r["ci95_dolny"], "ci95_gorny": r["ci95_gorny"]}
        for s, wz in rodziny for k in (32, 64, 96, 128, 256) for r in R if r["nazwa"] == wz.format(k)]
    katalog.mkdir(parents=True, exist_ok=True)
    for n, L in D.items():
        pisz(katalog / f"{n}.csv", L)


# ---------- rysowanie ----------
def rysunek(wys, uklad, tytul, podpis, nasze=True, **kw):
    fig, osie = plt.subplots(*uklad, figsize=(10, wys), layout="constrained", squeeze=False, **kw)
    fig.get_layout_engine().set(h_pad=0.08, w_pad=0.08, hspace=0.04, wspace=0.04)
    fig.suptitle("\n".join(textwrap.wrap(tytul, 74)), x=0.012, ha="left", fontsize=14.5, fontweight="bold")
    fig.supxlabel("\n".join(textwrap.wrap(podpis, 135)), x=0.012, ha="left", fontsize=8.5, color="#555555")
    if nasze:
        legenda(osie[0, 0], handles=[Patch(color=NASZ, label="TOKENIZATOREX 2.2 (nasz)"), Patch(color=INNY, label="pozostałe")])
    return fig, osie


def legenda(ax, ncols=2, **kw):
    """Legenda nad osiami, po prawej."""
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=ncols, frameon=False, fontsize=10, borderaxespad=0.2, **kw)


def przecinek(os, m=1):
    os.set_major_formatter(FuncFormatter(lambda v, _: pl(v, m)))


def naglowek(ax, t):
    ax.set_title(t, loc="left", fontsize=11, fontweight="bold")


def nazwa_klasy(k):
    return "Poza klasami" if k == "poza" else "Klasa " + k


def etykiety_y(ax, wiersze, fs=9.5, nazwa=lambda w: w["nazwa"]):
    ax.set_yticks(range(len(wiersze)), [nazwa(w) for w in wiersze], fontsize=fs)
    for lab, w in zip(ax.get_yticklabels(), wiersze):
        if w["nasz"]:
            lab.set(color=NASZ, fontweight="bold")
    ax.set_ylim(len(wiersze) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)


def kolor(w):
    return NASZ if w["nasz"] else INNY


def wasy(G, pole):
    return [[w[pole] - w["ci95_dolny"] for w in G], [w["ci95_gorny"] - w[pole] for w in G]]


def mapa(ax, M, fmt, vmin, vmax, fs=9):
    A = np.array(M, float)
    im = ax.imshow(A, aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax)
    for (i, j), v in np.ndenumerate(A):
        ax.text(j, i, fmt(v), ha="center", va="center", fontsize=fs, color="white" if im.norm(v) > 0.6 else TEKST)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


KIERUNKI = [(dx * d, dy * d) for d in (9, 15, 24, 36, 50, 68) for dx, dy in
            ((1, .4), (-1, .4), (1, -.6), (-1, -.6), (0, 1), (0, -1), (.7, 1), (-.7, 1), (.7, -1), (-.7, -1))]


def podpisz(fig, ax, punkty, podpisy):
    """Podpisy bez nakladania: pierwsze wolne miejsce wokol punktu."""
    fig.canvas.draw()
    s, rend, b = fig.dpi / 72, fig.canvas.get_renderer(), ax.bbox
    zaj = [(x - 4 * s, y - 4 * s, x + 4 * s, y + 4 * s) for x, y in (ax.transData.transform(p) for p in punkty)]
    for (x, y), t, c in podpisy:
        for dx, dy in KIERUNKI:
            a = ax.annotate(t, (x, y), (dx, dy), textcoords="offset points", fontsize=9, color=c,
                            fontweight="bold" if c == NASZ else "normal",
                            ha="left" if dx > 0 else "right" if dx < 0 else "center", va="center",
                            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "shrinkA": 0, "shrinkB": 3})
            a.update_positions(rend)
            e = Text.get_window_extent(a, rend)
            r = (e.x0 - 2, e.y0 - 1, e.x1 + 2, e.y1 + 1)
            if r[0] > b.x0 and r[2] < b.x1 and r[1] > b.y0 and r[3] < b.y1 and not any(
                    r[0] < q[2] and r[2] > q[0] and r[1] < q[3] and r[3] > q[1] for q in zaj):
                zaj.append(r)
                break
            a.remove()


def krotka(n):
    return n.replace("tokenizatorex-2.2-", "").replace("-lossless", "").replace("slayer-tokenizer-", "slayer-")


def r01(D):
    kl = [k for k in KLASY if any(w["klasa"] == k for w in D)]
    n = [sum(w["klasa"] == k for w in D) for k in kl]
    fig, osie = rysunek(0.235 * sum(n) + 4.2, (len(kl), 1), "W 64K i 128K prowadzi indor, a TOKENIZATOREX jest na końcu stawki",
                        "Bajty na token, więcej = lepiej. Wąsy: przedział 95% z losowania sesji. n = 319 sesji.",
                        height_ratios=[x + 1.5 for x in n], sharex=True)
    for ax, k in zip(osie[:, 0], kl):
        G = [w for w in D if w["klasa"] == k]
        ax.barh(range(len(G)), [w["bajty_na_token"] for w in G], 0.72, color=[kolor(w) for w in G], xerr=wasy(G, "bajty_na_token"),
                error_kw={"ecolor": "#555555", "capsize": 2, "lw": 0.9})
        for i, w in enumerate(G):
            ax.text(w["ci95_gorny"] + 0.04, i, pl(w["bajty_na_token"]), va="center", fontsize=9)
        etykiety_y(ax, G)
        naglowek(ax, f"{nazwa_klasy(k)} ({len(G)} tokenizerów)")
        ax.grid(axis="x")
    osie[-1, 0].set(xlabel="bajty na token", xlim=(0, 4.2))
    przecinek(osie[-1, 0].xaxis)
    return fig


def r02(D, skrot=True):
    ile, T = D[0], D[1:]
    if skrot:
        wyb = {w["nazwa"] for w in T[:5] + T[-5:]} | {w["nazwa"] for w in T if w["nasz"]}
        T = [w for w in T if w["nazwa"] in wyb]
    roz = {p: max(w[p] for w in D[1:]) / min(w[p] for w in D[1:]) for p in RODZAJE}
    naj = max(roz, key=roz.get)
    assert naj == "kod"
    tyt = f"Największe różnice są na kodzie: najlepszy tokenizer mieści w tokenie {pl(roz[naj], 1)} raza więcej bajtów niż najsłabszy"
    fig, osie = rysunek(0.3 * len(T) + 2.6, (1, 1), tyt if skrot else "Wszystkie 81 tokenizerów według rodzaju tekstu",
                        "Bajty na token, więcej = lepiej. Wiersze od najlepszego do najsłabszego wyniku na całych śladach. "
                        + ("Pokazane: 5 najlepszych, 5 najsłabszych i wszystkie nasze; pełna mapa: 02b_mapa_ciepla_pelna. " if skrot else "")
                        + "Pomarańczowe nazwy: nasze. W nagłówkach n = liczba segmentów.", nasze=False)
    ax, kol = osie[0, 0], ["calosc"] + RODZAJE
    mapa(ax, [[w[k] for k in kol] for w in T], pl, 1.4, 5.0)
    etykiety_y(ax, T)
    ax.set_ylim(len(T) - 0.5, -0.5)
    ax.set_xticks(range(len(kol)), [f"{OPIS[k]}\nn = {tys(ile[k])}" for k in kol], fontsize=9.5)
    ax.xaxis.tick_top()
    ax.axvline(0.5, color="white", lw=4)
    return fig


def r03(D):
    kl = [k for k in KLASY if any(w["klasa"] == k for w in D)]
    n = [sum(w["klasa"] == k for w in D) for k in kl]
    rho = {w["klasa"]: pl(w["rho"], 3) for w in D}
    fig, osie = rysunek(0.25 * sum(n) + 5, (len(kl), 1),
                        f"Przy liczeniu z bajtów tablica najlepiej zgadza się ze śladami w 32K (rho {rho['32K']}), słabiej w 64K ({rho['64K']}) i 128K ({rho['128K']})",
                        "Miejsce 1 = najlepsze. Tylko tokenizery obecne na tablicy: naszych 16k, 24k, 64k i 128k tam nie ma. "
                        "Wynik dla 32K zależy od wagi sesji (wykres 9). n = 319 sesji.", height_ratios=[x + 2 for x in n])
    for ax, k in zip(osie[:, 0], kl):
        G = [w for w in D if w["klasa"] == k]
        for w in G:
            ax.plot([0, 1], [w["miejsce_tablica"], w["miejsce_slady"]], color=NASZ if w["nasz"] else "#6F8CA5",
                    lw=2.4 if w["nasz"] else 1.2, marker="o", ms=4.5, zorder=3 if w["nasz"] else 2)
        for x, pole in ((0, "miejsce_tablica"), (1, "miejsce_slady")):
            razem = {}
            for w in G:
                razem.setdefault(w[pole], []).append(w)
            for m, L in razem.items():
                ax.text(1.04 if x else -0.04, m, " = ".join(w["nazwa"] for w in L), ha="left" if x else "right", va="center",
                        fontsize=9 if len(L) < 3 else 7.5, color=NASZ if L[0]["nasz"] else TEKST,
                        fontweight="bold" if L[0]["nasz"] else "normal")
        ax.set(xlim=(-1.0, 2.0), ylim=(len(G) + 0.6, 0.4))
        ax.set_xticks([0, 1], ["miejsce na tablicy", "miejsce na śladach"])
        ax.set_yticks([v for v in range(1, len(G) + 1) if len(G) < 12 or v % 2])
        ax.grid(axis="y")
        naglowek(ax, f"{nazwa_klasy(k)}: rho {rho[k]}, {len(G)} tokenizerów")
    return fig


def r04(D):
    fig, osie = rysunek(7.6, (1, 1), "Dobra polska proza nie gwarantuje dobrego JSON: nasze tokenizery są mocniejsze w prozie",
                        "Każdy punkt to jeden z 81 tokenizerów. Bajty na token, więcej = lepiej. Nad kropkowaną linią: lepiej w prozie niż "
                        "w JSON wywołań narzędzi. n = 319 sesji.")
    ax = osie[0, 0]
    ax.plot([1.7, 4.4], [1.7, 4.4], ls=":", color="#777777")
    for w in sorted(D, key=lambda w: w["nasz"]):
        ax.scatter(w["json_wywolan"], w["polska_proza"], s=62, color=kolor(w), edgecolor="white", lw=0.8, zorder=3 + w["nasz"])
    ax.set(xlabel="JSON wywołań narzędzi: bajty na token", ylabel="polska proza: bajty na token", xlim=(1.5, 4.4), ylim=(1.6, 4.8))
    przecinek(ax.xaxis)
    przecinek(ax.yaxis)
    ax.grid()
    wyb = {"CILLM-Splot-Multi-256K", "indor-tokenizer-128k-v2.4c", "indor-tokenizer-64k-v2.4c", "pOnczek-v3-32k", "Qwen3.5-2B",
           "bielik-11b-v3.2", "Slayer1B-1.10-Instruct-08.12", "grega-v5.2-128k", "gemma-4-E2B-it", "LFM3-1.7B"}
    S = [w for w in D if w["nasz"] and w["nazwa"] != "tokenizatorex-2.2-32k-lossless"] + [w for w in D if w["nazwa"] in wyb]
    podpisz(fig, ax, [(w["json_wywolan"], w["polska_proza"]) for w in D],
            [((w["json_wywolan"], w["polska_proza"]), krotka(w["nazwa"]), NASZ if w["nasz"] else TEKST) for w in S])
    return fig


def r05(D):
    fig, osie = rysunek(8.6, (2, 1), "Większy słownik zwykle pomaga, ale w tej samej klasie różnice między tokenizerami są duże",
                        "Każdy punkt to jeden z 81 tokenizerów. Koszt: uczenie modelu 1B według wzoru z tablicy, z głowicą rosnącą ze słownikiem. "
                        "n = 319 sesji.", sharex=True)
    for ax, pole, op in ((osie[0, 0], "bajty_na_token", "bajty na token\n(więcej = lepiej)"),
                         (osie[1, 0], "koszt_usd_z_glowica", "koszt uczenia, USD\n(mniej = lepiej)")):
        ax.set_xscale("log", base=2)
        for w in sorted(D, key=lambda w: w["nasz"]):
            ax.scatter(w["slownik"], w[pole], s=55, color=kolor(w), edgecolor="white", lw=0.8, zorder=3 + w["nasz"])
        ax.set_ylabel(op)
        ax.grid()
        ax.margins(x=0.06, y=0.12)
        ax.set_xticks([2 ** k for k in range(14, 19)], ["16K", "32K", "64K", "128K", "256K"])
        ax.minorticks_off()
        S = [w for w in D if w["nasz"] and w["nazwa"] != "tokenizatorex-2.2-32k-lossless"]
        podpisz(fig, ax, [(w["slownik"], w[pole]) for w in D], [((w["slownik"], w[pole]), krotka(w["nazwa"]), NASZ) for w in S])
    przecinek(osie[0, 0].yaxis)
    osie[1, 0].set_xlabel("rozmiar słownika (skala logarytmiczna)")
    return fig


def r06(D):
    T = [w for w in D if w["calosc"] > 0]
    fig, osie = rysunek(0.33 * len(T) + 2.6, (1, 1),
                        f"{len(D) - len(T)} z {len(D)} tokenizerów odtwarza tekst bez błędu; trzy Bieliki psują połowę segmentów, głównie JSON",
                        f"Odsetek segmentów, których nie da się odtworzyć co do znaku (mniej = lepiej). Pokazane tylko {len(T)} tokenizerów z błędami. "
                        "Pomarańczowe nazwy: nasze. n = 6903 segmenty.", nasze=False)
    ax, kol = osie[0, 0], ["calosc"] + RODZAJE
    mapa(ax, [[w[k] for k in kol] for w in T], lambda v: "0" if v == 0 else pl(v) + "%", 0, 100)
    etykiety_y(ax, T)
    ax.set_ylim(len(T) - 0.5, -0.5)
    ax.set_xticks(range(len(kol)), [OPIS[k] for k in kol])
    ax.xaxis.tick_top()
    ax.axvline(0.5, color="white", lw=4)
    return fig


def r07(D):
    en = next(w for w in D if w["kategoria"] == "EN-BENCH")
    wym = ["podzbiór", "rola", "język"]
    n = [sum(w["wymiar"] == x for w in D) for x in wym]
    fig, osie = rysunek(8.6, (3, 1), f"Angielskie benchmarki to {pl(en['procent_sesje'], 0)}% sesji, ale tylko {pl(en['procent_bajty'], 0)}% bajtów",
                        "319 sesji, 6903 segmenty, 12,6 MB tekstu po usunięciu powtórek. Ranking liczymy z bajtów. "
                        "Pominięte kategorie poniżej 0,05% bajtów.", nasze=False, height_ratios=[x + 1 for x in n], sharex=True)
    for ax, x in zip(osie[:, 0], wym):
        G = sorted([w for w in D if w["wymiar"] == x], key=lambda w: -w["procent_bajty"])
        a = "sesje" if x == "podzbiór" else "segmenty"
        for d, m, c in ((-0.2, a, SERIE[2]), (0.2, "bajty", SERIE[1])):
            ax.barh([i + d for i in range(len(G))], [w["procent_" + m] for w in G], 0.36, color=c)
            for i, w in enumerate(G):
                ile = f"{pl(w['bajty'] / 1e6)} MB" if m == "bajty" else tys(w[m])
                ax.text(w["procent_" + m] + 0.8, i + d, f"{pl(w['procent_' + m], 1)}%  ({ile})", va="center", fontsize=9)
        etykiety_y(ax, [{"nazwa": w["kategoria"], "nasz": 0} for w in G], 10)
        naglowek(ax, {"podzbiór": "Podzbiór", "rola": "Rola segmentu", "język": "Język segmentu"}[x])
        ax.legend(handles=[Patch(color=SERIE[2], label="% sesji" if a == "sesje" else "% segmentów"), Patch(color=SERIE[1], label="% bajtów")],
                  loc="lower right", frameon=False)
        ax.set_xlim(0, 92)
        ax.grid(axis="x")
    osie[-1, 0].set_xlabel("udział, %")
    return fig


def r08(D):
    D = sorted(D, key=lambda w: (-w["strony_128K"], w["nazwa"]))
    s = [int(w["strony_128K"]) for w in D]
    fig, osie = rysunek(0.27 * len(D) + 2.4, (1, 1), f"W oknie 128K mieści się od {min(s)} do {max(s)} stron polskiej prozy, zależnie od tokenizera",
                        "Strona = 1800 znaków. Policzone z bajtów na token na polskiej prozie ze śladów; w kodzie i JSON kolejność jest inna. "
                        "Wybrane tokenizery: nasze, punkty odniesienia oraz 3 najlepsze i 3 najsłabsze w klasie.")
    ax = osie[0, 0]
    ax.barh(range(len(D)), s, 0.72, color=[kolor(w) for w in D])
    for i, v in enumerate(s):
        ax.text(v + 2, i, str(v), va="center", fontsize=9)
    etykiety_y(ax, D, nazwa=lambda w: f"{w['nazwa']} ({w['klasa']})")
    ax.set_xlabel("strony w oknie 131 072 tokenów")
    ax.grid(axis="x")
    return fig


def r09(D):
    war = list(dict.fromkeys(w["wariant"] for w in D))
    naz = {"glowna": "wersja główna", "bez EN-BENCH": "bez EN-BENCH", "rowna waga sesji": "każda sesja waży tyle samo",
           "bez EN-BENCH, rowna waga": "bez EN-BENCH i równa waga"}
    r = {w["wariant"]: pl(w["wartosc"]) for w in D if w["miara"] == "rho" and w["klasa"] == "32K"}
    fig, osie = rysunek(7.6, (2, 1), "Bez benchmarków wynik się utrzymuje, ale przy równej wadze sesji zgodność w 32K spada "
                        f"z {r['glowna']} do {r['rowna waga sesji']}",
                        "Góra: zgodność kolejności z tablicą (rho Spearmana, 1 = ta sama kolejność), linie to przedziały 95% z losowania sesji. "
                        "Dół: miejsce TOKENIZATOREX 2.2 w klasie. Przy równej wadze EN-BENCH to 63% wyniku, bo ma 200 z 319 sesji.",
                        nasze=False, height_ratios=[4, 3])
    for ax, miara, kl in ((osie[0, 0], "rho", KLASY[:4]), (osie[1, 0], "miejsce", KLASY[:3])):
        for j, v in enumerate(war):
            for i, k in enumerate(kl):
                w = next(x for x in D if x["miara"] == miara and x["wariant"] == v and x["klasa"] == k)
                y, x = i + (j - 1.5) * 0.19, w["wartosc"]
                if miara == "rho":
                    ax.plot([w["ci95_dolny"], w["ci95_gorny"]], [y, y], color=SERIE[j], lw=1.6)
                ax.scatter(x, y, color=SERIE[j], marker="osD^"[j], s=46, zorder=3, label=naz[v] if i == 0 else None)
                ax.text(max(x, w["ci95_gorny"]) + 0.015 if miara == "rho" else x + 0.35, y,
                        pl(x) if miara == "rho" else f"{int(x)} z {int(w['z'])}", va="center", fontsize=9)
        ax.set_yticks(range(len(kl)), [nazwa_klasy(k) if miara == "rho" else f"TOKENIZATOREX {k}" for k in kl], fontsize=10.5)
        ax.set_ylim(len(kl) - 0.5, -0.5)
        ax.grid(axis="x")
    osie[0, 0].set(xlim=(0, 1.1), xlabel="rho Spearmana: tablica a ślady")
    osie[1, 0].set(xlim=(0, 25), xlabel="miejsce w klasie (1 = najlepsze)")
    osie[1, 0].set_xticks([1, 5, 10, 15, 20])
    przecinek(osie[0, 0].xaxis)
    legenda(osie[0, 0], 4)
    return fig


def r10(D):
    P = ["PL-DYRYGENT", "PL-OPENCODE", "EN-BENCH"]
    w = {(x["podzbior"], x["rodzaj"]): x for x in D}
    fig, osie = rysunek(5.6, (2, 1), "Kod i ścieżki pochodzą tylko z polskich sesji, a ponad połowa JSON z angielskiego benchmarku",
                        "PL-DYRYGENT i PL-OPENCODE: prawdziwa praca jednego zespołu. EN-BENCH: uruchomienia benchmarku. "
                        "Jedna sesja zwykle zawiera kilka rodzajów tekstu, więc liczby sesji się nie sumują.", nasze=False)
    for ax, pole, t in ((osie[0, 0], "bajty", "Tekst w MB"), (osie[1, 0], "sesje", "Liczba sesji, w których występuje")):
        mb = pole == "bajty"
        M = [[w[p, r][pole] / (1e6 if mb else 1) for r in RODZAJE] for p in P]
        mapa(ax, M, lambda v, mb=mb: "0" if v == 0 else "<0,01" if mb and v < 0.005 else pl(v) if mb else str(int(v)), 0, max(map(max, M)), 10.5)
        ax.set_yticks(range(3), P, fontsize=10.5)
        ax.set_xticks(range(6), [OPIS[r] for r in RODZAJE], fontsize=10.5)
        naglowek(ax, t)
    return fig


def r11(D):
    fig, osie = rysunek(8.2, (3, 1), "TOKENIZATOREX 2.2 jest najbliżej czołówki na prozie, a najdalej na kodzie",
                        "100% = najlepszy tokenizer w klasie dla danego rodzaju tekstu. Wąsy: przedział 95% z losowania sesji. "
                        "Ścieżki mają tylko 33 segmenty, a kod 54, stąd szerokie przedziały.", nasze=False, sharex=True)
    for ax, k in zip(osie[:, 0], KLASY):
        G = sorted([w for w in D if w["klasa"] == k], key=lambda w: RODZAJE.index(w["rodzaj"]))
        ax.barh(range(6), [w["procent_najlepszego"] for w in G], 0.68, color=NASZ, xerr=wasy(G, "procent_najlepszego"),
                error_kw={"ecolor": "#555555", "capsize": 3, "lw": 1})
        for i, w in enumerate(G):
            ax.text(w["ci95_gorny"] + 1.2, i, f"{pl(w['procent_najlepszego'], 0)}%  ({int(w['miejsce'])}. na {int(w['z'])})", va="center", fontsize=9.5)
        etykiety_y(ax, [{"nazwa": f"{OPIS[w['rodzaj']]} (n = {tys(w['segmenty'])})", "nasz": 0} for w in G], 10)
        ax.axvline(100, color="#777777", ls=":")
        naglowek(ax, nazwa_klasy(k))
        ax.grid(axis="x")
        ax.set_xlim(0, 104)
    osie[-1, 0].set_xlabel("% wyniku najlepszego tokenizera w klasie")
    return fig


def r12(D):
    A, B = ([w for w in D if w["czesc"] == c] for c in ("algorytm", "slownik"))
    gr = ["calosc", "polska proza", "kod", "json", "terminal", "md", "sciezki"]
    fig, osie = rysunek(10.2, (2, 1), "PathPiece daje około 1,6% zysku nad BPE; większy słownik daje więcej, ale coraz mniej na krok",
                        "Więcej = lepiej, przedziały 95% z losowania sesji. Para SuperBPE i BPE różni się też wersją, nie tylko algorytmem. "
                        "To kompresja, a nie jakość modelu: w projekcie Marin SuperBPE dawał mniej tokenów i gorsze przewidywanie tekstu.",
                        nasze=False, height_ratios=[5, 4])
    ax, K = osie[0, 0], ["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#E69F00"]
    for j, s in enumerate(dict.fromkeys(w["seria"] for w in A)):
        for i, g in enumerate(gr):
            w = next(x for x in A if x["seria"] == s and x["x"] == g)
            y = i + (j - 2) * 0.15
            ax.plot([w["ci95_dolny"], w["ci95_gorny"]], [y, y], color=K[j], lw=1.5)
            ax.scatter(w["wartosc"], y, color=K[j], marker="osD^v"[j], s=34, zorder=3, label=s.replace(" - ", " wobec ") if i == 0 else None)
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(range(len(gr)), [OPIS[g] for g in gr], fontsize=10.5)
    ax.set_ylim(len(gr) - 0.5, -0.5)
    ax.set_xlabel("różnica bajtów na token, %")
    naglowek(ax, "Algorytm przy tym samym rozmiarze słownika")
    ax.grid(axis="x")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12), ncols=3)
    ax = osie[1, 0]
    for s, c, m in (("slayer v10 PathPiece", K[0], "o"), ("pOnczek v3", K[2], "s"), ("slayer v11.1 BPE", K[3], "D"), ("TOKENIZATOREX 2.2", NASZ, "^")):
        G = sorted([w for w in B if w["seria"] == s], key=lambda w: w["x"])
        ax.errorbar([w["x"] for w in G], [w["wartosc"] for w in G], wasy(G, "wartosc"), color=c, marker=m, capsize=3, lw=2)
        ax.annotate(s, (G[-1]["x"], G[-1]["wartosc"]), (10, 12 if s[0] == "p" else 0), textcoords="offset points", va="center", fontsize=9.5)
    ax.set_xscale("log", base=2)
    ax.set_xlim(2 ** 14.8, 2 ** 19.3)
    ax.set_xticks([2 ** 15, 2 ** 16, 98304, 2 ** 17, 2 ** 18], ["32K", "64K", "96K", "128K", "256K"])
    ax.minorticks_off()
    ax.set(xlabel="rozmiar słownika (skala logarytmiczna)", ylabel="bajty na token")
    naglowek(ax, "Rozmiar słownika w tej samej rodzinie")
    ax.grid()
    ax.set_yticks([2, 2.5, 3, 3.5, 4])
    przecinek(ax.yaxis)
    return fig


RYSUJ = {"01_ranking_klas": r01, "02_mapa_ciepla": r02, "03_tablica_do_sladow": r03, "04_proza_vs_json": r04,
         "05_slownik_i_koszt": r05, "06_roundtrip": r06, "07_zbior_w_liczbach": r07, "08_strony_w_oknie": r08,
         "09_odpornosc": r09, "10_zrodla": r10, "11_tokenizatorex_profil": r11, "12_algorytm_i_slownik": r12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--przygotuj", metavar="WYNIKI_DEDUP_JSON")
    ap.add_argument("--viz", default=str(PAKIET / "viz"))
    ap.add_argument("--tylko", nargs="*")
    a = ap.parse_args()
    viz = Path(a.viz)
    if a.przygotuj:
        przygotuj(a.przygotuj, viz / "dane")
    for n, f in RYSUJ.items():
        if a.tylko and n[:2] not in a.tylko:
            continue
        D = czytaj(viz / "dane" / f"{n}.csv")
        for nazwa, fig in [(n, f(D))] + ([("02b_mapa_ciepla_pelna", r02(D, False))] if n.startswith("02") else []):
            fig.savefig(viz / f"{nazwa}.png", dpi=DPI)
            with Image.open(viz / f"{nazwa}.png") as o:  # paleta 256 kolorow, pliki 3-4 razy mniejsze
                maly = o.convert("RGB").quantize(256, dither=Image.Dither.NONE)
            maly.save(viz / f"{nazwa}.png", optimize=True)
            fig.savefig(viz / f"{nazwa}.svg", metadata={"Date": None})
            plt.close(fig)
            print("wykres", nazwa)


if __name__ == "__main__":
    main()
