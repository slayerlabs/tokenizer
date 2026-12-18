"""Czy wynik zalezy od doboru zrodel: ranking i rho bez EN-BENCH oraz z rowna waga sesji. Tylko liczby zbiorcze.

  python kod/odpornosc.py --zbior zbior.jsonl --wyniki WYNIKI --tokenizery tokenizery.json --tablica leaderboard.json --wyjscie wyniki

Zapisuje: odpornosc_rho.csv, odpornosc_miejsca.csv, tkx_profil.csv (TOKENIZATOREX jako % najlepszego w klasie
dla kazdego rodzaju tekstu, przedzial z tych samych losowan sesji) i zrodla_podtypy.csv (podzbior x rodzaj tekstu).
Rowna waga: srednia z bajtow na token policzonych osobno w kazdej sesji.
Prog z planu: zmiana rho ponizej 0,05 i zmiana miejsca TOKENIZATOREX najwyzej o 2.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mierz import bezpieczna, odcisk, przedzial, spearman, tabela, wczytaj  # noqa: E402

KLASY = ("32K", "64K", "128K", "256K")
WARIANTY = ("glowna", "bez EN-BENCH", "rowna waga sesji", "bez EN-BENCH, rowna waga")


def main():
    ap = argparse.ArgumentParser()
    for x in ("zbior", "wyniki", "tokenizery", "tablica", "wyjscie"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--losowan", type=int, default=1000)
    a = ap.parse_args()
    sesje = wczytaj(a.zbior)
    teksty, wiersze = tabela(sesje)
    odc, S = odcisk(teksty), len(sesje)
    lb = json.loads(Path(a.tablica).read_text(encoding="utf-8"))
    wpisy = [w for w in json.loads(Path(a.tokenizery).read_text(encoding="utf-8"))["tokenizery"]
             if not w["nazwa"].startswith("TokAB")]
    bajty = np.array([len(t.encode("utf-8", "surrogatepass")) for t in teksty], np.int64)
    w0 = [w for w in wiersze if w[1] == 0]
    ses, txt = np.array([w[0] for w in w0]), np.array([w[2] for w in w0])
    B = np.bincount(ses, bajty[txt], S)
    polskie = np.array([s["podzbior"] != "EN-BENCH" for s in sesje])
    naz, klasa, T, LICZBY = [], {}, [], []
    for w in wpisy:
        p = Path(a.wyniki) / "tokeny" / (bezpieczna(w["nazwa"]) + ".npz")
        if p.exists():
            with np.load(p) as z:
                assert str(z["odcisk"]) == odc, w["nazwa"]
                LICZBY.append(z["liczba"].astype(np.int64)[txt])
                T.append(np.bincount(ses, LICZBY[-1], S))
            naz.append(w["nazwa"])
            klasa[w["nazwa"]] = w["klasa"]
    Tseg = LICZBY
    T = np.array(T)
    R = np.divide(B, T, out=np.zeros_like(T), where=T > 0)
    jest = B > 0
    W = np.random.default_rng(20261215).multinomial(S, np.full(S, 1 / S), size=a.losowan).astype(float)

    def licz(war, wagi):
        m = jest & (polskie if "EN-BENCH" in war else True)
        w = wagi * m
        if "waga" in war:
            return (w @ R.T) / w.sum(-1, keepdims=True)
        return (w @ B)[:, None] / (w @ T.T)

    zest = lb["benchmark_sets"]["baseline"]
    tab = {n: np.mean([lb["cells"][z][n]["value"] for z in zest]) for n in naz
           if all(lb["cells"][z].get(n, {}).get("value") for z in zest)}
    wr, wm = [], []
    for war in WARIANTY:
        pkt, boot = licz(war, np.ones((1, S)))[0], licz(war, W)
        for kl in KLASY:
            idx = [i for i, n in enumerate(naz) if klasa[n] == kl]
            wsp = [i for i in idx if naz[i] in tab]
            t = [tab[naz[i]] for i in wsp]
            ci = przedzial([spearman(t, b[wsp]) for b in boot])
            wr.append({"wariant": war, "klasa": kl, "n": len(wsp), "rho": spearman(t, pkt[wsp]),
                       "ci95_dolny": ci[0], "ci95_gorny": ci[1]})
            kol = sorted(idx, key=lambda i: -pkt[i])
            for m, i in enumerate(kol):
                c = przedzial(boot[:, i])
                wm.append({"wariant": war, "klasa": kl, "nazwa": naz[i], "miejsce": m + 1, "z": len(idx),
                           "bajty_na_token": pkt[i], "ci95_dolny": c[0], "ci95_gorny": c[1]})
    podtyp, podzbior = np.array([w[5] for w in w0]), np.array([w[3] for w in w0])
    prof, zr = [], []
    for g in ("proza", "kod", "json", "terminal", "md", "sciezki"):
        m = podtyp == g
        Bg = np.bincount(ses[m], bajty[txt[m]], S)
        Tg = np.array([np.bincount(ses[m], x[m], S) for x in Tseg])
        pkt, boot = Bg.sum() / Tg.sum(1), (W @ Bg)[:, None] / (W @ Tg.T)
        for kl in KLASY[:3]:
            idx = [i for i, n in enumerate(naz) if klasa[n] == kl]
            best = max(idx, key=lambda i: pkt[i])
            kol = sorted(idx, key=lambda i: -pkt[i])
            for i in idx:
                if naz[i] in ("tokenizatorex-2.2-32k", "tokenizatorex-2.2-64k-lossless", "tokenizatorex-2.2-128k-lossless"):
                    c = przedzial(100 * boot[:, i] / boot[:, best])
                    prof.append({"klasa": kl, "nazwa": naz[i], "rodzaj": g, "segmenty": int(m.sum()),
                                 "bajty_na_token": pkt[i], "najlepszy": naz[best], "najlepszy_bajty_na_token": pkt[best],
                                 "procent_najlepszego": 100 * pkt[i] / pkt[best], "ci95_dolny": c[0], "ci95_gorny": c[1],
                                 "miejsce": kol.index(i) + 1, "z": len(idx)})
        for pz in ("PL-DYRYGENT", "PL-OPENCODE", "EN-BENCH"):
            q = m & (podzbior == pz)
            zr.append({"podzbior": pz, "rodzaj": g, "segmenty": int(q.sum()), "sesje": len(set(ses[q])),
                       "bajty": int(bajty[txt[q]].sum())})
    for nazwa, L in (("odpornosc_rho", wr), ("odpornosc_miejsca", wm), ("tkx_profil", prof), ("zrodla_podtypy", zr)):
        with open(Path(a.wyjscie) / f"{nazwa}.csv", "w", encoding="utf-8", newline="") as f:
            d = csv.DictWriter(f, list(L[0]), lineterminator="\n")
            d.writeheader()
            d.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in w.items()} for w in L)
    g = {w["klasa"]: w["rho"] for w in wr if w["wariant"] == WARIANTY[0]}
    gm = {w["nazwa"]: w["miejsce"] for w in wm if w["wariant"] == WARIANTY[0]}
    for war in WARIANTY:
        x = [w for w in wr if w["wariant"] == war]
        n = [w for w in wm if w["wariant"] == war and w["nazwa"].startswith("tokenizatorex")]
        print(war, "|", "; ".join(f"{w['klasa']} {w['rho']:.3f} ({w['rho'] - g[w['klasa']]:+.3f})" for w in x))
        print("   ", "; ".join(f"{w['nazwa'][18:]} {w['miejsce']}/{w['z']} ({w['miejsce'] - gm[w['nazwa']]:+d})" for w in n),
              "| najlepsze:", ", ".join(w["nazwa"] for w in wm if w["wariant"] == war and w["miejsce"] == 1))
        print("    prog:", "odporny" if all(abs(w["rho"] - g[w["klasa"]]) < 0.05 for w in x)
              and all(abs(w["miejsce"] - gm[w["nazwa"]]) <= 2 for w in n) else "NIEODPORNY")


if __name__ == "__main__":
    main()
