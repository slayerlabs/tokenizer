"""Porownania par i rodzin do sekcji "Co dziala, a co nie". Wypisuje tylko liczby zbiorcze, nigdy tresc sladow.

  python kod/co_dziala.py --zbior zbior.jsonl --wyniki wyniki --tokenizery tokenizery.json --cel co_dziala.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mierz import bezpieczna, odcisk, przedzial, tabela, wczytaj  # noqa: E402

PARY = [  # (A, B, co porownujemy)
    ("slayer-tokenizer-v10-32k-pathpiece", "TokAB250M-C-bpe-v10-32k", "v10 32K: PathPiece - BPE"),
    ("slayer-tokenizer-v11.1-64k-pathpiece", "slayer-tokenizer-v11.1-64k-bpe", "v11.1 64K: PathPiece - BPE"),
    ("slayer-tokenizer-v11.1-96k-pathpiece", "slayer-tokenizer-v11.1-96k-bpe", "v11.1 96K: PathPiece - BPE"),
    ("slayer-tokenizer-v11.1-128k-pathpiece", "slayer-tokenizer-v11.1-128k-bpe", "v11.1 128K: PathPiece - BPE"),
    ("TokAB250M-B-superbpe-v11.1-32k", "TokAB250M-C-bpe-v10-32k", "ablacja 250M: SuperBPE v11.1 - BPE v10"),
    ("TokAB250M-B-superbpe-v11.1-32k", "Slayer1B-1.10-Instruct-08.12", "ablacja 250M: SuperBPE v11.1 - Slayer1B"),
    ("TokAB250M-C-bpe-v10-32k", "Slayer1B-1.10-Instruct-08.12", "ablacja 250M: BPE v10 - Slayer1B"),
]
RODZINY = {
    "slayer v10 PathPiece": ["slayer-tokenizer-v10-32k-pathpiece", "slayer-tokenizer-v10-128k-pathpiece",
                             "slayer-tokenizer-v10-256k-pathpiece"],
    "slayer v11.1 BPE": [f"slayer-tokenizer-v11.1-{r}k-bpe" for r in (64, 96, 128)],
    "slayer SuperBPE": [f"slayer-tokenizer-superbpe-{r}k" for r in (32, 64, 128, 256)],
    "pOnczek v3": [f"pOnczek-v3-{r}k" for r in (32, 64, 128)],
    "TOKENIZATOREX 2.2": ["tokenizatorex-2.2-32k-lossless", "tokenizatorex-2.2-64k-lossless",
                          "tokenizatorex-2.2-128k-lossless"],
}
GRUPY = ["calosc", "polska proza", "kod", "json", "sciezki", "terminal", "md"]


def main():
    ap = argparse.ArgumentParser()
    for x in ("zbior", "wyniki", "tokenizery", "cel"):
        ap.add_argument("--" + x, required=True)
    a = ap.parse_args()
    sesje = wczytaj(a.zbior)
    teksty, wiersze = tabela(sesje)
    odc, S = odcisk(teksty), len(sesje)
    wpisy = {w["nazwa"]: w for w in json.loads(Path(a.tokenizery).read_text(encoding="utf-8"))["tokenizery"]}
    bajty = np.array([len(t.encode("utf-8", "surrogatepass")) for t in teksty], np.int64)
    w0 = [w for w in wiersze if w[1] == 0]
    ses, txt = np.array([w[0] for w in w0]), np.array([w[2] for w in w0])
    maski = {g: np.array([w[5] == g for w in w0]) for g in GRUPY[2:]}
    maski["calosc"] = np.ones(len(w0), bool)
    maski["polska proza"] = np.array([w[5] == "proza" and w[6] == "pl" for w in w0])
    W = np.random.default_rng(20261215).multinomial(S, np.full(S, 1 / S), size=1000).astype(float)
    pam, powrot = {}, {}
    for n in wpisy:
        p = Path(a.wyniki) / "tokeny" / (bezpieczna(n) + ".npz")
        if p.exists():
            with np.load(p) as z:
                assert str(z["odcisk"]) == odc, n
                pam[n], powrot[n] = z["liczba"].astype(np.int64), z["powrot"].astype(bool)

    def miara(n, g):
        m = maski[g]
        B, T = np.bincount(ses[m], bajty[txt[m]], S), np.bincount(ses[m], pam[n][txt[m]], S)
        with np.errstate(all="ignore"):
            return B.sum() / T.sum(), (W @ B) / (W @ T)

    def roznica(x, y, g):
        (px, bx), (py, by) = miara(x, g), miara(y, g)
        ci = przedzial(bx - by)
        return {"a": px, "b": py, "roznica": px - py, "procent": 100 * (px / py - 1), "ci95": ci,
                "w_granicach_rozrzutu": bool(ci[0] <= 0 <= ci[1])}

    wyn = {"pary": [{"opis": o, "A": x, "B": y, "grupy": {g: roznica(x, y, g) for g in GRUPY}} for x, y, o in PARY],
           "rodziny": {r: {n: {"slownik": wpisy[n]["rozmiar_slownika"], **{g: miara(n, g)[0] for g in GRUPY}}
                           for n in L} for r, L in RODZINY.items()},
           "kroki": {r: [{"od": x, "do": y, "grupy": {g: roznica(y, x, g) for g in ("calosc", "polska proza")}}
                         for x, y in zip(L, L[1:])] for r, L in RODZINY.items()}}
    roz = {}
    for kl in ("32K", "64K", "128K", "256K"):
        naz = [n for n in pam if wpisy[n]["klasa"] == kl and not n.startswith("TokAB")]
        roz[kl] = {g: (lambda v: {"n": len(v), "min": v.min(), "mediana": float(np.median(v)), "max": v.max(),
                                  "max_do_min": v.max() / v.min(), "wsp_zmiennosci": v.std() / v.mean()})(
            np.array([miara(n, g)[0] for n in naz])) for g in GRUPY}
    wyn["rozrzut"] = roz
    znaki = {"NBSP": " ", "tabulator": "\t", "spacja zerowa": "​", "CR": "\r", "dwie spacje": "  ",
             "wielokropek": "…", "BOM": "﻿"}
    u = np.unique(txt)
    wyn["powrot"] = {}
    for n, p in powrot.items():
        zle = [teksty[i] for i in u if not p[i]]
        if zle:
            wyn["powrot"][n] = {"tekstow_z_bledem": len(zle), "tekstow": len(u),
                                **{k: {"wsrod_bledow": sum(c in t for t in zle),
                                       "wsrod_dobrych": sum(c in teksty[i] for i in u if p[i])} for k, c in znaki.items()}}
    Path(a.cel).write_text(json.dumps(wyn, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


main()
