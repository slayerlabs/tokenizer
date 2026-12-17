"""Tabele z wyniki.json + wyniki_hf.json (Markdown). Użycie: python -I skrypty/tabele.py > tabele.md

Grupy po rozmiarze słownika: <=32k (do 33 000), 64k (33 001 - 70 000), 96k i więcej.
"PL dynaword (9)" = suma bajtów / suma tokenów po 9 domenach zestawu głównego.
"zestaw główny" (round-trip, utracone bajty, tokeny-bajty) = 9 domen dynaword + PL/EN SIB-200 + kod Python + kod C.

Od TOK-HF-R tabele obejmują też 8 zgłoszeń konkursowych HF PiotrSty z wyniki_hf.json
(rewizje z leaderboard.json); wiersze starego katalogu PiotrS/Hipek (PR #39, NFKC)
są oznaczone jako stara wersja z zajęć. Liczby wyłącznie z plików wyników.
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = json.load(open(os.path.join(R, "wyniki.json"), encoding="utf-8"))
T = W["tokenizery"]
_HF_PATH = os.path.join(R, "wyniki_hf.json")
WHF = json.load(open(_HF_PATH, encoding="utf-8")) if os.path.exists(_HF_PATH) else {"tokenizery": {}}
HF_T = WHF.get("tokenizery", {})
HF_IDS = list(HF_T.keys())
T_ALL = dict(T)
T_ALL.update(HF_T)
KORP = W["meta"]["korpusy"]
DYN9 = [k for k, v in KORP.items() if k.startswith("PL_dynaword_") and v["zestaw"] == "glowny"]
GLOWNY = DYN9 + ["PL_sib200", "EN_sib200", "KOD_python", "KOD_c"]


def f(x, n=2):
    return ("%.*f" % (n, x)).replace(".", ",")


def agg(t, keys, a="bajty", b="tokeny"):
    return sum(t["korpusy"][k][a] for k in keys) / sum(t["korpusy"][k][b] for k in keys)


def row(tid):
    t = T_ALL[tid]
    k = t["korpusy"]
    docs = sum(k[c]["dokumenty"] for c in GLOWNY)
    rt = sum(k[c]["roundtrip_dokladny"] for c in GLOWNY)
    rtn = sum(k[c]["roundtrip_po_nfc"] for c in GLOWNY)
    lost = 1 - sum(k[c]["bajty_po_decode"] for c in GLOWNY) / sum(k[c]["bajty"] for c in GLOWNY)
    byt = sum(k[c]["tokeny_bajty"] + k[c]["tokeny_unk"] for c in GLOWNY) / sum(k[c]["tokeny"] for c in GLOWNY)
    return {
        "id": tid, "V": t["slownik"]["rozmiar"], "model": t["slownik"]["model"], "norm": t["slownik"]["normalizacja"],
        "spec": t["slownik"]["tokeny_specjalne"],
        "pl9": agg(t, DYN9), "plsib": k["PL_sib200"]["bajty_na_token"], "en": k["EN_sib200"]["bajty_na_token"],
        "py": k["KOD_python"]["bajty_na_token"], "c": k["KOD_c"]["bajty_na_token"],
        "bzp": k["BZP_800"]["bajty_na_token"] if "BZP_800" in k else None,
        "bzp_rt": (k["BZP_800"]["roundtrip_dokladny"], k["BZP_800"]["dokumenty"]) if "BZP_800" in k else None,
        "rt": rt / docs, "rtn": rtn / docs, "lost": lost, "byt": byt,
        "cyf": t["cyfry"]["losowe_3000"]["cyfr_na_token"], "nfd": t["nfd"]["stosunek_nfd"] - 1,
        "parytet": k["PL_sib200"]["tokeny"] / k["EN_sib200"]["tokeny"],
        "rola": t["rola"], "autor": t["autor"], "pr": t["pr"],
        "zrodlo": t.get("zrodlo"), "sciezka": t.get("sciezka"),
        "hf": tid in HF_T,
        "stary_hipek": (t.get("sciezka") or "").startswith("PiotrS/Hipek/"),
    }


ROWS = {tid: row(tid) for tid in T_ALL}


def grupa(v):
    return "<=32k" if v <= 33000 else ("64k" if v <= 70000 else "96k+")


def skad(r):
    if r.get("hf"):
        return "PR #%d — zgłoszenie konkursowe (HF, rewizja z leaderboard.json)" % r["pr"]
    if r.get("stary_hipek"):
        return "PR #%d — stara wersja z zajęć (NFKC)" % r["pr"]
    if r["pr"]:
        return "PR #%d" % r["pr"]
    return {"oficjalny": "HF SlayerLab", "nasz": "nasz (HF)", "folder w main": "main"}.get(r["rola"], r["rola"])


def nazwa(r):
    return r["id"].replace("__", "/")


def liczba(v):
    return "{:,}".format(v).replace(",", " ")


def tabela(rows, best=True):
    """Kompresja: bajty na token (więcej = mniej tokenów). Pogrubione = najlepszy w grupie."""
    cols = [("pl9", 2), ("plsib", 2), ("en", 2), ("py", 2), ("c", 2), ("bzp", 2)]
    mx = {c: max(r[c] for r in rows if r[c] is not None) for c, _ in cols}
    out = ["| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: (-r["pl9"])):
        cells = []
        for c, n in cols:
            s = "–" if r[c] is None else f(r[c], n)
            if best and r[c] is not None and abs(r[c] - mx[c]) < 1e-9:
                s = "**" + s + "**"
            cells.append(s)
        gw = "*" if r["lost"] > 0.005 else ""
        out.append("| %s%s | %s | %s | %s |" % (nazwa(r), gw, skad(r), liczba(r["V"]), " | ".join(cells)))
    return "\n".join(out)


def tabela_tech(rows):
    """Cechy techniczne: round-trip, bajty po decode, tokeny-bajty, cyfry, NFD, parytet PL/EN."""
    out = ["| tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | "
           "bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: (-r["pl9"])):
        norm = r["norm"]
        if norm.count("+") > 2:
            norm = "NFC + zamiana spacji Unicode"
        out.append("| %s | %s | %s | %d | %s%% | %s%% | %s%% | %s%% | %s | %s%% | %s |" % (
            nazwa(r), {"Unigram": "Unigram/PathPiece"}.get(r["model"], r["model"]), norm, r["spec"],
            f(100 * r["rt"], 1), f(100 * r["rtn"], 1), f(100 * r["lost"], 2), f(100 * r["byt"], 2), f(r["cyf"], 2),
            ("+" if r["nfd"] >= 0 else "") + f(100 * r["nfd"], 1), f(r["parytet"], 3)))
    return "\n".join(out)


def tabela_cyfr(ids):
    out = ["| tokenizer | 2024 | 1234567 | 1234567890 | 1 234 567,89 zł | 2024-01-19 | rok 1900–2099 (tokeny) | "
           "losowe liczby: 4 / 7 / 10 / 12 cyfr (śr. tokenów) |",
           "|---|---|---|---|---|---|---|---|"]
    for tid in ids:
        t = T_ALL[tid]
        p = t["cyfry"]["proby"]
        y = t["cyfry"]["lata_1900_2099"]

        def s(k, n=None):
            pp = p[k][:n] if n else p[k]
            return "`" + "¦".join((x or "␣").replace(" ", "␣") for x in pp) + "`"
        L = t["cyfry"]["losowe_3000"]["srednio_tokenow_wg_dlugosci"]
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            tid.replace("__", "/"), s("liczba_4"), s("liczba_7"), s("liczba_10"), s("kwota"), s("data_iso"),
            ("%d" % y["min"]) if y["min"] == y["max"] else "%d–%d" % (y["min"], y["max"]),
            " / ".join(f(L[k], 2) for k in ("4", "7", "10", "12"))))
    return "\n".join(out)


GRUPY = (("<=32k", "Słownik do 32k"), ("64k", "Słownik 64k"), ("96k+", "Słownik 96k i więcej"))


def wiersze(g, main=None):
    """main=None: wszystkie; False: bez folderów z main; True: tylko foldery z main."""
    rows = [r for r in ROWS.values() if grupa(r["V"]) == g and r["id"] != "pOnczek-v3-128k-HF"]
    if main is not None:
        rows = [r for r in rows if (r["rola"] == "folder w main") == main]
    return rows


def niezmierzone():
    out = []
    for tid, e in W["niezmierzone"].items():
        out.append("| `%s` | %s | %s |" % (e["sciezka"], e["autor"], e["powod"].replace("|", "/")))
    return "\n".join(["| plik (main) | autor | powód |", "|---|---|---|"] + out)


def main():
    for g, title in GRUPY:
        print("### %s\n" % title)
        print(tabela(wiersze(g)))
        print()
        print(tabela_tech(wiersze(g)))
        print()
    print("### Cyfry\n")
    print(tabela_cyfr([t for t in T_ALL if t != "pOnczek-v3-128k-HF"]))
    print("\n### Niezmierzone\n")
    print(niezmierzone())


if __name__ == "__main__":
    main()
