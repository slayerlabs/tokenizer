"""Pomiar tokenizerow na sladach agentow (JSONL: jedna linia = jedna sesja).

Krok 1 (tokenizuj): kazdy unikalny tekst jest kodowany raz na tokenizer; zapis liczby tokenow,
  wyniku decode(encode(x)) == x i uzytych identyfikatorow do wyniki/tokeny/<nazwa>.npz (wznawialne).
Krok 2 (licz): miary, przedzialy ufnosci (bootstrap po sesjach) i zgodnosc z tablica - bez ponownej tokenizacji.
Skrypt nigdy nie wypisuje tresci sladow.

  python kod/mierz.py tokenizuj --zbior zbior/gotowy/zbior.jsonl --wyniki wyniki
  python kod/mierz.py licz --zbior zbior/gotowy/zbior.jsonl --wyniki wyniki
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
POSTACIE = ("tekst", "natywny")
WYMIARY = ("podzbior", "rola", "podtyp", "jezyk")
OKNA = (8192, 32768, 131072)
BAZA_KOSZTU = "Slayer1B-1.10-Instruct-08.12"


# ---------- dane ----------
def wczytaj(sciezka):
    with open(sciezka, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def tabela(sesje):
    """Splaszcza sesje: unikalne teksty + wiersze segmentow (sesja, postac, indeks tekstu, etykiety)."""
    teksty, indeks, wiersze = [], {}, []
    for i, s in enumerate(sesje):
        for seg in s["segmenty"]:
            for p, pole in enumerate(POSTACIE):
                t = seg.get(pole) or ""
                if not t:
                    continue
                if t not in indeks:
                    indeks[t] = len(teksty)
                    teksty.append(t)
                wiersze.append((i, p, indeks[t], s["podzbior"], seg["rola"], seg["podtyp"], seg["jezyk"]))
    return teksty, wiersze


def odcisk(teksty):
    h = hashlib.sha256()
    for t in teksty:
        b = t.encode("utf-8", "surrogatepass")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def bezpieczna(nazwa):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", nazwa)


# ---------- tokenizery ----------
class Tok:
    """Kodowanie bez tokenow specjalnych; dekodowanie bez ich ukrywania."""

    def __init__(self, wpis, baza=ROOT):
        pliki = [Path(baza) / p["hf_cache"].replace("\\", "/") for p in wpis["pliki"]]
        sposob = wpis["sposob_wczytania"]
        glowny = wpis.get("glowny_plik_sha256")
        self.sposob = sposob
        if sposob == "tokenizers":
            from tokenizers import Tokenizer
            k = [f for f, p in zip(pliki, wpis["pliki"]) if p["sha256"] == glowny] or \
                [f for f in pliki if f.name == "tokenizer.json"]
            self.t = Tokenizer.from_file(str(k[0]))
            self.t.no_truncation()
            self.t.no_padding()
        elif sposob == "sentencepiece":
            import sentencepiece as spm
            self.t = spm.SentencePieceProcessor(model_file=str([f for f in pliki if f.suffix == ".model"][0]))
        else:
            from transformers import AutoTokenizer
            self.t = AutoTokenizer.from_pretrained(str(Path(baza) / "hf_cache" / wpis["nazwa"]),
                                                   local_files_only=True, trust_remote_code=False)

    def koduj(self, partia):
        if self.sposob == "tokenizers":
            return [e.ids for e in self.t.encode_batch(partia, add_special_tokens=False)]
        if self.sposob == "sentencepiece":
            return self.t.encode(partia, out_type=int)
        return [self.t.encode(x, add_special_tokens=False) for x in partia]

    def dekoduj(self, partia):
        if self.sposob == "tokenizers":
            return self.t.decode_batch(partia, skip_special_tokens=False)
        if self.sposob == "sentencepiece":
            return [self.t.decode(x) for x in partia]
        return [self.t.decode(x, skip_special_tokens=False, clean_up_tokenization_spaces=False) for x in partia]


def partie(teksty, limit=2_000_000, sztuk=512):
    od, zn = 0, 0
    for i, t in enumerate(teksty):
        if i > od and (zn + len(t) > limit or i - od >= sztuk):
            yield od, i
            od, zn = i, 0
        zn += len(t)
    if od < len(teksty):
        yield od, len(teksty)


def jeden(wpis, zbior, cel, odc):
    start = time.time()
    teksty, _ = tabela(wczytaj(zbior))
    if odcisk(teksty) != odc:
        raise RuntimeError("zbior zmienil sie w trakcie")
    tok = Tok(wpis)
    liczba = np.zeros(len(teksty), np.int32)
    powrot = np.zeros(len(teksty), bool)
    uzyte = set()
    for a, b in partie(teksty):
        ids = tok.koduj(teksty[a:b])
        zpowrotem = tok.dekoduj(ids)
        for k, (x, y) in enumerate(zip(ids, zpowrotem)):
            liczba[a + k] = len(x)
            powrot[a + k] = y == teksty[a + k]
            uzyte.update(x)
    tmp = cel.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, liczba=liczba, powrot=powrot, uzyte=np.array(sorted(uzyte), np.int32), odcisk=odc)
    os.replace(tmp, cel)
    return round(time.time() - start, 1)


def gotowe(p, odc):
    try:
        with np.load(p) as z:
            return str(z["odcisk"]) == odc
    except Exception:
        return False


def tokenizuj(a):
    wpisy = [w for w in json.loads(Path(a.tokenizery).read_text(encoding="utf-8"))["tokenizery"]
             if w.get("sposob_wczytania")]
    if a.tylko:
        wpisy = [w for w in wpisy if w["nazwa"] in a.tylko]
    teksty, wiersze = tabela(wczytaj(a.zbior))
    odc = odcisk(teksty)
    print(f"unikalne teksty {len(teksty)}, segmenty {len(wiersze)}, tokenizery {len(wpisy)}, odcisk {odc[:12]}", flush=True)
    kat = Path(a.wyniki) / "tokeny"
    kat.mkdir(parents=True, exist_ok=True)
    reszta = [w for w in wpisy if not gotowe(kat / (bezpieczna(w["nazwa"]) + ".npz"), odc)]
    print(f"gotowe wczesniej {len(wpisy) - len(reszta)}, do zrobienia {len(reszta)}", flush=True)
    bledy = {}
    os.environ["RAYON_NUM_THREADS"] = str(max(1, (os.cpu_count() or 4) // a.procesy))
    with ProcessPoolExecutor(a.procesy) as ex:
        f = {ex.submit(jeden, w, a.zbior, kat / (bezpieczna(w["nazwa"]) + ".npz"), odc): w["nazwa"] for w in reszta}
        for n, x in enumerate(as_completed(f), 1):
            try:
                print(f"{n}/{len(reszta)} {f[x]} {x.result()} s", flush=True)
            except Exception as e:  # sam typ bledu: komunikat moglby zawierac tresc
                bledy[f[x]] = type(e).__name__
                print(f"{n}/{len(reszta)} {f[x]} BLAD {type(e).__name__}", flush=True)
    (Path(a.wyniki) / "bledy.json").write_text(json.dumps(bledy, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if bledy else 0


# ---------- miary ----------
def rangi(x):
    x = np.asarray(x, float)
    _, odw, ile = np.unique(x, return_inverse=True, return_counts=True)
    kon = np.cumsum(ile)
    return ((kon - ile + 1 + kon) / 2)[odw]


def spearman(x, y):
    if len(x) < 3:
        return None
    a, b = rangi(x), rangi(y)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None


def przedzial(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, [2.5, 97.5])] if len(x) else None


def licz(a):
    dane = json.loads(Path(a.tokenizery).read_text(encoding="utf-8"))["tokenizery"]
    lb = json.loads(Path(a.tablica).read_text(encoding="utf-8"))
    sesje = wczytaj(a.zbior)
    teksty, wiersze = tabela(sesje)
    odc = odcisk(teksty)
    S = len(sesje)
    bajty_t = np.array([len(t.encode("utf-8", "surrogatepass")) for t in teksty], np.int64)
    znaki_t = np.array([len(t) for t in teksty], np.int64)
    ses = np.array([w[0] for w in wiersze])
    post = np.array([w[1] for w in wiersze])
    txt = np.array([w[2] for w in wiersze])
    grupy = {"calosc": np.ones(len(wiersze), bool)}
    for k, wym in enumerate(WYMIARY):
        kol = np.array([w[3 + k] for w in wiersze])
        for v in sorted(set(kol)):
            grupy[f"{wym}:{v}"] = kol == v
    grupy["kombinacja:polska proza"] = np.array([w[5] == "proza" and w[6] == "pl" for w in wiersze])
    grupy["kombinacja:json wywolan"] = np.array([w[4] == "tool_call" for w in wiersze])
    toki = []
    for w in dane:
        p = Path(a.wyniki) / "tokeny" / (bezpieczna(w["nazwa"]) + ".npz")
        if gotowe(p, odc):
            with np.load(p) as z:
                toki.append((w, z["liczba"].astype(np.int64), z["powrot"], len(z["uzyte"])))
    if not toki:
        raise SystemExit("brak zmierzonych tokenizerow")
    rng = np.random.default_rng(20261215)
    # wagi = ile razy sesja wylosowana; wspolne dla wszystkich tokenizerow, wiec roznice sa parowane
    W = rng.multinomial(S, np.full(S, 1 / S), size=a.losowan).astype(np.float64)
    tc = lb["training_cost"]
    baza = [w["nazwa"] for w, *_ in toki].index(BAZA_KOSZTU) if BAZA_KOSZTU in [w["nazwa"] for w, *_ in toki] else None
    zest = lb["benchmark_sets"]["baseline"]
    wynik = {"odcisk": odc, "sesje": S, "segmenty": int((post == 0).sum()), "losowania": a.losowan,
             "brakujace": [w["nazwa"] for w in dane if w["nazwa"] not in {x[0]["nazwa"] for x in toki}], "postacie": {}}
    for p, pole in enumerate(POSTACIE):
        wp = {"grupy": {}, "tokenizery": {}, "pary": {}, "zgodnosc": {}}
        mp = post == p
        bpt_boot = None
        for g, mg in grupy.items():
            m = mp & mg
            if not m.any():
                continue
            si, ti = ses[m], txt[m]
            B = np.bincount(si, bajty_t[ti], S)
            Z = np.bincount(si, znaki_t[ti], S)
            wp["grupy"][g] = {"sesje": int((B > 0).sum()), "segmenty": int(m.sum()), "bajty": int(B.sum())}
            bB = W @ B
            kol = []
            for w, licz_t, pow_t, uz in toki:
                T = np.bincount(si, licz_t[ti], S)
                with np.errstate(divide="ignore", invalid="ignore"):
                    boot = bB / (W @ T)
                kol.append(boot)
                r = wp["tokenizery"].setdefault(w["nazwa"], {"klasa": w["klasa"], "nasz": bool(w.get("czy_nasz")),
                                                              "slownik": w["rozmiar_slownika"], "grupy": {}})
                r["grupy"][g] = {"bajty_na_token": float(B.sum() / T.sum()), "ci95": przedzial(boot),
                                 "znaki_na_token": float(Z.sum() / T.sum()), "tokeny": int(T.sum()),
                                 "powrot_dokladny": float(pow_t[ti].mean())}
                if g == "calosc":
                    r["sesja_mediana"], r["sesja_p90"] = (float(v) for v in np.percentile(T, [50, 90]))
                    r["mieszcza_sie"] = {str(o): int((T <= o).sum()) for o in OKNA}
                    r["nieuzywane_tokeny"] = float(1 - uz / max(uz, w["rozmiar_slownika"]))
            if g == "calosc":
                bpt_boot = np.array(kol)
        naz = [w["nazwa"] for w, *_ in toki]
        if baza is not None:
            tb = wp["tokenizery"][naz[baza]]["grupy"]["calosc"]["tokeny"]
            for n in naz:
                r = wp["tokenizery"][n]
                wzgl = r["grupy"]["calosc"]["tokeny"] / tb
                r["koszt_usd"] = tc["base_usd"] * wzgl
                r["koszt_usd_z_glowica"] = r["koszt_usd"] * \
                    (tc["model_body_parameters"] + r["slownik"] * tc["model_width"]) / tc["reference_parameters"]
        for kl in ["32K", "64K", "128K", "256K"] + sorted({w["klasa"] for w, *_ in toki} - {"32K", "64K", "128K", "256K"}):
            idx = [i for i, (w, *_) in enumerate(toki) if w["klasa"] == kl]
            pt = [wp["tokenizery"][naz[i]]["grupy"]["calosc"]["bajty_na_token"] for i in idx]
            idx = [i for _, i in sorted(zip(pt, idx), reverse=True)]
            pary = []
            for x, i in enumerate(idx):
                for j in idx[x + 1:]:
                    ci = przedzial(bpt_boot[i] - bpt_boot[j])
                    if ci and (ci[0] > 0 or ci[1] < 0):
                        pary.append({"lepszy": naz[i], "gorszy": naz[j], "roznica": float(
                            wp["tokenizery"][naz[i]]["grupy"]["calosc"]["bajty_na_token"]
                            - wp["tokenizery"][naz[j]]["grupy"]["calosc"]["bajty_na_token"]), "ci95": ci})
            wp["pary"][kl] = {"istotne": pary, "wszystkich": len(idx) * (len(idx) - 1) // 2}
            wsp = [i for i in idx if all(naz[i] in lb["cells"][z] and lb["cells"][z][naz[i]].get("value")
                                         for z in zest)]
            if len(wsp) < 3:
                continue
            tab = np.array([np.mean([lb["cells"][z][naz[i]]["value"] for z in zest]) for i in wsp])
            sl = np.array([wp["tokenizery"][naz[i]]["grupy"]["calosc"]["bajty_na_token"] for i in wsp])
            rho = [spearman(tab, bpt_boot[wsp, k]) for k in range(a.losowan)]
            mt, ms = rangi(-tab), rangi(-sl)
            wp["zgodnosc"][kl] = {
                "n": len(wsp), "spearman": spearman(tab, sl), "ci95": przedzial([r for r in rho if r is not None]),
                "tokenizery": [{"nazwa": naz[i], "tablica": float(tab[k]), "slady": float(sl[k]),
                                "miejsce_tablica": float(mt[k]), "miejsce_slady": float(ms[k]),
                                "awans": float(mt[k] - ms[k])} for k, i in enumerate(wsp)]}
        wynik["postacie"][pole] = wp
    cel = Path(a.wyniki) / f"wyniki_{a.etykieta}.json"
    cel.write_text(json.dumps(wynik, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"zapisano {cel.name}: {len(toki)} tokenizerow, {S} sesji, brakuje {len(wynik['brakujace'])}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["tokenizuj", "licz"])
    ap.add_argument("--zbior", required=True)
    ap.add_argument("--wyniki", default="wyniki")
    ap.add_argument("--tokenizery", default=str(ROOT / "tokenizery.json"))
    ap.add_argument("--tablica", default=str(ROOT / "data" / "leaderboard.json"))
    ap.add_argument("--procesy", type=int, default=2)
    ap.add_argument("--tylko", nargs="*")
    ap.add_argument("--losowan", type=int, default=1000)
    ap.add_argument("--etykieta", default="dedup", help="nazwa wersji zbioru w pliku wynikow")
    a = ap.parse_args(argv)
    return {"tokenizuj": tokenizuj, "licz": licz}[a.krok](a)


if __name__ == "__main__":
    sys.exit(main())
