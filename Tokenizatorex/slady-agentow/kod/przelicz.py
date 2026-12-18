"""Niezalezne przeliczenie wynikow: drugi, prosty rachunek bez importowania mierz.py.

Koduje kazdy segment osobno (bez partii i bez pamieci powtorek), sumuje tokeny i bajty,
a potem porownuje z plikiem wynikow co do jednego tokena. Nie wypisuje tresci.

  python kod/przelicz.py --zbior zbior/gotowy/zbior.jsonl --wyniki wyniki/wyniki_dedup.json --tokenizery "A" "B"
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zbior", required=True)
    ap.add_argument("--wyniki", required=True)
    ap.add_argument("--opis", default=str(ROOT / "tokenizery.json"))
    ap.add_argument("--tokenizery", nargs="+", required=True)
    a = ap.parse_args(argv)
    wyniki = json.loads(Path(a.wyniki).read_text(encoding="utf-8"))
    opis = {w["nazwa"]: w for w in json.loads(Path(a.opis).read_text(encoding="utf-8"))["tokenizery"]}
    zle = 0
    for nazwa in a.tokenizery:
        w = opis[nazwa]
        plik = next(p["hf_cache"] for p in w["pliki"] if p["sha256"] == w["glowny_plik_sha256"])
        tok = Tokenizer.from_file(str(ROOT / plik.replace("\\", "/")))
        tok.no_truncation()
        for pole in ("tekst", "natywny"):
            tokeny, bajty, powrot, ile = Counter(), Counter(), Counter(), Counter()
            with open(a.zbior, encoding="utf-8") as f:
                for linia in f:
                    if not linia.strip():
                        continue
                    s = json.loads(linia)
                    for seg in s["segmenty"]:
                        x = seg.get(pole)
                        if not x:
                            continue
                        ids = tok.encode(x, add_special_tokens=False).ids
                        ok = tok.decode(ids, skip_special_tokens=False) == x
                        for g in ("calosc", "podzbior:" + s["podzbior"], "rola:" + seg["rola"],
                                  "podtyp:" + seg["podtyp"], "jezyk:" + seg["jezyk"]):
                            tokeny[g] += len(ids)
                            bajty[g] += len(x.encode("utf-8", "surrogatepass"))
                            powrot[g] += ok
                            ile[g] += 1
            for g in tokeny:
                r = wyniki["postacie"][pole]["tokenizery"][nazwa]["grupy"][g]
                if (r["tokeny"] != tokeny[g] or abs(r["bajty_na_token"] - bajty[g] / tokeny[g]) > 1e-9
                        or abs(r["powrot_dokladny"] - powrot[g] / ile[g]) > 1e-9):
                    zle += 1
                    print(f"ROZJAZD {nazwa} {pole} {g}: {r['tokeny']} wobec {tokeny[g]}")
            print(f"{nazwa} {pole}: {len(tokeny)} grup, {tokeny['calosc']} tokenow")
    print("ROZJAZDY:", zle)
    return 1 if zle else 0


if __name__ == "__main__":
    raise SystemExit(main())
