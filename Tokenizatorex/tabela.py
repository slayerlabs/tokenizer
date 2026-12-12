"""Tabela wyników (Markdown) z pliku wyniki/pomiar.json.

  python tabela.py [wyniki/pomiar.json]

„PL ogółem” = suma bajtów / suma tokenów po 13 korpusach PL:* (12 domen
polish-dynaword + SIB-200 pol_Latn). Kara NFD = tokeny 50 dok. BZP w NFD /
tokeny tych samych dok. w oryginale − 1.
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ETYKIETY = {
    "tokenizatorex-2.2-32k": "TOKENIZATOREX 2.2-32k",
    "tokenizatorex-2.2-24k": "TOKENIZATOREX 2.2-24k",
    "tokenizatorex-2.2-16k": "TOKENIZATOREX 2.2-16k",
    "slayer-v9.1-64k": "Slayer v9.1-64k",
    "slayer-v9.2-64k": "Slayer v9.2-64k",
    "slayer-v11.1-64k-bpe": "Slayer v11.1-64k BPE",
    "slayer-v10-128k-pathpiece": "Slayer v10-128k PathPiece",
    "ponczek-v4-128k": "pOnczek v4-128k",
    "V0-32k": "(TOKENIZATOREX V0-32k, poprzednia wersja)",
}


def pl(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def tys(x):
    return f"{x:,}".replace(",", " ")


def main(path="wyniki/pomiar.json"):
    r = json.load(open(path, encoding="utf-8"))
    C = r["corpora"]
    pl_corp = [c for c in C if c.startswith("PL:")]
    print("| tokenizer | słownik | BZP | PL ogółem (13) | Dziennik Ustaw | EN | kod Python "
          "| kara NFD | round-trip (50 BZP) | nieużyte tokeny* |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in r["tokenizers"]:
        b = sum(C[c]["bytes"] for c in pl_corp)
        t = sum(C[c][name]["tokens"] for c in pl_corp)
        nfd = r["nfd"][name]["ratio_nfd"] - 1
        rt = r["roundtrip"][name]
        un = r["unused_union"][name]["unused_pct"]
        print(f"| {ETYKIETY.get(name, name)} | {tys(r['tokenizers'][name]['vocab_size'])} "
              f"| {pl(C['BZP'][name]['bytes_per_token'])} | {pl(b / t)} "
              f"| {pl(C['PL:dziennik_ustaw'][name]['bytes_per_token'])} "
              f"| {pl(C['EN:sib200'][name]['bytes_per_token'])} "
              f"| {pl(C['CODE:repo_py'][name]['bytes_per_token'])} "
              f"| {'+' if nfd >= 0.005 else ''}{nfd * 100:.0f}% | {rt['exact']}/{rt['of']} | {pl(un, 1)}% |")


if __name__ == "__main__":
    main(*sys.argv[1:])
