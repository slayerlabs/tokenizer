"""Trzecia kontrola: liczby tokenów z wyniki.json kontra opublikowany pomiar z PR #45 (Tokenizatorex/wyniki/pomiar.json,
commit 03abb32a) dla tokenizerów i korpusów wspólnych (BZP + 12 domen dynaword; te same dokumenty wg SHA).

  python -I skrypty/kontrola_pr45.py
"""
import json
import os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = json.load(open(os.path.join(R, "wyniki.json"), encoding="utf-8"))["tokenizery"]
B = json.load(open(os.path.join(R, "teksty", "zrodla", "pr45", "pomiar_pr45.json"), encoding="utf-8"))
PARY = {"tokenizatorex-2.2-32k": "TOKENIZATOREX-2.2-32k", "tokenizatorex-2.2-24k": "TOKENIZATOREX-2.2-24k",
        "tokenizatorex-2.2-16k": "TOKENIZATOREX-2.2-16k", "slayer-v9.1-64k": "Slayer-v9.1-64k",
        "slayer-v9.2-64k": "Slayer-v9.2-64k", "slayer-v11.1-64k-bpe": "Slayer-v11.1-64k-BPE",
        "slayer-v10-128k-pathpiece": "Slayer-v10-128k-PP", "ponczek-v4-128k": "pOnczek-v4-128k"}
ok = n = 0
roz = []
for b, a in PARY.items():
    assert B["tokenizers"][b]["sha256"] == A[a]["sha256"], a
    for cb, e in B["corpora"].items():
        ca = "BZP_800" if cb == "BZP" else "PL_dynaword_" + cb[3:]
        if ca not in A[a]["korpusy"]:
            continue
        n += 1
        x = A[a]["korpusy"][ca]
        if x["tokeny"] == e[b]["tokens"] and x["bajty"] == e["bytes"]:
            ok += 1
        else:
            roz.append([a, ca, x["tokeny"], e[b]["tokens"]])
print("zgodne %d / %d" % (ok, n), roz)
json.dump({"opis": "liczba tokenów i bajtów: wyniki.json vs PR #45 pomiar.json (te same pliki tokenizerów wg SHA-256)",
           "zgodne": ok, "wszystkie": n, "roznice": roz},
          open(os.path.join(R, "kontrola_pr45.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
