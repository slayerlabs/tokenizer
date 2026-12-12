"""Pobiera pliki tokenizerów z listy kandydaci.py (publicznie, bez tokenów) i zapisuje zrodla.json z SHA-256.

  python -I skrypty/pobierz.py
Każdy plik trafia do własnego katalogu tokenizery/<id>/tokenizer.json. Nic poza plikiem JSON nie jest pobierane
ani uruchamiane.
"""
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kandydaci import K  # noqa: E402

ROOT = os.path.dirname(HERE)
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(v, None)
UA = {"User-Agent": "tokenizer-bench/1.0"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read()


def main():
    out = {}
    hf_rev = {}
    for k in K:
        d = os.path.join(ROOT, "tokenizery", k["id"])
        p = os.path.join(d, "tokenizer.json")
        e = dict(k)
        try:
            if k["zrodlo"] == "gh":
                url = "https://raw.githubusercontent.com/slayerlabs/tokenizer/%s/%s" % (
                    k["ref"], urllib.parse.quote(k["sciezka"]))
            else:
                if k["repo"] not in hf_rev:
                    info = json.loads(get("https://huggingface.co/api/models/" + k["repo"]))
                    hf_rev[k["repo"]] = (info["sha"], (info.get("cardData") or {}).get("license"))
                e["rewizja"], e["licencja_karty"] = hf_rev[k["repo"]]
                url = "https://huggingface.co/%s/resolve/%s/tokenizer.json" % (k["repo"], e["rewizja"])
            e["url"] = url
            if not os.path.isfile(p):
                data = get(url)
                os.makedirs(d, exist_ok=True)
                with open(p, "wb") as f:
                    f.write(data)
            data = open(p, "rb").read()
            e["bajty"] = len(data)
            e["sha256"] = hashlib.sha256(data).hexdigest()
            e["ok"] = True
        except Exception as ex:  # brak pliku, 401/403/404
            e["ok"] = False
            e["blad"] = "%s: %s" % (type(ex).__name__, ex)
        out[k["id"]] = e
        print(k["id"], e.get("bajty"), e.get("sha256", "")[:12], e.get("blad", ""), flush=True)
    with open(os.path.join(ROOT, "zrodla.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
