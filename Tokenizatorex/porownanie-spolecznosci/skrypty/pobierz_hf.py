"""Pobiera 8 tokenizerów PiotrSty z HF w rewizjach z leaderboard.json Space konkursu.

  python -I skrypty/pobierz_hf.py

Space: SlayerLab/slayer-of-tokenizers-leaderboard, plik data/leaderboard.json.
Dla każdego repo rewizja brana jest z leaderboard.json (pole revision);
gdyby jej tam brakowało, brany jest aktualny commit HF i zaznaczane w zrodla_hf.json.
Pobierane są wyłącznie tokenizer.json oraz (jeśli istnieją) tokenizer_config.json
i special_tokens_map.json — żadnych wag. Bez tokenów HF. Wyjście: zrodla_hf.json,
pliki trafiają do tokenizery/<id>/ (katalog ignorowany przez git, jak w pobierz.py).
"""
import hashlib
import json
import os
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(v, None)
UA = {"User-Agent": "tokenizer-bench/1.0"}

SPACE = "SlayerLab/slayer-of-tokenizers-leaderboard"
REPO = [
    "PiotrSty/slayer-tokenizer-superbpe-32k",
    "PiotrSty/slayer-tokenizer-superbpe-64k",
    "PiotrSty/slayer-tokenizer-superbpe-128k",
    "PiotrSty/slayer-tokenizer-superbpe-256k",
    "PiotrSty/HIP-tokenizer",
    "PiotrSty/HIP-tokenizer-128k",
    "PiotrSty/HIP-BEAT",
    "PiotrSty/HIP-BEAT-256k",
]
PLIKI = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read(), r.headers.get("X-Repo-Commit")


def main():
    # rewizja Space'a i snapshot leaderboard.json
    info = json.loads(get("https://huggingface.co/api/spaces/" + SPACE)[0])
    space_sha = info["sha"]
    lb_url = "https://huggingface.co/spaces/%s/resolve/%s/data/leaderboard.json" % (SPACE, space_sha)
    lb_bytes, _ = get(lb_url)
    leaderboard = json.loads(lb_bytes)
    lb = {
        "space": SPACE,
        "space_rewizja": space_sha,
        "url": lb_url,
        "url_main": "https://huggingface.co/spaces/%s/resolve/main/data/leaderboard.json" % SPACE,
        "bajty": len(lb_bytes),
        "sha256_pliku": hashlib.sha256(lb_bytes).hexdigest(),
    }
    # wpis w leaderboard.json po repo (revision = zgłoszona rewizja)
    po_repo = {}
    for t in leaderboard.get("tokenizers", []):
        if t.get("repo") in REPO:
            po_repo[t["repo"]] = t

    out = {"leaderboard": lb, "tokenizery": {}}
    for repo in REPO:
        tid = repo.split("/", 1)[1]
        hf = json.loads(get("https://huggingface.co/api/models/" + repo)[0])
        aktualny = hf.get("sha")
        istniejace = {s.get("rfilename") for s in hf.get("siblings", [])}
        wpis = po_repo.get(repo)
        if wpis and wpis.get("revision"):
            rewizja, zrodlo_rew = wpis["revision"], "leaderboard.json"
        else:
            rewizja, zrodlo_rew = aktualny, "aktualny commit HF (brak w leaderboard.json)"
        e = {
            "id": tid,
            "autor": "PiotrSty (Hipek)",
            "pr": 39,
            "rola": "HF PiotrSty (zgloszenie konkursowe)",
            "zrodlo": "hf",
            "repo": repo,
            "rewizja": rewizja,
            "rewizja_zrodlo": zrodlo_rew,
            "aktualny_commit_hf": aktualny,
            "zgodna_z_aktualnym": (rewizja == aktualny),
            "sciezka": "tokenizer.json",
            "leaderboard_id": (wpis or {}).get("id"),
            "leaderboard_vocab_size": (wpis or {}).get("vocab_size"),
            "licencja_karty": (hf.get("cardData") or {}).get("license") or (wpis or {}).get("license"),
            "pliki": {},
            "ok": False,
        }
        d = os.path.join(ROOT, "tokenizery", tid)
        os.makedirs(d, exist_ok=True)
        try:
            for nazwa in PLIKI:
                if nazwa not in istniejace:
                    e["pliki"][nazwa] = {"obecny": False}
                    continue
                url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, rewizja, nazwa)
                p = os.path.join(d, nazwa)
                if not os.path.isfile(p):
                    data, _ = get(url)
                    with open(p, "wb") as f:
                        f.write(data)
                data = open(p, "rb").read()
                e["pliki"][nazwa] = {
                    "obecny": True, "url": url, "bajty": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            tok = e["pliki"]["tokenizer.json"]
            assert tok["obecny"], "brak tokenizer.json w repo"
            e["url"], e["bajty"], e["sha256"] = tok["url"], tok["bajty"], tok["sha256"]
            e["ok"] = True
        except Exception as ex:
            e["blad"] = "%s: %s" % (type(ex).__name__, ex)
        out["tokenizery"][tid] = e
        print(tid, e.get("rewizja", "")[:12], e.get("bajty"), e.get("sha256", "")[:12],
              e.get("blad", ""), flush=True)
    with open(os.path.join(ROOT, "zrodla_hf.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("leaderboard sha256:", lb["sha256_pliku"])
    print("zapisano zrodla_hf.json")


if __name__ == "__main__":
    main()
