"""Buduje teksty testowe (teksty/*.jsonl, pole "text") i manifest teksty.json: źródło, licencja, liczba dokumentów,
bajty, SHA-256 całego korpusu. Tekstów nie ma w repo; manifest pozwala sprawdzić, że ma się te same bajty.

  python -I skrypty/zbuduj_teksty.py

Wejście:
  teksty/zrodla/sib200/*.tsv   - Davlan/sib200 (rewizja 38977a66), pol_Latn i eng_Latn, train+dev+test
  teksty/zrodla/pr45/*.tsv     - listy ID/SHA z PR #45 (kontrola, że próbka dynaword to te same dokumenty)
  DYNAWORD_DIR                 - próbka SlayerLab/polish-dynaword (rewizja 49a1df6e) zbudowana jak w PR #45
  BZP                          - lokalny plik z ogłoszeniami BZP (tylko do liczenia; treści nie publikujemy)
  CPython v3.12.10             - pobierane z GitHub (python/cpython, tag v3.12.10)
"""
import csv
import hashlib
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "teksty")
Z = os.path.join(T, "zrodla")
DYNAWORD_DIR = os.environ.get("DYNAWORD_DIR", "data/polish-dynaword")
BZP = os.environ.get("BZP_JSONL", "data/bzp/proba.jsonl")
CPY = "https://raw.githubusercontent.com/python/cpython/v3.12.10/"
CPY_PY = ["Lib/json/decoder.py", "Lib/json/encoder.py", "Lib/heapq.py", "Lib/bisect.py", "Lib/textwrap.py",
          "Lib/fnmatch.py", "Lib/glob.py", "Lib/shlex.py", "Lib/string.py", "Lib/csv.py", "Lib/queue.py",
          "Lib/statistics.py"]
CPY_C = ["Objects/tupleobject.c", "Objects/boolobject.c", "Modules/_bisectmodule.c", "Modules/_heapqmodule.c"]

# domeny polish-dynaword o jasnym statusie (karta zbioru, rewizja 49a1df6e) -> zestaw główny
DYNA_GLOWNE = {
    "dziennik_ustaw": "materiały urzędowe (karta: public-domain, official documents)",
    "eurlex": "LicenseRef-EU-Reuse-Policy (decyzja KE 2011/833/UE o ponownym wykorzystaniu)",
    "global_voices": "CC-BY-3.0",
    "govpl": "CC-BY-SA-4.0",
    "parliamentary": "materiały urzędowe (karta: public-domain, official documents)",
    "plwiki_talk": "CC BY-SA 3.0/4.0 (per rekord)",
    "sejm_committee_transcripts": "materiały urzędowe (karta: public-domain, official documents)",
    "wikinews": "CC BY 2.5/4.0 (per rekord)",
    "wikipedia": "CC BY-SA 3.0/4.0 (per rekord)",
}
# domeny, w których licencja zależy od rekordu albo jej nie ma -> liczone osobno, poza zestawem głównym
DYNA_DODATKOWE = {
    "biblioteka_nauki": "licencja per rekord (pole license zbioru); w próbce nie zapisana - do potwierdzenia",
    "wolne_lektury": "per rekord: domena publiczna / LAL 1.3 / CC BY-SA; w próbce nie zapisana - do potwierdzenia",
    "ted_pl": "ogłoszenia TED: status ogłoszenia urzędowego, karta: 'no licence granted'",
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(name, texts, meta, man):
    p = os.path.join(T, name + ".jsonl")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    blob = b"\x00".join(t.encode("utf-8") for t in texts)
    man[name] = dict(meta, dokumenty=len(texts), bajty=sum(len(t.encode("utf-8")) for t in texts),
                     sha256_korpusu=sha(blob))
    print(name, man[name]["dokumenty"], man[name]["bajty"], man[name]["sha256_korpusu"][:12])


def jsonl(path):
    return [json.loads(l)["text"] for l in open(path, encoding="utf-8") if l.strip()]


def main():
    man = {}
    # --- polish-dynaword: kontrola SHA każdego dokumentu z listą z PR #45
    want = {}
    with open(os.path.join(Z, "pr45", "dynaword_probki.tsv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            want.setdefault(r["zrodlo"], []).append(r)
    for grupa, domeny in (("glowny", DYNA_GLOWNE), ("dodatkowy", DYNA_DODATKOWE)):
        for dom, lic in domeny.items():
            texts = jsonl(os.path.join(DYNAWORD_DIR, dom + ".jsonl"))
            rows = sorted(want[dom], key=lambda r: int(r["lp"]))
            assert len(rows) == len(texts), dom
            for r, t in zip(rows, texts):
                assert sha(t.encode("utf-8")) == r["sha256_tekstu"], (dom, r["id"])
            write("PL_dynaword_" + dom, texts, {
                "jezyk": "pl", "zestaw": grupa, "licencja": lic,
                "zrodlo": "SlayerLab/polish-dynaword @49a1df6ead40ccad3972310be63f0eb4c37a57a3, domena %s; "
                          "ID dokumentów i SHA: PR #45 Tokenizatorex/probki/dynaword_probki.tsv (zgodne 1:1); "
                          "z dokumentu najwyżej pierwsze 20 000 znaków" % dom}, man)
    # --- SIB-200 (FLORES-200): pełne 1004 zdania równoległe PL/EN
    for lang, code in (("pol_Latn", "PL"), ("eng_Latn", "EN")):
        rows = []
        for split in ("train", "dev", "test"):
            with open(os.path.join(Z, "sib200", "%s_%s.tsv" % (lang, split)), encoding="utf-8", newline="") as f:
                rd = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                rows += [(int(r["index_id"]), r["text"]) for r in rd]
        rows.sort()
        assert len(rows) == 1004 and len({i for i, _ in rows}) == 1004, len(rows)
        write(code + "_sib200", [t for _, t in rows], {
            "jezyk": code.lower(), "zestaw": "glowny", "licencja": "CC-BY-SA-4.0 (SIB-200 / FLORES-200)",
            "zrodlo": "Davlan/sib200 @38977a667f6fc264d5c26ec57a01e16db040b358, %s, train+dev+test, "
                      "posortowane po index_id (te same 1004 zdania po polsku i po angielsku)" % lang}, man)
    # --- kod: CPython 3.12.10
    os.makedirs(os.path.join(Z, "cpython"), exist_ok=True)
    for name, files, opis in (("KOD_python", CPY_PY, "Python"), ("KOD_c", CPY_C, "C")):
        texts = []
        for fn in files:
            loc = os.path.join(Z, "cpython", fn.replace("/", "__"))
            if not os.path.isfile(loc):
                with urllib.request.urlopen(CPY + fn, timeout=120) as r:
                    open(loc, "wb").write(r.read())
            texts.append(open(loc, "rb").read().decode("utf-8"))
        write(name, texts, {
            "jezyk": "kod", "zestaw": "glowny", "licencja": "PSF-2.0 (Python Software Foundation License)",
            "zrodlo": "python/cpython tag v3.12.10 (%s): %s" % (opis, ", ".join(files)),
            "pliki_sha256": {fn: sha(t.encode("utf-8")) for fn, t in zip(files, texts)}}, man)
    # --- BZP: lokalnie, tylko do liczenia
    if os.path.isfile(BZP):
        texts = jsonl(BZP)
        rows = list(csv.DictReader(open(os.path.join(Z, "pr45", "bzp_800.tsv"), encoding="utf-8", newline=""),
                                   delimiter="\t"))
        assert len(rows) == len(texts) == 800
        for r, t in zip(rows, texts):
            assert sha(t.encode("utf-8")) == r["sha256_tekstu"], r["lp"]
        write("BZP_800", texts, {
            "jezyk": "pl", "zestaw": "dodatkowy (nasza dziedzina, treści nie publikujemy)",
            "licencja": "ogłoszenia BZP są publiczne (e-Zamówienia); nasz plik to tekst po własnej ekstrakcji i "
                        "anonimizacji - używany wyłącznie do liczenia, w tym repozytorium go nie ma",
            "zrodlo": "800 ogłoszeń o zamówieniu BZP 2024-2025; numery i SHA: PR #45 Tokenizatorex/probki/bzp_800.tsv "
                      "(zgodne 1:1)"}, man)
    else:
        print("BRAK pliku BZP - pomijam", file=sys.stderr)
    with open(os.path.join(ROOT, "teksty.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
