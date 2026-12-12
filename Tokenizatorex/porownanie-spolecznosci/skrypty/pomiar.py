"""Pomiar tokenizerów: te same bajty, te same miary, ta sama procedura dla każdego.

  python -I skrypty/pomiar.py [--tylko ID ...] [--bez-bzp]

Wejście: zrodla.json (lista plików + SHA), teksty.json + teksty/*.jsonl. Wyjście: wyniki.json.
Tokenizer ładowany wyłącznie przez tokenizers.Tokenizer.from_file (żadnego kodu autorów). Plik, którego biblioteka
nie wczyta, trafia do "niezmierzone" z powodem.

Miary (dla każdego tokenizera identycznie, add_special_tokens=False):
  * bajty/token na każdym korpusie = bajty UTF-8 ORYGINALNEGO tekstu / liczba tokenów (więcej = mniej tokenów),
  * round-trip: odsetek dokumentów, dla których decode(encode(x)) == x bajt w bajt; osobno == NFC(x),
  * bajty_po_decode: ile bajtów ma tekst po decode(encode(x)) (mniej niż w oryginale = tokenizer coś gubi),
  * tokeny-bajty: odsetek tokenów będących pojedynczym surowym bajtem >= 0x80 (kawałek znaku spoza słownika)
    oraz tokeny <unk> (jeśli model ma unk),
  * słownik: rozmiar z tokenami dodanymi, liczba tokenów dodanych/specjalnych, typ modelu, normalizacja,
  * cyfry: jak dzielone są liczby (próby + 3000 losowych liczb 1-12 cyfr, ziarno stałe; lata 1900-2099),
  * NFC/NFD: ile tokenów więcej po zamianie polskiego tekstu na NFD i co wraca z decode.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import random
import sys
import unicodedata

import tokenizers
from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADD = dict(add_special_tokens=False)

PROBY = {
    "liczba_4": "2024", "liczba_7": "1234567", "liczba_10": "1234567890",
    "kwota": "1 234 567,89 zł", "ulamek_pl": "3,14159", "ulamek_en": "0.001", "procent": "12,5%",
    "data_iso": "2024-01-19", "data_pl": "19.01.2024", "telefon": "+48 601 234 567", "nip": "5261040828",
    "kod_pocztowy": "00-950", "rok_w_zdaniu": "W 1999 roku było 365 dni.", "pangram": "Zażółć gęślą jaźń",
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bytelevel_alphabet():
    """Mapa bajt -> znak, jak w GPT-2 / tokenizers ByteLevel."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2C = bytelevel_alphabet()
HIGH = {B2C[b] for b in range(0x80, 0x100)}


def load_corpora(bez_bzp):
    man = json.load(open(os.path.join(ROOT, "teksty.json"), encoding="utf-8"))
    corp = {}
    for name, m in man.items():
        if bez_bzp and name.startswith("BZP"):
            continue
        texts = [json.loads(l)["text"] for l in open(os.path.join(ROOT, "teksty", name + ".jsonl"), encoding="utf-8")
                 if l.strip()]
        blob = b"\x00".join(t.encode("utf-8") for t in texts)
        assert hashlib.sha256(blob).hexdigest() == m["sha256_korpusu"], "inne bajty niż w teksty.json: " + name
        corp[name] = texts
    return man, corp


def digit_tokens(tok, text, a, b):
    """Liczba tokenów, których zakres znaków nachodzi na [a, b) w tekście."""
    enc = tok.encode(text, **ADD)
    return sum(1 for (s, e) in enc.offsets if s < b and e > a and e > s)


def pieces(tok, text):
    """Kawałki tekstu przypadające na kolejne tokeny (wg zakresów znaków z biblioteki)."""
    return [text[s:e] for (s, e) in tok.encode(text, **ADD).offsets]


def measure(tid, path, corp, man):
    tok = Tokenizer.from_file(path)
    j = json.load(open(path, encoding="utf-8"))
    model = j["model"]
    added = j.get("added_tokens") or []
    norm = j.get("normalizer")

    def norm_desc(n):
        if not n:
            return "brak"
        if n.get("type") == "Sequence":
            return "+".join(norm_desc(x) for x in n.get("normalizers", []))
        return n.get("type", "?")

    vocab = tok.get_vocab(with_added_tokens=True)
    byte_ids = {i for t, i in vocab.items() if (len(t) == 1 and t in HIGH) or
                (len(t) == 6 and t.startswith("<0x") and t.endswith(">"))}
    unk_ids = set()
    if model.get("unk_token") and model["unk_token"] in vocab:
        unk_ids.add(vocab[model["unk_token"]])
    if model.get("type") == "Unigram" and model.get("unk_id") is not None:
        unk_ids.add(model["unk_id"])
    res = {
        "slownik": {
            "rozmiar": tok.get_vocab_size(with_added_tokens=True),
            "bez_dodanych": tok.get_vocab_size(with_added_tokens=False),
            "tokeny_dodane": len(added), "tokeny_specjalne": sum(1 for a in added if a.get("special")),
            "model": model.get("type"), "normalizacja": norm_desc(norm),
            "unk_token": model.get("unk_token"), "byte_fallback": model.get("byte_fallback"),
            "tokeny_bajtowe_w_slowniku": len(byte_ids),
        },
        "korpusy": {}, "cyfry": {}, "nfd": {},
    }
    for cname, texts in corp.items():
        nbytes = sum(len(t.encode("utf-8")) for t in texts)
        encs = tok.encode_batch(texts, **ADD)
        ntok = nb = nu = dec_bytes = 0
        rt = rt_nfc = 0
        diffs = collections.Counter()
        for t, e in zip(texts, encs):
            ids = e.ids
            ntok += len(ids)
            nb += sum(1 for i in ids if i in byte_ids)
            nu += sum(1 for i in ids if i in unk_ids)
            dec = tok.decode(ids, skip_special_tokens=False)
            dec_bytes += len(dec.encode("utf-8"))
            if dec == t:
                rt += 1
            else:
                k = next((i for i, (x, y) in enumerate(zip(t, dec)) if x != y), min(len(t), len(dec)))
                a = "U+%04X" % ord(t[k]) if k < len(t) else "koniec"
                b = "U+%04X" % ord(dec[k]) if k < len(dec) else "koniec"
                diffs[a + "->" + b] += 1
            if dec == unicodedata.normalize("NFC", t):
                rt_nfc += 1
        assert nbytes == man[cname]["bajty"]
        res["korpusy"][cname] = {
            "bajty": nbytes, "tokeny": ntok, "bajty_na_token": round(nbytes / ntok, 4),
            "roundtrip_dokladny": rt, "roundtrip_po_nfc": rt_nfc, "dokumenty": len(texts),
            "pierwsza_roznica": dict(diffs.most_common(5)),
            "tokeny_bajty": nb, "tokeny_unk": nu, "bajty_po_decode": dec_bytes,
        }
    # --- cyfry
    c = res["cyfry"]
    c["proby"] = {k: pieces(tok, v) for k, v in PROBY.items()}
    rnd = random.Random(20261212)
    per_len = collections.defaultdict(list)
    for L in range(1, 13):
        for _ in range(250):
            n = str(rnd.randint(1, 9)) + "".join(str(rnd.randint(0, 9)) for _ in range(L - 1))
            text = "to " + n + " i"
            per_len[L].append(digit_tokens(tok, text, 3, 3 + L))
    tot_d = sum(L * len(v) for L, v in per_len.items())
    tot_t = sum(sum(v) for v in per_len.values())
    c["losowe_3000"] = {
        "cyfr_na_token": round(tot_d / tot_t, 3),
        "srednio_tokenow_wg_dlugosci": {str(L): round(sum(v) / len(v), 3) for L, v in per_len.items()},
    }
    yrs = [digit_tokens(tok, "w roku %d r." % y, 7, 11) for y in range(1900, 2100)]
    c["lata_1900_2099"] = {"min": min(yrs), "max": max(yrs), "srednio": round(sum(yrs) / len(yrs), 3)}
    # --- NFC / NFD
    pl = corp["PL_sib200"]
    nfd = [unicodedata.normalize("NFD", t) for t in pl]
    base = sum(len(e.ids) for e in tok.encode_batch(pl, **ADD))
    encs = tok.encode_batch(nfd, **ADD)
    ntok = sum(len(e.ids) for e in encs)
    back_nfd = back_nfc = 0
    for t, e in zip(nfd, encs):
        dec = tok.decode(e.ids, skip_special_tokens=False)
        back_nfd += dec == t
        back_nfc += dec == unicodedata.normalize("NFC", t)
    pan = PROBY["pangram"]
    res["nfd"] = {
        "korpus": "PL_sib200", "dokumenty": len(pl),
        "dokumenty_nie_nfc_w_oryginale": sum(1 for t in pl if unicodedata.normalize("NFC", t) != t),
        "tokeny_oryginal": base, "tokeny_nfd": ntok, "stosunek_nfd": round(ntok / base, 4),
        "decode_zwraca_nfd": back_nfd, "decode_zwraca_nfc": back_nfc,
        "pangram_nfc_tokeny": len(tok.encode(pan, **ADD).ids),
        "pangram_nfd_tokeny": len(tok.encode(unicodedata.normalize("NFD", pan), **ADD).ids),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tylko", nargs="*")
    ap.add_argument("--bez-bzp", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "wyniki.json"))
    a = ap.parse_args()
    src = json.load(open(os.path.join(ROOT, "zrodla.json"), encoding="utf-8"))
    man, corp = load_corpora(a.bez_bzp)
    out = {"meta": {"data": datetime.date.today().isoformat(), "tokenizers": tokenizers.__version__,
                    "python": sys.version.split()[0], "add_special_tokens": False,
                    "korpusy": {k: {x: man[k][x] for x in ("dokumenty", "bajty", "sha256_korpusu", "zestaw")}
                                for k in corp}},
           "tokenizery": {}, "niezmierzone": {}}
    for tid, e in src.items():
        if a.tylko and tid not in a.tylko:
            continue
        info = {k: e.get(k) for k in ("autor", "pr", "rola", "zrodlo", "repo", "ref", "rewizja", "sciezka", "sha256")}
        if not e.get("ok"):
            out["niezmierzone"][tid] = dict(info, powod="nie pobrano: " + e.get("blad", "?"))
            continue
        path = os.path.join(ROOT, "tokenizery", tid, "tokenizer.json")
        assert sha_file(path) == e["sha256"], tid
        try:
            Tokenizer.from_file(path)
        except Exception as ex:
            out["niezmierzone"][tid] = dict(
                info, powod="nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: %s)"
                % str(ex).split("\n")[0][:80])
            print("--", tid, "niezmierzony", flush=True)
            continue
        r = measure(tid, path, corp, man)
        out["tokenizery"][tid] = dict(info, **r)
        k = r["korpusy"]
        print(tid, r["slownik"]["rozmiar"], *["%s=%.3f" % (n[:14], k[n]["bajty_na_token"]) for n in k
                                              if n in ("PL_sib200", "EN_sib200", "KOD_python", "BZP_800")], flush=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("zapisano", a.out)


if __name__ == "__main__":
    main()
