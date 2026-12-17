"""Własny czytnik 30 tokenizerów społeczności w formatach autorów.

Żadnego kodu autorów nie uruchamiamy: plik JSON jest tylko czytany.
Każda rodzina zapisana w swoich plikach (opis: FORMATY_30.md) jest
przekładana na jeden wspólny format wewnętrzny:

  * bajty tokenu dla każdego id (id słownikowe autora),
  * lista sklejeń BPE (para id -> id wynikowy) w kolejności rang,
  * pre-tokenizacja (regex wskazany w pliku) albo jej brak,
  * normalizacja, gdy plik ją podaje,
  * tokeny specjalne z id autora (jeśli plik je podaje).

Z tego budujemy obiekt `tokenizers.Tokenizer` (model BPE + ByteLevel),
czyli konwersję bez utraty sklejeń: kolejność sklejeń, bajty tokenów
i podział pre-tokenizacji są zachowane. Jedyna zmiana numeracji:
tokeny specjalne leżące w środku słownika autora (patryk: id 256;
ola polish_bpe_8k: id 256-260) biblioteka `tokenizers` umieszcza na
końcu słownika, więc id tokenów BPE po nich przesuwają się o liczbę
tych specjalnych. Podział tekstu na tokeny (ich bajty) się nie zmienia;
przesunięcie id jest raportowane w `describe()`.

Bitowa konwencja byte-level jest ta sama co w `pomiar.py` (mapa B2C).
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from tokenizers import Regex

# Standardowy regex cl100k (GPT-4) z pełnymi runami cyfr zamiast \p{N}{1,3};
# tak opisują go metadane wariantów Arek v2. To założenie, nie pole pliku.
CL100K_PATTERN_DIGITRUN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def bytelevel_alphabet():
    """Mapa bajt -> znak, jak w GPT-2 / tokenizers ByteLevel (jak w pomiar.py)."""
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
C2B = {c: b for b, c in B2C.items()}


def token_str(bs):
    """Ciąg bajtów -> napis tokenu w konwencji byte-level."""
    return "".join(B2C[b] for b in bs)


def bytes_of_token_str(s):
    return bytes(C2B[c] for c in s)


# ---------------------------------------------------------------- rodziny --

def _parse_arek(j):
    meta = j["meta"]
    vocab_str = j["model"]["vocab"]  # token byte-level -> id autora
    id_bytes = {i: bytes_of_token_str(t) for t, i in vocab_str.items()}
    merges = []  # (id_a, id_b, id_nowy)
    for rank, m in enumerate(j["model"]["merges"]):
        a, b = m.split(" ")
        ia, ib = vocab_str[a], vocab_str[b]
        merges.append((ia, ib, 256 + rank))
    if "regex_pretok" in meta:
        pattern = meta["regex_pretok"]
    elif "cl100k" in meta.get("pretok", ""):
        pattern = CL100K_PATTERN_DIGITRUN
    else:
        pattern = None  # wariant naive-kurs: brak pola = brak pre-tokenizacji
    return dict(rodzina="Arek (meta+model BPE)", id_bytes=id_bytes, merges=merges,
                pattern=pattern, normalization=None, specials=[],
                deklarowany_slownik=meta.get("vocab"))


def _parse_maciej(j):
    id_token = {int(k): v for k, v in j["vocab"].items()}  # id -> token byte-level
    id_bytes = {i: bytes_of_token_str(t) for i, t in id_token.items()}
    merges = [(a, b, 256 + rank) for rank, (a, b) in enumerate(j["merges"])]
    specials = sorted(((t, i) for t, i in j["special_tokens"].items()), key=lambda x: x[1])
    return dict(rodzina="maciej (slayerlabs-bpe)", id_bytes=id_bytes, merges=merges,
                pattern=j["pattern"], normalization=None, specials=specials,
                deklarowany_slownik=j["vocab_size"])


def _parse_triples(j, merges_key, rodzina):
    """Sklejenia [a, b, nowy] + opcjonalny słownik podający bajty tokenów."""
    if "vocab" in j and j["vocab"] and isinstance(next(iter(j["vocab"].values())), dict):
        id_bytes = {int(k): bytes(v["bytes"]) for k, v in j["vocab"].items()}
    else:
        id_bytes = {b: bytes([b]) for b in range(256)}
        for a, b, n in j[merges_key]:
            id_bytes[n] = id_bytes[a] + id_bytes[b]
    merges = [(a, b, n) for a, b, n in j[merges_key]]
    return id_bytes, merges, rodzina


def _parse_ola(j):
    id_bytes, merges, rodzina = _parse_triples(j, "merges", "ola (merges trójkowe)")
    specials = []
    pattern = j.get("pretokenizer_regex")
    if pattern:  # polish_bpe_8k: specjalne o id 256-260 są w słowniku
        for txt in j.get("special_tokens", []):
            for i, bs in list(id_bytes.items()):
                if bs == txt.encode("utf-8"):
                    specials.append((txt, i))
                    del id_bytes[i]
        specials.sort(key=lambda x: x[1])
    return dict(rodzina=rodzina, id_bytes=id_bytes, merges=merges, pattern=pattern,
                normalization=j.get("normalization"), specials=specials,
                deklarowany_slownik=j["vocab_size"])


def _parse_kasia(j):
    id_bytes, merges, rodzina = _parse_triples(j, "reguly_merge", "KasiaMP (reguly_merge)")
    return dict(rodzina=rodzina, id_bytes=id_bytes, merges=merges, pattern=None,
                normalization=None, specials=[], deklarowany_slownik=j["rozmiar_slownika"])


def _parse_jakub(j):
    id_bytes, merges, rodzina = _parse_triples(j, "merges", "Jakub K. (tylko merges)")
    return dict(rodzina=rodzina, id_bytes=id_bytes, merges=merges, pattern=None,
                normalization=None, specials=[], deklarowany_slownik=None)


def _parse_patryk(j):
    id_token = {i: t for t, i in j["token_to_id"].items()}
    specials = [(t, i) for i, t in id_token.items() if t == j["eos_token"]]
    id_bytes = {i: bytes_of_token_str(t) for i, t in id_token.items() if t != j["eos_token"]}
    merges = [(a, b, n) for a, b, n in j["merges"]]
    return dict(rodzina="patryk (token_to_id + merges)", id_bytes=id_bytes, merges=merges,
                pattern=None, normalization=None, specials=specials,
                deklarowany_slownik=j["vocab_size"])


def _parse_ppuzio(j):
    id_bytes, merges, rodzina = _parse_triples(j, "merges", "ppuzio v1 (byte_bpe)")
    # eos_token podano bez id: nie wymyślamy miejsca w słowniku.
    return dict(rodzina=rodzina, id_bytes=id_bytes, merges=merges, pattern=None,
                normalization=None, specials=[], deklarowany_slownik=j["vocab_size"])


def parse_file(path):
    """Czyta plik autora (tylko JSON) i zwraca znormalizowany opis rodziny."""
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    if isinstance(j.get("model"), dict) and "vocab" in j["model"]:
        spec = _parse_arek(j)
    elif j.get("format") == "slayerlabs-bpe":
        spec = _parse_maciej(j)
    elif "reguly_merge" in j:
        spec = _parse_kasia(j)
    elif "token_to_id" in j:
        spec = _parse_patryk(j)
    elif j.get("type") == "byte_bpe":
        spec = _parse_ppuzio(j)
    elif "merges" in j and "vocab" in j:
        spec = _parse_ola(j)
    elif set(j) == {"merges"}:
        spec = _parse_jakub(j)
    else:
        raise ValueError("nierozpoznana rodzina formatu: klucze %s" % sorted(j)[:8])
    # spójność: sklejenie = konkatenacja bajtów składników, id kolejne
    for a, b, n in spec["merges"]:
        assert spec["id_bytes"][n] == spec["id_bytes"][a] + spec["id_bytes"][b], (path, a, b, n)
    return spec


# ---------------------------------------------------------------- budowanie --

def build_tokenizer(spec):
    """Buduje `tokenizers.Tokenizer` ze znormalizowanego opisu rodziny."""
    # id autora -> id w czytniku: kolejność rosnąca, bez luk po specjalnych
    orig_ids = sorted(spec["id_bytes"])
    new_id = {old: i for i, old in enumerate(orig_ids)}
    vocab = {token_str(spec["id_bytes"][old]): new_id[old] for old in orig_ids}
    merges = [(token_str(spec["id_bytes"][a]), token_str(spec["id_bytes"][b]))
              for a, b, _n in spec["merges"]]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.decoder = decoders.ByteLevel()
    if spec["pattern"]:
        tok.pre_tokenizer = Sequence([
            Split(Regex(spec["pattern"]), behavior="isolated", invert=True),
            ByteLevel(use_regex=False, add_prefix_space=False),
        ])
    else:
        tok.pre_tokenizer = ByteLevel(use_regex=False, add_prefix_space=False)
    if spec["normalization"] == "NFC":
        tok.normalizer = normalizers.NFC()
    if spec["specials"]:
        tok.add_special_tokens([AddedToken(t, special=True) for t, _i in spec["specials"]])
    return tok, new_id


def load(path):
    """Wczytuje plik autora własnym czytnikiem; zwraca gotowy Tokenizer."""
    tok, _ = build_tokenizer(parse_file(path))
    return tok


def describe(path):
    """Informacje o pliku potrzebne do FORMATY_30/RAPORT_30 i do testów."""
    spec = parse_file(path)
    tok, new_id = build_tokenizer(spec)
    vocab_now = tok.get_vocab(with_added_tokens=True)
    specials = [{"tekst": t, "id_autora": i, "id_w_czytniku": vocab_now.get(t)}
                for t, i in spec["specials"]]
    przesuniecie = any(new_id[o] != o for o in new_id)
    return {
        "rodzina": spec["rodzina"],
        "slownik_autora": len(spec["id_bytes"]) + len(spec["specials"]),
        "slownik_deklarowany": spec["deklarowany_slownik"],
        "tokeny_bpe": len(spec["id_bytes"]),
        "sklejenia": len(spec["merges"]),
        "pretokenizacja": spec["pattern"] if spec["pattern"] else "brak",
        "normalizacja": spec["normalization"] or "brak",
        "specjalne": specials,
        "id_przesuniete_przez_specjalne": przesuniecie,
        "rozmiar_czytnika": tok.get_vocab_size(with_added_tokens=True),
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("użycie: czytnik_wlasny.py <plik_tokenizera> <tekst>")
        raise SystemExit(2)
    p, tekst = sys.argv[1], sys.argv[2]
    sp = parse_file(p)
    t, _ = build_tokenizer(sp)
    enc = t.encode(tekst, add_special_tokens=False)
    print(describe(p))
    print(enc.ids)
    print(enc.tokens)
    print(t.decode(enc.ids, skip_special_tokens=False))
