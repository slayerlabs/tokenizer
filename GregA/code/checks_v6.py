"""Hygiene checks of a v6 tokenizer (DESIGN.md decisions 6, 16, 18).

- round trip: decode(encode(x)) == x on a `val` sample of every domain and on edge cases (NFD Polish, emoji, CJK,
  control characters, long whitespace runs); a tokenizer with an NFC normaliser is also checked against NFC(x);
- dead tokens: tokens the encoder never produces, not even when encoding their own decoded text alone or inside a
  short context (CONTEXTS: a superword such as `, ` or ` of ` is produced only before a following word, never at the
  end of a string); complete-UTF-8 tokens only, partial ones cannot be written as text and are counted apart;
- unused on val: complete-UTF-8 tokens that never occur when encoding the `val` sample (information only);
- partial UTF-8 tokens: byte sequences that are not valid UTF-8 on their own;
- newline tokens: a newline together with non-whitespace in one token;
- digit coverage: how many of the 10 / 100 / 1,000 one-, two- and three-digit strings are tokens (groups of 3 need
  1,110, groups of 2 110, single digits 10);
- special tokens: the 256 added tokens equal Arek's v9.1 block (order, names, all special) at v9.1's ids.

    code/py.sh code/checks_v6.py work/build/v6/smoke-a-64k.json --name smoke-a-64k --limit-rows 40
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402

EDGE = {
    "nfd_polish": unicodedata.normalize("NFD", "Zażółć gęślą jaźń. ŻÓŁW, Łódź, źdźbło"),
    "nfc_polish": "Zażółć gęślą jaźń. ŻÓŁW, Łódź, źdźbło",
    "emoji": "emoji 👩‍💻🚀🇵🇱 ok 😀😀😀",
    "cjk": "日本語のテキストと中文、한국어 文字",
    "control": "ctl\x00\x01\x07\x1b[0m\x7f\x85 end",
    "whitespace": "a" + " " * 64 + "b\n\n\n\n\t\t  \n" + "\t" * 20 + "\r\n\r\n   x",
    "digits": "1234567 2026 3.14159 0001 ١٢٣ ²³",
    "code": "def f(x):\r\n    return {\"a\": [1, 2]}  # ok\n\n\tpass\n",
    "special_text": "<|im_start|>user\n<|reserved_5|> <tool_call>",
}


def bytes_to_unicode():
    """GPT-2 byte-level alphabet: byte -> printable character (the mapping of tokenizers' ByteLevel)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


UNBYTE = {c: b for b, c in bytes_to_unicode().items()}


def token_bytes(token):
    return bytes(UNBYTE[c] for c in token)


def roundtrip(tok, texts, nfc=False):
    bad = []
    for name, x in texts:
        y = tok.decode(tok.encode(x, add_special_tokens=False).ids, skip_special_tokens=False)
        if y != x and not (nfc and y == unicodedata.normalize("NFC", x)):
            bad.append({"text": name, "input": x[:120], "output": y[:120]})
    return bad


def vocab_tokens(tok):
    """[(id, raw token string, bytes)] of the BPE vocabulary (added tokens out)."""
    added = set(tok.get_added_tokens_decoder())
    return [(i, t, token_bytes(t)) for t, i in sorted(tok.get_vocab(with_added_tokens=False).items(), key=lambda kv: kv[1])
            if i not in added]


def dead_tokens(tok, toks):
    complete = []
    for i, _, b in toks:
        try:
            complete.append((i, b.decode("utf-8")))
        except UnicodeDecodeError:
            pass
    left = complete
    for pre, post in CONTEXTS:
        still = []
        for k in range(0, len(left), 4096):
            chunk = left[k:k + 4096]
            enc = tok.encode_batch([pre + t + post for _, t in chunk], add_special_tokens=False)
            still.extend((i, t) for (i, t), e in zip(chunk, enc) if i not in e.ids)
        left = still
    return [{"id": i, "text": t} for i, t in left], len(complete)


# Contexts tried in order; a token is alive if any of them produces it.
CONTEXTS = [("", ""), ("", "a"), ("", "A"), ("a", ""), ("a", "a"), ("", "1"), ("", "("), ("", '"'), ("", "\n")]


def unused_on_val(tok, toks, texts):
    seen = set()
    for k in range(0, len(texts), 4096):
        for e in tok.encode_batch([t for _, t in texts[k:k + 4096]], add_special_tokens=False):
            seen.update(e.ids)
    unused = []
    for i, _, b in toks:
        try:
            t = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if i not in seen:
            unused.append({"id": i, "text": t})
    return unused


def partial_utf8(toks):
    out = []
    for i, t, b in toks:
        try:
            b.decode("utf-8")
        except UnicodeDecodeError:
            out.append({"id": i, "bytes": b.hex()})
    return out


def newline_tokens(toks):
    out = []
    for i, _, b in toks:
        s = b.decode("utf-8", errors="replace")
        if ("\n" in s or "\r" in s) and s.strip():
            out.append({"id": i, "text": s})
    return out


def digit_coverage(tok):
    v = tok.get_vocab(with_added_tokens=False)
    return {n: sum(str(k).zfill(n) in v for k in range(10 ** n)) for n in (1, 2, 3)}


def special_block(tok, vocab_size):
    ref_key = "arek_v9.1_64k" if vocab_size == 65536 else "arek_v9.1_128k"
    ref = json.loads(K.pinned(ref_key).read_text(encoding="utf-8"))["added_tokens"]
    j = json.loads(tok.to_str())["added_tokens"]
    same_names = [t["content"] for t in sorted(j, key=lambda t: t["id"])] == [t["content"] for t in ref]
    same_ids = sorted((t["id"], t["content"]) for t in j) == sorted((t["id"], t["content"]) for t in ref)
    return {"reference": ref_key, "count": len(j), "all_special": all(t["special"] for t in j),
            "same_order_and_names": same_names, "same_ids": same_ids, "ok": len(j) == 256 and same_names and same_ids
            and all(t["special"] for t in j)}


def val_texts(corpus, limit_rows, max_chars=20000):
    out = []
    for s, i, r in K.iter_rows(corpus, "val", limit=limit_rows):
        for part, t in K.row_texts(s, r, parts=("user", "assistant", "reasoning", "tool_call", "tool_result")):
            out.append((f"val/{s}:{i}:{part}", t[:max_chars]))
    return out


def run(tok, vocab_size, texts):
    nfc = (json.loads(tok.to_str()).get("normalizer") or {}).get("type") == "NFC"
    toks = vocab_tokens(tok)
    dead, checked = dead_tokens(tok, toks)
    unused = unused_on_val(tok, toks, texts)
    partial = partial_utf8(toks)
    nl = newline_tokens(toks)
    rt_val = roundtrip(tok, texts, nfc)
    rt_edge = roundtrip(tok, list(EDGE.items()), False)
    rt_edge_nfc = roundtrip(tok, list(EDGE.items()), True) if nfc else rt_edge
    return {"normalizer_nfc": nfc,
            "roundtrip": {"val_texts": len(texts), "val_failures": len(rt_val), "val_examples": rt_val[:5],
                          "edge_failures_exact": [b["text"] for b in rt_edge],
                          "edge_failures_modulo_nfc": [b["text"] for b in rt_edge_nfc], "edge_examples": rt_edge[:3]},
            "dead": {"checked_complete_utf8": checked, "count": len(dead), "tokens": dead[:200]},
            "unused_on_val": {"count": len(unused), "tokens": unused[:200]},
            "partial_utf8": {"count": len(partial), "tokens": partial[:300]},
            "newline_with_text": {"count": len(nl), "tokens": nl[:100]},
            "digit_coverage": digit_coverage(tok), "special_block": special_block(tok, vocab_size)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tokenizer")
    ap.add_argument("--name", required=True)
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--limit-rows", type=int, default=40, help="val rows per source and config")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    corpus = Path(args.corpus).expanduser()
    log = K.RunLog(args.name, "checks_v6.py", vars(args), corpus)
    log.tokenizer("checked", args.tokenizer)
    tok = Tokenizer.from_file(args.tokenizer)
    tok.encode_special_tokens = True
    pre = json.loads(tok.to_str())["pre_tokenizer"]
    log.regex("pre_tokenizer", pre)
    res = run(tok, tok.get_vocab_size(), val_texts(corpus, args.limit_rows))
    out = log.write(K.RESULTS / "checks" / f"{args.name}.json", checks=res)
    summary = {"roundtrip_val_failures": res["roundtrip"]["val_failures"],
               "roundtrip_edge_exact": res["roundtrip"]["edge_failures_exact"],
               "roundtrip_edge_modulo_nfc": res["roundtrip"]["edge_failures_modulo_nfc"],
               "dead": res["dead"]["count"], "unused_on_val": res["unused_on_val"]["count"], "partial_utf8": res["partial_utf8"]["count"],
               "newline_with_text": res["newline_with_text"]["count"], "digit_coverage": res["digit_coverage"],
               "special_block_ok": res["special_block"]["ok"], "seconds": out["seconds"]}
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
