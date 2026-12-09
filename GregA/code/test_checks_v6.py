"""Tests of checks_v6 on small hand-built tokenizers and on the pinned Arek v9.1 64k (special block, round trip)."""
import json

import pytest

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

import checks_v6 as CH
import common_v6 as K

B2U = CH.bytes_to_unicode()


def bl(s):
    """Byte-level form of a string (how a token is stored in tokenizer.json)."""
    return "".join(B2U[b] for b in s.encode("utf-8"))


def toy(extra_tokens, merges):
    """Byte-level BPE: 256 byte tokens plus `extra_tokens` (strings) built by `merges` [(a, b)] of strings."""
    vocab = {c: i for i, c in enumerate(B2U[b] for b in range(256))}
    for t in extra_tokens:
        vocab[bl(t) if isinstance(t, str) else "".join(B2U[b] for b in t)] = len(vocab)
    m = [(bl(a) if isinstance(a, str) else "".join(B2U[x] for x in a),
          bl(b) if isinstance(b, str) else "".join(B2U[x] for x in b)) for a, b in merges]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=m))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    return tok


def test_byte_alphabet_roundtrip():
    assert len(B2U) == 256 and len(set(B2U.values())) == 256
    assert CH.token_bytes(bl("zażółć\n")) == "zażółć\n".encode()


def test_dead_partial_newline_digits():
    # "ab" reachable; "xyz" unreachable (only "xy"+"z" would build it, and "xy" has no merge); "a\n" is a newline
    # token; b"\xc5" alone is a partial UTF-8 byte (already in the 256), b"\xc5\xbc" = "ż" complete.
    tok = toy(["ab", "xyz", "a\n", "12", "1"], [("a", "b"), ("a", "\n")])
    toks = CH.vocab_tokens(tok)
    dead, checked = CH.dead_tokens(tok, toks)
    dead_texts = {d["text"] for d in dead}
    assert "xyz" in dead_texts and "ab" not in dead_texts
    assert "12" in dead_texts  # no merge builds it
    partial = CH.partial_utf8(toks)
    assert any(p["bytes"] == "c5" for p in partial) and len(partial) == 128  # bytes 0x80-0xff alone
    assert [t["text"] for t in CH.newline_tokens(toks)] == ["a\n"]
    cov = CH.digit_coverage(tok)
    assert cov[1] == 10 and cov[2] == 1 and cov[3] == 0


def test_roundtrip_flags_lossy():
    tok = toy([], [])
    assert CH.roundtrip(tok, [("x", "zażółć 👩‍💻")]) == []
    from tokenizers import normalizers
    tok.normalizer = normalizers.Lowercase()
    assert CH.roundtrip(tok, [("x", "ABC")])[0]["output"] == "abc"


@pytest.mark.needs_work
def test_arek_special_block_and_roundtrip():
    tok = Tokenizer.from_file(str(K.pinned("arek_v9.1_64k")))
    tok.encode_special_tokens = True
    sb = CH.special_block(tok, tok.get_vocab_size())
    assert sb["ok"] and sb["count"] == 256
    bad = CH.roundtrip(tok, list(CH.EDGE.items()))
    assert [b["text"] for b in bad] == []


@pytest.mark.needs_work
def test_special_block_detects_changes():
    tok = Tokenizer.from_file(str(K.pinned("arek_v9.1_64k")))
    j = json.loads(tok.to_str())
    j["added_tokens"][0]["special"] = False
    broken = Tokenizer.from_str(json.dumps(j))
    assert not CH.special_block(broken, broken.get_vocab_size())["ok"]
