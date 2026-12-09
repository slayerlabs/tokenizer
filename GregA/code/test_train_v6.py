"""Tests of train_v6 pieces that do not need a full run: the special block, stage-1 training with the NFC
normaliser and the training-only newline split, `finalize` (block at the end, pre-tokenizer without the split),
the equivalence check and the unique-piece counter. The two-stage path runs in the smoke run."""
import json
import unicodedata

import pytest

import common_v6 as K
import regexes_v6 as R
import train_v6 as T

TEXTS = ["Ala ma kota, a kot ma Alę.\nZażółć gęślą jaźń.\n", "def f(x):\n    return x + 1234567\n",
         "The quick brown fox jumps over the lazy dog.\n\n- item\n- item 2\n", "Łódź, Kraków; Gdańsk!\r\nKoniec"] * 30


@pytest.mark.needs_work
def test_special_block():
    b = T.special_block()
    assert len(b) == 256 and len(set(b)) == 256
    assert b[:5] == ["<|eot|>", "<|bos|>", "<|pad|>", "<|im_start|>", "<|im_end|>"]
    assert b[18] == "<|file_sep|>" and b[19] == "<|reserved_0|>"


@pytest.fixture(scope="module")
def small_a():
    v = R.variant("A")
    tok = T.stage1(iter(TEXTS), v["stage2"], 600, v["normalizer"])
    n = len(json.loads(tok.to_str())["model"]["vocab"]) - len(T.S.MARKERS)
    final, trained = T.finalize(tok, n + 256, T.special_block(), v["stage2"])
    return v, final, trained, n


@pytest.mark.needs_work
def test_finalize_layout(small_a):
    v, final, trained, n = small_a
    j = json.loads(final.to_str())
    assert j["normalizer"]["type"] == "NFC"
    assert [p["type"] for p in j["pre_tokenizer"]["pretokenizers"]] == ["Split", "ByteLevel"]
    assert j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == R.RAON
    assert sorted(j["model"]["vocab"].values()) == list(range(n))
    assert [t["id"] for t in j["added_tokens"]] == list(range(n, n + 256))
    assert all(t["special"] and not t["normalized"] for t in j["added_tokens"])
    assert not set(T.S.MARKERS) & set(j["model"]["vocab"])
    assert final.get_vocab_size() == n + 256


@pytest.mark.needs_work
def test_no_trained_token_crosses_newline(small_a):
    _, final, _, _ = small_a
    import checks_v6 as CH
    assert CH.newline_tokens(CH.vocab_tokens(final)) == []


@pytest.mark.needs_work
def test_equivalence_and_nfc(small_a):
    _, final, trained, _ = small_a
    eq = T.equivalence(final, trained, TEXTS[:4] + T.EDGE)
    assert eq["differ"] == 0
    nfd = unicodedata.normalize("NFD", "Zażółć gęślą jaźń")
    assert final.encode(nfd).ids == final.encode(unicodedata.normalize("NFC", nfd)).ids


@pytest.mark.needs_work
def test_special_text_not_parsed(small_a):
    _, final, _, n = small_a
    final.encode_special_tokens = True
    assert all(i < n for i in final.encode("<|im_start|>user", add_special_tokens=False).ids)


def test_piece_stats():
    v = R.variant("A")
    texts = ["Ala ma kota.\nAla ma kota."] * 5 + ["inny tekst"]
    st = T.piece_stats(iter(texts), {"stage1": T.pretok(v["stage1"]), "stage2": T.pretok(v["stage2"])},
                       merge_every=3)
    assert st["texts"] == 6
    # stage 1: Ala, Ġma, Ġkota, ".", "\n" per line pair -> unique Ala Ġma Ġkota . Ċ inny Ġtekst
    assert st["stage1"]["unique"] == 7 and st["stage1"]["pieces"] == 5 * 9 + 2
    assert st["stage2"]["unique"] == 4  # "Ala ma kota", ".", "\n", "inny tekst"


def test_rss_monitor():
    m = K.RssMonitor(every=0.01)
    x = bytearray(50_000_000)
    import time
    time.sleep(0.1)
    assert m.reset() >= 0.05
    del x
    assert m.stop() > 0


def test_word_cap_counts_byte_level_words():
    import superbpe as T5
    assert len(T5._WORD.findall("ĠofĠthe")) == 2
    assert len(T5._WORD.findall('",Ġ"message":Ġ"')) == 3
    assert len(T5._WORD.findall("ĊĠĠfoo")) == 1


def test_stage1_with_pre_returns_plain_pretok():
    v = R.variant("C3")
    tok = T.stage1(iter(TEXTS), v["stage1"], 600, None, pre=v["stage1_pre"])
    j = json.loads(tok.to_str())
    assert len(j["pre_tokenizer"]["pretokenizers"]) == 3
    assert j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == v["stage1"]
