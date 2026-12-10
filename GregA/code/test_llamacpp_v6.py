"""Tests of llamacpp_v6 against the stock upstream build: a tiny variant-A tokenizer (stage-2 regex = upstream
`raon`, NFC normaliser) written as a vocab-only GGUF must give the same ids as HF, NFD input included. Skipped when
the upstream clone or its `llama-tokenize` is missing."""
import json
import unicodedata

import pytest

import llamacpp_v6 as LC
import regexes_v6 as R
import train_v6 as T

pytestmark = pytest.mark.skipif(not LC.TOKENIZE.exists(), reason="no upstream llama-tokenize")

TEXTS = ["Ala ma kota, a kot ma Alę.\nZażółć gęślą jaźń.\n", "def f(x):\n    return x + 1234567\n",
         "The quick brown fox jumps over the lazy dog.\n\n- item\n- item 2\n", "Łódź, Kraków; Gdańsk!\r\nKoniec",
         "日本語 テキスト 👩‍💻 ok", "   spaces   and\ttabs\t\t"] * 20


@pytest.fixture(scope="module")
def tiny_a(tmp_path_factory):
    v = R.variant("A")
    tok = T.stage1(iter(TEXTS), v["stage2"], 700, v["normalizer"])
    n = len(json.loads(tok.to_str())["model"]["vocab"]) - len(T.S.MARKERS)
    final, _ = T.finalize(tok, n + 256, T.special_block(), v["stage2"])
    d = tmp_path_factory.mktemp("lc")
    path = d / "tiny-a.json"
    final.save(str(path))
    gguf = d / "tiny-a.gguf"
    info = LC.write_gguf(path, v["pretype"], gguf)
    return path, gguf, info, final


def test_gguf_written(tiny_a):
    _, _, info, final = tiny_a
    assert info["pre"] == "raon" and info["tokens"] == final.get_vocab_size()


def test_ids_identical(tiny_a):
    _, gguf, _, final = tiny_a
    texts = [(f"t{i}", t) for i, t in enumerate(TEXTS[:6] + ["<|im_start|>user\n<|reserved_5|>", "x" * 3000,
                                                             "ctl\x01\x07\x1b[0m end", "1 22 333 4444 55555"])]
    r = LC.compare(final, gguf, texts, workers=4)
    assert r["equal"] == r["texts"], r["mismatches"]


def test_nfd_needs_the_normaliser(tiny_a):
    path, gguf, _, final = tiny_a
    nfd = [(f"nfd{i}", unicodedata.normalize("NFD", s)) for i, s in enumerate(LC.NFD_EDGE)]
    with_nfc = LC.compare(final, gguf, nfd, workers=4)
    assert with_nfc["equal"] == len(nfd), with_nfc["mismatches"]
    without = LC.compare(LC.without_normalizer(path), gguf, nfd, workers=4)
    assert without["equal"] < len(nfd)  # llama.cpp applies NFC for raon, so HF without NFC disagrees
