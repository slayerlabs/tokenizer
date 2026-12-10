"""Tests of regexes_v6: upstream equality, variant mapping and the behaviour of each regex on hand-made strings."""
import unicodedata

import pytest
from tokenizers import Regex, pre_tokenizers

import regexes_v6 as R



def pieces(regex, text, nl_split=False):
    seq = [pre_tokenizers.Split(Regex(regex), behavior="isolated")]
    if nl_split:
        seq.append(pre_tokenizers.Split(Regex(R.TRAIN_NL_SPLIT), behavior="isolated"))
    return [p for p, _ in pre_tokenizers.Sequence(seq).pre_tokenize_str(text)]


def test_upstream_verbatim():
    import llamacpp_v6
    src = llamacpp_v6.UPSTREAM / "src/llama-vocab.cpp"
    if not src.exists():
        pytest.skip("no upstream clone")
    up = R.upstream_regex_exprs(src)
    assert up["raon"] == [R.RAON]
    assert up["exaone-moe"] == [R.EXAONE_MOE]


@pytest.mark.parametrize("regex,digits,pretype", [("A", "native", "raon"), ("A", "r3", "raon"),
                                                   ("B", "native", "exaone-moe"), ("B", "single", "exaone-moe"),
                                                   ("A", "r2", None), ("A", "single", None), ("B", "r3", None),
                                                   ("C", "native", None), ("C", "single", None)])
def test_pretype_only_when_verbatim(regex, digits, pretype):
    v = R.variant(regex, digits)
    assert v["pretype"] == pretype and v["needs_patch"] == (pretype is None)
    if pretype:
        assert v["stage2"] == R.UPSTREAM[pretype]


def test_normalizer_only_for_a():
    assert R.variant("A")["normalizer"] == "NFC"
    assert R.variant("B")["normalizer"] is None and R.variant("C")["normalizer"] is None


@pytest.mark.parametrize("digits,want", [("r3", ["1", "234", "567"]), ("r2", ["1", "23", "45", "67"]),
                                         ("single", list("1234567"))])
@pytest.mark.parametrize("regex", ["A", "B", "C"])
def test_digit_rules(regex, digits, want):
    v = R.variant(regex, digits)
    for stage in ("stage1", "stage2"):
        got = [p for p in pieces(v[stage], "x 1234567 y") if p.strip().isdigit()]
        assert got == want, (regex, digits, stage, got)


@pytest.mark.parametrize("regex", ["A", "B"])
def test_stage1_has_no_multiword_runs(regex):
    v = R.variant(regex)
    text = "Ala ma kota i psa"
    assert pieces(v["stage1"], text) == ["Ala", " ma", " kota", " i", " psa"]
    assert len(pieces(v["stage2"], text)) < 5  # stage 2 joins words


def test_raon_multiword_and_marks():
    v = R.variant("A")
    nfd = unicodedata.normalize("NFD", "Zażółć gęślą")
    p = pieces(v["stage1"], nfd)
    assert p == [unicodedata.normalize("NFD", "Zażółć"), unicodedata.normalize("NFD", " gęślą")]  # \p{M} kept
    assert pieces(v["stage2"], "Ala ma kota.") == ["Ala ma kota", "."]


@pytest.mark.parametrize("regex", ["A", "B", "C"])
@pytest.mark.parametrize("text", ["koniec.\n\nNowy akapit", "a)\nb", "x = 1;\r\n  y = 2;\n\tz", "Ala\nma kota",
                                  "path/\nnext", "foo:\n- bar\n  - baz"])
def test_no_piece_crosses_a_newline(regex, text):
    v = R.variant(regex)
    for stage in ("stage1", "stage2"):
        for p in pieces(v[stage], text, nl_split=True):
            assert not (("\n" in p or "\r" in p) and p.strip()), (regex, stage, repr(p))


def test_train_split_changes_only_newline_pieces():
    v = R.variant("A")
    text = "Ala ma kota.\n\nI psa!\nOK"
    a, b = pieces(v["stage2"], text), pieces(v["stage2"], text, nl_split=True)
    assert "".join(a) == "".join(b) == text
    # pieces without a newline are untouched; a piece with one is only cut at the newline run
    assert [p for p in a if "\n" not in p] == ["Ala ma kota", "I psa", "OK"]
    assert b == ["Ala ma kota", ".", "\n\n", "I psa", "!", "\n", "OK"]


def _pieces(regex, text, pre=None):
    from tokenizers import Regex, pre_tokenizers
    seq = [pre_tokenizers.Split(Regex(pre), behavior="isolated")] if pre else []
    seq.append(pre_tokenizers.Split(Regex(regex), behavior="isolated"))
    return [p for p, _ in pre_tokenizers.Sequence(seq).pre_tokenize_str(text)]


def _gaps(regex, text):
    """Character offsets where the stage-2 regex starts a piece."""
    out, pos = set(), 0
    for p in _pieces(regex, text):
        out.add(pos)
        pos += len(p)
    return out


def test_c2_escaped_newline_is_a_boundary():
    s2 = R.variant("C2")["stage2"]
    assert _pieces(s2, 'drwx ubuntu\\n-rw-r ubuntu') == ["drwx ubuntu", "\\n", "-rw-r ubuntu"]
    assert _pieces(s2, "a  \\r\\nb") == ["a", "  \\r\\n", "b"]
    assert _pieces(s2, "x\\ty") == ["x\\ty"]  # only newline escapes
    assert _pieces(R.variant("C")["stage2"], "a\\nb") == ["a\\nb"]


def test_c3_path_separators_are_boundaries():
    s2 = R.variant("C3")["stage2"]
    assert _pieces(s2, '"/home/ubuntu/hermes-agent",') == ['"', "/home", "/ubuntu", '/hermes-agent",']
    assert _pieces(s2, "M:\\Codex\\Bink2ReEnc") == ["M:", "\\Codex", "\\Bink", "2", "ReEnc"]
    assert _pieces(s2, "see https://x.org/a b") == ["see https:", "//x.org", "/a", " b"]
    assert "\\n" in _pieces(s2, "/path\\nnext")
    assert _pieces(s2, "a/\\n|b") == ["a", "/", "\\n", "|b"]
    # no lookbehind (llama.cpp): an escaped backslash before `n` is read as an escaped newline, as in C2
    assert _pieces(s2, "x\\\\new") == ["x", "\\", "\\n", "ew"]


@pytest.mark.parametrize("regex", ["C2", "C3"])
@pytest.mark.parametrize("text", ['{"a": "x\\ny"}, "/usr/bin/env python3"', "C:\\Users\\me\\n 12345 x/y",
                                  "def f():\n    return '\\n'.join(a)  # 1/2", '"\\"q\\": \\"/v2\\""'])
def test_stage1_pieces_respect_stage2_boundaries(regex, text):
    v = R.variant(regex)
    starts, pos = _gaps(v["stage2"], text), 0
    s1_starts = set()
    for p in _pieces(v["stage1"], text, pre=v["stage1_pre"]):
        s1_starts.add(pos)
        pos += len(p)
    assert starts <= s1_starts
