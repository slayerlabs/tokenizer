"""Tests of eval_v6: the decision-14 rule, the weighted CPT, the corpus pass on the fixture corpus and the
benchmark pass on a tiny benchmark directory."""
import gzip
import json

import pytest
from tokenizers import Tokenizer

import common_v6 as K
import eval_v6 as E


def dom(chars, **tokens):
    return {"chars": chars, "tokens": tokens}


def test_weighted_cpt():
    d = {"Polish": dom(400, a=100, b=200), "code": dom(300, a=100, b=100)}
    w = {"Polish": 0.5, "code": 0.5, "reasoning": 0.0}
    macro, mix, cov = E.weighted(d, w, "a")
    assert macro == pytest.approx((4 + 3) / 2) and cov == 1.0
    assert mix == pytest.approx(1 / (0.5 / 4 + 0.5 / 3))


@pytest.mark.parametrize("ta,patch_a,winner", [
    (95, False, "a"),     # both upstream: higher weighted CPT wins
    (105, False, "b"),
    (90, True, "a"),      # patched a: +11% and no domain worse -> wins
    (98, True, "b"),      # patched a: only +2% -> upstream b wins
])
def test_decision_14(ta, patch_a, winner):
    d = {"Polish": dom(1000, a=ta, b=100), "code": dom(1000, a=ta, b=100)}
    w = {"Polish": 0.5, "code": 0.5}
    r = E.decide("a", "b", d, w, {"a": patch_a, "b": False})
    assert r["winner"] == winner, r["why"]


def test_decision_14_domain_floor():
    # +10% overall for patched a, but code 2% worse -> b
    d = {"Polish": dom(1000, a=80, b=100), "code": dom(1000, a=102, b=100)}
    r = E.decide("a", "b", d, {"Polish": 0.5, "code": 0.5}, {"a": True, "b": False})
    assert r["gain"] > 0.03 and r["winner"] == "b"
    r = E.decide("a", "b", d, {"Polish": 0.5, "code": 0.5}, {"a": True, "b": True})
    assert r["winner"] is None


@pytest.mark.needs_work
def test_corpus_pass(tiny_corpus):
    tok = Tokenizer.from_file(str(K.pinned("arek_v9.1_64k")))
    acc = E.Acc({"arek": tok})
    E.corpus_pass(acc, tiny_corpus, "val", False, None, None, set())
    keys = set(acc.text)
    assert {"Polish", "English", "German", "Python", "Markdown", "tool definitions", "agent user", "reasoning",
            "agent user / dataset04"} <= keys
    assert all(acc.tokens[k]["arek"] > 0 for k in keys)
    assert acc.text["Polish"]["words"] > 0
    with pytest.raises(PermissionError):
        E.corpus_pass(acc, tiny_corpus, "test_id", False, None, None, set())


@pytest.mark.needs_work
def test_bench_pass(tmp_path, monkeypatch):
    for lang, name in (("en", "web"), ("en", "parity"), ("pl", "parity")):
        (tmp_path / lang).mkdir(exist_ok=True)
        rows = [{"text": " Hello world, this is a test. ", "word_count": 8, "char_count": 28, "byte_count": 28},
                {"text": "   "}]
        if lang == "pl":
            rows = [{"text": "Witaj świecie, to jest test i jeszcze więcej słów.", "word_count": 11}]
        with gzip.open(tmp_path / lang / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    monkeypatch.setattr(E, "BENCH", tmp_path)
    tok = Tokenizer.from_file(str(K.pinned("arek_v9.1_64k")))
    rows, parity = E.bench_pass({"arek": tok}, langs=("en", "pl"))
    web = next(r for r in rows if r["domain"] == "web")
    assert web["docs"] == 1 and web["words"] == 8
    assert web["arek"]["fertility"] == pytest.approx(web["arek"]["tokens"] / 8)
    assert parity["arek"]["pl"] > 0


def test_renyi2_eff_by_hand():
    import collections
    import math
    # uniform over 4 types: H_2 = log2 4 = 2; |V| = 16 -> 2 / 4
    assert E.renyi2_eff(collections.Counter({1: 5, 2: 5, 3: 5, 4: 5}), 16) == pytest.approx(0.5)
    # p = (1/2, 1/4, 1/4): sum p^2 = 3/8, H_2 = -log2(3/8)
    assert E.renyi2_eff(collections.Counter({1: 2, 2: 1, 3: 1}), 8) == pytest.approx(-math.log2(3 / 8) / 3)


def test_weighted_metric():
    d = {"Polish": {"metrics": {"a": {"m": 0.4}}}, "code": {"metrics": {"a": {"m": 0.6}}}}
    assert E.weighted_metric(d, {"Polish": 0.75, "code": 0.25, "reasoning": 0.0}, "a", "m") == pytest.approx(0.45)


def test_vocab_composition():
    from tokenizers import models
    vocab = {"a": 0, "b": 1, "Ġ": 2, "aĠb": 3, "ab": 4, "Ġa": 5}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.add_special_tokens(["<|x|>"])
    c = E.vocab_composition(tok)
    assert c["regular"] == 6 and c["special"] == 1 and c["multiword"] == 1 and c["max_bytes"] == 3
