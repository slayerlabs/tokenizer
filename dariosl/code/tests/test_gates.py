"""Testy bramek (gates.py) na malych, sztucznych tokenizerach."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from test_superbpe import make_text
from tokenizer_lab import gates, harden, superbpe, train


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("gates_ok")
    corpus = d / "train_pl_c.txt"
    corpus.write_text(make_text(4000, 7), encoding="utf-8")
    spec = d / "special.json"
    spec.write_text(json.dumps({"block_size": 16, "named": ["<|eot|>", "<|im_start|>", "<|im_end|>"]}))
    out = d / "tok"
    assert superbpe.main(["--input", str(corpus), "--special-tokens", str(spec), "--output", str(out),
                          "--base-vocab", "330", "--total-vocab", "700"]) == 0
    return out / "tokenizer.json"


@pytest.fixture(scope="module")
def good_hard(good, tmp_path_factory) -> Path:
    """Ten sam tokenizer co `good`, utwardzony (polityka bezpiecznego kodowania obok pliku)."""
    out = tmp_path_factory.mktemp("gates_hard")
    harden.harden(good.parent, out)
    return out / "tokenizer.json"


def edit(path: Path, tmp_path: Path, fn) -> Path:
    j = json.loads(path.read_text())
    fn(j)
    out = tmp_path / "bad.json"
    out.write_text(json.dumps(j, ensure_ascii=False))
    return out


def run(path: Path, tmp_path: Path, **kw) -> tuple[int, dict]:
    out = tmp_path / "gates.json"
    argv = [str(path), "--json-out", str(out), "--fuzz-n", "1500", "--test-glob", "--pl-glob", *kw.get("pl", [])]
    code = gates.main(argv)
    return code, json.loads(out.read_text())


def test_fuzz_deterministyczny_bez_surogatow():
    a, b = gates.make_fuzz(300, 1), gates.make_fuzz(300, 1)
    assert a == b and a != gates.make_fuzz(300, 2)
    assert all(not (0xD800 <= ord(c) <= 0xDFFF) for s in a for c in s)
    assert any("\r\n" in s for s in a) and any("́" in s for s in a)


def test_dobry_tokenizer_przechodzi_bramki(good_hard, tmp_path):
    good = good_hard
    pl = tmp_path / "pl.txt"
    pl.write_text("Zażółć gęślą jaźń. Łódź i świat.\n" * 50, encoding="utf-8")
    code, res = run(good, tmp_path, pl=[str(pl)])
    assert code == 0 and res["hard_gates_pass"]
    assert res["a_roundtrip"]["fuzz_n"] == 1500 and res["a_roundtrip"]["fuzz_failed"] == 0
    assert res["b_unreachable"]["unreachable_text"] == 0
    assert res["c_injection"]["safe_mode_hits"] == 0 and res["c_injection"]["control_ok"]
    assert res["c_injection"]["regular_tokens_containing_special_text"] == 0
    assert res["d_nfd"]["multiplier"] > 1.0
    assert res["e_longest"]["longest_token_bytes"] <= 32
    assert res["f_pretokenizer"]["single_split_regex"] is True
    assert "lookahead" in res["f_pretokenizer"]["regex_features"]


def test_zestawy_testowe_w_bramce_a(good_hard, tmp_path):
    good = good_hard
    docs = tmp_path / "t.jsonl"
    docs.write_text("\n".join(json.dumps({"text": t}) for t in ["Ala ma kota.", "def f():\n    pass\n", "zażółć"]))
    out = tmp_path / "g.json"
    assert gates.main([str(good), "--json-out", str(out), "--fuzz-n", "10", "--test-glob", str(docs), "--pl-glob"]) == 0
    res = json.loads(out.read_text())
    assert res["a_roundtrip"]["test_sets"]["t.jsonl"] == {"docs": 3, "failed": 0}


def test_porazka_odwracalnosci_daje_kod_1(good, tmp_path):
    bad = edit(good, tmp_path, lambda j: j.__setitem__("normalizer", {"type": "Lowercase"}))
    code, res = run(bad, tmp_path)
    assert code == 1 and not res["a_roundtrip"]["pass"] and res["a_roundtrip"]["fuzz_failed"] > 0


def test_porazka_tokeny_nieosiagalne(good, tmp_path):
    def add(j):
        j["model"]["vocab"]["zq"] = 9999  # token bez scalenia, ktore by go dalo

    code, res = run(edit(good, tmp_path, add), tmp_path)
    assert code == 1 and res["b_unreachable"]["unreachable_text"] >= 1
    assert any(e["text"] == "zq" for e in res["b_unreachable"]["examples"])


def test_niepelny_utf8_klasyfikowany_osobno(good, tmp_path):
    def add(j):
        j["model"]["vocab"]["ÃĦÃĦ"] = 9998  # dwa bajty 0xC3 0x84 po 2: ciag, ktory nie jest poprawnym UTF-8 jako calosc?

    code, res = run(edit(good, tmp_path, add), tmp_path)
    b = res["b_unreachable"]
    assert b["partial_utf8_tokens"] + b["checked_text"] == b["regular_tokens"] - b["non_byte_tokens"]


def test_brak_tokenow_specjalnych_to_porazka_c(tmp_path, corpus_file):
    out = tmp_path / "plain"
    train.main(["--input", str(corpus_file), "--vocab-size", "300", "--output", str(out), "--special-tokens", "--reserved", "0"])
    code, res = run(out / "tokenizer.json", tmp_path)
    assert code == 1 and not res["c_injection"]["pass"]


def test_c_surowy_encode_wstrzykuje_bez_utwardzenia(good, tmp_path):
    """d4: bramka c nie moze przejsc tylko dlatego, ze sama wlacza tryb bezpieczny."""
    code, res = run(good, tmp_path)
    c = res["c_injection"]
    assert c["safe_mode_hits"] == 0 and c["default_mode_injects"] and not c["hardened_artifact"]
    assert not c["pass"] and code == 1 and not res["hard_gates_pass"]


def test_c_przechodzi_po_utwardzeniu(good_hard, tmp_path):
    code, res = run(good_hard, tmp_path)
    c = res["c_injection"]
    assert c["hardened_artifact"] and c["pass"]


def test_c_niepelne_utwardzenie_to_porazka(good, good_hard, tmp_path):
    d = tmp_path / "half"
    d.mkdir()
    (d / "tokenizer.json").write_bytes(good.read_bytes())
    (d / "tokenizer_config.json").write_text('{"split_special_tokens": true}')  # bez polityki
    code, res = run(d / "tokenizer.json", tmp_path)
    assert not res["c_injection"]["pass"]


def test_zwykly_token_z_napisem_specjalnym_jest_ostrzezeniem(good_hard, tmp_path):
    def add(j):
        j["model"]["vocab"]["<|im_start|>x"] = 9997

    # katalog z polityka musi towarzyszyc edytowanemu plikowi
    d = tmp_path / "e"
    d.mkdir()
    harden.harden(good_hard.parent, d / "h")
    ed = edit(good_hard, tmp_path, add)
    (d / "h" / "tokenizer.json").write_bytes(ed.read_bytes())
    code, res = run(d / "h" / "tokenizer.json", tmp_path)
    assert res["c_injection"]["regular_tokens_containing_special_text"] >= 1
    assert res["c_injection"]["pass"]  # sam napis nie daje ID specjalnego w trybie bezpiecznym


def test_pretokenizer_bez_pojedynczego_splitu(good, tmp_path):
    def swap(j):
        j["pre_tokenizer"] = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}

    code, res = run(edit(good, tmp_path, swap), tmp_path)
    assert res["f_pretokenizer"]["single_split_regex"] is False


def _apostrophe_tokenizer(extra_vocab: dict[str, int] | None = None) -> Tokenizer:
    """Maly BPE: regex trzyma `I'm` w jednym kawalku (jak o200k), wiec token `I'` nie powstaje z wlasnych bajtow."""
    from tokenizers import Regex, models, pre_tokenizers

    b2u = gates.bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    vocab.update({"I'": 256, "I'm": 257})
    vocab.update(extra_vocab or {})
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("I", "'"), ("I'", "m")]))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"[A-Za-z]+(?i:'m)?|[^A-Za-z]"), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    return tok


def test_token_osiagalny_tylko_w_kontekscie_nie_jest_porazka_bramki_b():
    tok = _apostrophe_tokenizer()
    assert tok.encode("I'", add_special_tokens=False).ids != [256]  # z wlasnych bajtow nie powstaje
    assert 256 in tok.encode("I'M", add_special_tokens=False).ids  # ale powstaje w kontekscie
    b = gates.gate_unreachable(tok)
    assert b["unreachable_own_bytes"] == 1 and b["context_only"] == 1
    assert b["context_only_examples"][0]["text"] == "I'" and b["context_only_examples"][0]["context"] == "I'M"
    assert b["unreachable_text"] == 0 and b["pass"]


def test_token_naprawde_martwy_nadal_odpada_w_bramce_b():
    tok = _apostrophe_tokenizer({"zq": 258})  # bez scalenia: nie powstaje w zadnym kontekscie
    b = gates.gate_unreachable(tok)
    assert b["unreachable_own_bytes"] == 2 and b["context_only"] == 1
    assert b["unreachable_text"] == 1 and not b["pass"]
    assert b["examples"][0]["text"] == "zq"
