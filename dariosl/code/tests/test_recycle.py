"""Testy recyklingu martwych tokenow na malym sztucznym korpusie."""

from __future__ import annotations

import json
import random
import unicodedata
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from tokenizer_lab import recycle as rc
from tokenizer_lab import superbpe as sb
from tokenizer_lab.gates import make_fuzz, run_gates
from test_superbpe import corpus_pl_file, make_text, special_file  # noqa: F401  (fixtury)


def run_rec(out: Path, tok_dir: Path, corpus: Path, *extra) -> Path:
    assert rc.main(["--tokenizer", str(tok_dir), "--input", str(corpus), "--output", str(out), *extra]) == 0
    return out


@pytest.fixture(scope="module")
def tok64(tmp_path_factory, corpus_pl_file, special_file) -> Path:  # noqa: F811
    out = tmp_path_factory.mktemp("rt64")
    assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(out),
                    "--base-vocab", "330", "--total-vocab", "700", "--nfd-frac", "0.3"]) == 0
    return out


@pytest.fixture(scope="module")
def rec(tmp_path_factory, tok64, corpus_pl_file) -> Path:  # noqa: F811
    # --min-count 40: na tak malym korpusie bez tego nie ma co usuwac; to nadal tylko liscie
    return run_rec(tmp_path_factory.mktemp("rrec"), tok64, corpus_pl_file, "--min-count", "40")


def load(d: Path):
    return Tokenizer.from_file(str(d / "tokenizer.json")), json.loads((d / "config.json").read_text())


def test_usuwa_i_dodaje_tyle_samo_ids_zwarte_specjalne_na_miejscu(tok64, rec):
    t0, c0 = load(tok64)
    t1, c1 = load(rec)
    r = c1["recycle"]
    assert r["removed_leaves"] > 0 and r["added_merges"] == r["removed_leaves"]
    assert c1["actual_regular_tokens"] == c0["actual_regular_tokens"]
    assert c1["n_merges_total"] == c0["n_merges_total"]
    v0, _ = sb.model_parts(t0)
    v1, _ = sb.model_parts(t1)
    reg = sorted(i for i in v1.values() if i < c1["special_block_start"])
    assert reg == list(range(c0["special_block_start"]))
    assert {s: i for s, i in v1.items() if s.startswith("<|")} == {s: i for s, i in v0.items() if s.startswith("<|")}
    assert all(v1[chr(c)] == v0[chr(c)] for c in (0x41, 0x61) if chr(c) in v0)  # bajty bez ruchu


def test_usuniete_to_liscie_i_zadne_scalenie_nie_traci_skladnika(tok64, rec):
    _, m0 = sb.model_parts(Tokenizer.from_file(str(tok64 / "tokenizer.json")))
    v1, m1 = sb.model_parts(Tokenizer.from_file(str(rec / "tokenizer.json")))
    for a, b in m1:
        assert a in v1 and b in v1 and (a + b) in v1
    old_comp = {x for m in m0 for x in m}
    removed = {a + b for a, b in m0} - {a + b for a, b in m1}
    assert removed and not (removed & old_comp)  # lisc w starym grafie


def test_kodowanie_probki_bez_nowych_scalen_sie_nie_zmienia(tok64, tmp_path, corpus_pl_file):
    """Samo usuniecie lisci z uzyciem 0 nie zmienia kodowania probki (dowod z grafu scalen)."""
    t0 = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    cfg = json.loads((tok64 / "config.json").read_text())
    vocab, merges = sb.model_parts(t0)
    text = make_text(150, 1).replace("<|", "< |")  # krotka probka: wiele lisci ma na niej uzycie 0
    sample = tmp_path / "probka.txt"
    sample.write_text(text, encoding="utf-8")
    usage, _ = rc.count_usage(t0, [sample], 1)
    spec = {int(k) for k in cfg["special_ids"]}
    reg = {s: i for s, i in vocab.items() if i not in spec}
    removed, _ = rc.prune_leaves(reg, merges, usage, set(cfg["special_ids"].values()), 1)
    assert removed
    keep = [m for m in merges if m[0] + m[1] not in removed]
    pruned = sb.wide_tokenizer({s: i for s, i in reg.items() if s not in removed}, keep, cfg["wide_pattern"])
    blocks = list(sb.iter_blocks([sample], 1))  # uzycie liczone na blokach po 64 linie, wiec porownujemy bloki
    old = [[t0.id_to_token(i) for i in t0.encode(b, add_special_tokens=False).ids] for b in blocks]
    new = [[pruned.id_to_token(i) for i in pruned.encode(b, add_special_tokens=False).ids] for b in blocks]
    assert old == new


def test_rownowaznosc_z_koderem_referencyjnym(rec):
    tok, cfg = load(rec)
    vocab, merges = sb.model_parts(tok)
    rng = random.Random(3)
    lines = make_text(1500, 21).splitlines(keepends=True)
    docs = []
    for _ in range(300):
        k = rng.randint(1, 6)
        s = rng.randint(0, len(lines) - k)
        docs.append("".join(lines[s : s + k]))
    docs += [unicodedata.normalize("NFD", d) for d in docs[:100]]
    docs += make_fuzz(200, 5)
    for d in docs:
        d = d.replace("<|", "< |")
        ref = sb.encode_reference(d, cfg["wide_pattern"], vocab, merges, cfg["n_base_merges"])
        assert tok.encode(d, add_special_tokens=False).ids == ref
        assert tok.decode(ref) == d


def test_bramki_po_recyklingu(rec):
    from tokenizer_lab import harden

    hd = rec.with_name(rec.name + "_hard")
    harden.harden(rec, hd)
    res = run_gates(hd / "tokenizer.json", fuzz_n=2000)
    assert res["hard_gates_pass"], res
    assert res["b_unreachable"]["unreachable_text"] == 0


def test_determinizm_dwie_budowy_ten_sam_sha(tmp_path, tok64, corpus_pl_file, rec):
    a = run_rec(tmp_path / "x", tok64, corpus_pl_file, "--min-count", "40")
    assert (a / "tokenizer.json").read_bytes() == (rec / "tokenizer.json").read_bytes()


def test_rodzina_128k_z_zrecyklowanego_64k_ma_prefiks(tmp_path, rec, corpus_pl_file, special_file):  # noqa: F811
    out = tmp_path / "t128"
    assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(out),
                    "--total-vocab", "1000", "--nest-from", str(rec)]) == 0
    t64, c64 = load(rec)
    t128, _ = load(out)
    v64, m64 = sb.model_parts(t64)
    v128, m128 = sb.model_parts(t128)
    assert all(v128[s] == i for s, i in v64.items())
    assert m128[: len(m64)] == m64 and len(m128) > len(m64)
    new_ids = sorted(i for s, i in v128.items() if s not in v64)
    assert new_ids[0] == 700 and len(new_ids) == 300


def test_odmowa_dla_danych_testowych(tmp_path, tok64, corpus_pl_file):
    d = tmp_path / "data" / "raw" / "test"
    d.mkdir(parents=True)
    f = d / "x.txt"
    f.write_text("abc\n")
    with pytest.raises(SystemExit):
        rc.main(["--tokenizer", str(tok64), "--input", str(corpus_pl_file), "--usage-input", str(f),
                 "--output", str(tmp_path / "o")])
