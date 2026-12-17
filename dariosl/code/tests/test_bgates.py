"""Testy bramek B v0.2 (nowa linia, wciecie, superwordy)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tokenizer_lab import bgates
from tokenizer_lab import superbpe as sb


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("bg")
    rng = random.Random(5)
    words = ["the", "model", "token", "of", "zażółć", "gęślą", "x", "(e.g.", "foo,", "bar)"]
    lines = []
    for _ in range(5000):
        r = rng.random()
        if r < 0.7:
            lines.append(" ".join(rng.choice(words) for _ in range(rng.randint(3, 9))) + rng.choice(["", ".", ","]))
        elif r < 0.9:
            lines.append("    return x" + rng.choice(["", ".", "  "]))
        else:
            lines.append("")
    corpus = d / "train_en.txt"
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    special = d / "s.json"
    special.write_text(json.dumps({"block_size": 8, "named": ["<|eot|>"]}))
    out = d / "tok"
    assert sb.main(["--input", str(corpus), "--special-tokens", str(special), "--output", str(out),
                    "--base-vocab", "330", "--total-vocab", "800"]) == 0
    return out


def test_bramki_przechodza_na_zbudowanym_tokenizerze(built):
    res = bgates.check(built / "tokenizer.json")
    assert res["b1_newline_glued"]["pass"] and res["b2_indent_tokens"]["pass"]
    assert res["superwords"]["pass"] and res["roundtrip_samples"]["pass"]
    assert res["superwords"]["count"] > 0


def test_limit_tokenow_bazy_daje_porazke_gdy_przekroczony(built):
    loose = bgates.check(built / "tokenizer.json", max_parts=100)
    assert loose["superwords"]["pass"]
    res = bgates.check(built / "tokenizer.json", max_parts=2)
    dist = res["superwords"]["parts_distribution"]
    assert (max(int(k) for k in dist) > 2) == (not res["superwords"]["pass"])


def test_wzorce_b2_wciecie_vs_pusta_linia_ze_spacjami():
    assert bgates.NEWLINE_INDENT.search("\n    x")
    assert bgates.NEWLINE_INDENT.search("a\n    ")
    assert not bgates.NEWLINE_INDENT.search("\n    \n")
    assert not bgates.NEWLINE_INDENT.search("\n\n")


def test_liczniki_rostre_sa_w_wyniku_i_flaga_strict(built):
    res = bgates.check(built / "tokenizer.json")
    assert "count" in res["b2_strict_count"]
    assert set(res["superwords"]["strict_counts_incl_whitespace_only"]) == {"newline", "indent", "two_spaces"}
    assert res["superwords"]["strict_counts_incl_whitespace_only"]["newline"] >= res["superwords"]["violations"]["newline"]["count"]
    assert bgates.main([str(built / "tokenizer.json")]) == 0
