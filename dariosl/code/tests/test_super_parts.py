"""Testy flagi --max-super-parts (v0.2): domyslnie wynik bez zmian, z flaga zadne scalenie etapu 2 nie przekracza limitu."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenizer_lab import superbpe as sb
import random


def make_text(n_lines: int, seed: int) -> str:
    rng = random.Random(seed)
    words = ["the", "model", "token", "language", "learning", "small", "of", "in", "and", "with", "zażółć", "gęślą"]
    return "\n".join(" ".join(rng.choice(words) for _ in range(rng.randint(3, 9))) for _ in range(n_lines)) + "\n"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("sp") / "train_en_a.txt"
    p.write_text(make_text(6000, 3), encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def special(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("spsp") / "special.json"
    p.write_text(json.dumps({"block_size": 16, "named": ["<|eot|>", "<|im_start|>", "<|im_end|>"]}))
    return p


def run(tmp_path_factory, name, corpus, special, *extra) -> Path:
    out = tmp_path_factory.mktemp(name)
    assert sb.main(["--input", str(corpus), "--special-tokens", str(special), "--output", str(out),
                    "--base-vocab", "330", "--total-vocab", "800", *extra]) == 0
    return out


def parts_of(out: Path) -> list[int]:
    cfg = json.loads((out / "config.json").read_text())
    tok = json.loads((out / "tokenizer.json").read_text())
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in tok["model"]["merges"]]
    parts = sb.token_parts(merges, cfg["n_base_merges"])
    return [parts[a + b] for a, b in merges[cfg["n_base_merges"]:]]


def test_token_parts_liczy_tokeny_bazy():
    merges = [("a", "b"), ("ab", "c"), ("abc", "d"), ("x", "y")]
    assert sb.token_parts(merges, 2) == {"abcd": 2, "xy": 2}
    assert sb.token_parts(merges, 1) == {"abc": 2, "abcd": 3, "xy": 2}


def test_domyslnie_bez_flagi_wynik_bajt_w_bajt_taki_sam(tmp_path_factory, corpus, special):
    a = run(tmp_path_factory, "a", corpus, special)
    b = run(tmp_path_factory, "b", corpus, special)
    assert (a / "tokenizer.json").read_bytes() == (b / "tokenizer.json").read_bytes()
    assert json.loads((a / "config.json").read_text())["max_super_parts"] is None


def test_flaga_ogranicza_i_przy_luznym_limicie_nie_zmienia_wyniku(tmp_path_factory, corpus, special):
    base = run(tmp_path_factory, "base", corpus, special)
    mx = max(parts_of(base))
    assert mx >= 3, "korpus testowy powinien dawac wieloczesciowe superwordy"
    loose = run(tmp_path_factory, "loose", corpus, special, "--max-super-parts", str(mx))
    assert (base / "tokenizer.json").read_bytes() == (loose / "tokenizer.json").read_bytes()
    tight = run(tmp_path_factory, "tight", corpus, special, "--max-super-parts", "2", "--allow-short")
    assert max(parts_of(tight)) <= 2
    assert (base / "tokenizer.json").read_bytes() != (tight / "tokenizer.json").read_bytes()
