"""Wzorce 1:1 z presetami llama.cpp (seed-coder, llama3): rowne napisy, zapis w tokenizer.json, maly trening."""

from __future__ import annotations

import json
import random

import pytest

from tokenizer_lab import superbpe as sb

# Napisy referencyjne: pre_tokenizer z tokenizer.json ByteDance-Seed/Seed-Coder-8B-Base (rev 049f843238b4...);
# w pierwszej klasie i w klasie interpunkcji sa prawdziwe znaki CR/LF (tak jak w JSON-ie `\r\n` bez drugiego `\`).
SEED_CODER_REF = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\r\n]+|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
)
LLAMA3_REF = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def test_seed_coder_rowny_presetowi():
    assert sb.base_pattern("seed-coder", "single") == SEED_CODER_REF
    assert "seed-coder" in sb.BASE_PATTERN_NAMES


def test_llama3_rowny_presetowi():
    assert sb.base_pattern("llama3", "group3_left") == LLAMA3_REF
    assert "llama3" in sb.BASE_PATTERN_NAMES


@pytest.mark.parametrize("name,bad", [("seed-coder", "group3_left"), ("seed-coder", "group3_right"),
                                       ("llama3", "single"), ("llama3", "group3_right")])
def test_zla_polityka_cyfr_to_blad(name, bad):
    with pytest.raises(ValueError, match="doslownie"):
        sb.base_pattern(name, bad)


@pytest.mark.parametrize("name,digits", [("seed-coder", "single"), ("llama3", "group3_left")])
def test_nl_indent_to_blad(name, digits):
    with pytest.raises(ValueError, match="nl-indent"):
        sb.base_pattern(name, digits, nl_indent=True)


def test_maly_trening_seed_coder_scope_none(tmp_path):
    special_file = tmp_path / "special.json"
    special_file.write_text(json.dumps({"block_size": 16, "named": ["<|eot|>", "<|im_start|>", "<|im_end|>"]}))
    rng = random.Random(3)
    words = ["zażółć", "gęślą", "jaźń", "hello", "world", "def", "return", "x_1", "if", "else", "data", "agent"]
    lines = [" ".join(rng.choice(words) for _ in range(rng.randint(3, 9))) + rng.choice(["", ".", " 12345", "()"])
             for _ in range(1500)]
    corpus = tmp_path / "train_pl_a.txt"
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "tok"
    argv = ["--input", str(corpus), "--special-tokens", str(special_file), "--output", str(out),
            "--base-vocab", "330", "--total-vocab", "330", "--scope", "none", "--pretokenizer", "seed-coder",
            "--digits", "single", "--nfd-frac", "0.3", "--allow-short"]
    assert sb.main(argv) == 0
    tj = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    pt = tj["pre_tokenizer"]["pretokenizers"]
    assert pt[0]["type"] == "Split" and pt[0]["behavior"] == "Isolated" and pt[0]["invert"] is False
    assert pt[0]["pattern"]["Regex"] == SEED_CODER_REF
    assert pt[1]["type"] == "ByteLevel" and pt[1]["use_regex"] is False and pt[1]["add_prefix_space"] is False
