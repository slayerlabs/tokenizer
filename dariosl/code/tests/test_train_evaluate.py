"""Test end-to-end: trening na malym korpusie, potem pomiary."""

from __future__ import annotations

import json

import pytest
from tokenizers import Tokenizer

from tokenizer_lab import evaluate, train


@pytest.fixture(scope="module")
def trained(tmp_path_factory, corpus_file):
    out = tmp_path_factory.mktemp("tok")
    rc = train.main(
        [
            "--input", str(corpus_file),
            "--vocab-size", "400",
            "--pretokenizer", "llama3",
            "--reserved", "4",
            "--output", str(out),
        ]
    )
    assert rc == 0
    return out


def test_trening_zapisuje_pliki_i_sha256(trained, corpus_file):
    config = json.loads((trained / "config.json").read_text(encoding="utf-8"))
    assert (trained / "tokenizer.json").exists()
    assert config["inputs"][0]["sha256"] == train.sha256_file(corpus_file)
    assert config["tokenizer_json_sha256"] == train.sha256_file(trained / "tokenizer.json")
    assert config["actual_vocab_size"] <= 400
    assert "<|im_start|>" in config["special_tokens"] and "<|reserved_3|>" in config["special_tokens"]


def test_brak_normalizacji(trained):
    raw = json.loads((trained / "tokenizer.json").read_text(encoding="utf-8"))
    assert raw["normalizer"] is None


@pytest.mark.parametrize("name", train.PATTERN_NAMES)
def test_wzorce_tna_bez_utraty_tekstu(name):
    text = "Zażółć gęślą jaźń 12345 don't  \n\n x=1; # ====\t"
    assert "".join(train.preview_split(name, text)) == text


def test_trening_jest_powtarzalny(tmp_path, corpus_file):
    hashes = []
    for i in range(2):
        out = tmp_path / f"run{i}"
        train.main(["--input", str(corpus_file), "--vocab-size", "350", "--output", str(out)])
        hashes.append(train.sha256_file(out / "tokenizer.json"))
    assert hashes[0] == hashes[1]


def test_evaluate_end_to_end(trained, corpus_file, tmp_path):
    json_out = tmp_path / "wyniki.json"
    rc = evaluate.main(
        [
            "--tokenizer", str(trained / "tokenizer.json"),
            "--test", f"maly={corpus_file}",
            "--d-model", "3072",
            "--json-out", str(json_out),
        ]
    )
    assert rc == 0
    res = next(iter(json.loads(json_out.read_text(encoding="utf-8")).values()))
    f = res["per_file"]["maly"]
    assert f["reversible_all"] is True
    assert f["bytes_per_token"] > 1.0
    assert f["nfd_penalty_pct"] > 0  # ogonki w NFD rozpadaja sie na wiecej tokenow
    assert 0 <= res["unused_pct"] <= 100
    emb = res["embeddings"]
    assert emb["tied_params"] == res["vocab_size"] * 3072
    assert emb["untied_params"] == 2 * emb["tied_params"]


def test_koszt_embeddingow_przyklad_z_progow():
    e = evaluate.embedding_cost(64000, 3072, 4.2e9)
    assert round(e["tied_pct_of_model"], 1) == 4.7


def test_tokeny_jednego_znaku_sa_wykrywane(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text(("=" * 40 + "\n") * 500 + "abc def\n" * 50, encoding="utf-8")
    out = tmp_path / "t"
    train.main(["--input", str(corpus), "--vocab-size", "300", "--pretokenizer", "gpt2",
                "--output", str(out), "--min-frequency", "1"])
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    assert evaluate.count_long_run_tokens(tok, limit=8) >= 1
