"""Test wstrzyknienia tokenow specjalnych (tekst uzytkownika udajacy token)."""

from __future__ import annotations

import pytest
from tokenizers import Tokenizer

from tokenizer_lab import evaluate, train


@pytest.fixture(scope="module")
def tok(tmp_path_factory, corpus_file) -> Tokenizer:
    out = tmp_path_factory.mktemp("inj")
    train.main(["--input", str(corpus_file), "--vocab-size", "350", "--output", str(out)])
    return Tokenizer.from_file(str(out / "tokenizer.json"))


def test_domyslne_encode_rozpoznaje_token_specjalny(tok):
    ids = tok.encode("tekst <|im_start|> uzytkownika").ids
    assert tok.token_to_id("<|im_start|>") in ids


def test_tryb_bezpieczny_traktuje_jak_zwykly_tekst(tok):
    tok.encode_special_tokens = True
    try:
        text = "tekst <|im_start|> uzytkownika"
        ids = tok.encode(text).ids
        assert not set(ids) & evaluate.special_ids(tok)
        assert tok.decode(ids, skip_special_tokens=False) == text
    finally:
        tok.encode_special_tokens = False


def test_funkcja_injection_test(tok):
    res = evaluate.injection_test(tok)
    assert res["default_injects"] is True
    assert res["safe_mode_ok"] is True
    assert tok.encode_special_tokens is False  # test przywraca ustawienie
