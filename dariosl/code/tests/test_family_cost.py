"""Testy rachunku kosztu slownika (przyklady policzone recznie)."""

from __future__ import annotations

import math

import pytest

from tokenizer_lab import family_cost as fc

# Model modelowy: cialo 1e9 parametrow, d=1000.
BODY, D = 1_000_000_000, 1000


def test_parametry_embeddingow_tied_i_untied():
    assert fc.embed_params(D, 100_000, tied=True) == 100_000_000
    assert fc.embed_params(D, 100_000, tied=False) == 200_000_000


def test_udzial_embeddingow():
    # tied: 1e8 / 1.1e9 ; untied: 2e8 / 1.2e9 = 1/6
    assert fc.embed_share(BODY, D, 100_000, True) == pytest.approx(1 / 11)
    assert fc.embed_share(BODY, D, 100_000, False) == pytest.approx(1 / 6)


def test_flopy_i_udzial_logitow():
    # 2*1e9 + 2*1000*1e5 = 2.2e9 ; logity 2e8 -> 2/22
    assert fc.flops_per_token(BODY, D, 100_000) == pytest.approx(2.2e9)
    assert fc.logit_flops_share(BODY, D, 100_000) == pytest.approx(1 / 11)


def test_koszt_na_bajt_i_prog_oplacalnosci():
    # baza 50k: F0 = 2.1e9 ; 100k: F1 = 2.2e9 ; r = 22/21
    bpt = lambda v: fc.synthetic_bpt(v, 50_000, 4.0, 0.03)  # noqa: E731
    r = 22 / 21
    assert fc.relative_cost_per_byte(BODY, D, 100_000, 50_000, bpt) == pytest.approx(r / 1.03)
    # jedno podwojenie: prog g = r - 1
    assert fc.breakeven_gain(BODY, D, 100_000, 50_000) == pytest.approx(1 / 21)
    # dokladnie na progu koszt na bajt = 1
    g = fc.breakeven_gain(BODY, D, 100_000, 50_000)
    bpt_g = lambda v: fc.synthetic_bpt(v, 50_000, 4.0, g)  # noqa: E731
    assert fc.relative_cost_per_byte(BODY, D, 100_000, 50_000, bpt_g) == pytest.approx(1.0)


def test_krzywa_syntetyczna_i_zmierzona():
    assert fc.synthetic_bpt(128_000, 64_000, 4.0, 0.03) == pytest.approx(4.12)
    f = fc.parse_bpt_curve("32000:3.8,64000:4.2,128000:4.4")
    assert f(64_000) == pytest.approx(4.2)
    assert f(math.sqrt(32_000 * 64_000)) == pytest.approx(4.0)  # polowa odcinka w log2
    assert f(256_000) == pytest.approx(4.6)  # ekstrapolacja z ostatniego odcinka
    with pytest.raises(ValueError):
        fc.parse_bpt_curve("64000:4.2")


def test_pamiec_logitow():
    assert fc.logits_memory_gib(2**20, 2**10, 4) == pytest.approx(4.0)  # 2^32 B = 4 GiB


def test_zgodnosc_z_publikowanymi_liczbami():
    # SmolLM2-135M ma ok. 134.5M parametrow lacznie, Qwen2.5-0.5B ok. 0.36B bez embeddingow.
    m = fc.BY_NAME["SmolLM2-135M"]
    tot = fc.total_params(fc.body_params(m), m.d_model, m.native_vocab, True)
    assert tot == pytest.approx(134.5e6, rel=0.01)
    q = fc.BY_NAME["Qwen2.5-0.5B"]
    assert fc.body_params(q) == pytest.approx(0.36e9, rel=0.02)
    # Llama-3-8B untied: ok. 8.03B
    l = fc.BY_NAME["Llama-3-8B"]
    assert fc.total_params(fc.body_params(l), l.d_model, l.native_vocab, False) == pytest.approx(8.03e9, rel=0.01)


def test_cli_dziala(capsys):
    fc.main(["--models", "SmolLM2-135M", "--vocabs", "64000,128000"])
    out = capsys.readouterr().out
    assert "SYNTETYCZNA" in out and "128k" in out
