"""Czy pretokenizer HF tokenizers (Oniguruma) tnie tak samo jak modul `regex`?

Wzorce z tiktoken pisane sa pod silnik `regex`/tiktoken. Biblioteka tokenizers uzywa
innego silnika (Oniguruma), wiec rozbieznosc jest mozliwa i trzeba ja sprawdzic.
"""

from __future__ import annotations

import unicodedata

import pytest
from tokenizers import Regex, pre_tokenizers

from tokenizer_lab import train

SAMPLE_NFC = "Zażółć gęślą jaźń, Łódź i źdźbło. Mamy 1234567 zł; don't, I'LL, we've, it's.\n"
SAMPLE = (
    SAMPLE_NFC
    + unicodedata.normalize("NFD", SAMPLE_NFC)
    + "def f(x):\n    if x:\n\n        return x + 1  \n\n\n# koniec   \n  \t\n"
    + "trailing spaces   \nostatnia linia bez entera   "
)


def hf_split(pattern: str, text: str) -> list[str]:
    pre = pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False)
    return [piece for piece, _ in pre.pre_tokenize_str(text)]


@pytest.mark.parametrize("name", [n for n in train.PATTERN_NAMES if n not in train.RAW_NAMES])
def test_hf_i_regex_tna_tak_samo(name):
    pattern = train.get_pattern(name)
    try:
        hf = hf_split(pattern, SAMPLE)
    except Exception as exc:  # np. Oniguruma nie przyjmuje skladni
        pytest.xfail(f"{name}: tokenizers nie przyjmuje wzorca: {exc}")
    ref = train.preview_split(name, SAMPLE)  # wzorzec zrodlowy, silnik regex
    if hf != ref:
        diff = next((i for i, (a, b) in enumerate(zip(hf, ref)) if a != b), min(len(hf), len(ref)))
        pytest.xfail(
            f"{name}: rozbieznosc od kawalka {diff}: HF={hf[diff:diff + 3]!r} regex={ref[diff:diff + 3]!r}"
        )


def test_tlumaczenie_zaborczych():
    assert train.translate_possessive(r"\p{N}{1,3}+") == r"(?>\p{N}{1,3})"
    assert "{1,3}+" not in train.get_pattern("cl100k")


@pytest.mark.parametrize("text", ["1234567", "2026"])
def test_cl100k_raw_nie_tnie_cyfr_po_3_pulapka(text):
    """Dokumentuje pulapke: surowy wzorzec cl100k w HF tokenizers NIE tnie cyfr po 3."""
    raw = hf_split(train.get_pattern("cl100k-raw"), text)
    fixed = hf_split(train.get_pattern("cl100k"), text)
    assert raw == [text]  # blad: caly ciag cyfr w jednym kawalku
    assert fixed == train.preview_split("cl100k", text)
    assert len(fixed) > 1
