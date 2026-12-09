"""Tests of the leaderboard ports: word counting per language and for code, Zipf metrics, near duplicates, and an
exact cross-check against the leaderboard's own results for Arek v9.1 64k on two benchmark files."""
import collections
import gzip
import json

import pytest

import common_v6 as K
import leaderboard_v6 as L

RESULTS = K.DATA / "tokenizer-benchmark-results/evaluations"
BENCH = K.DATA / "multilingual-tokenizer-benchmark-74fa5907"

SENTENCES = {  # (sentence, Treebank words after Punkt)
    "en": ("Hello, world! It's fine.", ["Hello", ",", "world", "!", "It", "'s", "fine", "."]),
    "pl": ("Ala ma kota, a kot ma Alę.", ["Ala", "ma", "kota", ",", "a", "kot", "ma", "Alę", "."]),
    "de": ("Das ist gut, oder?", ["Das", "ist", "gut", ",", "oder", "?"]),
    "es": ("¿Dónde está la casa?", ["¿Dónde", "está", "la", "casa", "?"]),
    "fr": ("Le chat dort.", ["Le", "chat", "dort", "."]),
    "it": ("La pizza è buona.", ["La", "pizza", "è", "buona", "."]),
    "cs": ("Dobrý den, jak se máte?", ["Dobrý", "den", ",", "jak", "se", "máte", "?"]),
    "nl": ("Het is mooi weer.", ["Het", "is", "mooi", "weer", "."]),
    "uk": ("Це гарний день.", ["Це", "гарний", "день", "."]),
}


@pytest.mark.parametrize("lang", sorted(SENTENCES))
@pytest.mark.needs_data
def test_word_count_per_language(lang):
    text, words = SENTENCES[lang]
    assert L.nl_words(text, lang) == words
    assert L.word_count(text, lang) == len(words)


@pytest.mark.needs_work
def test_fertility_on_a_sentence():
    tok = __import__("tokenizers").Tokenizer.from_file(str(K.pinned("arek_v9.1_64k")))
    text, words = SENTENCES["pl"]
    n = len(tok.encode(text, add_special_tokens=False).ids)
    assert 0.5 < n / L.word_count(text, "pl") < 3


@pytest.mark.needs_data
def test_code_and_agent_word_count():
    code = "def f(x):\n    # add one to x\n    return x + 1\n"
    toks = L.pygments_tokenize(code, "python")
    assert "add" in toks and "one" in toks and "def" in toks and "+" in toks
    assert all(t.strip() for t in toks)
    assert L.word_count('{"a": [1, 2], "b": "two words"}', "agent") == len(
        L.pygments_tokenize('{"a": [1, 2], "b": "two words"}', "json"))
    assert L.word_count("Plain answer, no JSON.", "agent") == 6  # Plain answer , no JSON .
    assert not L.is_json_document("{not json")


def test_zipf_metrics_by_hand():
    z = L.compute_zipf_metrics(collections.Counter({1: 4, 2: 2, 3: 1, 4: 1}), vocab_size=8)
    assert z["freq_cardinality"] == 4 and z["freq_cardinality_ratio"] == 0.5
    assert z["freq_entropy"] == pytest.approx(1.75, abs=1e-5)  # probs 1/2, 1/4, 1/8, 1/8
    assert z["freq_shannon_efficiency"] == pytest.approx(0.875, abs=1e-5)
    assert z["freq_hapax_count"] == 2
    assert z["freq_gini"] == pytest.approx(0.3125, abs=1e-5)


def test_near_duplicates_by_hand():
    vocab = {t: i for i, t in enumerate(["Ġcat", "cat", "Cat", "ĠCat", "Ġ", "ĠĠ", "1", "12", "Ġdog", "café", "cafe"]
                                        + [f"Ġx{i}" for i in range(20)])}
    nd = L.detect_near_duplicated_tokens(vocab)
    assert nd["vocab_prefix"] == "Ġ"
    c = nd["count_by_step"]
    assert c["s1_num_space_duplicates"] == 0  # only "Ġ" is empty after the prefix; "ĠĠ" -> "Ġ" is not whitespace
    assert c["s4_num_rprefix_strip_digit_duplicates"] == 1  # "1", "12": same leading digit
    assert c["s2_num_rprefix_duplicates"] == 2  # cat/Ġcat, Cat/ĠCat
    assert c["s5_num_rprefix_strip_lower_duplicates"] == 1  # cat / Cat
    assert c["s6_num_rprefix_strip_lower_normalized_duplicates"] == 1  # café / cafe


@pytest.mark.needs_work
@pytest.mark.skipif(not RESULTS.exists() or not BENCH.exists(), reason="leaderboard results or benchmark missing")
@pytest.mark.parametrize("lang,dom", [("pl", "web"), ("code", "python")])
def test_cross_check_with_leaderboard(lang, dom):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(K.pinned("arek_v9.1_64k")))
    ref = next(r for r in map(json.loads, open(RESULTS / "results_SlayerLab_slayer-tokenizer-v9.1-64k_main.jsonl"))
               if (r["lang"], r["domain"]) == (lang, dom))
    texts, words = [], 0
    with gzip.open(BENCH / lang / f"{dom}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["text"].strip():
                texts.append(e["text"].strip())
                words += e["word_count"]
    enc = tok.encode_batch(texts, add_special_tokens=False)
    n = sum(len(e.ids) for e in enc)
    z = L.compute_zipf_metrics(collections.Counter(i for e in enc for i in e.ids), tok.get_vocab_size(False))
    assert n == ref["total_tokens"] and words == ref["total_words"]
    assert round(n / words, 3) == ref["fertility"]
    for k in ("freq_cardinality", "freq_renyi_efficiency", "freq_gini", "freq_hapax_count", "freq_shannon_efficiency"):
        assert z[k] == ref[k], k
    nd = L.detect_near_duplicated_tokens(L.filtered_vocab(tok))
    assert nd["duplicates_plus_lower"] == pytest.approx(ref["vocab_near_duplicates"], abs=1e-9)
    # our own word count reproduces the dataset's word_count on the first documents
    with gzip.open(BENCH / lang / f"{dom}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in list(f)[:20]:
            e = json.loads(line)
            if e["text"].strip():
                assert L.word_count(e["text"].strip(), "pl" if lang == "pl" else "python") == e["word_count"]
