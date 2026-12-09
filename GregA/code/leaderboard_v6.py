"""Metrics ported from the Multilingual Tokenizer Leaderboard (Space `eduagarcia/multilingual-tokenizer-leaderboard`,
commit a2366b928f337b0cbc68d8dc029d5d5f141bc6ff, files `tokenizer_evaluate.py` and `docs/about.md`). Ported, not
imported: the formulas below follow that code line by line; what is left out is marked.

- `word_count(text, lang)`: docs/about.md "Word Count Functions": NLTK `word_tokenize(text, language)` (Treebank
  words after Punkt sentence splitting) for natural language; `pygments_tokenize` for code, where comments, strings,
  text and Markdown headings / emphasis / output are tokenized as English words and every other lexer token counts
  as one word. Our additions, not in the leaderboard: Czech and Dutch use their own Punkt models, Ukrainian uses
  Russian (NLTK has no Ukrainian); agent bodies and tool definitions use the JSON lexer when the text parses as a JSON
  object or array, else English .
- `compute_zipf_metrics(counter, vocab_size)`: tokenizer_evaluate.py lines 619-746, without freq_auc, freq_slope and
  freq_power_law (they need scipy and are out of scope, not used here).
- `detect_vocab_prefix`, `detect_near_duplicated_tokens`: lines 211-441, without the verbose printing and the
  per-step group dictionaries (counts only). `filtered_vocab(tok)` is our version of
  `get_filtered_vocab_and_remove_special_tokens` for a `tokenizers.Tokenizer`: the raw vocabulary minus added tokens
  whose content is not whitespace.
"""
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402

sys.dont_write_bytecode = True
NLTK_DATA = K.DATA / "nltk-data-punkt_tab"
LANGS_NLTK = {"en": "english", "pt": "portuguese", "it": "italian", "pl": "polish", "de": "german", "es": "spanish",
              "fr": "french", "ru": "russian",
              # ours, not in the leaderboard list
              "cs": "czech", "nl": "dutch", "uk": "russian"}
CODE_LEXERS = {"py": "python", "js": "javascript", "ts": "typescript", "java": "java", "c": "c", "cpp": "cpp",
               "go": "go", "rs": "rust", "sh": "bash", "md": "markdown", "json": "json",
               # benchmark file names
               "python": "python", "javascript": "javascript", "typescript": "typescript", "c++": "cpp",
               "rust": "rust", "shell": "bash", "markdown": "markdown", "lua": "lua", "html": "html", "css": "css",
               "sql": "sql", "php": "php", "dockerfile": "docker", "tex": "tex"}
_nltk = None


def _word_tokenize():
    global _nltk
    if _nltk is None:
        import nltk
        nltk.data.path.insert(0, str(NLTK_DATA))
        _nltk = nltk.word_tokenize
    return _nltk


def nl_words(text, lang="en"):
    return _word_tokenize()(text, LANGS_NLTK[lang])


_NL_PARENTS = None


def _is_natural_language_like(tok_type):
    global _NL_PARENTS
    if _NL_PARENTS is None:
        from pygments.token import Token
        _NL_PARENTS = {Token.Comment, Token.Literal.String, Token.Text, Token.Generic.Heading,
                       Token.Generic.Subheading, Token.Generic.Emph, Token.Generic.Strong, Token.Generic.Output,
                       Token.Generic.Error, Token.Generic.Traceback}
    return any(tok_type in p for p in _NL_PARENTS)


def pygments_tokenize(code, language):
    from pygments import lex
    from pygments.lexers import get_lexer_by_name
    lexer = get_lexer_by_name(language, stripnl=True, stripall=True)
    result = []
    for tok_type, value in lex(code, lexer):
        if _is_natural_language_like(tok_type):
            result.extend(nl_words(value, "en"))
        else:
            result.append(value)
    return [t for t in result if t.strip() != ""]


def is_json_document(text):
    s = text.lstrip()
    if not s[:1] in ("{", "["):
        return False
    try:
        json.loads(text)
        return True
    except (ValueError, RecursionError):
        return False


def word_count(text, lang):
    """lang: a LANGS_NLTK key, a CODE_LEXERS key, or `agent` (JSON lexer for JSON documents, else English)."""
    if lang == "agent":
        return len(pygments_tokenize(text, "json")) if is_json_document(text) else len(nl_words(text, "en"))
    if lang in LANGS_NLTK:
        return len(nl_words(text, lang))
    return len(pygments_tokenize(text, CODE_LEXERS[lang]))


def compute_zipf_metrics(token_counter, vocab_size=None):
    """tokenizer_evaluate.compute_zipf_metrics without freq_auc / freq_slope / freq_power_law."""
    import numpy as np
    if not token_counter:
        return {}
    cardinality = len(token_counter)
    freq_cardinality_ratio = round(float(cardinality / vocab_size), 5) if vocab_size and vocab_size > 0 else 0.0
    freqs = np.array(sorted(token_counter.values(), reverse=True), dtype=np.float64)
    total = freqs.sum()
    probs = freqs / total
    freq_entropy = round(float(-np.sum(probs * np.log2(np.maximum(probs, 1e-30)))), 5)
    freq_renyi_entropy = round(float(1.0 / (1.0 - 3.0) * np.log2(np.sum(probs ** 3.0))), 5)
    freq_shannon_efficiency = round(float(freq_entropy / np.log2(cardinality)), 5) if cardinality > 1 else 0.0
    freq_renyi_efficiency = round(float(freq_renyi_entropy / np.log2(cardinality)), 5) if cardinality > 1 else 0.0
    freq_shannon_efficiency_full = (round(float(freq_entropy / np.log2(vocab_size)), 5)
                                    if vocab_size and vocab_size > 1 else 0.0)
    freq_renyi_efficiency_full = (round(float(freq_renyi_entropy / np.log2(vocab_size)), 5)
                                  if vocab_size and vocab_size > 1 else 0.0)
    n_probs = len(probs)
    start_i, end_i = int(n_probs * 0.03), int(n_probs * 0.83)
    if start_i >= end_i:
        start_i = max(0, end_i - 1)
    freq_percentile_freq = round(float(np.sum(probs[start_i:end_i])), 5)
    freq_hapax_count = int(np.sum(freqs == 1.0))
    freq_hapax_ratio = round(float(freq_hapax_count / cardinality), 5)
    cumulative = np.cumsum(freqs)
    freq_half_mass_count = int(np.searchsorted(cumulative, 0.5 * total) + 1)
    freq_90pct_mass_count = int(np.searchsorted(cumulative, 0.9 * total) + 1)
    freq_90pct_mass_ratio = round(float(freq_90pct_mass_count / vocab_size), 5) if vocab_size and vocab_size > 0 else 0.0
    sorted_f = np.sort(freqs)
    n = len(sorted_f)
    index = np.arange(1, n + 1, dtype=np.float64)
    freq_gini = round(float((2.0 * np.sum(index * sorted_f) / (n * sorted_f.sum())) - (n + 1.0) / n), 5)
    return {"freq_cardinality": int(cardinality), "freq_cardinality_ratio": freq_cardinality_ratio,
            "freq_entropy": freq_entropy, "freq_renyi_entropy": freq_renyi_entropy,
            "freq_shannon_efficiency": freq_shannon_efficiency, "freq_renyi_efficiency": freq_renyi_efficiency,
            "freq_shannon_efficiency_full": freq_shannon_efficiency_full,
            "freq_renyi_efficiency_full": freq_renyi_efficiency_full, "freq_percentile_freq": freq_percentile_freq,
            "freq_hapax_count": freq_hapax_count, "freq_hapax_ratio": freq_hapax_ratio,
            "freq_half_mass_count": freq_half_mass_count, "freq_90pct_mass_count": freq_90pct_mass_count,
            "freq_90pct_mass_ratio": freq_90pct_mass_ratio, "freq_gini": freq_gini}


POSSIBLE_PREFIXES = ["Ġ", chr(9601), "##", "</w>", "@@"]


def filtered_vocab(tok):
    """Raw vocabulary minus the added tokens that are not whitespace (leaderboard: special tokens removed)."""
    vocab = tok.get_vocab(with_added_tokens=True)
    special = {t.content for t in tok.get_added_tokens_decoder().values() if t.content.strip()}
    return {k: v for k, v in vocab.items() if k not in special}


def detect_vocab_prefix(vocab):
    prefixes = []
    for token_str in vocab:
        for prefix in POSSIBLE_PREFIXES:
            if prefix in token_str:
                prefixes.append(prefix)
    counts = Counter(prefixes)
    candidate = POSSIBLE_PREFIXES[0]
    for prefix in POSSIBLE_PREFIXES[1:]:
        if counts[prefix] > counts[candidate]:
            candidate = prefix
    if counts[candidate] < int(len(vocab) * 0.03):
        return None
    return candidate


def _normalize_for_nfkd_mn(text_token):
    if not text_token:
        return ""
    normalized = unicodedata.normalize("NFKD", text_token)
    return "".join(c for c in normalized if unicodedata.category(c) != "Mn")


def detect_near_duplicated_tokens(vocab_dict, detect_prefix=True, vocab_prefix=None):
    vocab_keys = sorted(list(vocab_dict.keys()))
    n_vocab = len(vocab_keys)
    if detect_prefix:
        vocab_prefix = detect_vocab_prefix(vocab_dict)
    s1 = set()
    s2, s3, s4, s5, s6 = (defaultdict(list) for _ in range(5))
    digits = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    for token in vocab_keys:
        original = str(token)
        rp = original
        if vocab_prefix in ["</w>", "@@"] and original.endswith(vocab_prefix):
            rp = original[:-len(vocab_prefix)]
        elif vocab_prefix and original.startswith(vocab_prefix):
            rp = original[len(vocab_prefix):]
        if len(rp.strip()) == 0:
            s1.add(original)
            continue
        s2[rp].append(original)
        rps = rp.strip()
        s3[rps].append(original)
        if rps[0] in digits and rps.isdigit():
            s4[rps[0]].append(original)
        rpsl = rps.lower()
        s5[rpsl].append(original)
        s6[_normalize_for_nfkd_mn(rpsl)].append(original)
    counted = set()

    def count_duplicates(mapping):
        count = 0
        for key, dups in mapping.items():
            if len(dups) > 1:
                canonical = None
                for t in dups:
                    if t not in counted:
                        if not canonical:
                            canonical = t
                        else:
                            counted.add(t)
                            count += 1
        return count

    c1 = 0
    if len(s1) > 1:
        lst = list(s1)
        c1 = len(s1) - 1
        counted.update(lst[1:])
    c2, c3, c4, c5, c6 = (count_duplicates(m) for m in (s2, s3, s4, s5, s6))
    total = c1 + c2 + c3 + c4
    plus_lower = total + c5
    plus_lower_norm = plus_lower + c6
    return {"n_vocab": n_vocab, "vocab_prefix": vocab_prefix,
            "count_by_step": {"s1_num_space_duplicates": c1, "s2_num_rprefix_duplicates": c2,
                              "s3_num_rprefix_strip_duplicates": c3, "s4_num_rprefix_strip_digit_duplicates": c4,
                              "s5_num_rprefix_strip_lower_duplicates": c5,
                              "s6_num_rprefix_strip_lower_normalized_duplicates": c6},
            "total_duplicates": total, "total_duplicates_plus_lower": plus_lower,
            "total_duplicates_plus_lower_norm": plus_lower_norm,
            "duplicates": total / n_vocab if n_vocab else 0,
            "duplicates_plus_lower": plus_lower / n_vocab if n_vocab else 0,  # the leaderboard's main field
            "duplicates_plus_lower_norm": plus_lower_norm / n_vocab if n_vocab else 0}
