"""Word count of a session's content: the denominator of fertility, the same for every chat format.

Ported from the Multilingual Tokenizer Leaderboard (Space `eduagarcia/multilingual-tokenizer-leaderboard` @
a2366b928f337b0cbc68d8dc029d5d5f141bc6ff, `tokenizer_evaluate.py`, docs "Word Count Functions"), the `agent` case
of GregA's `code/leaderboard_v6.py`: a text that parses as a JSON object or array is split by the pygments JSON lexer
(strings tokenized as English words, every other lexer token one word); any other text by NLTK `word_tokenize` for
English. NLTK `punkt_tab` is downloaded on first use into the cache and checked against its SHA-256.
"""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

PUNKT_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"  # tokenizers/punkt_tab.zip
_word_tokenize = None
_nl_parents = None


def setup(cache):
    """Download NLTK punkt_tab into cache/nltk (once), check it, and make NLTK read it from there."""
    global _word_tokenize
    import nltk
    d = Path(cache) / "nltk"
    z = d / "tokenizers" / "punkt_tab.zip"
    if not z.exists():
        shutil.rmtree(d / "tokenizers" / "punkt_tab", ignore_errors=True)  # else nltk sees it installed
        assert nltk.download("punkt_tab", download_dir=str(d), quiet=True), "nltk.download punkt_tab failed"
    got = hashlib.sha256(z.read_bytes()).hexdigest()
    assert got == PUNKT_SHA256, f"{z}: sha256 {got} != pinned {PUNKT_SHA256}"
    shutil.rmtree(d / "tokenizers" / "punkt_tab", ignore_errors=True)  # what NLTK reads comes from the checked zip
    with zipfile.ZipFile(z) as f:
        f.extractall(d / "tokenizers")
    nltk.data.path.insert(0, str(d))
    _word_tokenize = nltk.word_tokenize


def nl_words(text):
    assert _word_tokenize is not None, "call words.setup(cache) first"
    return _word_tokenize(text, "english")


def _natural_language_like(tok_type):
    global _nl_parents
    if _nl_parents is None:
        from pygments.token import Token
        _nl_parents = {Token.Comment, Token.Literal.String, Token.Text, Token.Generic.Heading,
                       Token.Generic.Subheading, Token.Generic.Emph, Token.Generic.Strong, Token.Generic.Output,
                       Token.Generic.Error, Token.Generic.Traceback}
    return any(tok_type in p for p in _nl_parents)


def json_words(text):
    from pygments import lex
    from pygments.lexers import get_lexer_by_name
    out = []
    for tok_type, value in lex(text, get_lexer_by_name("json", stripnl=True, stripall=True)):
        if _natural_language_like(tok_type):
            out.extend(nl_words(value))
        else:
            out.append(value)
    return [t for t in out if t.strip() != ""]


def is_json_document(text):
    s = text.lstrip()
    if s[:1] not in ("{", "["):
        return False
    try:
        json.loads(text)
        return True
    except (ValueError, RecursionError):
        return False


def word_count(text):
    return len(json_words(text)) if is_json_document(text) else len(nl_words(text))


def session_words(messages, tools):
    """Words of the session content (system prompt, user / assistant / tool texts, tool-call arguments, tool
    definitions), counted once per session."""
    from formats import arguments, hf_tools
    texts = [m.get("content") or "" for m in messages]
    for m in messages:
        for c in m.get("tool_calls") or []:
            texts.append(json.dumps(arguments(c["arguments"]), ensure_ascii=False))
    texts += [json.dumps(t["function"], ensure_ascii=False) for t in hf_tools(tools)]
    return sum(word_count(t) for t in texts if t)
