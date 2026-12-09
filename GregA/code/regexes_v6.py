"""Pre-tokenizer regexes of GregA v6 (DESIGN.md decisions 17, 4).

Stage 2 (the regex in the final tokenizer.json):
  A  the upstream llama.cpp `raon` regex, verbatim (digits in groups of 3 from the right);
  B  the upstream `exaone-moe` regex, verbatim as llama.cpp holds it in `regex_exprs` (single digits);
  C  our own, the v5.2 pair (V5_STAGE1 / V5_STAGE2) without the JSON-escape rule; needs a llama.cpp patch.
  C2 C plus an escaped newline (`\\n`, `\\r\\n` as two-character escapes, e.g. inside JSON tool results) as a line
     boundary: isolated like a real newline.
  C3 C2 plus `/` and `\\` as superword boundaries: a slash or backslash run (with one optional leading space) starts a
     new piece that runs to the next whitespace, slash or digit, so a superword never crosses a path separator.
Stage 1 for A and B is the same regex without the multi-word letter runs; for C it is NL_STAGE1. For C2 and C3 stage 1
first splits with the stage-2 regex (`stage1_pre`), then with NL_STAGE1, so every stage-2 boundary is a stage-1
boundary by construction.

A and B are copied from upstream `src/llama-vocab.cpp` at 0a59041a (master, 2026-12-08); `upstream_regex_exprs()`
re-reads them from a llama.cpp checkout and the tests compare. llama.cpp keeps one regex per pre-type in
`regex_exprs` for both; for exaone-moe it rewrites the tokenizer.json `(?i:'s|...)` into `(?:'[sS]|...)`, and we use
that rewritten form in tokenizer.json too, so HF and llama.cpp run the same pattern (`(?i:)` would also match e.g.
`'ſ` and the Kelvin sign in Oniguruma, the case-folding equivalents that `[sS]` / `[kK]` do not).

`--digits` replaces the regex's own digit rule (`native` keeps it): r3 = groups of 3 from the right, r2 = groups of
2 from the right, single = one digit. Any regex that is not byte-identical to an upstream one needs a patch.

`TRAIN_NL_SPLIT` is applied only while training (both stages), after the stage regex: it cuts a newline run out of
a piece that also holds non-whitespace (the `[\\r\\n/]*` tail after punctuation in raon and exaone-moe), so no
token crosses a newline (decision 17). Whitespace-only pieces and pieces without a newline are unchanged by it,
and every learned token is then newline-free or whitespace-only, so encoding with the final regex alone gives the
same ids (checked by train_v6.py on a sample, and by the llama.cpp check).
"""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

UPSTREAM_COMMIT = "0a59041a37667478c8dd35f5b37ed264455372ef"
CJK = "[一-龥぀-ゟ゠-ヿ]"
_NCJK_LETTER = r"(?:(?![一-龥぀-ゟ゠-ヿ])\p{L})\p{M}*"
# Verbatim from llama-vocab.cpp @ 0a59041a, LLAMA_VOCAB_PRE_TYPE_RAON (the \u escapes are the literal characters)
RAON = (" ?[一-龥぀-ゟ゠-ヿ]+| ?(?:(?:(?![一-龥぀-ゟ゠-ヿ])\\p{L})"
        "\\p{M}*)+(?: (?:(?:(?![一-龥぀-ゟ゠-ヿ])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*"
        "(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
# Verbatim from llama-vocab.cpp @ 0a59041a, LLAMA_VOCAB_PRE_TYPE_EXAONE_MOE
EXAONE_MOE = ("(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*"
              "(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+")
UPSTREAM = {"raon": RAON, "exaone-moe": EXAONE_MOE}
PRETYPE_ENUM = {"raon": "LLAMA_VOCAB_PRE_TYPE_RAON", "exaone-moe": "LLAMA_VOCAB_PRE_TYPE_EXAONE_MOE"}

# the multi-word part of each stage-2 regex, removed for stage 1
_RAON_MULTI = "(?: " + "(?:" + _NCJK_LETTER + ")+)*"
_EXAONE_MULTI = r"(?: \p{L}\p{M}*)*"

DIGITS = {"r3": r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))", "r2": r"\p{N}{1,2}(?=(?:\p{N}{2})*(?!\p{N}))",
          "single": r"\p{N}"}
NATIVE_DIGITS = {"A": "r3", "B": "single", "C": "r3", "C2": "r3", "C3": "r3"}  # C: v5.2 used groups of 3 from the right
ESCAPED_NL = r"[^\S\r\n]*(?:(?:\\r)?\\n)+"
# a backslash that starts an escaped newline is left to ESCAPED_NL (else `/\\n` became one piece)
PATH_SEP = r"[^\S\r\n]?(?:/|\\(?!n|r\\n))+[^\s/\\\p{N}]*"
TRAIN_NL_SPLIT = r"\s*[\r\n]\s*"
NORMALIZER = {"A": "NFC", "B": None, "C": None, "C2": None, "C3": None}  # decision 3: A carries NFC (upstream raon applies it)
PRETYPE = {"A": "raon", "B": "exaone-moe", "C": None, "C2": None, "C3": None}
REGEXES = tuple(NATIVE_DIGITS)


def _replace_once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


# The GregA v5.2 regex pair (its JSON-escape rule left out), digit rule `\p{N}{1,3}` once in each.
V5_STAGE1 = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
             r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}|"
             r" ?[^\s\p{L}\p{N}]+|[^\S\r\n]*[\r\n]+|\s+(?!\S)|\s+")
V5_STAGE2 = r"[^\S\r\n]*[\r\n]+|\p{N}{1,3}|[^\S\r\n]+(?!\S)"


def _c_regex():
    return V5_STAGE1, V5_STAGE2


def variant(regex, digits="native"):
    """{stage1, stage2, digits, pretype, needs_patch, normalizer} of a regex variant A/B/C and digit rule."""
    assert regex in REGEXES and digits in ("native", *DIGITS)
    rule = NATIVE_DIGITS[regex] if digits == "native" else digits
    if regex == "A":
        s2 = RAON
        s1 = _replace_once(RAON, _RAON_MULTI, "")
        native = DIGITS["r3"]
        s1, s2 = (_replace_once(s, native, DIGITS[rule]) for s in (s1, s2))
    elif regex == "B":
        s2 = EXAONE_MOE
        s1 = _replace_once(EXAONE_MOE, _EXAONE_MULTI, "")
        s1, s2 = (_replace_once(s, "|" + DIGITS["single"] + "|", "|" + DIGITS[rule] + "|") for s in (s1, s2))
    else:
        s1, s2 = (_replace_once(s, r"\p{N}{1,3}", DIGITS[rule]) for s in _c_regex())
        if regex in ("C2", "C3"):  # newline rule first, then the escaped newline, then the rest
            nl = r"[^\S\r\n]*[\r\n]+|"
            s2 = _replace_once(s2, nl, nl + ESCAPED_NL + "|")
            if regex == "C3":
                d = DIGITS[rule] + "|"
                s2 = _replace_once(s2, d, d + PATH_SEP + "|")
    stage1_pre = s2 if regex in ("C2", "C3") else None
    pretype = PRETYPE[regex] if PRETYPE[regex] and s2 == UPSTREAM[PRETYPE[regex]] else None
    return {"regex": regex, "digits": rule, "stage1": s1, "stage2": s2, "stage1_pre": stage1_pre, "pretype": pretype,
            "needs_patch": pretype is None, "normalizer": NORMALIZER[regex],
            "train_nl_split": TRAIN_NL_SPLIT}


def _cpp_literal(body):
    """Decode a C++ string literal body (the escapes llama-vocab.cpp uses: \\\\, \\", \\uXXXX)."""
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c == "\\":
            n = body[i + 1]
            if n == "u":
                out.append(chr(int(body[i + 2:i + 6], 16)))
                i += 6
                continue
            out.append({"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}[n])
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def upstream_regex_exprs(llama_vocab_cpp):
    """{pretype: [regex, ...]} for raon and exaone-moe, parsed from `regex_exprs = {...}` in llama-vocab.cpp."""
    src = Path(llama_vocab_cpp).read_text(encoding="utf-8")
    out = {}
    for name, enum in PRETYPE_ENUM.items():
        m = re.search(r"case " + enum + r":\s*regex_exprs = \{(.*?)\};", src, re.S)
        assert m, enum
        exprs = []
        for line in m.group(1).splitlines():
            line = line.strip()
            if line.startswith('"'):
                exprs.append(_cpp_literal(line.rstrip(",")[1:-1]))
        out[name] = exprs
    return out
