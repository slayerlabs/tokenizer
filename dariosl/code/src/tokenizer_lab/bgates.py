"""Bramki B v0.2: granice nowej linii, wciecia i limity superwordow (dopelnienie `tokenizer-gates`).

  B1  nowa linia nie jest sklejona z interpunkcja ani innym widocznym znakiem: zaden zwykly token nie
      zawiera jednoczesnie znaku nowej linii i znaku niebialego;
  B2  brak tokenow z wcieciem: zaden zwykly token nie zawiera nowej linii z doklejonymi spacjami lub tabami, po
      ktorych jest tresc albo koniec tokenu (puste linie ze spacjami, np. "\\n    \\n", to nie wciecie);
  S   superwordy (tokeny etapu 2, wg `config.json` obok pliku): bez nowej linii, bez wciecia (nowa linia + biale znaki),
      bez 2 i wiecej spacji pod rzad (reguly dotycza superwordow z trescia; superwordy z samych bialych znakow,
      np. "\\n\\n", licza sie osobno w `whitespace_only`), najwyzej `--max-chars` znakow (48) i `--max-parts` tokenow bazy
      (limit liczb tokenow bazy jest liczony zawsze; porazka tylko, gdy podano `--max-parts`).
  R   round-trip bezstratny na probce tekstow (nowe linie, wciecia, CRLF, interpunkcja) - szybka kontrola, pelna jest w a).

Uzycie: tokenizer-bgates ARTEFAKT/tokenizer.json [--json-out wynik.json] [--max-parts 8]
Kod wyjscia 1 przy porazce B1, B2, S albo R.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

from .evaluate import bytes_to_unicode
from .superbpe import token_parts

# wciecie = nowa linia, potem spacje/taby, potem tresc albo koniec tokenu (pusta linia ze spacjami, np. "\n    \n", to nie wciecie)
NEWLINE_INDENT = re.compile(r"[\r\n][ \t\v\f]+(?:\S|\Z)")
TWO_SPACES = re.compile(r" {2,}")
NON_WS = re.compile(r"\S")
# ROSTRE (litera zasady zespolu): jakakolwiek nowa linia + biale znaki, bez wyjatku dla pustych linii i tokenow z samych bialych znakow
NEWLINE_INDENT_STRICT = re.compile(r"[\r\n][ \t\v\f]+")



# tryb nlruns: dozwolone tokeny z samych znakow \r i \n (co najmniej 2), np. "\n\n" czy "\r\n\r\n" (przerwy akapitow)
NL_RUN = re.compile(r"[\r\n]{2,}")


def is_nl_run(text: str) -> bool:
    return bool(NL_RUN.fullmatch(text))


def strict_ws_violation(text: str, allow_nlruns: bool = False) -> bool:
    """Prawda, gdy tekst superwordu lamie litere zasady zespolu (ten sam test co liczniki ROSTRE w `check`):
    nowa linia, nowa linia + biale znaki (wciecie) albo ciag 2+ spacji.
    `allow_nlruns`: wyjatek dla tokenow z samych znakow nowej linii (min. 2); reszta bez zmian."""
    if allow_nlruns and is_nl_run(text):
        return False
    return bool(re.search(r"[\r\n]", text) or NEWLINE_INDENT_STRICT.search(text) or TWO_SPACES.search(text))


ROUNDTRIP_SAMPLES = [
    "end.\nNext line", "a,\n\n  b", "def f(x):\n    return x\n", "x = 1;\r\n\ty = 2;\r\n", "\n\n\n", "  \n  ", "wiersz.\n",
    "{\n  \"a\": [1, 2],\n  \"b\": null\n}\n", "- item\n  - nested\n", "zażółć gęślą jaźń\n\ttab",
]


def regular_token_texts(tok: Tokenizer, special_ids: set[int]) -> list[tuple[int, str]]:
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    out = []
    for s, i in tok.get_vocab().items():
        if i in special_ids:
            continue
        try:
            out.append((i, bytes(u2b[c] for c in s).decode("utf-8")))
        except (KeyError, UnicodeDecodeError):
            out.append((i, bytes(u2b[c] for c in s if c in u2b).decode("utf-8", errors="replace")))
    return out


def check(tokenizer_path: Path, max_parts: int | None = None, max_chars: int = 48, allow_nlruns: bool = False) -> dict:
    """Wynik z dwoma poziomami: `pass` wg wersji ze zwolnieniem pustych linii i tokenow z samych bialych znakow,
    oraz liczniki ROSTRE (`b2_strict_count`, `superwords.strict_counts_incl_whitespace_only`) wg litery zasady zespolu."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    cfg_path = tokenizer_path.parent / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else None
    special = {int(k) for k in cfg["special_ids"]} if cfg else {t["id"] for t in json.loads(tok.to_str())["added_tokens"]}
    texts = regular_token_texts(tok, special)

    b1 = [(i, t) for i, t in texts if re.search(r"[\r\n]", t) and NON_WS.search(t)]
    b2 = [(i, t) for i, t in texts if NEWLINE_INDENT.search(t)]
    b2_strict = [(i, t) for i, t in texts if NEWLINE_INDENT_STRICT.search(t)]
    res = {
        "tokenizer": str(tokenizer_path),
        "b2_strict_count": {"count": len(b2_strict), "examples": [t for _, t in b2_strict[:6]],
                            "note": "litera zasady: kazda nowa linia z doklejonymi spacjami/tabami, tez puste linie ze spacjami; tylko raport (chyba ze --strict)"},
        "b1_newline_glued": {"count": len(b1), "examples": [t for _, t in b1[:8]], "pass": not b1},
        "b2_indent_tokens": {"count": len(b2), "examples": [t for _, t in b2[:8]], "pass": not b2},
    }

    if cfg and cfg.get("scope") != "none":
        model = json.loads(tok.to_str())["model"]
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        nb = cfg["n_base_merges"]
        parts = token_parts(merges, nb)
        by_text = dict(texts)
        vocab = tok.get_vocab()
        bad: dict[str, list] = {"newline": [], "indent": [], "two_spaces": [], "too_long": []}
        strict = {"newline": 0, "indent": 0, "two_spaces": 0}  # liczone tez dla superwordow z samych bialych znakow
        strict_allow = {"newline": 0, "indent": 0, "two_spaces": 0}  # to samo bez czystych ciagow nowych linii (tryb nlruns)
        nl_runs = 0
        ws_only = 0
        over_parts = []
        dist: dict[int, int] = {}
        for a, b in merges[nb:]:
            sid = vocab[a + b]
            t = by_text.get(sid, "")
            nl_run = is_nl_run(t)
            nl_runs += nl_run
            for key, hit in (("newline", bool(re.search(r"[\r\n]", t))), ("indent", bool(NEWLINE_INDENT_STRICT.search(t))),
                             ("two_spaces", bool(TWO_SPACES.search(t)))):
                strict[key] += hit
                strict_allow[key] += hit and not nl_run
            if not NON_WS.search(t):
                ws_only += 1
            else:
                if re.search(r"[\r\n]", t):
                    bad["newline"].append(t)
                if NEWLINE_INDENT.search(t):
                    bad["indent"].append(t)
                if TWO_SPACES.search(t):
                    bad["two_spaces"].append(t)
            if len(t) > max_chars:
                bad["too_long"].append(t)
            p = parts[a + b]
            dist[p] = dist.get(p, 0) + 1
            if p > 8:
                over_parts.append((p, t))
        ok = not any(bad.values()) and (max_parts is None or not [1 for p, _ in over_parts if p > max_parts]
                                       and max(dist, default=0) <= max_parts)
        res["superwords"] = {
            "count": len(merges) - nb, "violations": {k: {"count": len(v), "examples": v[:5]} for k, v in bad.items()},
            "whitespace_only": ws_only, "strict_counts_incl_whitespace_only": strict,
            "nl_run_superwords": nl_runs, "strict_counts_allowing_nlruns": strict_allow, "parts_distribution": {str(k): dist[k] for k in sorted(dist)},
            "over_8_parts": len(over_parts), "over_8_examples": [t for _, t in over_parts[:5]],
            "max_parts_limit": max_parts, "max_chars_limit": max_chars, "pass": ok,
        }
    else:
        res["superwords"] = {"pass": True, "note": "brak config.json albo scope none: pominieto"}

    prev = tok.encode_special_tokens
    tok.encode_special_tokens = True
    try:
        fails = [s for s in ROUNDTRIP_SAMPLES if tok.decode(tok.encode(s, add_special_tokens=False).ids) != s]
    finally:
        tok.encode_special_tokens = prev
    res["roundtrip_samples"] = {"failed": fails, "pass": not fails}
    res["pass"] = all(res[k]["pass"] for k in ("b1_newline_glued", "b2_indent_tokens", "superwords", "roundtrip_samples"))
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Bramki B v0.2 (nowa linia, wciecie, superwordy).")
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--max-parts", type=int, default=None, help="porazka, gdy superword ma wiecej tokenow bazy")
    p.add_argument("--max-chars", type=int, default=48)
    p.add_argument("--strict", action="store_true", help="porazka tez wg litery zasady (puste linie ze spacjami i superwordy z samych bialych znakow licza sie)")
    p.add_argument("--strict-allow-nlruns", action="store_true",
                   help="z --strict: superwordy z samych znakow nowej linii (min. 2, np. \"\\n\\n\") nie licza sie jako naruszenie")
    a = p.parse_args(argv)
    res = check(a.tokenizer, a.max_parts, a.max_chars)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sw = res["superwords"]
    counts_key = "strict_counts_allowing_nlruns" if a.strict_allow_nlruns else "strict_counts_incl_whitespace_only"
    strict_bad = res["b2_strict_count"]["count"] + sum(sw.get(counts_key, {}).values())
    if a.strict and strict_bad:
        res["pass"] = False
        res["strict_failed"] = strict_bad
        res["strict_allow_nlruns"] = a.strict_allow_nlruns
    if a.json_out:
        a.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"ROSTRE (litera zasady): B2 {res['b2_strict_count']['count']}, superwordy {sw.get('strict_counts_incl_whitespace_only', '-')}", file=sys.stderr)
    print(f"B1 {res['b1_newline_glued']['count']} | B2 {res['b2_indent_tokens']['count']} | "
          f"superwordy >8 tokenow bazy: {sw.get('over_8_parts', '-')} | S {'OK' if sw['pass'] else 'PORAZKA'} | "
          f"round-trip {'OK' if res['roundtrip_samples']['pass'] else 'PORAZKA'} | "
          f"{'OK' if res['pass'] else 'PORAZKA'}", file=sys.stderr)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
