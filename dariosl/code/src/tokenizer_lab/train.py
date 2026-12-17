"""Trening tokenizera byte-level BPE na plikach tekstowych.

Co to jest BPE (Byte Pair Encoding)? Zaczynamy od pojedynczych bajtow tekstu
i wielokrotnie scalamy NAJCZESTSZA pare sasiadujacych kawalkow w jeden nowy
kawalek (token). Powtarzamy, az slownik osiagnie zadany rozmiar. Wiecej:
docs/lekcje/01-bpe-i-nfc-nfd.md.

Wazne zalozenia tego skryptu:
- BEZ normalizacji tekstu w tokenizerze. Dzieki temu decode(encode(x)) == x
  dla kazdego tekstu (odwracalnosc). Normalizacje (np. NFC) robimy PRZED
  tokenizerem, w przygotowaniu danych, i to jest osobna, jawna decyzja.
- Pretokenizer to wyrazenie regularne (regex), ktore tnie tekst na "slowa"
  zanim BPE zacznie scalac. Tokeny nie przekraczaja granic takich kawalkow.
- Zapisujemy tokenizer.json oraz config.json (parametry, wersje, sha256
  wejsc), zeby trening dalo sie powtorzyc i sprawdzic.

Uzycie:
    uv run python -m tokenizer_lab.train --input "data/raw/*.txt" \
        --vocab-size 64000 --pretokenizer llama3 --output artifacts/tok-64k
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import regex
import tokenizers
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

# ---------------------------------------------------------------------------
# Wzorce pretokenizera (regex).
#
# gpt2, cl100k i o200k NIE sa wpisane recznie: pobieramy je w momencie uruchomienia
# z biblioteki tiktoken (`tiktoken.get_encoding(nazwa)._pat_str`). Dzieki temu
# zrodlem prawdy jest oficjalny kod OpenAI, a nie moja pamiec. Wersje tiktoken
# zapisujemy w config.json.
#
# o200k (GPT-4o) ma \p{M} (znaki laczace, np. osobny akcent z NFD) w klasach liter.
# Prosto: dzieki temu litera + doklejony akcent zostaja w jednym "slowie", wiec
# tekst w NFD nie rozpada sie w miejscu akcentu. cl100k i gpt2 tego nie maja.
#
# UWAGA (znalezione testem): w cl100k fragment `\p{N}{1,3}+` jest zaborczym powtorzeniem
# ograniczonym. W Oniguruma (silnik HF tokenizers) `{1,3}+` NIE jest zaborcze, tylko
# "powtorz grupe {1,3} jeszcze raz lub wiecej", wiec cyfry przestaja byc ciete po 3
# (1234567 zostaje jednym kawalkiem, a w tiktoken to 123|456|7). Dlatego dla wzorcow z
# tiktoken tlumaczymy `X{m,n}+` na grupe atomowa `(?>X{m,n})`, ktora znaczy to samo
# w obu silnikach. Wzorzec zrodlowy i przetlumaczony zapisujemy w config.json.
# `cl100k-raw` to wzorzec BEZ tlumaczenia, tylko do demonstracji tego bledu.
#
# llama3 i custom-pl sa wpisane recznie (tiktoken ich nie ma).
# TODO weryfikacji: wzorzec llama3 porownac znak po znaku ze zrodlem Meta
# (repo meta-llama/llama3, plik llama/tokenizer.py, pat_str).
# Oznaczenia: \p{L} litera, \p{N} cyfra, \p{M} znak laczacy, \s bialy znak.
# Kwantyfikatory z plusem (?+, ++) sa "zaborcze": nie oddaja dopasowanego tekstu.
# ---------------------------------------------------------------------------

TIKTOKEN_NAMES = {
    "gpt2": "gpt2",
    "cl100k": "cl100k_base",
    "o200k": "o200k_base",
    "cl100k-raw": "cl100k_base",  # tylko demonstracja bledu, bez tlumaczenia
}
RAW_NAMES = {"cl100k-raw"}

# Atom (\p{N}, \x, [klasa], kropka) po ktorym stoi ograniczone powtorzenie z plusem.
_BOUNDED_POSSESSIVE = re.compile(
    r"(\\[pP]\{[^}]*\}|\\.|\[(?:\\.|[^\]\\])*\]|\.)(\{\d+(?:,\d*)?\})\+"
)


def translate_possessive(pattern: str) -> str:
    """Zamienia `X{m,n}+` na `(?>X{m,n})` (grupa atomowa, to samo znaczenie)."""
    return _BOUNDED_POSSESSIVE.sub(r"(?>\1\2)", pattern)

LOCAL_PATTERNS: dict[str, str] = {
    # Llama 3: podobny do cl100k, ale skrocenia bez wymogu apostrofu na poczatku
    # grupy i nowe linie laczone w jeden kawalek. TODO weryfikacji ze zrodlem (Meta).
    "llama3": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
    # Wlasny wariant pod polski (nasza propozycja, nie cudzy wzorzec):
    # jak llama3, ale slowo to litery ORAZ znaki laczace [\p{L}\p{M}], zeby
    # tekst w NFD (litera + osobny akcent) nie rozpadal sie na kawalki
    # w miejscu akcentu. Bez skrocen angielskich - w polskim ich nie ma.
    # TODO: to jest hipoteza do zmierzenia, nie gotowe rozwiazanie.
    "custom-pl": (
        r"[^\r\n\p{L}\p{N}\p{M}]?[\p{L}\p{M}]+"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}\p{M}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
}

PATTERN_NAMES = sorted(set(TIKTOKEN_NAMES) | set(LOCAL_PATTERNS))


def get_source_pattern(name: str) -> str:
    """Wzorzec zrodlowy: z tiktoken (bez zmian) albo lokalny."""
    if name in TIKTOKEN_NAMES:
        import tiktoken

        return tiktoken.get_encoding(TIKTOKEN_NAMES[name])._pat_str
    return LOCAL_PATTERNS[name]


def get_pattern(name: str) -> str:
    """Wzorzec do uzycia w HF tokenizers (dla tiktoken: po tlumaczeniu zaborczych)."""
    src = get_source_pattern(name)
    if name in TIKTOKEN_NAMES and name not in RAW_NAMES:
        return translate_possessive(src)
    return src


DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def tiktoken_version() -> str:
    import tiktoken

    return tiktoken.__version__


def sha256_file(path: Path) -> str:
    """Suma kontrolna pliku (identyfikuje dokladnie te dane, na ktorych trenowano)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def expand_inputs(patterns: list[str]) -> list[Path]:
    """Rozwija sciezki i wzorce glob na posortowana liste unikalnych plikow."""
    found: set[Path] = set()
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        found.update(Path(m) for m in matches if Path(m).is_file())
    return sorted(found)


def build_special_tokens(extra: list[str] | None, reserved: int) -> list[str]:
    """Lista tokenow specjalnych: podane (albo domyslne) plus N zarezerwowanych.

    Zarezerwowane (<|reserved_0|> ...) to puste miejsca na przyszlosc: pozniej
    mozna nadac im znaczenie bez zmiany rozmiaru slownika i embeddingow.
    """
    base = list(DEFAULT_SPECIAL_TOKENS if extra is None else extra)
    base += [f"<|reserved_{i}|>" for i in range(reserved)]
    if len(set(base)) != len(base):
        raise ValueError("Tokeny specjalne nie moga sie powtarzac")
    return base


def build_pretokenizer(name: str, pattern: str | None = None) -> pre_tokenizers.PreTokenizer:
    """Regex tnie tekst na kawalki, potem ByteLevel zamienia bajty na znaki.

    use_regex=False: ByteLevel nie dokłada własnego regexu GPT-2, bo ciecie
    robi nasz wzorzec. add_prefix_space=False: nie doklejamy spacji do
    poczatku tekstu (inaczej tekst nie bylby odwracalny 1:1).
    """
    if pattern is None:  # jawny wzorzec pozwala budowac pochodne (np. superbpe.py)
        pattern = get_pattern(name)
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )


def preview_split(name: str, text: str) -> list[str]:
    """Pokazuje, jak wzorzec tnie tekst (biblioteka `regex`, do podgladu i testow).

    Uwaga: tokenizers uzywa silnika Oniguruma, a tu jest modul `regex`.
    Zgodnosc obu sprawdza tests/test_pretokenizer_equivalence.py.
    """
    return regex.findall(get_source_pattern(name), text)


def train_tokenizer(
    files: list[Path],
    vocab_size: int,
    pretokenizer: str,
    special_tokens: list[str],
    min_frequency: int = 2,
    pattern: str | None = None,
    max_token_length: int | None = None,
) -> Tokenizer:
    """Trenuje byte-level BPE. vocab_size liczy tez 256 bajtow i tokeny specjalne.

    `pattern` (opcjonalnie) zastepuje wzorzec nazwany w `pretokenizer`; `max_token_length`
    ogranicza dlugosc tokenu w bajtach (w byte-level jeden znak alfabetu = jeden bajt)."""
    if vocab_size < 256 + len(special_tokens):
        raise ValueError("vocab_size mniejszy niz 256 bajtow + tokeny specjalne")
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = None  # celowo: brak normalizacji = pelna odwracalnosc
    tok.pre_tokenizer = build_pretokenizer(pretokenizer, pattern)
    tok.decoder = decoders.ByteLevel()
    extra = {} if max_token_length is None else {"max_token_length": max_token_length}
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
        **extra,
    )
    tok.train([str(f) for f in files], trainer)
    return tok


def write_outputs(
    tok: Tokenizer,
    out_dir: Path,
    files: list[Path],
    args_summary: dict,
) -> dict:
    """Zapisuje tokenizer.json i config.json (parametry + sha256 wejsc)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    tok.save(str(tok_path))
    config = {
        **args_summary,
        "actual_vocab_size": tok.get_vocab_size(),
        "tokenizers_version": tokenizers.__version__,
        "pretokenizer_pattern_source": get_source_pattern(args_summary["pretokenizer"]),
        "pretokenizer_pattern": get_pattern(args_summary["pretokenizer"]),
        "tiktoken_version": tiktoken_version(),
        "inputs": [
            {"path": str(f), "bytes": f.stat().st_size, "sha256": sha256_file(f)}
            for f in files
        ],
        "tokenizer_json_sha256": sha256_file(tok_path),
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Trening byte-level BPE (HF tokenizers).")
    p.add_argument("--input", nargs="+", required=True, help="pliki tekstowe albo wzorce glob")
    p.add_argument("--vocab-size", type=int, required=True, help="docelowy rozmiar slownika")
    p.add_argument("--pretokenizer", choices=PATTERN_NAMES, default="llama3")
    p.add_argument(
        "--special-tokens",
        nargs="*",
        default=None,
        help=f"tokeny specjalne (domyslnie {' '.join(DEFAULT_SPECIAL_TOKENS)})",
    )
    p.add_argument("--reserved", type=int, default=16, help="ile zarezerwowanych tokenow dodac")
    p.add_argument("--min-frequency", type=int, default=2, help="minimalna czestosc pary do scalenia")
    p.add_argument("--output", type=Path, required=True, help="katalog wyjsciowy")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    files = expand_inputs(args.input)
    if not files:
        print("Brak plikow wejsciowych dla podanych sciezek/wzorcow.", file=sys.stderr)
        return 2
    specials = build_special_tokens(args.special_tokens, args.reserved)
    tok = train_tokenizer(files, args.vocab_size, args.pretokenizer, specials, args.min_frequency)
    config = write_outputs(
        tok,
        args.output,
        files,
        {
            "vocab_size": args.vocab_size,
            "pretokenizer": args.pretokenizer,
            "special_tokens": specials,
            "min_frequency": args.min_frequency,
        },
    )
    print(
        f"Zapisano {args.output}/tokenizer.json: slownik {config['actual_vocab_size']} "
        f"(zadany {args.vocab_size}), plikow wejsciowych: {len(files)}"
    )
    if config["actual_vocab_size"] < args.vocab_size:
        print(
            "Uwaga: slownik mniejszy niz zadany - korpus za maly, zeby wybrac tyle scalen "
            "(przy min-frequency).",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
