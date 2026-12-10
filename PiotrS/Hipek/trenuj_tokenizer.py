# -*- coding: utf-8 -*-
"""Szkielet treningu tokenizerów pl/eng dla nowego modelu (~4.2B).

Cel (teza do obrony, patrz spotkanie):
  1. Byte fallback  -> zero nieznanych tokenów, odporność na kod/cyfry/emoji/obce skrypty.
  2. Rebalans korpusu PL/EN -> to pokrętło, NIE konsekwencja wag pretreningu.
  3. Większy słownik (64k–100k) -> dla 4.2B embedding jest relatywnie tańszy niż dla 1B.

Macierz wariantów do wytrenowania (porównuj przy stałym |V|!):
  A. BPE 32k, bez fallbacku            -> kontrola = reprodukcja "v7"
  B. BPE 32k, byte fallback            -> A vs B = czysty efekt fallbacku
  C. BPE 64k, byte fallback, rebalans  -> B vs C = efekt większego słownika
  D. Unigram 64k, byte fallback, rebalans -> C vs D = algorytm (BPE vs Unigram)

Uwagi metodologiczne (arXiv):
  - BPB/kompresja zależy od |V| i słabo koreluje z downstream — nie porównuj
    fertility między różnymi rozmiarami słownika jako "lepszy/gorszy"
    (Schaeffer & Koyejo 2026, arXiv:2611.04215).
  - Dawanie językowi większego udziału w korpusie tokenizera NIE zawsze pomaga
    (Meister et al. 2026, arXiv:2610.12144) — rebalans trzeba zweryfikować
    pomiarem, nie przyjąć z góry.
  - Właściwą główną metryką jest sonda downstream (mały LM, iso-compute)
    (Lotz et al. 2025, arXiv:2506.03101) — patrz TODO w ewaluuj_tokenizer.py.

Przykłady uruchomienia (z poziomu katalogu tokenizer/):

  # A. kontrola = reprodukcja v7
  python trenuj_tokenizer.py --alg bpe --vocab-size 32768 \
      --pl "../dane/pl/*.txt" --en "../dane/en/*.txt" \
      --pl-weight 0.82 --en-weight 0.18 \
      --out tokenizery/bpe_32k_nofallback.json

  # B. fallback
  python trenuj_tokenizer.py --alg bpe --vocab-size 32768 --byte-fallback \
      --pl "../dane/pl/*.txt" --en "../dane/en/*.txt" \
      --pl-weight 0.82 --en-weight 0.18 \
      --out tokenizery/bpe_32k_fallback.json

  # C. większy słownik + rebalans (przykładowy 0.5/0.5 — zweryfikuj pomiarem)
  python trenuj_tokenizer.py --alg bpe --vocab-size 65536 --byte-fallback \
      --pl "../dane/pl/*.txt" --en "../dane/en/*.txt" \
      --pl-weight 0.5 --en-weight 0.5 \
      --out tokenizery/bpe_64k_fallback.json

  # D. unigram
  python trenuj_tokenizer.py --alg unigram --vocab-size 65536 --byte-fallback \
      --pl "../dane/pl/*.txt" --en "../dane/en/*.txt" \
      --pl-weight 0.5 --en-weight 0.5 \
      --out tokenizery/unigram_64k_fallback.json
"""
from __future__ import annotations

import argparse
import random

from tokenizers import Tokenizer
from tokenizers import models, pre_tokenizers, decoders, trainers, normalizers

from korpus import iter_docs

# Dodane tokeny specjalne. v7 ma tylko <|endoftext|>; dodaj tu <|pad|>, <|bos|> itd.,
# gdy protokół treningu modelu ich wymaga.
SPECJALNE = ["<|endoftext|>"]

# Regex cl100k (styl GPT-4): grupuje cyfry w kawałki po 1-3 (zamiast całych
# ciągów jak GPT-2), co lepiej komponuje długie liczby/ID/timestampy.
CL100K_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"""
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


def ustaw_pretokenizer(tok, regex_mode):
    """Pretokenizer: "gpt2" (ByteLevel domyślny) albo "cl100k" (Split + ByteLevel)."""
    if regex_mode == "cl100k":
        from tokenizers import Regex
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(CL100K_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    else:
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)


def stream_ze_wagami(pl_iter, en_iter, w_pl, w_en, budzet_znakow, rng):
    """Losuje dokument PL/EN proporcjonalnie do wag, aż do ``budzet_znakow``.

    Gdy jeden język się wyczerpie, dalsze dokumenty losuje z pozostałych.
    Wagi interpretowane względnie: (0.82, 0.18) == (82, 18).
    """
    iteratory = {"pl": pl_iter, "en": en_iter}
    wagi = {"pl": w_pl, "en": w_en}
    zuzyto = 0
    while zuzyto < budzet_znakow:
        lang = rng.choices(list(wagi), weights=list(wagi.values()), k=1)[0]
        doc = next(iteratory[lang], None)
        if doc is None:
            del wagi[lang]          # język się wyczerpał — wykluczamy z losowania
            if not wagi:
                break
            continue
        zuzyto += len(doc)
        yield doc


def trenuj(alg, stream, vocab_size, byte_fallback, min_frequency, normalization="nfkc", regex_mode="gpt2"):
    """Buduje i trenuje tokenizer (byte-level) na strumieniu dokumentów.

    ``normalization``: "none" (jak v7 — tekst NFD rozbija diakrytyki na więcej
    tokenów), "nfc" (tylko złożenie kanoniczne) albo "nfkc" (domyślne — złożenie
    kanoniczne + zgodność, standard SentencePiece).
    ``regex_mode``: "gpt2" (domyślny regex ByteLevel) albo "cl100k" (cyfry 1-3).
    """
    if alg == "bpe":
        # unk_token=None + byte_fallback to setup w stylu GPT-4/o200k.
        # ByteLevel pokrywa wszystkie 256 bajtów, więc "unk" nie występuje.
        tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=byte_fallback, fuse_unk=False))
        ustaw_pretokenizer(tok, regex_mode)
        tok.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECJALNE,
            min_frequency=min_frequency,
            show_progress=True,
        )
    elif alg == "unigram":
        # Unigram z byte_fallback wymaga tokenu <unk> jako kotwicy unk_id —
        # bez niego tokenizer pada z "unk_id is missing". Sam fallback i tak
        # rozkłada nieznane znaki na bajty, więc <unk> to tylko siatka
        # bezpieczeństwa. Przy byte_fallback=False <unk> jest faktycznie
        # używany dla nieznanych znaków (to ma sens dla unigramu bez fallbacku).
        tok = Tokenizer(models.Unigram(byte_fallback=byte_fallback))
        ustaw_pretokenizer(tok, regex_mode)
        tok.decoder = decoders.ByteLevel()
        tr = trainers.UnigramTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECJALNE + ["<unk>"],
            unk_token="<unk>",
            show_progress=True,
        )
    else:
        raise ValueError(f"nieznany algorytm: {alg} (dostępne: bpe, unigram)")

    # Normalizacja Unicode: bez niej tekst NFD (diakrytyki rozłożone, z PDF/Mac)
    # daje dużo więcej tokenów dla tego samego słowa — np. "zażółć" raz jako 3,
    # raz jako 11 tokenów. NFKC składa je do formy kanonicznej.
    if normalization != "none":
        tok.normalizer = normalizers.NFKC() if normalization == "nfkc" else normalizers.NFC()

    tok.train_from_iterator(stream, trainer=tr)
    return tok


def main():
    ap = argparse.ArgumentParser(
        description="Trening tokenizera byte-level (BPE lub Unigram) pl/eng.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--alg", choices=["bpe", "unigram"], default="bpe")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--byte-fallback", action="store_true",
                    help="włącz byte fallback (unk_token=None); bez flagi = setup v7")
    ap.add_argument("--normalization", choices=["none", "nfc", "nfkc"], default="nfkc",
                    help="normalizacja Unicode: none = jak v7 (tekst NFD rozbija diakrytyki), "
                         "nfc = złożenie kanoniczne, nfkc = złożenie + zgodność (standard)")
    ap.add_argument("--regex", choices=["gpt2", "cl100k"], default="gpt2",
                    help="regex pretokenizera: gpt2 (domyślny) albo cl100k (cyfry w kawałki 1-3)")
    ap.add_argument("--pl", nargs="*", default=[], metavar="WZORZEC",
                    help="wzorce glob do korpusu PL")
    ap.add_argument("--en", nargs="*", default=[], metavar="WZORZEC",
                    help="wzorce glob do korpusu EN")
    ap.add_argument("--pl-weight", type=float, default=0.82)
    ap.add_argument("--en-weight", type=float, default=0.18)
    ap.add_argument("--budget", type=int, default=2_000_000_000,
                    help="maks. liczba znaków do wytrenowania tokenizera")
    ap.add_argument("--min-frequency", type=int, default=2,
                    help="próg częstości merge'u (tylko BPE)")
    ap.add_argument("--out", required=True, help="ścieżka wyjściowego tokenizer.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.pl and not args.en:
        ap.error("podaj co najmniej jeden wzorzec --pl lub --en")

    random.seed(args.seed)
    rng = random.Random(args.seed)

    stream = stream_ze_wagami(
        iter_docs(args.pl),
        iter_docs(args.en),
        args.pl_weight,
        args.en_weight,
        args.budget,
        rng,
    )

    tok = trenuj(args.alg, stream, args.vocab_size, args.byte_fallback, args.min_frequency, args.normalization, args.regex)
    tok.save(args.out)
    print(f"zapisano: {args.out} (vocab={tok.get_vocab_size()})")


if __name__ == "__main__":
    main()
