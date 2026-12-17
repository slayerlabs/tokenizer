"""Trening dwuetapowy w stylu SuperBPE: baza BPE na slowach, potem "superwordy".

Zrodlo metody: Liu i in., "SuperBPE: Space Travel for Language Models",
https://arxiv.org/abs/2503.13423. Kod napisany od zera wg opisu metody (nie wg cudzej implementacji).

Idea (po ludzku). Zwykly BPE zaczyna od bajtow i scala najczestsze pary, ale tylko wewnatrz
"slowa" wyznaczonego regexem (pretokenizerem). Dlatego nigdy nie powstanie token typu
" of the" czy "):\\n    return". SuperBPE robi to w dwoch etapach:

  Etap 1 (baza): zwykly byte-level BPE na waskim regexie (slowa), do rozmiaru `--base-vocab`.
  Etap 2 (superwordy): regex jest POSZERZONY ("zakres superwordu"), a scalenia uczymy dalej,
         na ciagach tokenow bazy, az slownik osiagnie docelowy rozmiar.

Zakresy (`--scope`):
  line   : kawalek = litery, interpunkcja i POJEDYNCZE spacje w obrebie jednej linii; nigdy nie
           przechodzi przez znak nowej linii, wciecie, cyfre ani przez 2 i wiecej spacji;
  words4 : j.w., ale najwyzej 4 "slowa" (ciagi bez bialych znakow) rozdzielone pojedynczymi spacjami;
  none   : BEZ superwordow (os ablacji E-004): zwykle BPE na regexie bazy, cala pojemnosc w etapie 1,
           pre-tokenizer w pliku = regex bazy, etap 2 pomijany (`--base-vocab` jest wtedy ignorowane:
           baza = `--total-vocab` minus blok specjalnych).

Wciecie (`--nl-indent`, os ablacji E-004): do regexu bazy i szerokiego dodajemy do 16 spacji lub tabow
po nowej linii do JEDNEGO kawalka (`\\n    ` zamiast `\\n` + `    `). Zmiana dotyczy obu regexow naraz,
zeby szeroki dalej byl zgrubieniem bazowego.

Jak jeden plik HF odtwarza oba etapy. tokenizer.json ma: (1) pre_tokenizer = JEDEN szeroki regex
(Split "isolated" + ByteLevel bez wlasnego regexu), (2) liste scalen = scalenia bazy, potem scalenia
etapu 2. Model BPE w HF stosuje scalenia wg rankingu (najnizszy rank pierwszy), wiec: najpierw
wyczerpuja sie wszystkie scalenia bazy (kazdy ma nizszy rank niz jakiekolwiek scalenie etapu 2, a
tokeny etapu 2 nie wystepuja w parach bazy), potem scalenia etapu 2. To dokladnie "dwuetapowe
kodowanie": [szeroki regex] -> [scalenia bazy w calym szerokim kawalku] -> [scalenia etapu 2].
Uwaga (swiadoma decyzja): scalenia bazy dzialaja w calym SZEROKIM kawalku, nie w waskich slowach.
Gdyby regex szeroki ciac mial granice, ktorych baza nie ma, tokeny bazy stalyby sie nieosiagalne;
dlatego wymagamy, by kazda granica szerokiego regexu byla tez granica regexu bazowego
(`check_coarsening`), a etap 2 uczymy na dokladnie tej segmentacji, ktora zwroci gotowy plik.

Rodzina zagniezdzona (`--nest-from`). 128k powstaje jako KONTYNUACJA etapu 2 po 64k: kodujemy
korpus tokenizerem 64k (ten sam szeroki regex, wszystkie jego scalenia), uczymy kolejne scalenia na
tych ciagach i DOPISUJEMY je na koniec listy scalen. Dlaczego tokenizacja jest poprawna: scalenia
64k maja nizsze rangi niz nowe, a nowe tokeny nie wystepuja w parach scalen 64k, wiec model 128k
najpierw robi dokladnie to samo co model 64k, a dopiero potem stosuje nowe scalenia. Wynik to
poprawny byte-level BPE (kazdy tekst odwracalny), ID 0..65535 i pierwsze scalenia sa identyczne
jak w 64k (wspolne ID dla rodziny). Tokeny specjalne 64k siedza w bloku 256 ID na koncu 64k
(65280-65535) i w 128k ZOSTAJA tam; nowe tokeny zwykle dostaja ID od 65536. Specjalne wpisujemy do
vocab modelu na ich ID i do added_tokens (HF honoruje ID tylko dla tokenu obecnego w vocab).

Reszta decyzji:
- Napisy tokenow specjalnych w danych treningowych zamieniamy na "\\n" (granica kawalka), zeby
  zaden zwykly token ich nie zawieral (inaczej tryb bezpieczny mialby kolizje).
- `--nfd-frac`: pliki .txt nie maja granic dokumentow, wiec jednostka = AKAPIT (blok oddzielony
  pusta linia); wybrane akapity plikow PL (nazwa pasuje do `--pl-pattern`) sa dopisywane drugi raz
  w NFD, przed obiema fazami. Wybor: crc32(plik:numer akapitu), deterministyczny.
- Etap 2 liczy scalenia wlasnym kodem (HF nie umie "kontynuowac"): kopiec z leniwa walidacja,
  rozstrzyganie remisow liczba wystapien, potem para ID; limit `--max-token-bytes` obowiazuje tez
  w etapie 1 (max_token_length); filtr osiagalnosci (domyslnie wlaczony) odrzuca scalenie, ktorego
  wyniku nie dalo by sie uzyskac kodowaniem jego wlasnych bajtow (bramka "0 tokenow nieosiagalnych").

Uzycie:
    uv run tokenizer-train-super --input "data/raw/train/*.txt" --base-vocab 49152 \\
        --total-vocab 65536 --scope line --output artifacts/super-64k
    uv run tokenizer-train-super --input "data/raw/train/*.txt" --total-vocab 131072 \\
        --nest-from artifacts/super-64k --output artifacts/super-128k
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import json
import platform
import re
import resource
import sys
import time
import unicodedata
import zlib
from pathlib import Path

import regex
import tokenizers
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

from . import train as base_train
from .evaluate import bytes_to_unicode

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPECIAL_TOKENS = REPO_ROOT / "configs" / "special_tokens.json"
BLOCK_LINES = 64  # etap 2 probkuje i koduje korpus blokami po tyle linii
LONG_CHUNK = 128  # kawalki dluzsze (w tokenach bazy) tniemy na takie kawalki TYLKO w treningu etapu 2
DEFAULT_PL_PATTERN = r"(?:^|[_\-.])pl(?:[_\-.]|$)"

# ---------------------------------------------------------------------------
# Wzorce: baza (waski), szeroki (zakres superwordu), cyfry.
# ---------------------------------------------------------------------------

DIGITS = {
    "single": r"\p{N}",
    "group3_left": r"\p{N}{1,3}",
    # grupy po 3 liczone od prawej: kawalek konczy sie, gdy do konca ciagu cyfr zostaje wielokrotnosc 3
    "group3_right": r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
}
_DIGIT_SLOT = r"\p{N}{1,3}"
_O200K_PUNCT = r" ?[^\s\p{L}\p{N}]+[\r\n/]*"
_O200K_PUNCT_NL = r" ?[^\s\p{L}\p{N}]+"
_NEWLINE_ALT = r"|\s*[\r\n]+|"
_NEWLINE_INDENT_ALT = r"|\s*[\r\n]+[ \t]{0,16}|"
SCOPES = {"line": "*", "words4": "{0,3}"}
SCOPE_CHOICES = sorted(SCOPES) + ["none"]
# Wzorce 1:1 z presetami llama.cpp (tokenizer scope none dziala w stockowym llama.cpp bez zmian w C++).
# Uzywane DOSLOWNIE (bez podmiany slotu cyfr), dlatego wymagaja konkretnej polityki cyfr.
# seed-coder: pre_tokenizer z tokenizer.json ByteDance-Seed/Seed-Coder-8B-Base (rev 049f8432...); w polu
# JSON `\r\n` w pierwszej klasie to prawdziwe znaki CR/LF (stad zwykle, nie raw, literaly nizej).
VERBATIM_PATTERNS = {
    "seed-coder": (
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\r\n]+"
        "|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        "single",
    ),
    # llama-3 (preset llama-bpe), tylko do porownan
    "llama3": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+",
        "group3_left",
    ),
}
BASE_PATTERN_NAMES = sorted(set(base_train.PATTERN_NAMES) | {"o200k-nl"} | set(VERBATIM_PATTERNS))


def base_pattern(name: str, digits: str, nl_indent: bool = False) -> str:
    """Waski regex bazy z polityka cyfr.

    `o200k-nl` = o200k z jedna zmiana: galaz interpunkcji nie dokleja `\\r\\n` (w o200k jest
    ` ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*`; `/` i tak nalezy do klasy, wiec zmienia sie tylko nowa linia).
    Bez tego granica przed nowa linia byla by granica szerokiego regexu, ktorej baza nie ma.
    `nl_indent`: galaz nowej linii dokleja do 16 spacji/tabow wciecia (jeden kawalek).
    Nazwy z VERBATIM_PATTERNS zwracaja wzorzec presetu bez zmian; wymagaja zgodnej polityki cyfr i bez nl_indent."""
    if name in VERBATIM_PATTERNS:
        pat, need = VERBATIM_PATTERNS[name]
        if digits != need:
            raise ValueError(f"wzorzec {name!r} jest uzywany doslownie i wymaga --digits {need} (podano {digits!r})")
        if nl_indent:
            raise ValueError(f"wzorzec {name!r} jest uzywany doslownie; --nl-indent niedozwolone")
        return pat
    if name == "o200k-nl":
        src = base_train.get_pattern("o200k")
        if _O200K_PUNCT not in src:
            raise ValueError("wzorzec o200k z tiktoken wyglada inaczej niz zakladamy (galaz interpunkcji)")
        src = src.replace(_O200K_PUNCT, _O200K_PUNCT_NL)
    else:
        src = base_train.get_pattern(name)
    if src.count(_DIGIT_SLOT) != 1:
        raise ValueError(f"wzorzec {name!r} nie ma pojedynczej grupy cyfr {_DIGIT_SLOT}; wybierz inny --pretokenizer")
    src = src.replace(_DIGIT_SLOT, DIGITS[digits])
    if nl_indent:
        if src.count(_NEWLINE_ALT) != 1:
            raise ValueError(f"wzorzec {name!r} nie ma pojedynczej galezi nowej linii {_NEWLINE_ALT}")
        src = src.replace(_NEWLINE_ALT, _NEWLINE_INDENT_ALT)
    return src


def wide_pattern(scope: str, digits: str, nl_indent: bool = False) -> str:
    """Szeroki regex (zakres superwordu): cyfry | nowe linie | kawalek linii | biale znaki.

    Kawalek linii = [jeden bialy znak (nie nowa linia)]? + ciag znakow bez bialych i bez cyfr,
    potem do N-1 razy (pojedyncza spacja + taki ciag). Cyfry, nowe linie i 2+ spacje wyznaczaja
    granice; reszta alternatyw (biale znaki) jest taka sama jak w o200k."""
    rep = SCOPES[scope]
    return (
        DIGITS[digits]
        + (r"|\s*[\r\n]+[ \t]{0,16}" if nl_indent else r"|\s*[\r\n]+")
        + r"|[^\S\r\n]?[^\s\p{N}]+(?: [^\s\p{N}]+)" + rep
        + r"|\s+(?!\S)"
        + r"|\s+"
    )


def build_pre_tokenizer(pattern: str) -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )


def split_boundaries(pattern: str, text: str) -> set[int]:
    """Pozycje granic kawalkow (indeksy znakow) wg modulu `regex` (silnik niezalezny od HF)."""
    cuts: set[int] = set()
    pos = 0
    for m in regex.finditer(pattern, text):
        if m.start() != pos:
            cuts.add(m.start())
        cuts.add(m.end())
        pos = m.end()
    cuts.discard(len(text))
    return cuts


def check_coarsening(base_pat: str, wide_pat: str, texts: list[str]) -> list[str]:
    """Granice szerokiego regexu musza byc podzbiorem granic bazowego. Zwraca przyklady naruszen."""
    bad: list[str] = []
    for t in texts:
        if not split_boundaries(wide_pat, t) <= split_boundaries(base_pat, t):
            bad.append(t[:80])
            if len(bad) >= 5:
                break
    return bad


# ---------------------------------------------------------------------------
# Tokeny specjalne.
# ---------------------------------------------------------------------------


def load_special_names(path: Path) -> tuple[list[str], int]:
    """Z pliku JSON: lista nazw (named + reserved do `block_size`) i rozmiar bloku."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    block = int(spec["block_size"])
    names = list(spec["named"])
    tmpl = spec.get("reserved_template", "<|reserved_{k}|>")
    k = 0
    while len(names) < block:
        names.append(tmpl.format(k=k))
        k += 1
    if len(names) != block or len(set(names)) != block:
        raise ValueError("lista tokenow specjalnych: za duzo nazw albo duplikaty")
    return names, block


def special_text_regex(names: list[str]) -> re.Pattern:
    return re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)))


# ---------------------------------------------------------------------------
# Przygotowanie wejscia: napisy specjalne -> "\n", dopisanie NFD.
# ---------------------------------------------------------------------------


def nfd_selected(file_name: str, paragraph_index: int, frac: float) -> bool:
    h = zlib.crc32(f"{file_name}:{paragraph_index}".encode("utf-8")) % 1_000_000
    return h < int(frac * 1_000_000)


def prepare_inputs(
    files: list[Path],
    prep_dir: Path,
    special_re: re.Pattern,
    nfd_frac: float,
    pl_re: re.Pattern,
) -> tuple[list[Path], list[dict]]:
    """Kopie robocze plikow: napisy specjalne -> nowa linia; dla plikow PL dodatkowy plik `*.nfd`."""
    prep_dir.mkdir(parents=True, exist_ok=True)
    out_files: list[Path] = []
    stats: list[dict] = []
    for i, src in enumerate(files):
        is_pl = bool(pl_re.search(src.name))
        dst = prep_dir / f"{i:02d}_{src.name}"
        nfd_dst = prep_dir / f"{i:02d}_{src.name}.nfd"
        replaced = paragraphs = nfd_pars = nfd_bytes = 0
        para: list[str] = []
        nfd_out = None
        if is_pl and nfd_frac > 0:
            nfd_out = nfd_dst.open("w", encoding="utf-8", newline="")

        def flush() -> None:
            nonlocal paragraphs, nfd_pars, nfd_bytes
            if not para:
                return
            if nfd_out is not None and nfd_selected(src.name, paragraphs, nfd_frac):
                text = "".join(para)
                nfd = unicodedata.normalize("NFD", text)
                if nfd != text:
                    nfd_out.write(nfd if nfd.endswith("\n") else nfd + "\n")
                    nfd_pars += 1
                    nfd_bytes += len(nfd.encode("utf-8"))
            paragraphs += 1
            para.clear()

        with src.open("r", encoding="utf-8", newline="") as fh, dst.open("w", encoding="utf-8", newline="") as w:
            for line in fh:
                if "<|" in line:
                    line, n = special_re.subn("\n", line)
                    replaced += n
                w.write(line)
                para.append(line)
                if not line.strip():
                    flush()
            flush()
        if nfd_out is not None:
            nfd_out.close()
        out_files.append(dst)
        if nfd_out is not None and nfd_pars:
            out_files.append(nfd_dst)
        elif nfd_out is not None:
            nfd_dst.unlink(missing_ok=True)
        stats.append(
            {
                "source": str(src),
                "is_pl": is_pl,
                "special_strings_replaced": replaced,
                "paragraphs": paragraphs,
                "nfd_paragraphs_appended": nfd_pars,
                "source_bytes": src.stat().st_size,
                "nfd_bytes_appended": nfd_bytes,
                "nfd_share_of_source_bytes": round(nfd_bytes / max(1, src.stat().st_size), 4) if is_pl else None,
            }
        )
    return out_files, stats


# ---------------------------------------------------------------------------
# Odczyt/zapis modelu BPE jako (vocab, merges).
# ---------------------------------------------------------------------------


def model_parts(tok: Tokenizer) -> tuple[dict[str, int], list[tuple[str, str]]]:
    m = json.loads(tok.to_str())["model"]
    merges = [tuple(x.split(" ")) if isinstance(x, str) else tuple(x) for x in m["merges"]]
    return dict(m["vocab"]), merges


def wide_tokenizer(vocab: dict[str, int], merges: list[tuple[str, str]], pattern: str) -> Tokenizer:
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=None))
    tok.normalizer = None
    tok.pre_tokenizer = build_pre_tokenizer(pattern)
    tok.decoder = decoders.ByteLevel()
    return tok


def assemble_tokenizer(
    regular: dict[str, int],
    merges: list[tuple[str, str]],
    specials: dict[int, str],
    pattern: str,
) -> Tokenizer:
    """Sklada koncowy tokenizer: vocab (zwykle + specjalne na swoich ID), merges, added_tokens."""
    vocab = dict(regular)
    for sid, name in specials.items():
        vocab[name] = sid
    tok = wide_tokenizer(vocab, merges, pattern)
    j = json.loads(tok.to_str())
    j["added_tokens"] = [
        {"id": sid, "content": name, "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True}
        for sid, name in sorted(specials.items())
    ]
    return Tokenizer.from_str(json.dumps(j, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Kodowanie korpusu do kawalkow (ciagi ID) i uczenie etapu 2.
# ---------------------------------------------------------------------------


def iter_blocks(files: list[Path], sample_every: int):
    """Bloki po BLOCK_LINES linii; bierzemy co `sample_every`-ty blok (kolejnosc plikow zachowana)."""
    idx = 0
    for f in files:
        buf: list[str] = []
        with f.open("r", encoding="utf-8", newline="") as fh:
            for line in fh:
                buf.append(line)
                if len(buf) == BLOCK_LINES:
                    if idx % sample_every == 0:
                        yield "".join(buf)
                    idx += 1
                    buf = []
        if buf:
            if idx % sample_every == 0:
                yield "".join(buf)
            idx += 1


def collect_chunks(tok: Tokenizer, blocks, batch: int = 128) -> tuple[collections.Counter, dict]:
    """Koduje bloki i grupuje tokeny wg kawalkow regexu (word_ids). Zwraca Counter {krotka ID: ile razy}."""
    chunks: collections.Counter = collections.Counter()
    n_tokens = n_chunks = n_split = 0
    pending: list[str] = []

    def run(texts: list[str]) -> None:
        nonlocal n_tokens, n_chunks, n_split
        for enc in tok.encode_batch(texts, add_special_tokens=False):
            ids, wid = enc.ids, enc.word_ids
            n_tokens += len(ids)
            start = 0
            for i in range(1, len(ids) + 1):
                if i == len(ids) or wid[i] != wid[i - 1]:
                    n_chunks += 1
                    if i - start > 1:
                        if i - start > LONG_CHUNK:
                            n_split += 1
                            for s in range(start, i, LONG_CHUNK):
                                piece = tuple(ids[s : min(i, s + LONG_CHUNK)])
                                if len(piece) > 1:
                                    chunks[piece] += 1
                        else:
                            chunks[tuple(ids[start:i])] += 1
                    start = i

    for b in blocks:
        pending.append(b)
        if len(pending) >= batch:
            run(pending)
            pending = []
    if pending:
        run(pending)
    return chunks, {"tokens": n_tokens, "chunks": n_chunks, "unique_chunks_ge2": len(chunks),
                    "long_chunks_split": n_split}


def encode_reference(
    text: str,
    wide_pat: str,
    vocab: dict[str, int],
    merges: list[tuple[str, str]],
    n_base_merges: int | None = None,
) -> list[int]:
    """Niezalezny od HF wzorzec kodowania: regex -> bajty -> scalenia wg rankingu (czysty Python).

    `n_base_merges`: jesli podane, robi DWA przebiegi jawnie (najpierw scalenia 0..n-1 do wyczerpania,
    potem reszta) - to definicja "dwuetapowego" kodowania, z ktora porownujemy gotowy plik."""
    b2u = bytes_to_unicode()
    ranks = {m: i for i, m in enumerate(merges)}
    cache: dict[str, list[int]] = {}

    def merge_pass(toks: list[str], lo: int, hi: int) -> list[str]:
        while len(toks) > 1:
            best, bi = None, -1
            for i in range(len(toks) - 1):
                r = ranks.get((toks[i], toks[i + 1]))
                if r is not None and lo <= r < hi and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            toks[bi : bi + 2] = [toks[bi] + toks[bi + 1]]
        return toks

    out: list[int] = []
    for m in regex.finditer(wide_pat, text):
        piece = m.group(0)
        got = cache.get(piece)
        if got is None:
            toks = [b2u[b] for b in piece.encode("utf-8")]
            if n_base_merges is None:
                toks = merge_pass(toks, 0, len(merges))
            else:
                toks = merge_pass(toks, 0, n_base_merges)
                toks = merge_pass(toks, n_base_merges, len(merges))
            got = [vocab[t] for t in toks]
            cache[piece] = got
        out.extend(got)
    return out


class Stage2:
    """Uczenie scalen etapu 2 na ciagach tokenow (kopiec z leniwa walidacja, wynik deterministyczny)."""

    def __init__(
        self,
        chunks: collections.Counter,
        tokstr: dict[int, str],
        ranks: dict[tuple[str, str], int],
        all_strings: set[str],
        next_id: int,
        max_bytes: int,
        min_count: int,
        reach_pattern: str | None,
        max_parts: int | None = None,
        parts: dict[str, int] | None = None,
        strict_ws: bool = False,
        strict_ws_mode: str = "letter",
    ) -> None:
        self.strict_ws_mode = strict_ws_mode  # letter = litera zasady; nlruns = jak letter, ale czyste ciagi nowych linii dozwolone
        self.strict_ws = strict_ws  # odrzuca scalenia, ktorych tekst lamie ROSTRA zasade bialych znakow (bgates)
        self.max_parts = max_parts  # None = bez limitu (domyslnie, wynik bez zmian)
        self.parts = dict(parts or {})  # tekst tokenu -> liczba tokenow bazy (brak wpisu = 1)
        self.tokstr = dict(tokstr)
        self.ranks = dict(ranks)
        self.vocabset = set(all_strings)
        self.next_id = next_id
        self.max_bytes = max_bytes
        self.min_count = min_count
        self.u2b = {v: k for k, v in bytes_to_unicode().items()}
        self.reach_re = regex.compile(reach_pattern) if reach_pattern else None
        self.words: list[list[int]] = []
        self.wcount: list[int] = []
        for seq in sorted(chunks):  # kolejnosc niezalezna od wstawiania do Counter
            self.words.append(list(seq))
            self.wcount.append(chunks[seq])
        self.ok: dict[tuple[int, int], bool] = {}
        self.pair_count: dict[tuple[int, int], int] = {}
        self.where: dict[tuple[int, int], list[int]] = {}
        self.new_tokens: list[tuple[int, str]] = []
        self.new_merges: list[tuple[str, str]] = []
        self.banned_unreachable = 0
        self.banned_duplicate = 0

    def _allowed(self, p: tuple[int, int]) -> bool:
        v = self.ok.get(p)
        if v is None:
            a, b = p
            sa, sb = self.tokstr[a], self.tokstr[b]
            v = len(sa) + len(sb) <= self.max_bytes and (sa + sb) not in self.vocabset
            if v and self.max_parts is not None:
                v = self.parts.get(sa, 1) + self.parts.get(sb, 1) <= self.max_parts
            if v and self.strict_ws:
                from .bgates import strict_ws_violation  # import leniwy: bgates importuje ten modul
                text = bytes(self.u2b.get(c, 63) for c in sa + sb).decode("utf-8", errors="replace")
                v = not strict_ws_violation(text, self.strict_ws_mode == "nlruns")
            self.ok[p] = v
        return v

    def _reachable(self, sa: str, sb: str) -> bool:
        s = sa + sb
        key = (sa, sb)
        self.ranks[key] = len(self.ranks)
        try:
            toks = list(s)
            ranks = self.ranks
            while len(toks) > 1:
                best, bi = None, -1
                for i in range(len(toks) - 1):
                    r = ranks.get((toks[i], toks[i + 1]))
                    if r is not None and (best is None or r < best):
                        best, bi = r, i
                if best is None:
                    break
                toks[bi : bi + 2] = [toks[bi] + toks[bi + 1]]
            if toks != [s]:
                return False
            try:
                text = bytes(self.u2b[c] for c in s).decode("utf-8")
            except UnicodeDecodeError:
                return True  # niepelny UTF-8: regexu nie da sie ocenic na tekscie
            m = list(self.reach_re.finditer(text))
            return len(m) == 1 and m[0].span() == (0, len(text))
        finally:
            del self.ranks[key]  # rank przypiszemy dopiero po przyjeciu scalenia

    def run(self, n_merges: int) -> None:
        pair_count, where, words, wcount = self.pair_count, self.where, self.words, self.wcount
        for idx, w in enumerate(words):
            c = wcount[idx]
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                if self._allowed(p):
                    pair_count[p] = pair_count.get(p, 0) + c
                    wl = where.get(p)
                    if wl is None:
                        where[p] = [idx]
                    elif wl[-1] != idx:
                        wl.append(idx)
        heap = [(-c, p[0], p[1]) for p, c in pair_count.items() if c >= self.min_count]
        heapq.heapify(heap)

        while len(self.new_tokens) < n_merges:
            pair = None
            while heap:
                negc, a, b = heapq.heappop(heap)
                cur = pair_count.get((a, b), 0)
                if cur != -negc:
                    if cur >= self.min_count:
                        heapq.heappush(heap, (-cur, a, b))
                    continue
                if cur < self.min_count:
                    heap.clear()
                    break
                sa, sb = self.tokstr[a], self.tokstr[b]
                if (sa + sb) in self.vocabset:
                    self.banned_duplicate += 1
                elif self.reach_re is not None and not self._reachable(sa, sb):
                    self.banned_unreachable += 1
                else:
                    pair = (a, b)
                    break
                self.ok[(a, b)] = False
                pair_count.pop((a, b), None)
                where.pop((a, b), None)
            if pair is None:
                return  # brak kandydatow
            self._apply(pair, heap)

    def _apply(self, pair: tuple[int, int], heap: list) -> None:
        a, b = pair
        n = self.next_id
        self.next_id += 1
        sa, sb = self.tokstr[a], self.tokstr[b]
        s = sa + sb
        self.tokstr[n] = s
        if self.max_parts is not None:
            self.parts[s] = self.parts.get(sa, 1) + self.parts.get(sb, 1)
        self.vocabset.add(s)
        self.ranks[(sa, sb)] = len(self.ranks)
        self.new_tokens.append((n, s))
        self.new_merges.append((sa, sb))
        pair_count, where, words, wcount = self.pair_count, self.where, self.words, self.wcount
        touched: set[tuple[int, int]] = set()
        for idx in sorted(set(where.pop(pair, ()))):
            w = words[idx]
            L = len(w)
            new: list[int] = []
            i = 0
            changed = False
            while i < L:
                if i < L - 1 and w[i] == a and w[i + 1] == b:
                    new.append(n)
                    i += 2
                    changed = True
                else:
                    new.append(w[i])
                    i += 1
            if not changed:
                continue
            c = wcount[idx]
            for j in range(L - 1):
                p = (w[j], w[j + 1])
                if p in pair_count:
                    pair_count[p] -= c
            for j in range(len(new) - 1):
                p = (new[j], new[j + 1])
                if self._allowed(p):
                    pair_count[p] = pair_count.get(p, 0) + c
                    if p[0] == n or p[1] == n:
                        touched.add(p)
                        wl = where.get(p)
                        if wl is None:
                            where[p] = [idx]
                        elif wl[-1] != idx:
                            wl.append(idx)
            words[idx] = new
        pair_count.pop(pair, None)
        self.ok[pair] = False
        for p in touched:
            c = pair_count.get(p, 0)
            if c >= self.min_count:
                heapq.heappush(heap, (-c, p[0], p[1]))


# ---------------------------------------------------------------------------
# Glowny przeplyw.
# ---------------------------------------------------------------------------


def token_parts(merges: list[tuple[str, str]], n_base_merges: int) -> dict[str, int]:
    """Z ilu tokenow BAZY sklada sie kazdy token etapu 2 (token bazy = 1; zwraca tylko tokeny etapu 2)."""
    parts: dict[str, int] = {}
    for a, b in merges[n_base_merges:]:
        parts[a + b] = parts.get(a, 1) + parts.get(b, 1)
    return parts


def peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 30 if sys.platform == "darwin" else 1 << 20), 3)


def load_parent(path: Path) -> tuple[Path, dict, Tokenizer]:
    p = Path(path)
    tok_path = p / "tokenizer.json" if p.is_dir() else p
    cfg_path = tok_path.parent / "config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"--nest-from: brak {cfg_path} (potrzebne parametry rodzica)")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "id_space" not in cfg:
        raise SystemExit("--nest-from: config.json rodzica nie ma pola id_space (zbudowany innym narzedziem?)")
    return tok_path, cfg, Tokenizer.from_file(str(tok_path))


def build(args: argparse.Namespace) -> dict:
    t_start = time.time()
    timings: dict[str, float] = {}
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    parent = None
    if args.nest_from:
        parent_path, parent_cfg, parent_tok = load_parent(args.nest_from)
        parent = (parent_path, parent_cfg, parent_tok)
        if parent_cfg["scope"] == "none":
            raise SystemExit("--nest-from: rodzic bez superwordow (scope none) nie ma etapu 2, ktory dalo by kontynuowac")
        if bool(parent_cfg.get("nl_indent", False)) != args.nl_indent:
            raise SystemExit(f"--nl-indent {args.nl_indent} rozni sie od rodzica ({bool(parent_cfg.get('nl_indent', False))}); "
                             "w rodzinie zagniezdzonej dziedziczymy regex")
        for k in ("scope", "digits", "pretokenizer", "max_token_bytes"):
            given = getattr(args, k)
            if given is not None and given != parent_cfg[k]:
                raise SystemExit(f"--{k.replace('_', '-')} {given!r} rozni sie od rodzica ({parent_cfg[k]!r}); "
                                 "w rodzinie zagniezdzonej te parametry dziedziczymy")
            setattr(args, k, parent_cfg[k])
        args.special_tokens = Path(parent_cfg["special_tokens_file"])  # tylko do zapisu w config.json
        if abs(parent_cfg.get("nfd_frac", 0.0) - args.nfd_frac) > 1e-9:
            print(f"UWAGA: --nfd-frac {args.nfd_frac} rozni sie od rodzica ({parent_cfg.get('nfd_frac')}); "
                  "dane NFD w rodzinie powinny byc te same", file=sys.stderr)
    else:
        args.scope = args.scope or "line"
        args.digits = args.digits or "single"
        args.pretokenizer = args.pretokenizer or "o200k-nl"
        args.max_token_bytes = args.max_token_bytes or 32
        args.special_tokens = args.special_tokens or DEFAULT_SPECIAL_TOKENS

    if parent:  # nazwy specjalnych bierzemy z rodzica (plik z propozycja moze sie zmienic po jego zbudowaniu)
        names = [parent_cfg["special_ids"][k] for k in sorted(parent_cfg["special_ids"], key=int)]
        block = parent_cfg["special_block_size"]
    else:
        names, block = load_special_names(args.special_tokens)
    no_super = args.scope == "none"
    base_pat = base_pattern(args.pretokenizer, args.digits, args.nl_indent)
    wide_pat = base_pat if no_super else wide_pattern(args.scope, args.digits, args.nl_indent)
    files = base_train.expand_inputs(args.input)
    if not files:
        raise SystemExit("Brak plikow wejsciowych dla podanych sciezek/wzorcow.")

    # --- przygotowanie wejscia -------------------------------------------------------------
    t = time.time()
    prep_dir = out_dir / "_prep"
    prepared, prep_stats = prepare_inputs(
        files, prep_dir, special_text_regex(names), args.nfd_frac, re.compile(args.pl_pattern)
    )
    timings["prepare_s"] = round(time.time() - t, 1)

    sample_text = []
    for f in prepared[:8]:
        with f.open("r", encoding="utf-8", newline="") as fh:
            sample_text.append("".join(line for _, line in zip(range(300), fh)))
    violations = [] if no_super else check_coarsening(base_pat, wide_pat, sample_text)
    if violations and not args.allow_noncoarse:
        raise SystemExit("Szeroki regex ma granice, ktorych baza nie ma (tokeny bazy bylyby nieosiagalne). "
                         f"Przyklady: {violations!r}. Zmien --pretokenizer albo uzyj --allow-noncoarse.")

    # --- etap 1 albo rodzic ------------------------------------------------------------------
    stage1_info: dict = {}
    if parent:
        _, parent_cfg, parent_tok = parent
        vocab_all, merges_parent = model_parts(parent_tok)
        specials_parent = {int(k): v for k, v in parent_cfg["special_ids"].items()}
        regular = {s: i for s, i in vocab_all.items() if i not in specials_parent}
        encoder = parent_tok
        next_id = int(parent_cfg["id_space"])
        n_target = args.total_vocab - next_id
        if n_target <= 0:
            raise SystemExit("--total-vocab musi byc wieksze niz id_space rodzica")
        base_merges = merges_parent
        n_base_merges = parent_cfg["n_base_merges"]
        specials = specials_parent
        id_space = args.total_vocab
        s0 = parent_cfg["special_block_start"]
    else:
        s0 = args.total_vocab - block
        if no_super:
            args.base_vocab = s0  # cala pojemnosc w bazie
        t = time.time()
        stage1 = base_train.train_tokenizer(
            prepared, args.base_vocab, args.pretokenizer, [], args.min_frequency,
            pattern=base_pat, max_token_length=args.max_token_bytes,
        )
        timings["stage1_s"] = round(time.time() - t, 1)
        vocab1, merges1 = model_parts(stage1)
        if sorted(vocab1.values()) != list(range(len(vocab1))):
            raise SystemExit("etap 1: ID nie sa ciagle 0..n-1 (nieoczekiwane)")
        regular = vocab1
        base_merges = merges1
        n_base_merges = len(merges1)
        if len(vocab1) > s0:
            raise SystemExit("--base-vocab nie miesci sie przed blokiem tokenow specjalnych")
        if no_super and len(vocab1) < s0 and not args.allow_short:
            raise SystemExit(f"Etap 1 dal tylko {len(vocab1)} z {s0} tokenow (za maly korpus); uzyj --allow-short.")
        n_target = 0 if no_super else s0 - len(vocab1)
        next_id = len(vocab1)
        encoder = wide_tokenizer(vocab1, merges1, wide_pat)
        specials = {s0 + k: n for k, n in enumerate(names)}
        id_space = args.total_vocab
        stage1_info = {"actual_base_vocab": len(vocab1), "base_merges": len(merges1)}

    # --- korpus etapu 2 ----------------------------------------------------------------------
    t = time.time()
    if no_super:
        chunks, chunk_stats = collections.Counter(), {}
    else:
        chunks, chunk_stats = collect_chunks(encoder, iter_blocks(prepared, args.stage2_sample_every))
    timings["encode_chunks_s"] = round(time.time() - t, 1)

    tokstr = {i: s for s, i in regular.items()}
    ranks_all = {m: i for i, m in enumerate(base_merges)}
    all_strings = set(regular) | set(specials.values())
    t = time.time()
    max_parts = args.max_super_parts
    if max_parts is None and parent:
        max_parts = parent[1].get("max_super_parts")  # rodzina zagniezdzona dziedziczy limit rodzica
    strict_ws = bool(args.strict_ws or args.strict_ws_mode or (parent and parent[1].get("strict_ws")))  # rodzina zagniezdzona dziedziczy
    strict_ws_mode = args.strict_ws_mode or ((parent and parent[1].get("strict_ws_mode")) or "letter")
    st2 = Stage2(
        chunks, tokstr, ranks_all, all_strings, next_id, args.max_token_bytes, args.min_pair_count,
        wide_pat if args.reach_filter else None,
        max_parts=max_parts,
        parts=token_parts(base_merges, n_base_merges) if max_parts is not None else None,
        strict_ws=strict_ws,
        strict_ws_mode=strict_ws_mode,
    )
    del chunks
    st2.run(n_target)
    timings["stage2_s"] = round(time.time() - t, 1)
    got = len(st2.new_tokens)
    if got < n_target and not args.allow_short:
        raise SystemExit(f"Etap 2 znalazl tylko {got} z {n_target} scalen (za maly korpus albo za twarde filtry). "
                         "Zwieksz dane / zmniejsz --stage2-sample-every / uzyj --allow-short.")

    final_regular = dict(regular)
    for tid, s in st2.new_tokens:
        final_regular[s] = tid
    merges_final = list(base_merges) + st2.new_merges
    tok = assemble_tokenizer(final_regular, merges_final, specials, wide_pat)
    tok_path = out_dir / "tokenizer.json"
    tok.save(str(tok_path))

    config = {
        "tool": "tokenizer-train-super",
        "arxiv_method": "https://arxiv.org/abs/2503.13423",
        "scope": args.scope,
        "digits": args.digits,
        "nl_indent": args.nl_indent,
        "pretokenizer": args.pretokenizer,
        "max_token_bytes": args.max_token_bytes,
        "base_vocab_requested": None if parent else args.base_vocab,
        "total_vocab": args.total_vocab,
        "id_space": id_space,
        "special_block_start": s0,
        "special_block_size": block,
        "special_tokens_file": str(Path(args.special_tokens).resolve()),
        "special_tokens_sha256": parent[1]["special_tokens_sha256"] if parent else base_train.sha256_file(Path(args.special_tokens)),
        "special_ids": {str(k): v for k, v in sorted(specials.items())},
        "n_base_merges": n_base_merges,
        "n_stage2_merges_requested": n_target,
        "n_stage2_merges_done": got,
        "n_merges_total": len(merges_final),
        "stage2_sample_every": args.stage2_sample_every,
        "min_frequency_stage1": args.min_frequency,
        "min_pair_count_stage2": args.min_pair_count,
        "reach_filter": args.reach_filter,
        "max_super_parts": max_parts,
        "strict_ws": strict_ws,
        "strict_ws_mode": strict_ws_mode if strict_ws else None,
        "banned_unreachable": st2.banned_unreachable,
        "banned_duplicate_string": st2.banned_duplicate,
        "nfd_frac": args.nfd_frac,
        "pl_pattern": args.pl_pattern,
        "base_pattern": base_pat,
        "wide_pattern": wide_pat,
        "coarsening_violations_in_sample": violations,
        "stage1": stage1_info,
        "chunks": chunk_stats,
        "nested_from": None if not parent else {
            "tokenizer": str(parent[0]), "tokenizer_json_sha256": base_train.sha256_file(parent[0]),
            "parent_id_space": parent[1]["id_space"],
        },
        "prepared_inputs": prep_stats,
        "inputs": [{"path": str(f), "bytes": f.stat().st_size, "sha256": base_train.sha256_file(f)} for f in files],
        "versions": {"tokenizers": tokenizers.__version__, "regex": regex.__version__,
                     "python": platform.python_version(), "tiktoken": base_train.tiktoken_version()},
        "actual_regular_tokens": len(final_regular),
        "timings": timings,
        "peak_rss_gb": peak_rss_gb(),
        "tokenizer_json_sha256": base_train.sha256_file(tok_path),
    }
    timings["total_s"] = round(time.time() - t_start, 1)
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.keep_prep:
        for f in prep_dir.glob("*"):
            f.unlink()
        prep_dir.rmdir()
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Trening dwuetapowy (SuperBPE): baza BPE + superwordy; opcjonalnie rodzina zagniezdzona.")
    p.add_argument("--input", nargs="+", required=True, help="pliki tekstowe albo wzorce glob")
    p.add_argument("--output", type=Path, required=True, help="katalog wyjsciowy")
    p.add_argument("--base-vocab", type=int, default=49152, help="rozmiar slownika bazy (256 bajtow + scalenia etapu 1), bez tokenow specjalnych")
    p.add_argument("--total-vocab", type=int, default=65536, help="calkowita przestrzen ID (zwykle + blok specjalnych na koncu 64k)")
    p.add_argument("--scope", choices=SCOPE_CHOICES, default=None, help="zakres superwordu: line (domyslnie) | words4 | none (bez superwordow, zwykle BPE na regexie bazy)")
    p.add_argument("--nl-indent", action="store_true", help="nowa linia + do 16 spacji/tabow wciecia jako jeden kawalek (regex bazy i szeroki)")
    p.add_argument("--max-token-bytes", type=int, default=None, help="najdluzszy token w bajtach (domyslnie 32)")
    p.add_argument("--stage2-sample-every", type=int, default=1, help="etap 2 uczy sie z co N-tego bloku po 64 linie (1 = wszystko)")
    p.add_argument("--digits", choices=sorted(DIGITS), default=None, help="cyfry: single | group3_left | group3_right (domyslnie single)")
    p.add_argument("--special-tokens", type=Path, default=None, help="JSON z tokenami specjalnymi (domyslnie configs/special_tokens.json)")
    p.add_argument("--nfd-frac", type=float, default=0.0, help="ulamek akapitow plikow PL dopisanych drugi raz w NFD")
    p.add_argument("--pl-pattern", default=DEFAULT_PL_PATTERN, help="regex na nazwe pliku: ktore pliki to polski (do NFD)")
    p.add_argument("--pretokenizer", choices=BASE_PATTERN_NAMES, default=None, help="regex bazy (domyslnie o200k-nl)")
    p.add_argument("--min-frequency", type=int, default=2, help="etap 1: minimalna czestosc pary")
    p.add_argument("--min-pair-count", type=int, default=2, help="etap 2: minimalna liczba wystapien pary")
    p.add_argument("--nest-from", type=Path, default=None, help="tokenizer 64k (plik albo katalog): buduje rodzine zagniezdzona")
    p.add_argument("--max-super-parts", type=int, default=None, metavar="N",
                   help="superword sklada sie z najwyzej N tokenow bazy (domyslnie bez limitu; wynik bez flagi bez zmian)")
    p.add_argument("--strict-ws", action="store_true",
                   help="etap 2: odrzuc scalenia, ktorych tekst zawiera nowa linie, wciecie albo 2+ spacje (ten sam test co bgates --strict)")
    p.add_argument("--strict-ws-mode", choices=("letter", "nlruns"), default=None,
                   help="tryb --strict-ws (podanie wlacza filtr): letter (domyslnie) = litera zasady; nlruns = jak letter, ale tokeny z samych "
                        "znakow nowej linii (min. 2) dozwolone; rodzina zagniezdzona dziedziczy tryb rodzica")
    p.add_argument("--no-reach-filter", dest="reach_filter", action="store_false", help="wylacza filtr osiagalnosci tokenow w etapie 2")
    p.add_argument("--allow-short", action="store_true", help="nie przerywaj, gdy etap 2 znajdzie mniej scalen niz trzeba (luka w ID)")
    p.add_argument("--allow-noncoarse", action="store_true", help="nie przerywaj, gdy szeroki regex nie jest zgrubieniem bazowego")
    p.add_argument("--keep-prep", action="store_true", help="zostaw kopie robocze wejscia w <output>/_prep")
    a = p.parse_args(argv)
    if a.nfd_frac < 0 or a.nfd_frac > 1:
        p.error("--nfd-frac w zakresie 0..1")
    if a.stage2_sample_every < 1:
        p.error("--stage2-sample-every >= 1")
    return a


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = build(args)
    print(
        f"Zapisano {args.output}/tokenizer.json: scalen {cfg['n_merges_total']} "
        f"(baza {cfg['n_base_merges']}, etap 2 {cfg['n_stage2_merges_done']}/{cfg['n_stage2_merges_requested']}), "
        f"id_space {cfg['id_space']}, sha256 {cfg['tokenizer_json_sha256'][:16]}, "
        f"czas {cfg['timings']['total_s']} s, RAM {cfg['peak_rss_gb']} GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
