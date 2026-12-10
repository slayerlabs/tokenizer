"""Dane v0.2: zestaw rozwojowy 7 osi (dev), pule treningowe EU/CHAT/NOTATION i skladanie mieszanek.

Po ludzku. Ocena v0.2 to srednia z 7 rownowaznych osi bajtow na token: PL, EN, CODE, EU (inne jezyki europejskie),
MATH, CHAT (rozmowy wieloturowe), NOTATION (LaTeX, JSON/YAML/TOML/XML/CSV, ini/Makefile/Dockerfile, PGN, SMILES, IPA,
daty/UUID/IP/IBAN/hashe, regex). Osie PL, EN, CODE, MATH to istniejace zestawy testowe z `data/manifest.json`
(odtwarzane tu wg manifestu, z kontrola sha256); nowe osie to zestawy z tego modulu. To NASZ zestaw do mierzenia NASZYCH
wersji miedzy soba, nie do porownan z cudzymi tokenizerami.

Polecenia (`tokenizer-fetch-eval7 <polecenie>`; wymaga extra `data`: pyarrow, huggingface_hub):
  base-tests   odtwarza 7 istniejacych zestawow testowych do data/raw/test (sha256 musi zgadzac sie z manifest.json)
  dev          buduje nowe zestawy rozwojowe EU/CHAT/NOTATION do data/raw/dev7 i zapisuje data/manifest_v02.json
  pools        pobiera pule treningowe nowych domen (EU, CHAT, NOTATION) o rozmiarze wynikajacym z siatki wariantow
  mix          sklada jedna mieszanke (katalog .txt) z danych K0 (probka 2 v0.1) i pul
  check        dowod rozlacznosci: dev vs pule vs dane K0 (hash dokumentow, identyfikatory, wspolne dlugie linie)
  plan         tylko liczy kwoty bajtow mieszanki (bez dysku)

Zasady danych: tylko zrodla z jasna licencja (bez NC, bez gated), rewizje przypiete do commitow, dane tylko przez manifest
(poza gitem). Napisy w stylu tokenow specjalnych (`<|nazwa|>`) zamieniamy na nowa linie. Pliki dzielimy WYLACZNIE po "\\n"
(nigdy `str.splitlines`: U+2028 w JSONL rozcinalby dokumenty).
Rozlacznosc: dev i trening biora INNE pliki/podzialy (split test, inny miesiac, inny szard) albo dziela plik po skrocie
nazwy repozytorium (commitpackft), a dokument z hashem obecnym w dev jest odrzucany z puli.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from .fetch_data import (  # noqa: E402  (funkcje istniejacego modulu, bez zmian w nim)
    MAX_CHARS, MIN_CHARS, SHUFFLE_SEED_TEST, SHUFFLE_SEED_TRAIN, sanitize_specials, sha256_file, text_hash,
)

FW2 = "HuggingFaceFW/fineweb-2"
FW2_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
ULTRA = "HuggingFaceH4/ultrachat_200k"
ULTRA_REV = "8049631c405ae6576f93f445c6b8166f76f5505a"
OASST = "OpenAssistant/oasst2"
OASST_REV = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
NUMINA = "AI-MO/NuminaMath-CoT"
NUMINA_REV = "9d8d210c9f6a36c8f3cd84045668c9b7800ef517"
CPFT = "bigcode/commitpackft"
CPFT_REV = "fc56fe33c030c6daa414c2b112c932b8eed085e6"
LICHESS = "Lichess/standard-chess-games"
LICHESS_REV = "de4e636eddf568a9394cc01fb0b9e1da04a6babf"
PUBCHEM = "hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC"
PUBCHEM_REV = "d4240af10be3a99139ae33e240afcd1807dcb52d"
IPA = "StephanAkkerman/open-dict-words-ipa"
IPA_REV = "df46a5186988a425e38745b50c184fb855e5c92d"

EU_LANGS = ("deu", "fra", "spa", "ita", "ces", "nld", "por", "slk")
DEV_SEED = SHUFFLE_SEED_TEST
TRAIN_SEED = SHUFFLE_SEED_TRAIN
DEV_MB_NOTATION = 24.0  # suma bajtow dev osi NOTATION
DEV_MB_CHAT = 10.0
DEV_DOCS_EU = 500  # na jezyk
BASE_RATIO = {"pl": 35, "en": 28, "code": 25, "agent": 7, "math": 5}  # proporcje v0.1 (po odjeciu nowych grup)
MIX_GROUPS = ("pl", "en", "code", "agent", "math", "eu", "chat", "notation")

# Grupy starych zrodel (probka 2 v0.1): nazwa pliku (bez .txt) -> waga w grupie (wg limitow bajtow v0.1)
OLD_GROUPS: dict[str, dict[str, float]] = {
    "pl": {"train_pl_fineweb2": 55, "train_pl_finepdfs_edu": 30, "train_pl_wikipedia": 20},
    "en": {"train_en_fineweb_edu": 1},
    "code": {"train_code_python": 1},
    "agent": {"train_agent_glaive": 1, "train_agent_swe_traj": 1},
    "math": {"train_math_finemath": 1},
}


@dataclass(frozen=True)
class Comp:
    """Skladnik nowej domeny: dev i trening z (zwykle) roznych plikow tego samego zrodla."""

    name: str  # domena dev: eu_deu, chat_ultrachat, notation_json ...; plik puli: train_<name>.txt
    group: str  # eu | chat | notation
    kind: str
    weight: float  # udzial w osi/grupie (suma w grupie = 1 po normalizacji)
    repo: str
    revision: str
    license: str
    license_source: str
    dev: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)
    note: str = ""
    pool_mb: float = 0.0  # deklarowany rozmiar puli (MB); tylko dla dodatkowych pul PL (pl_pool=ext)

    @property
    def pool_name(self) -> str:
        return "train_" + self.name


def _eu() -> list[Comp]:
    out = []
    for lang in EU_LANGS:
        out.append(Comp(
            f"eu_{lang}", "eu", "fw2", 1.0, FW2, FW2_REV, "odc-by",
            "karta zbioru (front matter: license: odc-by); warunki Common Crawl: do sprawdzenia",
            dev={"path": f"data/{lang}_Latn/test/000_00000.parquet", "docs": DEV_DOCS_EU},
            train={"path": f"data/{lang}_Latn/train/000_00000.parquet"},
            note="split test vs train zbioru (inne pliki)",
        ))
    return out


CPFT_LIC = "mit (karta zbioru; per rekord permisywne licencje repozytoriow, rozklad w license_tally)"
CPFT_SRC = "karta zbioru bigcode/commitpackft: license mit, gated false; kolumna license per rekord"


def _cpft(name: str, lang: str, w: float, **kw) -> Comp:
    return Comp(f"notation_{name}", "notation", "commitpack", w, CPFT, CPFT_REV, CPFT_LIC, CPFT_SRC,
                dev={"path": f"data/{lang}/data.jsonl", "split": "repo-hash%10==0"},
                train={"path": f"data/{lang}/data.jsonl", "split": "repo-hash%10!=0"}, **kw)


def components() -> list[Comp]:
    c = _eu()
    c += [
        Comp("chat_ultrachat", "chat", "ultrachat", 60, ULTRA, ULTRA_REV, "mit",
             "karta zbioru (front matter: license: mit, gated: false)",
             dev={"path": "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"},
             train={"path": "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"},
             note="angielskie rozmowy wieloturowe; split test_sft vs train_sft"),
        Comp("chat_oasst2", "chat", "oasst2", 40, OASST, OASST_REV, "apache-2.0",
             "karta zbioru (front matter: license: apache-2.0, gated: false)",
             dev={"path": "data/validation-00000-of-00001-1deeef95c3248fe0.parquet"},
             train={"path": "data/train-00000-of-00001-88ba0162028a73fc.parquet"},
             note="rozmowy wielojezyczne (w tym PL); watek = sciezka korzen-lisc wg rankingu; split validation vs train"),
        Comp("notation_latex", "notation", "numina", 24, NUMINA, NUMINA_REV, "apache-2.0",
             "karta zbioru (front matter: license: apache-2.0, gated: false)",
             dev={"path": "data/train-00004-of-00005.parquet"}, train={"path": "data/train-00000-of-00005.parquet"},
             note="zadania i rozwiazania z LaTeX-em; inne pliki dev i trening"),
        _cpft("json", "json", 17), _cpft("yaml", "yaml", 11), _cpft("toml", "toml", 3), _cpft("xml", "xml", 9),
        _cpft("ini", "ini", 5), _cpft("makefile", "makefile", 1.5), _cpft("dockerfile", "dockerfile", 0.5),
        _cpft("csv", "csv", 1),
        Comp("notation_pgn", "notation", "lichess", 10, LICHESS, LICHESS_REV, "cc0-1.0",
             "karta zbioru (front matter: license: cc0-1.0, gated: false)",
             dev={"path": "data/year=2018/month=01/train-00000-of-00071.parquet"},
             train={"path": "data/year=2018/month=02/train-00000-of-00068.parquet"},
             note="partie PGN bez nazw graczy (nagłówki + ruchy z zegarem); inny miesiac dev i trening"),
        Comp("notation_smiles", "notation", "smiles", 4, PUBCHEM, PUBCHEM_REV, "cc0-1.0",
             "karta zbioru (front matter: license: cc0-1.0, gated: false)",
             dev={"path": "data/shard_100.parquet"}, train={"path": "data/shard_001.parquet"},
             note="linie SMILES (kolumna SMILES); inny szard dev i trening"),
        Comp("notation_ipa", "notation", "ipa", 3, IPA, IPA_REV, "mit",
             "karta zbioru (front matter: license: mit, gated: false)",
             dev={"split": "line-hash%10==0"}, train={"split": "line-hash%10!=0"},
             note="slowo + transkrypcja IPA, jezyki europejskie; podzial po hashu linii"),
        Comp("notation_synth", "notation", "synth", 10, "(wlasny generator)", "src/tokenizer_lab/fetch_eval7.py",
             "MIT (wygenerowane tym repozytorium)", "syntetyczne: daty ISO, UUID, IP, IBAN z poprawna suma, hashe, MAC, semver",
             dev={"seed": 7001}, train={"seed": 7002}, note="losowe identyfikatory w wierszach logow; rozne ziarna"),
        Comp("notation_regex", "notation", "regex", 1, CPFT, CPFT_REV, CPFT_LIC, CPFT_SRC,
             dev={"path": "data/python/data.jsonl", "split": "repo-hash%10==0"},
             train={"path": "data/python/data.jsonl", "split": "repo-hash%10!=0"},
             note="wiersze z literalami regex wyciagniete z plikow Pythona (re.compile/match/search/sub/...)"),
    ]
    return c


SKIPPED_NOTATIONS = {
    "gcode": "brak czystego zrodla: commitpackft 'g-code' to 35 KB glownie plikow .g (Genyris), nie G-code maszyn CNC",
    "emoji": "nie znaleziono zbioru z jasna licencja i naturalnym tekstem z emoji (zbiory emoji to grafiki, tweety maja warunki platformy)",
    "tex_dokumenty": "commitpackft 'tex' to 0,5 MB, za malo na udzial w osi; LaTeX pokrywa NuminaMath",
}


# ---------------------------------------------------------------------------------------------------------------------
# Rozszerzona pula PL (runda 5, `pl_pool: ext`). NOWE pliki/grupy wierszy tych samych zrodel co trening PL v0.1; stare
# pule i pliki K0 zostaja bez zmian (domyslny plan bit w bit jak dotad). Wagi w grupie pl ~ rozmiar puli (MB/3,33), wiec
# plan czerpie ze wszystkich zrodel proporcjonalnie do pojemnosci (stare 183+100+67 MB + nowe 200+150+100 MB = 800 MB).
# Rozlacznosc: inne pliki parquet niz dev (pl_finepdfs_edu 000_00010, pl_fineweb2_late 001_00004, dynaword wolne_lektury i
# dziennik_ustaw) i niz K0 (000_00000), a wikipedia z tego samego pliku co K0 tylko z grup wierszy spoza K0.
# ---------------------------------------------------------------------------------------------------------------------

FINEPDFS = "HuggingFaceFW/finepdfs-edu"
FINEPDFS_REV = "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde"
DYNAWORD = "SlayerLab/polish-dynaword"
DYNAWORD_REV = "cc80dd9ae30203a54cf669f402f25754d964cf3c"
# grupy wierszy dynaword/wikipedia uzyte w K0 (manifest.json, train_samples["2-1000-agent"].train_pl_wikipedia.row_groups_used)
K0_WIKI_GROUPS = (0, 20, 65, 77, 109, 160, 310, 385, 548, 617, 670, 681, 704, 719)
PL_POOL_MODES = ("base", "ext")
LIC_ODC_FW = "karta zbioru (front matter: license: odc-by); warunki Common Crawl: do sprawdzenia"


def pl_extra_components() -> list[Comp]:
    return [
        Comp("pl_fineweb2_x1", "plx", "fw2", 60, FW2, FW2_REV, "odc-by", LIC_ODC_FW,
             train={"path": "data/pol_Latn/train/000_00001.parquet"}, pool_mb=200.0,
             note="fineweb-2 pol_Latn, inny plik niz K0 (000_00000) i dev (001_00004)"),
        Comp("pl_finepdfs_edu_x1", "plx", "fw2", 45, FINEPDFS, FINEPDFS_REV, "odc-by", LIC_ODC_FW,
             train={"path": "data/pol_Latn/train/000_00001.parquet"}, pool_mb=150.0,
             note="finepdfs-edu pol_Latn, inny plik niz K0 (000_00000) i dev (000_00010)"),
        Comp("pl_wikipedia_x1", "plx", "dynawiki", 30, DYNAWORD, DYNAWORD_REV,
             "CC-BY-SA-3.0, CC-BY-SA-4.0 albo oba, per rekord",
             "karta podzbioru wikipedia.md (karta glowna: license other, per-record)",
             train={"path": "data/wikipedia/wikipedia.parquet", "skip_groups": K0_WIKI_GROUPS}, pool_mb=100.0,
             note="ten sam plik co K0, ale tylko grupy wierszy spoza K0 (skip_groups)"),
    ]


def pool_components() -> list[Comp]:
    """Wszystkie skladniki z pula pobierana do v02pool: nowe domeny plus dodatkowe pule PL."""
    return components() + pl_extra_components()


def pl_extra_overlaps() -> list[str]:
    """Statyczna kontrola rozlacznosci zrodel dodatkowych pul PL: te same (repo, plik) co dev PL albo co K0 (bez skip_groups)."""
    from . import fetch_data as fd

    dev = {(x.repo, x.path) for x in fd.SOURCES if x.role == "test"}
    k0 = {(x.repo, x.path) for x in fd.SOURCES if x.role == "train"}
    bad = []
    for c in pl_extra_components():
        key = (c.repo, c.train["path"])
        if key in dev:
            bad.append(f"{c.name}: plik {key[1]} jest zrodlem dev")
        if key in k0:
            groups = set(c.train.get("skip_groups", ()))
            if c.kind != "dynawiki" or not set(K0_WIKI_GROUPS) <= groups:
                bad.append(f"{c.name}: plik {key[1]} jest zrodlem K0 bez wykluczenia jego grup wierszy")
    return bad


def comp_by_name() -> dict[str, Comp]:
    return {c.name: c for c in components()}


def axis_comps(group: str) -> list[Comp]:
    return [c for c in components() if c.group == group]


# ---------------------------------------------------------------------------------------------------------------------
# Wspolne narzedzia: odczyt, filtry, zapis.
# ---------------------------------------------------------------------------------------------------------------------


def jsonl_lines(path: Path) -> Iterator[str]:
    """Linie pliku JSONL dzielone WYLACZNIE po '\\n' (nie splitlines i nie iteracja z universal newlines)."""
    with path.open("r", encoding="utf-8", newline="") as f:
        buf = ""
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            parts = buf.split("\n")
            buf = parts.pop()
            yield from parts
        if buf:
            yield buf


def open_pq(repo: str, rev: str, path: str):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    f = HfFileSystem().open(f"datasets/{repo}@{rev.replace('/', '%2F')}/{path}", "rb", block_size=16 << 20)
    return pq.ParquetFile(f)


def open_hf_text(repo: str, rev: str, path: str):
    """Plik tekstowy z Hub jako strumien bajtow (dla jsonl)."""
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{repo}@{rev.replace('/', '%2F')}/{path}", "rb", block_size=16 << 20)


def hf_lines(repo: str, rev: str, path: str) -> Iterator[str]:
    """Linie pliku z Hub, dzielone po '\\n', strumieniowo (bez pobierania calosci)."""
    f = open_hf_text(repo, rev, path)
    buf = b""
    while True:
        chunk = f.read(4 << 20)
        if not chunk:
            break
        buf += chunk
        parts = buf.split(b"\n")
        buf = parts.pop()
        for p in parts:
            yield p.decode("utf-8")
    if buf:
        yield buf.decode("utf-8")


def hub_meta(repo: str, rev: str, path: str) -> dict:
    from huggingface_hub import HfApi

    try:
        info = HfApi().get_paths_info(repo, [path], repo_type="dataset", revision=rev)[0]
        lfs = getattr(info, "lfs", None)
        return {"path": path, "size": getattr(info, "size", None),
                "sha256": getattr(lfs, "sha256", None) if lfs else None,
                "sha256_kind": "metadane LFS z Hub (nie liczone lokalnie)" if lfs else "plik poza LFS: brak sha256 w metadanych"}
    except Exception as e:  # siec/uprawnienia nie moga przewrocic budowy zbioru; brak sumy zapisujemy jawnie
        return {"path": path, "size": None, "sha256": None, "sha256_kind": f"brak metadanych ({type(e).__name__})"}


def clean(text: str) -> tuple[str, int]:
    return sanitize_specials(text)


@dataclass
class Picked:
    docs: list[str] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)
    bytes_utf8: int = 0
    dropped_dev_dup: int = 0
    scanned: int = 0
    specials_replaced: int = 0
    extra: dict = field(default_factory=dict)


def pick(stream: Iterable[tuple[str, str]], *, n_docs: int | None, byte_quota: int | None, min_chars: int = MIN_CHARS,
         max_chars: int = MAX_CHARS, exclude: frozenset[str] = frozenset()) -> Picked:
    """Wybiera dokumenty ze strumienia (tekst, id) az do liczby dokumentow albo limitu bajtow (jak select_docs)."""
    out = Picked()
    seen: set[str] = set()
    for text, did in stream:
        out.scanned += 1
        text, n = clean(text)
        out.specials_replaced += n
        if not text or not (min_chars < len(text) < max_chars):
            continue
        h = text_hash(text)
        if h in exclude:
            out.dropped_dev_dup += 1
            continue
        if h in seen:
            continue
        seen.add(h)
        out.docs.append(text)
        out.ids.append(did)
        out.bytes_utf8 += len(text.encode("utf-8"))
        if n_docs is not None and len(out.docs) >= n_docs:
            break
        if byte_quota is not None and out.bytes_utf8 >= byte_quota:
            break
    return out


def pq_rows(pf: Any, cols: list[str], seed: int, batch: int = 200, groups: list[int] | None = None) -> Iterator[dict]:
    order = groups if groups is not None else list(range(pf.num_row_groups))
    if groups is None:
        random.Random(seed).shuffle(order)
    for g in order:
        for b in pf.iter_batches(batch_size=batch, row_groups=[g], columns=cols):
            data = {c: b.column(c).to_pylist() for c in cols}
            for i in range(len(data[cols[0]])):
                yield {c: data[c][i] for c in cols}


# ---------------------------------------------------------------------------------------------------------------------
# Renderery i strumienie dla poszczegolnych rodzajow zrodel.
# ---------------------------------------------------------------------------------------------------------------------


def render_chat(messages: list[dict]) -> str:
    """Rozmowa jako tekst: 'role\\ntresc\\n' po kolei (bez naszych tokenow specjalnych: sa osobnymi ID)."""
    return "".join(f"{m['role']}\n{m['content']}\n" for m in messages)


def stream_fw2(c: Comp, role: str, seed: int) -> Iterator[tuple[str, str]]:
    pf = open_pq(c.repo, c.revision, c.dev["path"] if role == "dev" else c.train["path"])
    for r in pq_rows(pf, ["text", "id"], seed):
        yield r["text"], str(r["id"])


def stream_dynawiki(c: Comp, role: str, seed: int) -> Iterator[tuple[str, str]]:
    """Wikipedia z dynaword: grupy wierszy z pominieciem `skip_groups` (te z K0), reszta tasowana ziarnem."""
    pf = open_pq(c.repo, c.revision, c.train["path"])
    skip = set(c.train.get("skip_groups", ()))
    order = [g for g in range(pf.num_row_groups) if g not in skip]
    random.Random(seed).shuffle(order)
    for r in pq_rows(pf, ["text", "id"], seed, groups=order):
        yield r["text"], str(r["id"])


def stream_ultra(c: Comp, role: str, seed: int):
    pf = open_pq(c.repo, c.revision, (c.dev if role == "dev" else c.train)["path"])
    for r in pq_rows(pf, ["messages", "prompt_id"], seed):
        yield render_chat(r["messages"]), str(r["prompt_id"])


def oasst_threads(rows: list[dict], max_paths: int) -> Iterator[tuple[str, str]]:
    """Watki oasst2: z drzewa wiadomosci bierzemy do `max_paths` sciezek korzen-lisc, odpowiedzi wg rankingu (0 = najlepsza)."""
    kids: dict[str, list[dict]] = collections.defaultdict(list)
    roots: list[dict] = []
    for m in rows:
        if m.get("deleted") or m.get("review_result") is False:
            continue
        if m["parent_id"] in (None, "None", ""):
            roots.append(m)
        else:
            kids[m["parent_id"]].append(m)

    def key(m: dict):
        r = m.get("rank")
        return (1, 0) if r is None else (0, r)

    for root in sorted(roots, key=lambda m: m["message_id"]):
        paths = 0
        stack = [[root]]
        while stack and paths < max_paths:
            path = stack.pop()
            ch = sorted(kids.get(path[-1]["message_id"], []), key=key)
            if not ch:
                if len(path) >= 2:
                    paths += 1
                    role = {"prompter": "user", "assistant": "assistant"}
                    yield render_chat([{"role": role.get(m["role"], m["role"]), "content": m["text"]} for m in path]), \
                        f"{root['message_tree_id']}#{paths}"
                continue
            for k in reversed(ch):
                stack.append(path + [k])


def stream_oasst(c: Comp, role: str, seed: int):
    pf = open_pq(c.repo, c.revision, (c.dev if role == "dev" else c.train)["path"])
    cols = ["message_id", "parent_id", "text", "role", "rank", "deleted", "review_result", "message_tree_id"]
    rows = [r for r in pq_rows(pf, cols, seed, groups=list(range(pf.num_row_groups)))]
    threads = list(oasst_threads(rows, 1 if role == "dev" else 3))
    random.Random(seed).shuffle(threads)
    yield from threads


def stream_numina(c: Comp, role: str, seed: int):
    pf = open_pq(c.repo, c.revision, (c.dev if role == "dev" else c.train)["path"])
    for r in pq_rows(pf, ["problem", "solution", "source"], seed):
        if r["problem"] and r["solution"] and "\\" in r["solution"]:
            yield f"{r['problem']}\n\n{r['solution']}", hashlib.sha1((r["problem"] or "").encode()).hexdigest()[:16]


def repo_in_dev(repos: str) -> bool:
    return int(hashlib.md5((repos or "").encode()).hexdigest(), 16) % 10 == 0


MAX_PER_REPO = 5


def stream_cpft(c: Comp, role: str, seed: int, max_per_repo: int = MAX_PER_REPO):
    """commitpackft: nowa zawartosc plikow; podzial dev/train po hashu nazwy repozytorium; do 5 plikow na repozytorium."""
    cfg = c.dev if role == "dev" else c.train
    per_repo: collections.Counter = collections.Counter()
    for line in hf_lines(c.repo, c.revision, cfg["path"]):
        if not line.strip():
            continue
        d = json.loads(line)
        repos = d.get("repos") or ""
        if repo_in_dev(repos) != (role == "dev"):
            continue
        if per_repo[repos] >= max_per_repo:
            continue
        text = d.get("new_contents") or ""
        if 100 < len(text) < MAX_CHARS:
            per_repo[repos] += 1
            yield text, f"{repos.split(',')[0]}:{d.get('new_file') or d.get('commit')}"


REGEX_LINE = re.compile(r"""\bre\.(?:compile|match|search|sub|subn|findall|finditer|split|fullmatch)\(\s*r?(["'])(.+?)\1""")


def stream_regex(c: Comp, role: str, seed: int):
    """Wiersze z regexami z plikow Pythona; dokument = 40 kolejnych wierszy z jednego pliku/kilku plikow."""
    buf: list[str] = []
    n = 0
    for text, did in stream_cpft(c, role, seed, max_per_repo=40):
        for line in text.split("\n"):
            if REGEX_LINE.search(line) and len(line) < 400:
                buf.append(line.rstrip())
                if len(buf) >= 40:
                    n += 1
                    yield "\n".join(buf) + "\n", f"regex#{n}"
                    buf = []


def pgn_doc(r: dict) -> str:
    def tag(k: str, v: Any) -> str:
        return f'[{k} "{v}"]\n'
    d = r.get("UTCDate")
    t = r.get("UTCTime")
    head = (tag("Event", r.get("Event")) + tag("Site", r.get("Site")) + tag("Date", d.strftime("%Y.%m.%d") if d else "????.??.??")
            + tag("UTCTime", t.strftime("%H:%M:%S") if t else "??:??:??") + tag("Result", r.get("Result"))
            + tag("WhiteElo", r.get("WhiteElo")) + tag("BlackElo", r.get("BlackElo")) + tag("ECO", r.get("ECO"))
            + tag("Opening", r.get("Opening")) + tag("TimeControl", r.get("TimeControl"))
            + tag("Termination", r.get("Termination")))
    return head + "\n" + (r.get("movetext") or "") + "\n"


def stream_pgn(c: Comp, role: str, seed: int):
    pf = open_pq(c.repo, c.revision, (c.dev if role == "dev" else c.train)["path"])
    cols = ["Event", "Site", "Result", "UTCDate", "UTCTime", "WhiteElo", "BlackElo", "ECO", "Opening", "TimeControl",
            "Termination", "movetext"]
    for r in pq_rows(pf, cols, seed, batch=500):
        yield pgn_doc(r), str(r["Site"])


def stream_smiles(c: Comp, role: str, seed: int):
    pf = open_pq(c.repo, c.revision, (c.dev if role == "dev" else c.train)["path"])
    buf: list[str] = []
    ids: list[str] = []
    for r in pq_rows(pf, ["SMILES", "CID"], seed, batch=2000):
        if r["SMILES"]:
            buf.append(r["SMILES"])
            ids.append(str(r["CID"]))
        if len(buf) >= 60:
            yield "\n".join(buf) + "\n", ids[0]
            buf, ids = [], []


IPA_FILES = ("de.txt", "nl.txt", "fr_FR.txt", "es_ES.txt", "pt_BR.txt", "sv.txt", "nb.txt", "ro.txt", "en_US.txt")


def stream_ipa(c: Comp, role: str, seed: int):
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    lines: list[tuple[str, str]] = []
    for fn in IPA_FILES:
        p = hf_hub_download(c.repo, fn, repo_type="dataset", revision=c.revision)
        for ln in jsonl_lines(Path(p)):
            if not ln.strip():
                continue
            is_dev = int(hashlib.md5(f"{fn}:{ln}".encode()).hexdigest(), 16) % 10 == 0
            if is_dev == (role == "dev"):
                lines.append((fn, ln))
    rng.shuffle(lines)
    for i in range(0, len(lines) - 40, 40):
        chunk = lines[i : i + 40]
        yield "\n".join(l for _, l in chunk) + "\n", f"{chunk[0][0]}:{i}"


# --- synteza: identyfikatory, daty, sumy kontrolne ---------------------------------------------------------------------

_HEX = "0123456789abcdef"


def iban_pl(rng: random.Random) -> str:
    return _iban(rng, "PL", 26)


def _iban(rng: random.Random, cc: str, n: int) -> str:
    bban = "".join(rng.choice("0123456789") for _ in range(n))
    digits = "".join(str(int(ch, 36)) for ch in bban + cc + "00")
    check = 98 - int(digits) % 97
    return f"{cc}{check:02d}{bban}"


def iban_valid(iban: str) -> bool:
    s = iban[4:] + iban[:4]
    return int("".join(str(int(ch, 36)) for ch in s)) % 97 == 1


def synth_line(rng: random.Random) -> str:
    def hexs(n: int) -> str:
        return "".join(rng.choice(_HEX) for _ in range(n))

    def uuid4() -> str:
        return f"{hexs(8)}-{hexs(4)}-4{hexs(3)}-{rng.choice('89ab')}{hexs(3)}-{hexs(12)}"

    ts = dt.datetime(2020, 1, 1) + dt.timedelta(seconds=rng.randrange(0, 7 * 365 * 86400), milliseconds=rng.randrange(1000))
    tz = rng.choice(["Z", "+01:00", "+02:00", "-05:00", "+00:00"])
    iso = ts.strftime("%Y-%m-%dT%H:%M:%S") + f".{ts.microsecond // 1000:03d}" + tz
    ip4 = ".".join(str(rng.randrange(256)) for _ in range(4))
    ip6 = ":".join(f"{rng.randrange(65536):x}" for _ in range(8))
    mac = ":".join(hexs(2) for _ in range(6))
    kind = rng.randrange(12)
    if kind == 0:
        return f"{iso} INFO request_id={uuid4()} client={ip4} status={rng.choice([200, 201, 204, 301, 404, 500])}"
    if kind == 1:
        return f"{iso} WARN session {uuid4()} from {ip6} timeout after {rng.randrange(1, 9999)} ms"
    if kind == 2:
        return f"commit {hexs(40)}\nAuthor: dev <dev@example.org>\nDate:   {ts.strftime('%a %b %d %H:%M:%S %Y')} +0100\n"
    if kind == 3:
        return f"sha256:{hexs(64)}  artifact-{rng.randrange(1000)}.tar.gz"
    if kind == 4:
        return f"md5sum {hexs(32)} file{rng.randrange(100)}.bin"
    if kind == 5:
        return f"Przelew na rachunek {iban_pl(rng)} z dnia {ts.strftime('%Y-%m-%d')} kwota {rng.randrange(1, 99999)},{rng.randrange(100):02d} PLN"
    if kind == 6:
        cc, n = rng.choice([("DE", 18), ("FR", 23), ("GB", 18), ("NL", 14), ("ES", 20), ("IT", 23), ("CZ", 20)])
        return f"IBAN: {_iban(rng, cc, n)} BIC: {hexs(4).upper()}PL{rng.choice(['WA', 'KR', 'GD'])}XXX"
    if kind == 7:
        return f"eth0: {mac} inet {ip4}/{rng.randrange(8, 31)} brd {ip4.rsplit('.', 1)[0]}.255 mtu {rng.choice([1500, 9000, 1400])}"
    if kind == 8:
        return f'{{"id": "{uuid4()}", "created": "{iso}", "ip": "{ip4}", "ok": {rng.choice(["true", "false"])}}}'
    if kind == 9:
        return f"v{rng.randrange(10)}.{rng.randrange(30)}.{rng.randrange(100)}-rc.{rng.randrange(9)} released {ts.strftime('%d.%m.%Y %H:%M')}"
    if kind == 10:
        return f"{ip4} - - [{ts.strftime('%d/%b/%Y:%H:%M:%S')} +0000] \"GET /api/v{rng.randrange(1, 4)}/items/{rng.randrange(10**6)} HTTP/1.1\" 200 {rng.randrange(10**5)}"
    return f"git rev-parse HEAD -> {hexs(7)}; nonce=0x{hexs(16)}; ts={int(ts.timestamp())}"


def stream_synth(c: Comp, role: str, seed: int):
    rng = random.Random((c.dev if role == "dev" else c.train)["seed"])
    n = 0
    while True:
        n += 1
        yield "\n".join(synth_line(rng) for _ in range(30)) + "\n", f"synth#{n}"


STREAMS: dict[str, Callable] = {
    "fw2": stream_fw2, "ultrachat": stream_ultra, "oasst2": stream_oasst, "numina": stream_numina,
    "commitpack": stream_cpft, "lichess": stream_pgn, "smiles": stream_smiles, "ipa": stream_ipa,
    "synth": stream_synth, "regex": stream_regex, "dynawiki": stream_dynawiki,
}
MIN_CHARS_BY_KIND = {"smiles": 100, "ipa": 100, "regex": 100, "synth": 100, "oasst2": 60, "ultrachat": 100, "numina": 100,
                     "lichess": 200, "commitpack": 100}


def dev_quota(c: Comp, scale: float = 1.0) -> tuple[int | None, int | None]:
    """(n_docs, byte_quota) dev dla skladnika."""
    if c.group == "eu":
        return int(DEV_DOCS_EU * scale) or 1, None
    total = DEV_MB_CHAT if c.group == "chat" else DEV_MB_NOTATION
    wsum = sum(x.weight for x in axis_comps(c.group))
    return None, int(total * 1e6 * c.weight / wsum * scale)


def build_comp(c: Comp, role: str, *, byte_quota: int | None, n_docs: int | None, exclude: frozenset[str] = frozenset()) -> Picked:
    seed = DEV_SEED if role == "dev" else TRAIN_SEED
    stream = STREAMS[c.kind](c, role, seed)
    return pick(stream, n_docs=n_docs, byte_quota=byte_quota, min_chars=MIN_CHARS_BY_KIND.get(c.kind, MIN_CHARS),
                exclude=exclude)


def write_docs(docs: list[str], path: Path, jsonl: bool, src: str = "") -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        with path.open("w", encoding="utf-8", newline="") as w:
            for d in docs:
                w.write(json.dumps({"text": d, "src": src}, ensure_ascii=False) + "\n")
    else:
        with path.open("w", encoding="utf-8", newline="") as w:
            for d in docs:
                w.write(d if d.endswith("\n") else d + "\n")
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


# ---------------------------------------------------------------------------------------------------------------------
# Dev: zestaw 7 osi.
# ---------------------------------------------------------------------------------------------------------------------


def run_dev(out: Path, manifest_path: Path, scale: float = 1.0, only: list[str] | None = None) -> dict:
    manifest: dict = {"version": 1, "created": dt.date.today().isoformat(),
                      "opis": "zestaw rozwojowy 7 osi v0.2 (EU, CHAT, NOTATION nowe; PL, EN, CODE, MATH = data/manifest.json test)",
                      "skipped_notations": SKIPPED_NOTATIONS, "dev_sets": {}}
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["dev_sets"] = old.get("dev_sets", {})
    for c in components():
        if only and c.name not in only:
            continue
        n_docs, quota = dev_quota(c, scale)
        t0 = time.time()
        print(f"[dev] {c.name} ({c.kind}) docs={n_docs} bytes={quota}", flush=True)
        p = build_comp(c, "dev", byte_quota=quota, n_docs=n_docs)
        src = f"{c.repo}@{c.revision[:8]}"
        jl = write_docs(p.docs, out / f"{c.name}.jsonl", True, src)
        tx = write_docs(p.docs, out / f"{c.name}.txt", False)
        fpath = c.dev.get("path")
        manifest["dev_sets"][c.name] = {
            "axis": c.group.upper(), "kind": c.kind, "repo_id": c.repo, "revision": c.revision, "license": c.license,
            "license_source": c.license_source, "file": hub_meta(c.repo, c.revision, fpath) if fpath and c.kind != "synth" else None,
            "split": c.dev.get("split"), "note": c.note, "docs": len(p.docs), "bytes_utf8": p.bytes_utf8,
            "target": {"n_docs": n_docs, "byte_quota": quota}, "scanned_records": p.scanned,
            "special_like_strings_replaced_with_newline": p.specials_replaced,
            "jsonl": jl, "txt": tx, "seconds": round(time.time() - t0, 1),
            "doc_text_sha256_list_sha256": hashlib.sha256("\n".join(sorted(text_hash(d) for d in p.docs)).encode()).hexdigest(),
        }
        print(f"   docs={len(p.docs)} bytes={p.bytes_utf8} ({time.time() - t0:.0f}s)", flush=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_base_tests(out: Path, manifest_path: Path) -> dict:
    """Odtwarza 7 zestawow testowych z `data/manifest.json` i sprawdza sha256 tekstu (rozbieznosc = stop)."""
    from .fetch_data import SOURCES, SHUFFLE_SEED_TEST as SEED, open_parquet, select_docs, write_selection

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    want = {s["name"]: s["output"] for s in manifest["sources"] if s["role"] == "test"}
    done = {}
    for s in SOURCES:
        if s.role != "test":
            continue
        print(f"[test] {s.name}", flush=True)
        sel = select_docs(open_parquet(s), s, seed=SEED)
        res = write_selection(s, sel, out.parent, subdir=out.name)
        ok = res["txt_sha256"] == want[s.name]["txt_sha256"]
        done[s.name] = {"sha256_ok": ok, "docs": len(sel.docs)}
        if not ok:
            raise SystemExit(f"Test {s.name} rozni sie od manifestu (zbior sie zmienil?): przerywam.")
    return done


# ---------------------------------------------------------------------------------------------------------------------
# Mieszanki: kwoty bajtow, pule, skladanie.
# ---------------------------------------------------------------------------------------------------------------------


def parse_mix(text: str) -> dict[str, float]:
    mix: dict[str, float] = {}
    for part in filter(None, text.split(",")):
        k, sep, v = part.partition("=")
        if not sep or k.strip() not in ("eu", "chat", "notation"):
            raise ValueError(f"zly element mieszanki {part!r}; dozwolone: eu, chat, notation (reszta wg proporcji v0.1)")
        mix[k.strip()] = float(v)
    return mix


def parse_base_ratio(text: str) -> dict[str, float] | None:
    """`pl=45,en=23,...` -> proporcje starych grup (brakujace klucze z BASE_RATIO); pusty tekst = None (domyslne v0.1)."""
    if not text:
        return None
    out = dict(BASE_RATIO)
    for part in filter(None, text.split(",")):
        k, sep, v = part.partition("=")
        if not sep or k.strip() not in BASE_RATIO:
            raise ValueError(f"zly element base_ratio {part!r}; dozwolone klucze: {', '.join(BASE_RATIO)}")
        out[k.strip()] = float(v)
    return out


def full_shares(new: dict[str, float], base_ratio: dict[str, float] | None = None) -> dict[str, float]:
    """Procenty wszystkich 8 grup: nowe (eu/chat/notation) podane, stare w proporcji v0.1 (albo `base_ratio`) do reszty do 100."""
    n = {g: float(new.get(g, 0.0)) for g in ("eu", "chat", "notation")}
    rest = 100.0 - sum(n.values())
    if rest <= 0:
        raise ValueError("nowe grupy zajmuja 100% i wiecej")
    ratio = BASE_RATIO if base_ratio is None else {**BASE_RATIO, **base_ratio}
    if set(ratio) != set(BASE_RATIO) or any(v < 0 for v in ratio.values()) or sum(ratio.values()) <= 0:
        raise ValueError(f"zle base_ratio {base_ratio!r}")
    tot = sum(ratio.values())
    shares = {g: rest * v / tot for g, v in ratio.items()}
    shares.update(n)
    return shares


def group_members(group: str, pl_pool: str = "base") -> dict[str, float]:
    """Skladniki grupy: nazwa pliku (bez .txt) -> waga. `pl_pool="ext"`: grupa pl dostaje tez dodatkowe pule PL."""
    if pl_pool not in PL_POOL_MODES:
        raise ValueError(f"zle pl_pool {pl_pool!r}; dozwolone: {', '.join(PL_POOL_MODES)}")
    if group == "pl" and pl_pool == "ext":
        return {**OLD_GROUPS["pl"], **{c.pool_name: c.weight for c in pl_extra_components()}}
    if group in OLD_GROUPS:
        return dict(OLD_GROUPS[group])
    return {c.pool_name: c.weight for c in axis_comps(group)}


def plan_mix(shares: dict[str, float], mb: float, avail: dict[str, int] | None = None, pl_pool: str = "base") -> dict[str, dict]:
    """Kwota bajtow na plik. Gdy pula/plik ma mniej niz kwota, brak jest rozdzielany po rodzenstwie grupy (wg wag)."""
    total = mb * 1e6
    plan: dict[str, dict] = {}
    for g, pct in shares.items():
        if pct <= 0:
            continue
        members = group_members(g, pl_pool)
        target = total * pct / 100
        quota = {n: 0.0 for n in members}
        capacity = {n: (float("inf") if avail is None else float(avail.get(n, 0))) for n in members}
        need = target
        active = dict(members)
        while need > 1 and active:
            wsum = sum(active.values())
            short = 0.0
            for n, w in list(active.items()):
                give = need * w / wsum
                room = capacity[n] - quota[n]
                if give > room:
                    short += give - max(room, 0)
                    quota[n] += max(room, 0)
                    del active[n]
                else:
                    quota[n] += give
            need = short
        for n, q in quota.items():
            plan[n] = {"group": g, "quota": int(round(q)), "target": int(round(target * members[n] / sum(members.values()))),
                       "shortfall": int(round(max(0.0, target * members[n] / sum(members.values()) - q)))}
        plan.setdefault("_group_shortfall", {})[g] = int(round(max(0.0, need)))
    return plan


def cut_prefix(src: Path, dst: Path, nbytes: int) -> int:
    """Kopiuje poczatek pliku: do `nbytes` i dalej do konca biezacej linii (deterministyczny prefiks)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with src.open("rb") as r, dst.open("wb") as w:
        while written < nbytes:
            chunk = r.read(min(8 << 20, max(nbytes - written, 1)))
            if not chunk:
                return written
            w.write(chunk)
            written += len(chunk)
        tail = r.readline()
        w.write(tail)
        written += len(tail)
    return written


def cut_window(src: Path, dst: Path, nbytes: int, seed: int, key: str) -> int:
    """Jak `cut_prefix`, ale okno zaczyna sie od linii wylosowanej ziarnem (z zawinieciem na poczatek pliku).
    Ten sam rozmiar i te same udzialy, inne dokumenty; deterministyczne dla (seed, key)."""
    size = src.stat().st_size
    if nbytes >= size:
        return cut_prefix(src, dst, nbytes)
    dst.parent.mkdir(parents=True, exist_ok=True)
    off = random.Random(f"{seed}:{key}").randrange(size)
    written = 0
    with src.open("rb") as r, dst.open("wb") as w:
        r.seek(off)
        if off > 0:
            r.readline()  # dojdz do granicy linii (nie zaczynamy w polowie dokumentu)
        start = r.tell()
        if start >= size:
            r.seek(0)
            start = 0
        while written < nbytes:
            chunk = r.read(min(8 << 20, nbytes - written))
            if not chunk:
                if start == 0:
                    break
                r.seek(0)
                limit = min(nbytes - written, start)  # zawiniecie: nie wychodz poza punkt startu
                chunk = r.read(limit)
                if not chunk:
                    break
                w.write(chunk)
                written += len(chunk)
                break
            w.write(chunk)
            written += len(chunk)
        tail = r.readline()
        w.write(tail)
        written += len(tail)
    return written


def avail_bytes(k0_dir: Path, pool_dir: Path) -> dict[str, int]:
    out = {}
    for g in OLD_GROUPS.values():
        for n in g:
            p = k0_dir / f"{n}.txt"
            out[n] = p.stat().st_size if p.is_file() else 0
    for c in pool_components():
        p = pool_dir / f"{c.pool_name}.txt"
        out[c.pool_name] = p.stat().st_size if p.is_file() else 0
    return out


def run_mix(name: str, mix: dict[str, float], mb: float, k0_dir: Path, pool_dir: Path, out_dir: Path,
            sample_seed: int | None = None, base_ratio: dict[str, float] | None = None, pl_pool: str = "base") -> dict:
    avail = avail_bytes(k0_dir, pool_dir)
    shares = full_shares(mix, base_ratio)
    plan = plan_mix(shares, mb, avail, pl_pool)
    group_short = plan.pop("_group_shortfall", {})
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    files = {}
    for n, p in sorted(plan.items()):
        if p["quota"] <= 0:
            continue
        src = (k0_dir if n in {x for g in OLD_GROUPS.values() for x in g} else pool_dir) / f"{n}.txt"
        if sample_seed:  # None albo 0 = dotychczasowy deterministyczny prefiks (bit w bit jak dotad)
            got = cut_window(src, out_dir / f"{n}.txt", p["quota"], sample_seed, n)
        else:
            got = cut_prefix(src, out_dir / f"{n}.txt", p["quota"])
        files[n] = {**p, "bytes": got, "sha256": sha256_file(out_dir / f"{n}.txt")}
    total = sum(f["bytes"] for f in files.values())
    by_group: dict[str, int] = collections.Counter()
    for f in files.values():
        by_group[f["group"]] += f["bytes"]
    info = {"name": name, "mix_new_groups_pct": mix, "shares_pct": {g: round(v, 3) for g, v in shares.items()},
            "mb_target": mb, "bytes_total": total, **({"sample_seed": sample_seed} if sample_seed else {}),
            **({"base_ratio": base_ratio} if base_ratio else {}),
            **({"pl_pool": pl_pool} if pl_pool != "base" else {}),
            "share_pct_actual": {g: round(100 * b / total, 2) for g, b in by_group.items()},
            "group_shortfall_bytes": {g: v for g, v in group_short.items() if v > 0}, "files": files}
    dev = {g: round(by_group.get(g, 0) * 100 / total - shares[g], 2) for g in shares if shares[g] > 0}
    info["share_deviation_pp"] = dev
    info["share_deviation_over_0_5pp"] = {g: d for g, d in dev.items() if abs(d) > 0.5}
    (out_dir / "_mix.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return info


def grid_needs(grid: dict, mb_default: float, avail: dict[str, int] | None = None) -> dict[str, int]:
    """Najwiekszy potrzebny rozmiar puli (bajty) na skladnik nowych domen wsrod wszystkich wariantow siatki.

    `avail` (zmierzone rozmiary pul) wlacza rozdzial niedoboru po rodzenstwie grupy: wtedy potrzeba rodzenstwa rosnie
    o to, czego brakuje malym zrodlom. Rozmiar danych jest jeden na runde (`--mb` / MB)."""
    need: dict[str, int] = collections.defaultdict(int)
    for v in grid["variants"]:
        if v.get("data") == "v01":
            continue
        mix = {**grid.get("base_mix", {}), **v.get("mix", {})}
        br = v.get("base_ratio") or grid.get("defaults", {}).get("base_ratio")
        pl_pool = v.get("pl_pool") or grid.get("defaults", {}).get("pl_pool") or "base"
        plan = plan_mix(full_shares(mix, br), mb_default, avail, pl_pool)
        extra = {c.pool_name: c for c in pl_extra_components()}
        for n, p in plan.items():
            if n != "_group_shortfall" and p["group"] in ("eu", "chat", "notation"):
                need[n] = max(need[n], p["quota"])
            elif n in extra:  # dodatkowa pula PL: zawsze co najmniej deklarowany rozmiar (jedna pula na wszystkie warianty)
                need[n] = max(need[n], p["quota"], int(extra[n].pool_mb * 1e6))
    return dict(need)


def run_pools(pool_dir: Path, needs: dict[str, int], dev_dirs: list[Path], only: list[str] | None = None, headroom: float = 1.15,
              regrid: Callable[[dict[str, int]], dict[str, int]] | None = None, rounds: int = 5) -> dict:
    """Pobiera pule (prefiks deterministycznej selekcji) o rozmiarze `needs * headroom`; pomija pule juz wystarczajace.

    Po pobraniu `regrid(avail)` (gdy podano) liczy potrzeby ponownie ze zmierzonymi rozmiarami: zrodlo mniejsze od kwoty
    przerzuca brak na rodzenstwo, wiec rodzenstwo moze wymagac wiekszej puli. Powtarzamy do `rounds` razy."""
    exclude = dev_hashes(*dev_dirs)
    cmap = {c.pool_name: c for c in pool_components()}
    meta_path = pool_dir / "pools.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    pool_dir.mkdir(parents=True, exist_ok=True)
    for rnd in range(rounds):
        fetched = 0
        for pn, c in cmap.items():
            if only and pn not in only:
                continue
            want = int(needs.get(pn, 0) * headroom)
            if want <= 0:
                continue
            have = meta.get(pn, {}).get("bytes_utf8", 0)
            exhausted = meta.get(pn, {}).get("exhausted", False)
            if have >= needs[pn] or (exhausted and meta.get(pn, {}).get("target_bytes", 0) >= want):
                print(f"[pool] {pn}: juz jest {have} B (potrzeba {needs[pn]}){' (zrodlo wyczerpane)' if exhausted else ''}", flush=True)
                continue
            fetched += 1
            t0 = time.time()
            print(f"[pool] {pn}: cel {want} B", flush=True)
            p = build_comp(c, "train", byte_quota=want, n_docs=None, exclude=exclude)
            w = write_docs(p.docs, pool_dir / f"{pn}.txt", False)
            fpath = c.train.get("path")
            meta[pn] = {
                "group": c.group, "kind": c.kind, "repo_id": c.repo, "revision": c.revision, "license": c.license,
                "license_source": c.license_source, "file": hub_meta(c.repo, c.revision, fpath) if fpath and c.kind != "synth" else None,
                "split": c.train.get("split"), "target_bytes": want, "docs": len(p.docs), "bytes_utf8": p.bytes_utf8,
                "exhausted": p.bytes_utf8 < want, "shortfall_bytes": max(0, want - p.bytes_utf8),
                "dropped_as_in_dev_by_hash": p.dropped_dev_dup, "scanned_records": p.scanned,
                "special_like_strings_replaced_with_newline": p.specials_replaced, "txt": w,
                "doc_ids_sample": p.ids[:3], "seconds": round(time.time() - t0, 1),
            }
            print(f"   docs={len(p.docs)} bytes={p.bytes_utf8} shortfall={meta[pn]['shortfall_bytes']} ({time.time() - t0:.0f}s)", flush=True)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if regrid is None:
            break
        # do planu: tylko zrodla WYCZERPANE sa ograniczone swoim rozmiarem; pula, ktora jest mala tylko dlatego, ze tyle
        # zazadalismy, moze byc wieksza (nieograniczona), wiec niedobor rodzenstwa zwiekszy jej potrzebe i pobierzemy wiecej
        avail = {n: (m["bytes_utf8"] if m.get("exhausted") else 10**13) for n, m in meta.items()}
        for g in OLD_GROUPS.values():
            avail.update({n: 10**13 for n in g})  # stare zrodla: nie ograniczaja planu (K0 ma wlasna kontrole rozmiaru)
        for c in pool_components():
            avail.setdefault(c.pool_name, 10**13)
        new_needs = regrid(avail)
        grew = {n: v for n, v in new_needs.items() if v > needs.get(n, 0)}
        if not grew or fetched == 0 and rnd > 0:
            needs = {**needs, **new_needs}
            break
        needs = {**needs, **grew}
        print(f"[pool] niedobor rodzenstwa: zwiekszam potrzeby {sorted(grew)} (runda {rnd + 1})", flush=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return meta


def compare_dev_manifests(new: dict, ref: dict) -> dict:
    """Czy zestaw dev odtworzony na tej maszynie jest bajt w bajt ten sam co w manifescie repo (sha256 jsonl i txt)."""
    bad = {}
    for name, e in ref.get("dev_sets", {}).items():
        n = new.get("dev_sets", {}).get(name)
        if n is None:
            bad[name] = "brak"
            continue
        for kind in ("jsonl", "txt"):
            if e[kind]["sha256"] != n[kind]["sha256"]:
                bad[name] = f"{kind} sha256 rozny"
                break
    return {"checked": len(ref.get("dev_sets", {})), "mismatch": bad, "identical": not bad}


# ---------------------------------------------------------------------------------------------------------------------
# Rozlacznosc.
# ---------------------------------------------------------------------------------------------------------------------


def dev_files(dev_dirs: list[Path]) -> list[Path]:
    out: list[Path] = []
    for d in dev_dirs:
        out += sorted(d.glob("*.jsonl"))
    return out


def dev_hashes(*dirs: Path) -> frozenset[str]:
    """sha256 tekstow wszystkich dokumentow dev (7 osi) z plikow jsonl."""
    hs = set()
    for d in dirs:
        for f in sorted(d.glob("*.jsonl")):
            for line in jsonl_lines(f):
                if line.strip():
                    hs.add(text_hash(json.loads(line)["text"]))
    return frozenset(hs)


def _lines_hash(path: Path, min_len: int) -> Iterator[bytes]:
    with path.open("r", encoding="utf-8", newline="") as f:
        for ln in f:
            if len(ln) >= min_len:
                yield hashlib.blake2b(ln.encode("utf-8"), digest_size=8).digest()


def run_check(dev_dirs: list[Path], train_dirs: list[Path], min_len: int = 80, max_shared_frac: float = 0.01) -> dict:
    """Dowod rozlacznosci dev vs dane treningowe: dokumenty (sha256 tekstu), wspolne dlugie linie, wspolne pliki zrodlowe.

    Wynik `disjoint` = brak wspolnych dokumentow i udzial dev-linii znalezionych w treningu <= max_shared_frac
    (powtarzajace sie stopki stron moga sie zdarzyc, dlatego prog, nie zero)."""
    dev_doc = dev_hashes(*dev_dirs)
    dev_lines: dict[bytes, str] = {}
    n_dev_lines = 0
    for d in dev_dirs:
        for f in sorted(d.glob("*.jsonl")):
            for line in jsonl_lines(f):
                if not line.strip():
                    continue
                for ln in json.loads(line)["text"].split("\n"):
                    if len(ln) + 1 >= min_len:
                        n_dev_lines += 1
                        dev_lines.setdefault(hashlib.blake2b((ln + "\n").encode("utf-8"), digest_size=8).digest(), f.stem)
    hits: collections.Counter = collections.Counter()
    scanned_files = 0
    for d in train_dirs:
        for f in sorted(d.glob("*.txt")):
            scanned_files += 1
            for h in _lines_hash(f, min_len):
                dom = dev_lines.get(h)
                if dom:
                    hits[(dom, f.stem)] += 1
    total_hits = sum(hits.values())
    frac = total_hits / max(1, n_dev_lines)
    overlaps = pl_extra_overlaps()
    return {
        "method": f"sha256 tekstu dokumentow dev vs dokumenty odrzucone przy budowie puli (patrz pools.json) + wspolne linie >= {min_len} znakow (blake2b-8)",
        "dev_docs": len(dev_doc), "dev_long_lines": n_dev_lines, "train_files_scanned": scanned_files,
        "shared_long_lines": total_hits, "shared_long_lines_fraction_of_dev": round(frac, 6),
        "top_shared": [{"dev": a, "train_file": b, "lines": n} for (a, b), n in hits.most_common(8)],
        "pl_extra_source_overlaps": overlaps,
        "max_allowed_fraction": max_shared_frac, "disjoint": frac <= max_shared_frac and not overlaps,
    }


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dane v0.2: dev 7 osi, pule i mieszanki.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("base-tests")
    s.add_argument("--out", type=Path, default=Path("data/raw/test"))
    s.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    s = sub.add_parser("dev")
    s.add_argument("--out", type=Path, default=Path("data/raw/dev7"))
    s.add_argument("--manifest", type=Path, default=Path("data/manifest_v02.json"))
    s.add_argument("--scale", type=float, default=1.0, help="mnoznik rozmiaru dev (tylko do suchego przebiegu)")
    s.add_argument("--only", nargs="*", default=None)
    s.add_argument("--verify-against", type=Path, default=None, help="manifest dev w repo: sha256 zestawow musza sie zgadzac (exit 1)")
    s = sub.add_parser("pools")
    s.add_argument("--grid", type=Path, required=True)
    s.add_argument("--mb", type=float, default=1000.0)
    s.add_argument("--pool-dir", type=Path, default=Path("data/raw/v02pool"))
    s.add_argument("--dev-dir", type=Path, default=Path("data/raw/dev7"))
    s.add_argument("--test-dir", type=Path, default=Path("data/raw/test"))
    s.add_argument("--only", nargs="*", default=None)
    s = sub.add_parser("mix")
    s.add_argument("--name", required=True)
    s.add_argument("--mix", default="", help="eu=10,chat=5,notation=10 (reszta wg proporcji v0.1)")
    s.add_argument("--mb", type=float, default=1000.0)
    s.add_argument("--k0-dir", type=Path, required=True)
    s.add_argument("--pool-dir", type=Path, default=Path("data/raw/v02pool"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--base-ratio", default="", help="pl=45,en=23,code=20,agent=7,math=5 (domyslnie 35/28/25/7/5 z v0.1; podzial reszty po eu/chat/notation)")
    s.add_argument("--pl-pool", choices=PL_POOL_MODES, default="base",
                   help="ext = grupa PL czerpie tez z dodatkowych pul (train_pl_*_x1); domyslnie tylko stare pliki K0")
    s.add_argument("--sample-seed", type=int, default=None,
                   help="ziarno okna probkowania (replikat poziomu szumu): inne dokumenty, te same udzialy; domyslnie prefiks jak dotad")
    s = sub.add_parser("check")
    s.add_argument("--max-shared-frac", type=float, default=0.01, help="dopuszczalny udzial dlugich linii dev obecnych w treningu (wspolne dokumenty zawsze = blad)")
    s.add_argument("--dev-dir", type=Path, nargs="+", default=[Path("data/raw/dev7"), Path("data/raw/test")])
    s.add_argument("--train-dir", type=Path, nargs="+", required=True)
    s.add_argument("--json-out", type=Path, default=None)
    s = sub.add_parser("plan")
    s.add_argument("--mix", default="")
    s.add_argument("--base-ratio", default="")
    s.add_argument("--mb", type=float, default=1000.0)
    s.add_argument("--pl-pool", choices=PL_POOL_MODES, default="base")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.cmd == "base-tests":
        print(json.dumps(run_base_tests(a.out, a.manifest), indent=1))
    elif a.cmd == "dev":
        m = run_dev(a.out, a.manifest, a.scale, a.only)
        print(f"manifest: {a.manifest} ({len(m['dev_sets'])} zestawow)")
        if a.verify_against:
            res = compare_dev_manifests(m, json.loads(a.verify_against.read_text(encoding="utf-8")))
            print(json.dumps(res, ensure_ascii=False))
            return 0 if res["identical"] else 1
    elif a.cmd == "pools":
        grid = json.loads(a.grid.read_text(encoding="utf-8"))
        needs = grid_needs(grid, a.mb)
        print("potrzebne pule (B):", json.dumps(needs))
        run_pools(a.pool_dir, needs, [a.dev_dir, a.test_dir], a.only, regrid=lambda av: grid_needs(grid, a.mb, av))
    elif a.cmd == "mix":
        info = run_mix(a.name, parse_mix(a.mix), a.mb, a.k0_dir, a.pool_dir, a.out, a.sample_seed, parse_base_ratio(a.base_ratio), a.pl_pool)
        print(json.dumps({k: info[k] for k in ("name", "bytes_total", "share_pct_actual", "share_deviation_over_0_5pp")}))
    elif a.cmd == "check":
        res = run_check(a.dev_dir, a.train_dir, max_shared_frac=a.max_shared_frac)
        if a.json_out:
            a.json_out.parent.mkdir(parents=True, exist_ok=True)
            a.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0 if res["disjoint"] else 1
    elif a.cmd == "plan":
        plan = plan_mix(full_shares(parse_mix(a.mix), parse_base_ratio(a.base_ratio)), a.mb, None, a.pl_pool)
        plan.pop("_group_shortfall", None)
        print(json.dumps(plan, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
