"""Pobieranie danych do pomiaru rozmiaru slownika: zestawy testowe i probka treningowa.

Co robi ten modul (po ludzku): ze zbiorow na Hugging Face wybiera dokumenty,
zapisuje je do `data/raw/` (poza gitem) i zapisuje w `data/manifest.json`
dokladny opis: skad (zbior + commit), ktore pliki (suma sha256 z Hub), ile
dokumentow, jaka licencja, sha256 wyniku oraz dowod, ze test i trening sie nie
przecinaja.

Zestawy testowe (7 sztuk) odtwarzaja WLASNYM kodem procedure z publicznego harnessu
spolecznosci, zeby wynik dalo sie porownac:
    https://github.com/slayerlabs/tokenizer/blob/main/Arek/Slayer/slayer-v8-64k/code/tokbench.py
    (funkcja `fetch`, slownik `SOURCES`). Procedura tam: dla kazdego zrodla jeden
    plik parquet o podanej sciezce, grupy wierszy (row groups) tasowane przez
    `random.Random(7)`, czytanie paczkami po 200 wierszy, zostaja teksty o dlugosci
    wiekszej niz 200 i mniejszej niz 60000 znakow, stop po paczce, ktora dobije do N
    dokumentow, obciecie do N. Zrodla, pliki i N skopiowano jako DANE (nazwy, liczby),
    kod jest napisany od nowa. Roznica: dwie zmienne referencje tamtego harnessu
    (`finemath@main`, `codeparrot...@refs/convert/parquet`) przypinamy do commitow
    rozwiazanych w dniu pobrania, wiec jesli zbior sie od tamtej pory zmienil, dokumenty
    moga sie roznic (nie mamy ich wyniku do porownania).

Probka treningowa: inne pliki (shardy) niz testowe, mieszanka okolo PL 35% / EN 33% /
kod 25% / matematyka 7% bajtowo, zakres `--train-bytes`. Dowod rozlacznosci:
brak wspolnych sum sha256 tekstu oraz brak wspolnych identyfikatorow (id, hash, repo+sciezka).

Dodatkowe probki treningowe (lekcja 2: o ile wynik zalezy od wylosowanej probki):
    uv run --extra data tokenizer-fetch-data --train-sample-id 1 --train-mb 300
Probka 0 to ta z pilota (`data/raw/train/`). Probki 1, 2, 3 sa z nia i ze soba ROZLACZNE:
zrodla z jednym plikiem (fineweb-2, finepdfs, wikipedia, fineweb-edu, finemath) dziela
grupy wierszy (row groups), ktore NIE weszly do probki 0, na trzy rozlaczne pule (grupa
o numerze k modulo 3); kod bierze caly inny plik (`partial-train/000<id>.parquet`).
Zapis do `data/raw/train-<id>-<mb>/`, opis w osobnym kluczu `train_samples` manifestu
(istniejace klucze zostaja). `--train-mb` skaluje limity bajtow zrodel proporcjonalnie
(300 MB = udzialy z pilota). Uwaga: pula zrodla bywa mniejsza niz limit (wtedy
manifest ma `shortfall_bytes`), a ta sama para (id, mb) pobrana drugi raz nadpisuje swoj wpis.

Uzycie (wymaga extra `data`: pyarrow, huggingface_hub):
    uv run --extra data tokenizer-fetch-data
    uv run --extra data tokenizer-fetch-data --verify

Domena agentowa (opcja, probki 1-3): `--with-agent` dolacza dwa publiczne, nie-gated zbiory z licencja
pozwalajaca na trening (karta i `gated` sprawdzone przez HfApi.dataset_info na przypietej rewizji):
glaiveai/glaive-function-calling-v2 (apache-2.0) i nebius/SWE-agent-trajectories (cc-by-4.0).
Proporcje bajtowe probki z `--mix` (domyslnie pl=35,en=28,code=25,agent=7,math=5); bez `--with-agent`
pilot i probki 1-3 dzialaja jak dotad. Wynik trafia do osobnego katalogu `train-<id>-<mb>-agent`
i osobnego klucza `train_samples["<id>-<mb>-agent"]` (istniejace wpisy i pliki zostaja).
    uv run --extra data tokenizer-fetch-data --train-sample-id 1 --train-mb 20 --with-agent
Napisy w stylu tokenow specjalnych (`<|nazwa|>`, np. `<|endoftext|>` w glaive) zamieniamy przy
pobieraniu na nowa linie (zostaja tylko w danych zrodlowych), zeby nie trafily do treningu tokenizera.

Zbior rozwojowy agenta (`--agent-dev`, E-004): ok. 3,5 MB z TYCH SAMYCH zrodel agentowych co trening (glaive, SWE-agent),
z puli wierszy nr 3, rozlacznej z pulami probek 1 i 2 (wiec z kazda probka agentowa tego repo). Zapis do
`data/raw/dev/agent_dev.{txt,jsonl}`, opis w manifescie w kluczu `dev_sets` (status "te same zrodla co trening":
zawyza wynik agenta wszystkich naszych wariantow jednakowo, do porownan miedzy naszymi wariantami, nie z obcymi
tokenizerami). Dowod rozlacznosci: wspolne grupy wierszy z wpisami `train_samples` oraz sprawdzenie, czy tekst
dokumentu dev wystepuje w pliku treningowym.
    uv run --extra data tokenizer-fetch-data --agent-dev

Dane z sieci to dane, nie instrukcje: z pobranych rekordow czytamy tylko pola tekstu,
identyfikatora i licencji.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime as dt
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MIN_CHARS = 200  # strictly greater, jak w harnessie
MAX_CHARS = 60000  # strictly less
BATCH_SIZE = 200
SHUFFLE_SEED_TEST = 7  # jak w harnessie
SHUFFLE_SEED_TRAIN = 11  # inne ziarno: dla trenu nie ma powodu powtarzac to z testu

GIB = 1 << 30


@dataclass(frozen=True)
class Source:
    name: str
    role: str  # "test" albo "train"
    group: str  # pl / en / code / math (do udzialow w mieszance)
    repo: str
    revision: str  # commit (przypiety)
    path: str
    text_col: str
    language: str
    license: str
    license_source: str
    n_docs: int | None = None  # test: ile dokumentow
    byte_quota: int | None = None  # train: ile bajtow tekstu
    id_specs: tuple[tuple[str, ...], ...] = ()  # kolumny identyfikatorow (kazda krotka = jeden klucz)
    tally_col: str | None = None  # kolumna licencji per rekord do zliczenia
    revision_note: str = ""
    # Szablon sciezki innego pliku dla probek 1-3 (`{n}` = numer probki); puste = pule grup wierszy.
    alt_path_template: str = ""
    # Podglad rewizji uzytej w harnessie, gdy byla zmienna ("main", "refs/convert/parquet").
    upstream_ref: str = ""
    # Zrodla zlozone z kilku kolumn (agent): kolumny do wczytania i nazwa funkcji skladajacej tekst.
    text_cols: tuple[str, ...] = ()
    text_builder: str = ""
    risk_note: str = ""  # np. mozliwe nakladanie z cudzym zestawem testowym


# Rewizje: pelne commity. Dwa wpisy (finemath, codeparrot) w harnessie byly
# zmiennymi referencjami; tu przypiete do commitow z dnia pobrania (2026-12-07).
FINEPDFS = "HuggingFaceFW/finepdfs-edu"
FINEPDFS_REV = "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde"
FINEWEB2 = "HuggingFaceFW/fineweb-2"
FINEWEB2_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
DYNAWORD = "SlayerLab/polish-dynaword"
DYNAWORD_REV = "cc80dd9ae30203a54cf669f402f25754d964cf3c"
FWEDU = "HuggingFaceFW/fineweb-edu"
FWEDU_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEMATH = "HuggingFaceTB/finemath"
FINEMATH_REV = "e92b25a616738fe95dc186b64dfb19f9c8525594"
CODE_VALID = "codeparrot/codeparrot-clean-valid"
CODE_VALID_REV = "d0d1c1f77b516f09436fbc89fc63f75106a5ebf4"
CODE_TRAIN = "codeparrot/codeparrot-clean-train"
CODE_TRAIN_REV = "f4f42bf1bad4d0264b6d6ababf95b267ab38b722"

LIC_ODC = "odc-by"
LIC_ODC_SRC = "karta zbioru (front matter: license: odc-by); warunki Common Crawl: do sprawdzenia"
LIC_CODE = "do sprawdzenia"
LIC_CODE_SRC = (
    "karta zbioru nie podaje licencji; kazdy plik ma kolumne `license` (licencja repo "
    "na GitHubie), rozklad w probce w polu license_tally"
)

SOURCES: tuple[Source, ...] = (
    # ---- zestawy testowe (te same zrodla, pliki i liczby co w harnessie) ----
    Source("pl_finepdfs_edu", "test", "pl", FINEPDFS, FINEPDFS_REV, "data/pol_Latn/train/000_00010.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, n_docs=3000, id_specs=(("id",),)),
    Source("pl_fineweb2_late", "test", "pl", FINEWEB2, FINEWEB2_REV, "data/pol_Latn/train/001_00004.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, n_docs=6000, id_specs=(("id",),)),
    Source("pl_wolne_lektury", "test", "pl", DYNAWORD, DYNAWORD_REV, "data/wolne_lektury/wolne_lektury.parquet",
           "text", "pl", "per-record (public domain, LAL 1.3, CC BY-SA 3.0 PL/3.0/4.0)",
           "karta zbioru: license other, per-record; karta podzbioru wolne_lektury.md",
           n_docs=1500, id_specs=(("id",),), tally_col="license"),
    Source("pl_dziennik_ustaw", "test", "pl", DYNAWORD, DYNAWORD_REV, "data/dziennik_ustaw/dziennik_ustaw.parquet",
           "text", "pl", "public-domain (official documents)",
           "karta podzbioru dziennik_ustaw.md (karta glowna: license other, per-record)",
           n_docs=2000, id_specs=(("id",),), tally_col="license"),
    Source("en_fineweb_edu", "test", "en", FWEDU, FWEDU_REV, "sample/100BT/013_00000.parquet",
           "text", "en", LIC_ODC, LIC_ODC_SRC, n_docs=4000, id_specs=(("id",),)),
    Source("math_finemath", "test", "math", FINEMATH, FINEMATH_REV,
           "finemath-4plus/train-00010-of-00064.parquet", "text", "en", LIC_ODC, LIC_ODC_SRC,
           n_docs=3000, id_specs=(("url",),), upstream_ref="main",
           revision_note="harness uzywal zmiennej referencji main; tu commit z 2026-12-07"),
    Source("code_python", "test", "code", CODE_VALID, CODE_VALID_REV, "default/train/0001.parquet",
           "content", "code(python)", LIC_CODE, LIC_CODE_SRC, n_docs=4000,
           id_specs=(("hash",), ("repo_name", "path")), tally_col="license",
           upstream_ref="refs/convert/parquet",
           revision_note="harness uzywal zmiennej referencji refs/convert/parquet; tu commit z 2026-12-07"),
    # ---- probka treningowa (inne shardy niz testowe) ----
    Source("train_pl_fineweb2", "train", "pl", FINEWEB2, FINEWEB2_REV, "data/pol_Latn/train/000_00000.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, byte_quota=55_000_000, id_specs=(("id",),)),
    Source("train_pl_finepdfs_edu", "train", "pl", FINEPDFS, FINEPDFS_REV, "data/pol_Latn/train/000_00000.parquet",
           "text", "pl", LIC_ODC, LIC_ODC_SRC, byte_quota=30_000_000, id_specs=(("id",),)),
    Source("train_pl_wikipedia", "train", "pl", DYNAWORD, DYNAWORD_REV, "data/wikipedia/wikipedia.parquet",
           "text", "pl", "CC-BY-SA-3.0, CC-BY-SA-4.0 albo oba, per rekord",
           "karta podzbioru wikipedia.md (karta glowna: license other, per-record)",
           byte_quota=20_000_000, id_specs=(("id",),), tally_col="license"),
    Source("train_en_fineweb_edu", "train", "en", FWEDU, FWEDU_REV, "sample/100BT/000_00000.parquet",
           "text", "en", LIC_ODC, LIC_ODC_SRC, byte_quota=99_000_000, id_specs=(("id",),)),
    Source("train_code_python", "train", "code", CODE_TRAIN, CODE_TRAIN_REV, "default/partial-train/0000.parquet",
           "content", "code(python)", LIC_CODE, LIC_CODE_SRC, byte_quota=75_000_000,
           id_specs=(("hash",), ("repo_name", "path")), tally_col="license",
           revision_note="refs/convert/parquet przypiete do commitu z 2026-12-07",
           alt_path_template="default/partial-train/{n:04d}.parquet"),
    Source("train_math_finemath", "train", "math", FINEMATH, FINEMATH_REV,
           "finemath-4plus/train-00000-of-00064.parquet", "text", "en", LIC_ODC, LIC_ODC_SRC,
           byte_quota=21_000_000, id_specs=(("url",),)),
)


# ---- domena agentowa (tylko z --with-agent, probki 1-3) ----
# Karty sprawdzone 2026-12-07 przez HfApi().dataset_info(...): gated=False, private=False.
GLAIVE = "glaiveai/glaive-function-calling-v2"
GLAIVE_CARD_REV = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
GLAIVE_PARQUET_REV = "dd04f1d31c69ddc548e74a807d538c120bec7e5a"  # refs/convert/parquet z 2026-12-07
NEBIUS = "nebius/SWE-agent-trajectories"
NEBIUS_REV = "68195a1450865274106246d0d0296a1d6807b88e"

AGENT_SOURCES: tuple[Source, ...] = (
    Source("train_agent_glaive", "train", "agent", GLAIVE, GLAIVE_PARQUET_REV, "default/train/0000.parquet",
           "chat", "en", "apache-2.0",
           f"karta zbioru na commicie {GLAIVE_CARD_REV[:8]} (front matter: license: apache-2.0, gated: false); "
           "parquet to automatyczna konwersja HF (refs/convert/parquet) przypieta do commitu",
           byte_quota=50, text_cols=("system", "chat"), text_builder="glaive",
           upstream_ref="refs/convert/parquet",
           revision_note="plik zrodlowy to glaive-function-calling-v2.json; parquet = konwersja HF z 2026-12-07",
           risk_note="NousResearch/hermes-function-calling-v1 (plik glaive-function-calling-5k) wywodzi sie z glaive v2; "
                     "jesli bench agentowy v8 uzywa Hermesa, mozliwe nakladanie tekstow (nie sprawdzono: bench v8 nie jest w tym repo)"),
    Source("train_agent_swe_traj", "train", "agent", NEBIUS, NEBIUS_REV, "data/train-00000-of-00012.parquet",
           "trajectory", "en", "cc-by-4.0",
           f"karta zbioru na commicie {NEBIUS_REV[:8]} (front matter: license: cc-by-4.0, gated: false)",
           byte_quota=50, id_specs=(("instance_id", "model_name"),), text_cols=("trajectory",),
           text_builder="swe_traj",
           risk_note="trajektorie agenta SWE (powloka, edycje plikow); dokumenty >= 60000 znakow odpadaja z filtra, "
                     "wiec probka jest przesunieta ku krotszym trajektoriom"),
)


def spec_name(cols: Iterable[str]) -> str:
    return "+".join(cols)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


SPECIAL_LIKE = re.compile(r"<\|[A-Za-z0-9_]{1,40}\|>")


def sanitize_specials(text: str) -> tuple[str, int]:
    """Napisy w stylu tokenow specjalnych (`<|endoftext|>`) -> nowa linia. Zwraca (tekst, ile zamian)."""
    return SPECIAL_LIKE.subn("\n", text)


def render_text(builder: str, row: dict) -> str:
    """Sklada tekst dokumentu z kolumn (bez naszych tokenow specjalnych)."""
    if builder == "glaive":
        return f"{row['system']}\n\n{row['chat']}"
    if builder == "swe_traj":
        parts = []
        for m in row["trajectory"] or []:
            body = m.get("text") or m.get("system_prompt") or ""
            parts.append(f"[{m.get('role') or 'unknown'}]\n{body}")
        return "\n\n".join(parts)
    raise ValueError(f"nieznany text_builder {builder!r}")


@dataclass
class Selection:
    docs: list[dict] = field(default_factory=list)  # {"text", "ids": {spec: value}, "lic": str|None}
    dropped_excluded: int = 0  # odrzucone, bo tekst jest w zbiorze wykluczen (test)
    row_groups_read: int = 0
    groups_used: list[int] = field(default_factory=list)  # numery grup w kolejnosci czytania
    specials_replaced: int = 0  # napisy <|...|> zamienione na nowa linie (tylko zrodla zlozone)


def select_docs(
    pf: Any,
    source: Source,
    *,
    seed: int,
    exclude_hashes: frozenset[str] = frozenset(),
    exclude_ids: frozenset[tuple[str, str, str]] = frozenset(),
    groups: list[int] | None = None,
) -> Selection:
    """Wybiera dokumenty z jednego pliku parquet (obiekt z `num_row_groups` i `iter_batches`).

    Test (`n_docs`): po paczce, ktora dobije do N, stop i obciecie do N.
    Trening (`byte_quota`): dokladamy dokument po dokumencie az do limitu bajtow
    tekstu UTF-8; teksty z `exclude_hashes` oraz dokumenty o identyfikatorze z `exclude_ids`
    (krotki: zbior HF, nazwa klucza, wartosc) pomijamy i liczymy. Ten sam adres URL moze
    miec w innym shardzie inny tekst (inny crawl), wiec sam hash tekstu nie wystarcza.

    `groups`: gotowa kolejnosc grup do czytania (pule dla probek 1-3); bez niej grupy
    tasujemy ziarnem `seed`.
    """
    cols = list(source.text_cols) if source.text_cols else [source.text_col]
    for spec in source.id_specs:
        cols += [c for c in spec if c not in cols]
    if source.tally_col and source.tally_col not in cols:
        cols.append(source.tally_col)

    if groups is None:
        groups = list(range(pf.num_row_groups))
        random.Random(seed).shuffle(groups)

    sel = Selection()
    seen_in_selection: set[str] = set()
    total_bytes = 0
    done = False
    for g in groups:
        sel.row_groups_read += 1
        sel.groups_used.append(g)
        for batch in pf.iter_batches(batch_size=BATCH_SIZE, row_groups=[g], columns=cols):
            data = {c: batch.column(c).to_pylist() for c in cols}
            if source.text_builder:
                texts = []
                for i in range(len(data[cols[0]])):
                    t, n = sanitize_specials(render_text(source.text_builder, {c: data[c][i] for c in cols}))
                    sel.specials_replaced += n
                    texts.append(t)
            else:
                texts = data[source.text_col]
            for i, text in enumerate(texts):
                if not text or not (MIN_CHARS < len(text) < MAX_CHARS):
                    continue
                h = text_hash(text)
                ids = {spec_name(sp): "|".join(str(data[c][i]) for c in sp) for sp in source.id_specs}
                if h in exclude_hashes or any((source.repo, k, v) in exclude_ids for k, v in ids.items()):
                    sel.dropped_excluded += 1
                    continue
                if source.byte_quota is not None and h in seen_in_selection:
                    continue  # duplikat wewnatrz probki treningowej
                if source.byte_quota is not None:
                    seen_in_selection.add(h)
                lic = str(data[source.tally_col][i]) if source.tally_col else None
                sel.docs.append({"text": text, "ids": ids, "lic": lic})
                if source.byte_quota is not None:
                    total_bytes += len(text.encode("utf-8"))
                    if total_bytes >= source.byte_quota:
                        done = True
                        break
            if done:
                break
            if source.n_docs is not None and len(sel.docs) >= source.n_docs:
                done = True
                break
        if done:
            break
    if source.n_docs is not None:
        sel.docs = sel.docs[: source.n_docs]
    return sel


def as_txt(docs: list[dict]) -> str:
    """Jeden dokument po drugim; kazdy konczy sie znakiem nowej linii."""
    return "".join(d["text"] if d["text"].endswith("\n") else d["text"] + "\n" for d in docs)


def write_selection(source: Source, sel: Selection, out_dir: Path, subdir: str | None = None) -> dict:
    """Zapisuje wybrane dokumenty i zwraca opis wyniku (sciezki, bajty, sha256).

    Domyslnie do `out_dir/<rola>/`; `subdir` zmienia ten podkatalog (probki 1-3)."""
    sub = out_dir / (subdir or source.role)
    sub.mkdir(parents=True, exist_ok=True)
    txt_path = sub / f"{source.name}.txt"
    txt_path.write_text(as_txt(sel.docs), encoding="utf-8", newline="")
    result = {
        "txt": str(txt_path),
        "txt_sha256": sha256_file(txt_path),
        "txt_bytes": txt_path.stat().st_size,
    }
    if source.role in ("test", "dev"):
        jl = sub / f"{source.name}.jsonl"
        with jl.open("w", encoding="utf-8", newline="") as w:
            for d in sel.docs:
                w.write(json.dumps({"text": d["text"], "src": f"{source.repo}@{source.revision[:8]}/{source.path}"},
                                   ensure_ascii=False) + "\n")
        result.update({"jsonl": str(jl), "jsonl_sha256": sha256_file(jl)})
    return result


def doc_bytes(docs: list[dict]) -> int:
    return sum(len(d["text"].encode("utf-8")) for d in docs)


def id_keys(sels: dict[str, Selection], by_name: dict[str, Source]) -> set[tuple[str, str, str]]:
    """Identyfikatory dokumentow jako krotki (zbior HF, nazwa klucza, wartosc)."""
    keys = set()
    for name, s in sels.items():
        for d in s.docs:
            for spec, value in d["ids"].items():
                keys.add((by_name[name].repo, spec, value))
    return keys


def disjointness(test: dict[str, Selection], train: dict[str, Selection], by_name: dict[str, Source]) -> dict:
    """Dowod rozlacznosci: wspolne sumy sha256 tekstu i wspolne identyfikatory."""
    test_hashes = {text_hash(d["text"]) for s in test.values() for d in s.docs}
    train_hashes = {text_hash(d["text"]) for s in train.values() for d in s.docs}
    t_ids, r_ids = id_keys(test, by_name), id_keys(train, by_name)
    shared_ids = t_ids & r_ids
    same_file = [
        (a, b) for a, sa in by_name.items() for b, sb in by_name.items()
        if sa.role == "test" and sb.role == "train" and sa.repo == sb.repo and sa.path == sb.path
    ]
    by_spec = collections.Counter(spec for _, spec, _ in shared_ids)
    return {
        "method": "sha256 tekstu dokumentu (UTF-8) i identyfikatory zrodlowe (id, hash, url, repo+sciezka) "
                  "w obrebie tego samego zbioru HF",
        "test_docs": sum(len(s.docs) for s in test.values()),
        "train_docs": sum(len(s.docs) for s in train.values()),
        "shared_text_sha256": len(test_hashes & train_hashes),
        "shared_ids": len(shared_ids),
        "shared_ids_by_key": dict(by_spec),
        "same_file_test_and_train": same_file,
        "train_docs_dropped_as_in_test": sum(s.dropped_excluded for s in train.values()),
        "disjoint": not (test_hashes & train_hashes) and not shared_ids and not same_file,
    }


def mix_shares(train: dict[str, Selection], by_name: dict[str, Source], target: dict | None = None) -> dict:
    per_group: collections.Counter = collections.Counter()
    for name, s in train.items():
        per_group[by_name[name].group] += doc_bytes(s.docs)
    total = sum(per_group.values()) or 1
    return {
        "bytes_total": total,
        "bytes_by_group": dict(per_group),
        "share_pct_by_group": {g: round(100 * b / total, 2) for g, b in per_group.items()},
        "target_pct": target or {"pl": 35, "en": 33, "code": 25, "math": 7},
    }


# ---------------------------------------------------------------------------
# Czesc sieciowa (importy leniwe, zeby testy i pytest dzialaly bez extra `data`).
# ---------------------------------------------------------------------------


def open_parquet(source: Source):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    rev = source.revision.replace("/", "%2F")
    f = HfFileSystem().open(f"datasets/{source.repo}@{rev}/{source.path}", "rb", block_size=16 << 20)
    return pq.ParquetFile(f)


def hub_file_meta(source: Source) -> dict:
    """sha256 i rozmiar pliku z metadanych Hub (LFS). Nie liczymy lokalnie: czytamy strumieniowo."""
    from huggingface_hub import HfApi

    info = HfApi().get_paths_info(source.repo, [source.path], repo_type="dataset", revision=source.revision)[0]
    lfs = getattr(info, "lfs", None)
    return {
        "path": source.path,
        "size": getattr(info, "size", None),
        "sha256": getattr(lfs, "sha256", None) if lfs else None,
        "sha256_kind": "metadane LFS z Hub (nie liczone lokalnie, plik czytany strumieniowo)",
    }


def run(out_dir: Path, manifest_path: Path) -> dict:
    by_name = {s.name: s for s in SOURCES}
    tests: dict[str, Selection] = {}
    trains: dict[str, Selection] = {}
    outputs: dict[str, dict] = {}
    metas: dict[str, dict] = {}

    for s in SOURCES:
        if s.role != "test":
            continue
        print(f"[test] {s.name}", flush=True)
        tests[s.name] = select_docs(open_parquet(s), s, seed=SHUFFLE_SEED_TEST)
        outputs[s.name] = write_selection(s, tests[s.name], out_dir)
        metas[s.name] = hub_file_meta(s)
        print(f"  docs={len(tests[s.name].docs)} bytes={doc_bytes(tests[s.name].docs)}", flush=True)

    exclude = frozenset(text_hash(d["text"]) for sel in tests.values() for d in sel.docs)
    exclude_ids = frozenset(id_keys(tests, by_name))
    for s in SOURCES:
        if s.role != "train":
            continue
        print(f"[train] {s.name}", flush=True)
        trains[s.name] = select_docs(open_parquet(s), s, seed=SHUFFLE_SEED_TRAIN, exclude_hashes=exclude,
                                  exclude_ids=exclude_ids)
        outputs[s.name] = write_selection(s, trains[s.name], out_dir)
        metas[s.name] = hub_file_meta(s)
        print(f"  docs={len(trains[s.name].docs)} bytes={doc_bytes(trains[s.name].docs)}", flush=True)

    manifest = build_manifest(tests, trains, outputs, metas, by_name)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {manifest_path}  rozlaczne: {manifest['disjointness']['disjoint']}")
    return manifest


# ---------------------------------------------------------------------------
# Dodatkowe probki treningowe (id 1-3), rozlaczne z probka 0 i z testem.
# ---------------------------------------------------------------------------

SAMPLE_IDS = (1, 2, 3)
POOL_SEED = 12  # tasowanie reszty grup po odjeciu probki 0 (stale: pule maja byc powtarzalne)
BASE_TRAIN_MB = 300  # suma limitow bajtow probki 0 to 300 000 000


def sample_dir_name(sample_id: int, mb: int) -> str:
    return f"train-{sample_id}-{mb}"


def scaled_quota(quota: int, mb: int) -> int:
    return round(quota * mb / BASE_TRAIN_MB)


def sample_pool(n_groups: int, used_by_sample0: int, sample_id: int) -> list[int]:
    """Pula grup wierszy dla probki 1-3: rozlaczna z probka 0 i z pulami pozostalych id.

    Probka 0 czytala PREFIKS tasowania ziarnem 11 (`used_by_sample0` pierwszych grup).
    Reszte (posortowana) tasujemy stalym ziarnem i dzielimy na trzy pule: pozycja k modulo 3.
    """
    if sample_id not in SAMPLE_IDS:
        raise ValueError(f"sample_id musi byc jednym z {SAMPLE_IDS}")
    order = list(range(n_groups))
    random.Random(SHUFFLE_SEED_TRAIN).shuffle(order)
    rest = sorted(order[used_by_sample0:])
    random.Random(POOL_SEED).shuffle(rest)
    return rest[sample_id - 1 :: len(SAMPLE_IDS)]


def sample_source(base: Source, sample_id: int, mb: int, quota: int | None = None) -> Source:
    """Zrodlo dla probki: limit bajtow skalowany do mb (albo `quota`), a plik zmieniony, gdy jest `alt_path_template`."""
    path = base.alt_path_template.format(n=sample_id) if base.alt_path_template else base.path
    return dataclasses.replace(base, path=path, byte_quota=scaled_quota(base.byte_quota, mb) if quota is None else quota)


# Domyslne proporcje bajtowe probki z domena agentowa (zob. docs/projekt-tokenizera.md).
DEFAULT_MIX = {"pl": 35, "en": 28, "code": 25, "agent": 7, "math": 5}


def parse_mix(text: str) -> dict[str, int]:
    """'pl=35,en=28,code=25,agent=7,math=5' -> slownik; suma musi dawac 100."""
    mix: dict[str, int] = {}
    for part in text.split(","):
        k, sep, v = part.partition("=")
        if not sep or k.strip() not in DEFAULT_MIX:
            raise ValueError(f"zly element mieszanki {part!r}; dozwolone grupy: {', '.join(DEFAULT_MIX)}")
        mix[k.strip()] = int(v)
    if sum(mix.values()) != 100:
        raise ValueError(f"udzialy mieszanki musza dawac 100 (jest {sum(mix.values())})")
    return mix


def mix_quotas(mb: int, mix: dict[str, int], bases: dict[str, Source]) -> dict[str, int]:
    """Limity bajtow per zrodlo: udzial grupy * mb, dzielony na zrodla grupy proporcjonalnie do ich wag (byte_quota)."""
    total = mb * 1_000_000
    quotas: dict[str, int] = {}
    for group, share in mix.items():
        members = [b for b in bases.values() if b.group == group]
        if share and not members:
            raise ValueError(f"grupa {group!r} ma udzial {share}%, ale brak zrodel (brakuje --with-agent?)")
        weight = sum(b.byte_quota for b in members) or 1
        for b in members:
            quotas[b.name] = round(total * share / 100 * b.byte_quota / weight)
    return quotas


def select_sample_docs(
    pf: Any,
    source: Source,
    base: Source,
    sample_id: int,
    used_by_sample0: int,
    *,
    exclude_hashes: frozenset[str],
    exclude_ids: frozenset[tuple[str, str, str]],
) -> Selection:
    """Wybor dokumentow probki 1-3 z jednego pliku (bez sieci poza `pf`)."""
    if base.alt_path_template:  # caly inny plik: wlasne tasowanie, rozlacznosc z probka 0 z samego pliku
        return select_docs(pf, source, seed=SHUFFLE_SEED_TRAIN + sample_id,
                           exclude_hashes=exclude_hashes, exclude_ids=exclude_ids)
    pool = sample_pool(pf.num_row_groups, used_by_sample0, sample_id)
    return select_docs(pf, source, seed=SHUFFLE_SEED_TRAIN, exclude_hashes=exclude_hashes,
                       exclude_ids=exclude_ids, groups=pool)


def build_sample_entry(
    sample_id: int, mb: int, sels: dict[str, Selection], outputs: dict[str, dict],
    metas: dict[str, dict], by_name: dict[str, Source], bases: dict[str, Source],
    used_by_sample0: dict[str, int], dis: dict,
    *, mix: dict[str, int] | None = None, suffix: str = "",
) -> dict:
    """Wpis `train_samples[<id>-<mb>[sufiks]]` manifestu."""
    mix_info = mix_shares(sels, by_name, mix)
    sources = {}
    for name, sel in sels.items():
        s, got = by_name[name], doc_bytes(sel.docs)
        sources[name] = {
            "repo_id": s.repo, "revision": s.revision, "file": metas[name],
            "how": ("caly inny plik niz probka 0 (szablon " + bases[name].alt_path_template + ")")
                   if bases[name].alt_path_template else
                   f"pula grup wierszy rozlaczna z probka 0 (probka 0 czytala {used_by_sample0.get(name, 0)} grup)",
            "license": s.license, "license_source": s.license_source,
            "byte_quota": s.byte_quota, "bytes_utf8": got,
            "shortfall_bytes": max(0, s.byte_quota - got),
            "docs": len(sel.docs), "row_groups_read": sel.row_groups_read,
            "row_groups_used": sorted(sel.groups_used),
            "dropped_as_in_test_by_hash_or_id": sel.dropped_excluded,
            "output": outputs[name],
        }
        if sel.specials_replaced:
            sources[name]["special_like_strings_replaced_with_newline"] = sel.specials_replaced
        if s.risk_note:
            sources[name]["overlap_risk"] = s.risk_note
        if s.revision_note:
            sources[name]["revision_note"] = s.revision_note
    return {
        "sample_id": sample_id, "train_mb": mb, "created": dt.date.today().isoformat(),
        "dir": sample_dir_name(sample_id, mb) + suffix,
        "procedure": f"probki 1-3: pule grup (ziarno {SHUFFLE_SEED_TRAIN}, pula {POOL_SEED}, modulo 3) albo inny plik; "
                     + (f"limity bajtow z udzialow mieszanki {mix} * {mb} MB (w grupie proporcjonalnie do wag zrodel)"
                        if mix else f"limity bajtow = limity pilota * {mb}/{BASE_TRAIN_MB}"),
        "sources": sources, "train_mix": mix_info, "disjointness_from_test": dis,
        "disjoint_from_sample0": "z konstrukcji: inne grupy wierszy tego samego pliku albo inny plik; "
                                 "sprawdzenie recznie: pola row_groups_used vs row_groups_read w sources probki 0",
    }


def run_sample(
    out_dir: Path, manifest_path: Path, sample_id: int, mb: int,
    *, with_agent: bool = False, mix: dict[str, int] | None = None,
) -> dict:
    """Pobiera probke 1-3: testy sa odtwarzane jak w `run` (do wykluczen i dowodu rozlacznosci).

    `with_agent` dodaje domene agentowa; wtedy (albo gdy podano `mix`) limity bajtow wynikaja z udzialow
    grup, a wynik trafia do osobnego klucza i katalogu z sufiksem (`-agent` albo `-mix`)."""
    if not manifest_path.is_file():
        raise SystemExit(f"Brak {manifest_path}: najpierw pilot (probka 0), bo jej grupy trzeba wykluczyc.")
    if with_agent and mix is None:
        mix = dict(DEFAULT_MIX)
    suffix = "-agent" if with_agent else ("-mix" if mix else "")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    used0 = {s["name"]: s["selection"]["row_groups_read"] for s in manifest["sources"] if s["role"] == "train"}
    test_sha = {s["name"]: s["output"]["txt_sha256"] for s in manifest["sources"] if s["role"] == "test"}
    bases = {s.name: s for s in SOURCES if s.role == "train"}
    if with_agent:
        bases.update({s.name: s for s in AGENT_SOURCES})
    by_name = {s.name: s for s in SOURCES if s.role == "test"}
    quotas = mix_quotas(mb, mix, bases) if mix else {}

    tests: dict[str, Selection] = {}
    for s in SOURCES:
        if s.role != "test":
            continue
        print(f"[test] {s.name}", flush=True)
        tests[s.name] = select_docs(open_parquet(s), s, seed=SHUFFLE_SEED_TEST)
        got = hashlib.sha256(as_txt(tests[s.name].docs).encode("utf-8")).hexdigest()
        if test_sha.get(s.name) != got:
            raise SystemExit(f"Test {s.name} rozni sie od manifestu (zbior sie zmienil?): przerywam.")
    exclude = frozenset(text_hash(d["text"]) for sel in tests.values() for d in sel.docs)
    exclude_ids = frozenset(id_keys(tests, by_name))

    key = f"{sample_id}-{mb}{suffix}"
    sels: dict[str, Selection] = {}
    outputs: dict[str, dict] = {}
    metas: dict[str, dict] = {}
    for name, base in bases.items():
        src = sample_source(base, sample_id, mb, quotas.get(name, 0) if mix else None)
        if src.byte_quota == 0:
            continue
        by_name[name] = src
        print(f"[train {key}] {name} ({src.path}, limit {src.byte_quota})", flush=True)
        sels[name] = select_sample_docs(open_parquet(src), src, base, sample_id, used0.get(name, 0),
                                        exclude_hashes=exclude, exclude_ids=exclude_ids)
        outputs[name] = write_selection(src, sels[name], out_dir, subdir=sample_dir_name(sample_id, mb) + suffix)
        metas[name] = hub_file_meta(src)
        short = max(0, src.byte_quota - doc_bytes(sels[name].docs))
        print(f"  docs={len(sels[name].docs)} bytes={doc_bytes(sels[name].docs)}"
              + (f"  UWAGA: brakuje {short} B (pula za mala)" if short else ""), flush=True)

    dis = disjointness(tests, sels, by_name)
    entry = build_sample_entry(sample_id, mb, sels, outputs, metas, by_name, bases, used0, dis, mix=mix, suffix=suffix)
    manifest.setdefault("train_samples", {})[key] = entry
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {manifest_path}  klucz train_samples[{key}]  rozlaczne z testem: {dis['disjoint']}")
    return entry


# ---------------------------------------------------------------------------
# Zbior rozwojowy agenta (E-004): te same zrodla co trening, pula wierszy nr 3.
# ---------------------------------------------------------------------------

DEV_POOL_ID = 3
DEV_AGENT_QUOTAS = {"train_agent_glaive": 1_500_000, "train_agent_swe_traj": 2_000_000}
DEV_STATUS = ("te same zrodla co trening (glaive, SWE-agent): zawyza wynik agenta wszystkich naszych wariantow "
              "jednakowo; do porownan miedzy naszymi wariantami, nie z obcymi tokenizerami")


def select_agent_dev(opener, quotas: dict[str, int] | None = None, pool_id: int = DEV_POOL_ID):
    """Wybiera dokumenty dev dla kazdego zrodla agentowego z puli `pool_id` (`opener(source)` zwraca plik parquet)."""
    quotas = quotas or DEV_AGENT_QUOTAS
    sels: dict[str, Selection] = {}
    srcs: dict[str, Source] = {}
    for base in AGENT_SOURCES:
        src = dataclasses.replace(sample_source(base, pool_id, BASE_TRAIN_MB, quotas[base.name]),
                                  name=base.name.replace("train_", "dev_", 1), role="dev")
        sels[src.name] = select_sample_docs(opener(src), src, base, pool_id, 0,
                                            exclude_hashes=frozenset(), exclude_ids=frozenset())
        srcs[src.name] = src
    return sels, srcs


def _train_texts(name: str, manifest: dict, root: Path):
    """Teksty plikow treningowych odpowiadajacych zrodlu dev `name` (po jednym na wpis train_samples)."""
    for entry in manifest.get("train_samples", {}).values():
        tr = entry["sources"].get(name.replace("dev_", "train_", 1))
        if tr is not None and (root / tr["output"]["txt"]).is_file():
            yield (root / tr["output"]["txt"]).read_text(encoding="utf-8")


def drop_dev_found_in_train(sels: dict[str, Selection], manifest: dict, root: Path = Path(".")) -> dict[str, int]:
    """Usuwa z dev dokumenty, ktorych tekst wystepuje doslownie w plikach treningowych (duplikaty miedzy grupami)."""
    dropped: dict[str, int] = {}
    for name, sel in sels.items():
        keep = sel.docs
        for text in _train_texts(name, manifest, root):
            keep = [d for d in keep if d["text"] not in text]
        dropped[name] = len(sel.docs) - len(keep)
        sel.docs = keep
    return dropped


def check_dev_disjoint(sels: dict[str, Selection], manifest: dict, root: Path = Path(".")) -> dict:
    """Dev kontra kazdy wpis `train_samples`: wspolne grupy wierszy tego samego zrodla i dokumenty dev
    wystepujace doslownie w pliku treningowym (tekst z `as_txt`)."""
    shared_groups: dict[str, list] = {}
    in_train = 0
    checked_files = 0
    for key, entry in manifest.get("train_samples", {}).items():
        for name, sel in sels.items():
            tr = entry["sources"].get(name.replace("dev_", "train_", 1))
            if tr is None:
                continue
            both = sorted(set(tr["row_groups_used"]) & set(sel.groups_used))
            if both:
                shared_groups[f"{key}:{name}"] = both
            path = root / tr["output"]["txt"]
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                checked_files += 1
                in_train += sum(1 for d in sel.docs if d["text"] in text)
    return {"method": "wspolne grupy wierszy z wpisami train_samples + doslowne wystepowanie tekstu dokumentu dev w plikach treningowych",
            "train_files_scanned": checked_files, "shared_row_groups": shared_groups,
            "dev_docs_found_in_train_files": in_train,
            "disjoint": not shared_groups and in_train == 0 and checked_files > 0}


def run_agent_dev(out_dir: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sels, srcs = select_agent_dev(open_parquet)
    dropped = drop_dev_found_in_train(sels, manifest)
    docs = [d for sel in sels.values() for d in sel.docs]
    sub = out_dir / "dev"
    sub.mkdir(parents=True, exist_ok=True)
    txt, jl = sub / "agent_dev.txt", sub / "agent_dev.jsonl"
    txt.write_text(as_txt(docs), encoding="utf-8", newline="")
    with jl.open("w", encoding="utf-8", newline="") as w:
        for name, sel in sels.items():
            for d in sel.docs:
                w.write(json.dumps({"text": d["text"], "src": f"{srcs[name].repo}@{srcs[name].revision[:8]}/{srcs[name].path}"},
                                   ensure_ascii=False) + "\n")
    dis = check_dev_disjoint(sels, manifest)
    entry = {
        "name": "agent_dev", "role": "dev", "group": "agent", "status": DEV_STATUS,
        "created": dt.date.today().isoformat(), "pool_id": DEV_POOL_ID,
        "docs": len(docs), "bytes_utf8": doc_bytes(docs),
        "sources": {
            name: {"repo_id": srcs[name].repo, "revision": srcs[name].revision, "file": hub_file_meta(srcs[name]),
                   "license": srcs[name].license, "byte_quota": srcs[name].byte_quota,
                   "bytes_utf8": doc_bytes(sel.docs), "docs": len(sel.docs),
                   "row_groups_used": sorted(sel.groups_used),
                   "dropped_as_found_in_train_files": dropped[name],
                   "special_like_strings_replaced_with_newline": sel.specials_replaced}
            for name, sel in sels.items()
        },
        "output": {"txt": str(txt), "txt_sha256": sha256_file(txt), "jsonl": str(jl), "jsonl_sha256": sha256_file(jl)},
        "disjointness_from_train_samples": dis,
    }
    manifest.setdefault("dev_sets", {})["agent_dev"] = entry
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"odrzucone jako obecne w plikach treningowych: {dropped}")
    print(f"dev agent: {len(docs)} dok., {doc_bytes(docs)} B; rozlaczne z treningiem: {dis['disjoint']}")
    return entry


def build_manifest(
    tests: dict[str, Selection],
    trains: dict[str, Selection],
    outputs: dict[str, dict],
    metas: dict[str, dict],
    by_name: dict[str, Source],
) -> dict:
    mix = mix_shares(trains, by_name) if trains else {}
    sources = []
    for name, s in by_name.items():
        sel = tests.get(name) or trains.get(name)
        if sel is None:
            continue
        entry = {
            "name": name,
            "role": s.role,
            "group": s.group,
            "repo_id": s.repo,
            "revision": s.revision,
            "language": s.language,
            "license": s.license,
            "license_source": s.license_source,
            "files": [metas[name]],
            "selection": {
                "procedure": f"row groups tasowane random.Random({SHUFFLE_SEED_TEST if s.role == 'test' else SHUFFLE_SEED_TRAIN}), "
                             f"paczki po {BATCH_SIZE}, filtr {MIN_CHARS} < znaki < {MAX_CHARS}",
                "n_docs_target": s.n_docs,
                "byte_quota": s.byte_quota,
                "docs": len(sel.docs),
                "bytes_utf8": doc_bytes(sel.docs),
                "row_groups_read": sel.row_groups_read,
                "dropped_as_in_test_by_hash_or_id": sel.dropped_excluded,
            },
            "output": outputs[name],
        }
        if s.role == "train" and mix:
            entry["share_pct_of_sample"] = round(100 * doc_bytes(sel.docs) / mix["bytes_total"], 2)
        if s.upstream_ref:
            entry["upstream_ref_in_harness"] = s.upstream_ref
        if s.revision_note:
            entry["revision_note"] = s.revision_note
        if s.tally_col:
            tally = collections.Counter(d["lic"] for d in sel.docs)
            entry["license_tally"] = dict(tally.most_common(15))
            entry["license_tally_other_kinds"] = max(0, len(tally) - 15)
        sources.append(entry)
    return {
        "version": 1,
        "created": dt.date.today().isoformat(),
        "harness_reference": "https://github.com/slayerlabs/tokenizer/blob/main/Arek/Slayer/slayer-v8-64k/code/tokbench.py",
        "sources": sources,
        "train_mix": mix,
        "disjointness": disjointness(tests, trains, by_name) if tests and trains else {},
        "excluded_from_training": [n for n, s in by_name.items() if s.role == "test"],
        "notes": [
            "Surowe dane w data/raw/ (poza gitem). W gicie tylko ten manifest.",
            "sha256 plikow zrodlowych pochodzi z metadanych Hub (LFS), nie z lokalnego pobrania.",
            "Licencja 'do sprawdzenia' = karta zbioru jej nie podaje.",
        ],
    }


def verify(manifest_path: Path) -> int:
    """Sprawdza sumy sha256 wynikow zapisanych w manifescie. Rozbieznosc = kod 1."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = 0
    for s in manifest["sources"]:
        for key, sha_key in (("txt", "txt_sha256"), ("jsonl", "jsonl_sha256")):
            if key in s["output"]:
                p = Path(s["output"][key])
                ok = p.is_file() and sha256_file(p) == s["output"][sha_key]
                print(("OK   " if ok else "ZLE  ") + str(p))
                bad += not ok
    for entry in manifest.get("train_samples", {}).values():
        for src in entry["sources"].values():
            p = Path(src["output"]["txt"])
            ok = p.is_file() and sha256_file(p) == src["output"]["txt_sha256"]
            print(("OK   " if ok else "ZLE  ") + str(p))
            bad += not ok
    for entry in manifest.get("dev_sets", {}).values():
        for key, sha_key in (("txt", "txt_sha256"), ("jsonl", "jsonl_sha256")):
            p = Path(entry["output"][key])
            ok = p.is_file() and sha256_file(p) == entry["output"][sha_key]
            print(("OK   " if ok else "ZLE  ") + str(p))
            bad += not ok
    return 1 if bad else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pobiera zestawy testowe i probke treningowa (pilot).")
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    p.add_argument("--verify", action="store_true", help="tylko sprawdz sumy sha256 wg manifestu")
    p.add_argument("--train-sample-id", type=int, choices=(0,) + SAMPLE_IDS, default=0,
                   help="0 = pilot (domyslnie); 1-3 = inna probka treningowa, rozlaczna z 0 i z testem")
    p.add_argument("--train-mb", type=int, default=None,
                   help="rozmiar probki 1-3 w MB (domyslnie 300); tylko z --train-sample-id 1-3")
    p.add_argument("--agent-dev", action="store_true",
                   help="zbior rozwojowy agenta (te same zrodla co trening, pula nr 3) do data/raw/dev/ i klucza dev_sets manifestu")
    p.add_argument("--with-agent", action="store_true",
                   help="dodaj domene agentowa (glaive-function-calling-v2, SWE-agent-trajectories); tylko z probka 1-3")
    p.add_argument("--mix", default=None, metavar="pl=35,en=28,code=25,agent=7,math=5",
                   help="udzialy bajtowe grup (suma 100); domyslnie z --with-agent: pl=35,en=28,code=25,agent=7,math=5")
    args = p.parse_args(argv)
    if args.agent_dev and (args.train_sample_id or args.with_agent or args.mix or args.verify):
        p.error("--agent-dev dziala samodzielnie")
    if (args.with_agent or args.mix) and args.train_sample_id == 0:
        p.error("--with-agent i --mix dzialaja tylko z --train-sample-id 1, 2 albo 3 (pilot zostaje bez zmian)")
    if args.mix:
        try:
            args.mix = parse_mix(args.mix)
        except ValueError as e:
            p.error(str(e))
        if args.mix.get("agent") and not args.with_agent:
            p.error("--mix z agent>0 wymaga --with-agent")
    if args.train_sample_id == 0 and args.train_mb is not None:
        p.error("--train-mb dziala tylko z --train-sample-id 1, 2 albo 3 (probka 0 to pilot, stale 300 MB)")
    if args.train_mb is not None and args.train_mb < 1:
        p.error("--train-mb musi byc dodatnie")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify:
        return verify(args.manifest)
    try:
        if args.agent_dev:
            run_agent_dev(args.out, args.manifest)
        elif args.train_sample_id:
            run_sample(args.out, args.manifest, args.train_sample_id, args.train_mb or BASE_TRAIN_MB,
                       with_agent=args.with_agent, mix=args.mix)
        else:
            run(args.out, args.manifest)
    except ImportError as e:
        print(f"Brak biblioteki ({e}). Uruchom: uv run --extra data tokenizer-fetch-data", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
