"""Budowa korpusu E-005: ten sam TEKST dla wszystkich tokenizerow, w shardach o stalej mieszance.

Wejscie: `data_spec.json` (zrodla, kwoty, rewizje) albo lokalne pliki (smoke).
Wyjscie (katalog --out):
  train/shard-00000.jsonl ...   kazdy shard ma mieszanke bajtowa z `mix` (prefiks shardow tez ma te proporcje)
  eval/<domena>.jsonl           odlozony tekst per domena, z id dokumentu
  manifest.json                 shardy (bajty, sha256, bajty per domena), zrodla, rewizje, niedobory

Zasady:
- tekst po NFC; ciagi w stylu tokenow specjalnych `<|nazwa|>` zamieniane na nowa linie (tokenizer nie
  moze zobaczyc "prawdziwego" tokenu w danych); dokument 200 < znaki < 60000 (jak harness repo);
- bajty = len(text.encode("utf-8")) PO tej obrobce (to jest mianownik BPB);
- dedup po sha256 tekstu w calym korpusie i wzgledem opcjonalnego pliku `--forbidden-hashes`;
- dokumenty z puli tasowane ziarnem, wiec kolejnosc nie zalezy od niczego poza specyfikacja.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

SPECIAL_LIKE = re.compile(r"<\|[A-Za-z0-9_\-]{1,40}\|>")
MIN_CHARS, MAX_CHARS = 200, 60_000


def clean_text(text: str) -> str | None:
    t = unicodedata.normalize("NFC", text)
    t = SPECIAL_LIKE.sub("\n", t)
    if not (MIN_CHARS < len(t) < MAX_CHARS):
        return None
    return t


def text_sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


_REV_CACHE: dict[tuple[str, str | None], str] = {}


def resolve_revision(repo: str, rev: str | None) -> str:
    """Pelny 40-znakowy sha commita zbioru (krotki prefiks albo brak = rozwiazane przez Hub). Zapisywany w manifescie."""
    key = (repo, rev)
    if key not in _REV_CACHE:
        if rev and len(rev) == 40:
            _REV_CACHE[key] = rev
        else:
            from huggingface_hub import HfApi

            _REV_CACHE[key] = HfApi().dataset_info(repo, revision=rev).sha
    return _REV_CACHE[key]


def _open_remote(repo: str, path: str, rev: str | None):
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{repo}@{resolve_revision(repo, rev)}/{path}", "rb", block_size=16 << 20)


def license_ok(rec: dict, src: dict) -> bool:
    """Opcjonalny filtr licencji: `license_field` (lista licencji repo) i `allowed_licenses`; pusta lista = odrzut."""
    field = src.get("license_field")
    if not field:
        return True
    lics = [str(x).lower() for x in (rec.get(field) or [])]
    return bool(lics) and all(x in {a.lower() for a in src["allowed_licenses"]} for x in lics)


def iter_source(src: dict, seed: int) -> Iterator[tuple[str, str]]:
    """Daje (id_dokumentu, surowy_tekst) ze zrodla; kolejnosc grup wierszy tasowana ziarnem."""
    kind = src.get("kind", "parquet")
    col = src.get("text_col", "text")
    name = f"{src['repo']}/{src['file']}" if "repo" in src else src["path"]
    if kind == "jsonl_local":
        with open(src["path"], encoding="utf-8") as f:
            for i, line in enumerate(f):
                yield f"{name}#{i}", json.loads(line)[col]
        return
    f = _open_remote(src["repo"], src["file"], src.get("revision")) if "repo" in src else open(src["path"], "rb")
    if kind == "parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(f)
        groups = list(range(pf.num_row_groups))
        random.Random(f"e005-{seed}-{name}").shuffle(groups)
        for g in groups:
            tab = pf.read_row_group(g, columns=[col])
            for j, v in enumerate(tab.column(col).to_pylist()):
                if src.get("builder") == "swe_traj":  # trajektoria = lista wiadomosci {role, text}
                    v = "\n\n".join(f"[{m.get('role') or 'unknown'}]\n{m.get('text') or m.get('system_prompt') or ''}" for m in (v or []))
                if isinstance(v, str):
                    yield f"{name}@rg{g}#{j}", v
    elif kind == "json":  # lista JSON albo JSONL
        raw = f.read().decode("utf-8")
        recs = json.loads(raw) if raw.lstrip()[:1] == "[" else [json.loads(x) for x in raw.split("\n") if x.strip()]
        order = list(range(len(recs)))
        random.Random(f"e005-{seed}-{name}").shuffle(order)
        for i in order:
            if not license_ok(recs[i], src):
                continue
            v = recs[i].get(col)
            if isinstance(v, str):
                yield f"{name}#{i}", v
    else:
        raise ValueError(f"nieznany kind: {kind}")


class DomainStream:
    """Strumien oczyszczonych, unikalnych dokumentow jednej domeny z kilku zrodel wg wag bajtowych."""

    def __init__(self, sources: list[dict], seed: int, forbidden: set[str], seen: set[str]):
        self.iters = [iter_source(s, seed) for s in sources]
        self.weights = [float(s.get("weight", 1.0)) for s in sources]
        self.given = [0.0] * len(sources)
        self.alive = [True] * len(sources)
        self.forbidden, self.seen = forbidden, seen
        self.stats = {"read": 0, "kept": 0, "dropped_len": 0, "dropped_dup": 0, "dropped_forbidden": 0}

    def next(self) -> tuple[str, str] | None:
        while any(self.alive):
            # zrodlo najbardziej "zalegle" wzgledem swojej wagi
            cand = [i for i, a in enumerate(self.alive) if a]
            i = min(cand, key=lambda k: self.given[k] / self.weights[k])
            try:
                doc_id, raw = next(self.iters[i])
            except StopIteration:
                self.alive[i] = False
                continue
            self.stats["read"] += 1
            t = clean_text(raw)
            if t is None:
                self.stats["dropped_len"] += 1
                continue
            h = text_sha(t)
            if h in self.forbidden:
                self.stats["dropped_forbidden"] += 1
                continue
            if h in self.seen:
                self.stats["dropped_dup"] += 1
                continue
            self.seen.add(h)
            self.given[i] += len(t.encode("utf-8"))
            self.stats["kept"] += 1
            return doc_id, t
        return None


def collect(stream: "DomainStream", quota: int) -> list[tuple[str, str]]:
    """Zbiera dokumenty do kwoty bajtow; zwraca liste (id, tekst)."""
    out, got = [], 0
    while got < quota:
        item = stream.next()
        if item is None:
            break
        out.append(item)
        got += len(item[1].encode("utf-8"))
    return out


def build(spec: dict, out: Path, seed: int = 7, forbidden_path: str | None = None, allow_shortfall: bool = False) -> dict:
    """Najpierw pule domen (od najrzadszej: spec `pool_order`), dopiero potem sklejanie shardow.

    Niedobor puli konczy sie bledem ZANIM zacznie sie strumieniowanie duzych domen (PL, EN), bo na oplaconej
    instancji pozny blad kosztuje pieniadze. `allow_shortfall` zmienia blad w wpis w manifescie.
    """
    mix = spec["mix"]
    tot = sum(mix.values())
    shard_bytes = int(spec["shard_bytes"])
    n_shards = -(-int(spec["budget_bytes"]) // shard_bytes)
    forbidden = set(Path(forbidden_path).read_text().split()) if forbidden_path else set()
    seen: set[str] = set()
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    order = spec.get("pool_order") or list(spec["domains"])
    assert set(order) == set(spec["domains"]), "pool_order musi zawierac wszystkie domeny"

    revisions: dict[str, str] = {}
    for dom, d in spec["domains"].items():  # rewizje rozwiazane do pelnych sha PRZED pobieraniem
        for role in ("train", "eval"):
            for src in d[role]:
                if "repo" in src:
                    revisions[src["repo"]] = resolve_revision(src["repo"], src.get("revision"))

    eval_manifest, train_pool, streams, shortfalls = {}, {}, {}, {}
    for dom in order:  # eval pierwszy w domenie: jego hashe trafiaja do `seen`, wiec trening nie zawiera dokumentu z evalu
        d = spec["domains"][dom]
        ev = DomainStream(d["eval"], seed, forbidden, seen)
        docs = collect(ev, int(spec["eval_bytes_per_domain"]))
        with open(out / "eval" / f"{dom}.jsonl", "w", encoding="utf-8") as f:
            for doc_id, t in docs:
                f.write(json.dumps({"id": doc_id, "text": t, "bytes": len(t.encode("utf-8"))}, ensure_ascii=False) + "\n")
        eval_manifest[dom] = {"docs": len(docs), "bytes": sum(len(t.encode("utf-8")) for _, t in docs), "stats": ev.stats}
        quota = int(n_shards * shard_bytes * mix[dom] / tot)
        streams[dom] = DomainStream(d["train"], seed, forbidden, seen)
        train_pool[dom] = collect(streams[dom], quota)
        got = sum(len(t.encode("utf-8")) for _, t in train_pool[dom])
        if got < quota:
            shortfalls[dom] = quota - got
            if not allow_shortfall:
                raise SystemExit(f"NIEDOBOR domeny {dom}: {got:,} z {quota:,} B (po filtrach). Zmniejsz budzet, dodaj zrodla albo uzyj --allow-shortfall. Statystyki: {streams[dom].stats}")
        print(f"pula {dom}: {got:,} B ({len(train_pool[dom])} dok.)", flush=True)

    # sklejanie shardow: kazdy ma kwote bajtow per domena = udzial * shard_bytes (+- jeden dokument)
    cursors = {dom: 0 for dom in mix}
    shards = []
    for k in range(n_shards):
        rows, per_dom, sbytes = [], {}, 0
        for dom, share in mix.items():
            quota = shard_bytes * share / tot
            b = 0
            while b < quota and cursors[dom] < len(train_pool[dom]):
                doc_id, t = train_pool[dom][cursors[dom]]
                cursors[dom] += 1
                rows.append({"id": doc_id, "domain": dom, "text": t})
                b += len(t.encode("utf-8"))
            per_dom[dom] = b
            sbytes += b
        random.Random(f"e005-shard-{k}").shuffle(rows)
        name = f"shard-{k:05d}"
        path = out / "train" / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        shards.append({"id": name, "bytes": sbytes, "docs": len(rows), "bytes_by_domain": per_dom,
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {
        "spec": spec, "seed": seed, "resolved_revisions": revisions, "n_shards": len(shards), "shards": shards,
        "total_bytes": sum(s["bytes"] for s in shards), "shortfall_bytes_by_domain": shortfalls,
        "eval": eval_manifest, "train_stats": {d: s.stats for d, s in streams.items()},
        "forbidden_hashes": len(forbidden),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--forbidden-hashes", help="plik z sha256 tekstow (jeden na wiersz), ktorych nie wolno uzyc")
    ap.add_argument("--allow-shortfall", action="store_true")
    a = ap.parse_args()
    m = build(json.loads(Path(a.spec).read_text()), Path(a.out), a.seed, a.forbidden_hashes, a.allow_shortfall)
    print(f"shardow: {m['n_shards']}, bajtow: {m['total_bytes']:,}, niedobory: {m['shortfall_bytes_by_domain']}")


if __name__ == "__main__":
    main()
