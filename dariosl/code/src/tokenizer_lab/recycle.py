"""Recykling martwych tokenow (E-004, os z sekcji 8 pkt 2 docs/projekt-tokenizera.md).

Po co. Po zbudowaniu tokenizera (tokenizer-train-super) czesc tokenow nigdy nie pojawia sie w
kodowaniu danych: zostaly "zjedzone" przez pozniejsze, dluzsze scalenia. Zajmuja ID (czyli wiersze
macierzy embeddingow), a nic nie robia. Usuwamy je i na ich miejsce dokladamy kolejne scalenia
etapu 2, do tego samego rozmiaru slownika.

Dlaczego usuwanie jest poprawne. Scalenie `t = (a, b)` jest skladnikiem pozniejszego scalenia, gdy
`t` wystepuje po lewej albo prawej stronie jakiegos innego scalenia. Usuniecie takiego `t`
zepsulo by tamto scalenie (token nie dalby sie juz zbudowac). Dlatego usuwamy WYLACZNIE "liscie"
grafu scalen: tokeny niebazowe, ktore nie sa skladnikiem zadnego scalenia, i to iteracyjnie (po
usunieciu lisci ich rodzice-skladniki moga stac sie lisciami). Lisc nie ma potomkow, wiec:
 1. kazdy pozostaly token nadal sie buduje z tych samych scalen, a kodowanie jego napisu daje
    dalej ten sam jeden token (gdyby `t` odpalil w trakcie kodowania napisu tokenu `u`, `t`
    musialby byc potem zjedzony, czyli bylby skladnikiem - a nie jest);
 2. lisc, ktory odpala na tekscie, zostaje w wyniku kodowania, wiec "uzycie lisca" = liczba jego
    wystapien w kodowaniu; uzycie 0 na probce znaczy, ze kodowanie probki NIE ZMIENI sie po usunieciu;
 3. tokeny bazowe (256 bajtow) i specjalne nie sa kandydatami, wiec ich ID sie nie ruszaja.
Rozne od Picky BPE (arXiv 2409.04599, usuwanie tokenow w trakcie treningu; ze strony arXiv znamy
tylko abstrakt): tu usuwamy po treningu, kryterium jest proste (uzycie < `--min-count`), a poprawnosc
wynika z grafu scalen, nie z kryterium IoS.

Nowe scalenia. Probke kodujemy tokenizerem PO usunieciu, liczymy ciagi tokenow w kawalkach szerokiego
regexu i uczymy dalej ta sama klasa `Stage2` co w tokenizer-train-super. Nowe scalenia dostaja
najnizsze pozycje (na koncu listy), a nowe tokeny nie wystepuja w parach starszych scalen, wiec
kodowanie dwuetapowe nadal jest poprawne (baza, potem etap 2). Napisy usunietych tokenow zostaja na
liscie zakazanych (nie odtwarzamy ich pod inna sciezka).

ID. Zachowujemy kolejnosc starych ID, przenumerowujemy zwarcie 0..N-1 (bajty zostaja na 0..255),
nowe tokeny dostaja kolejne ID do `special_block_start`, specjalne zostaja na swoich ID.
Rodzina zagniezdzona: tokenizer po recyklingu ma pelny `config.json` (id_space, n_base_merges),
wiec `tokenizer-train-super --nest-from <wynik>` buduje 128k jako dopisanie scalen na koncu;
recykling 64k trzeba zrobic PRZED zbudowaniem 128k (recykling zmienia ID i liste scalen).

Uzycie:
    uv run tokenizer-recycle --tokenizer artifacts/super-64k --input "data/raw/train/*.txt" \\
        --output artifacts/super-64k-recykl
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer

from . import superbpe as sb
from . import train as base_train


def check_not_test(paths: list[Path]) -> None:
    for p in paths:
        parts = p.resolve().parts
        for i in range(len(parts) - 1):
            if parts[i] == "raw" and parts[i + 1] == "test":
                raise SystemExit(f"Odmowa: {p} lezy w data/raw/test (dane testowe nie sluza do recyklingu).")


def count_usage(tok: Tokenizer, files: list[Path], every: int) -> tuple[collections.Counter, int]:
    usage: collections.Counter = collections.Counter()
    total = 0
    batch: list[str] = []

    def run(texts: list[str]) -> None:
        nonlocal total
        for enc in tok.encode_batch(texts, add_special_tokens=False):
            usage.update(enc.ids)
            total += len(enc.ids)

    for b in sb.iter_blocks(files, every):
        batch.append(b)
        if len(batch) >= 128:
            run(batch)
            batch = []
    if batch:
        run(batch)
    return usage, total


def prune_leaves(
    vocab: dict[str, int], merges: list[tuple[str, str]], usage: collections.Counter,
    protected: set[str], min_count: int,
) -> tuple[set[str], int]:
    """Zbior napisow tokenow do usuniecia (iteracyjnie liscie z uzyciem < min_count) i liczba rund."""
    children = collections.Counter()  # ile zywych scalen uzywa tokenu jako skladnika
    for a, b in merges:
        children[a] += 1
        children[b] += 1
    removed: set[str] = set()
    alive = list(merges)
    rounds = 0
    while True:
        cand = [m for m in alive
                if children[m[0] + m[1]] == 0 and (m[0] + m[1]) not in protected
                and usage.get(vocab[m[0] + m[1]], 0) < min_count]
        if not cand:
            break
        rounds += 1
        dead = {m for m in cand}
        for a, b in dead:
            removed.add(a + b)
            children[a] -= 1
            children[b] -= 1
        alive = [m for m in alive if m not in dead]
    return removed, rounds


def recycle(args: argparse.Namespace) -> dict:
    t0 = time.time()
    timings: dict[str, float] = {}
    tok_path, cfg, tok = sb.load_parent(args.tokenizer)
    inputs = base_train.expand_inputs(args.input)
    usage_inputs = base_train.expand_inputs(args.usage_input) if args.usage_input else inputs
    if not inputs or not usage_inputs:
        raise SystemExit("Brak plikow wejsciowych.")
    check_not_test(inputs + usage_inputs)
    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)

    names = [cfg["special_ids"][k] for k in sorted(cfg["special_ids"], key=int)]
    specials = {int(k): v for k, v in cfg["special_ids"].items()}
    s0 = cfg["special_block_start"]
    wide_pat = cfg["wide_pattern"]
    sre = sb.special_text_regex(names)
    pl_re = re.compile(cfg.get("pl_pattern", sb.DEFAULT_PL_PATTERN))
    nfd = cfg.get("nfd_frac", 0.0)

    t = time.time()
    prep_dir = out / "_prep"
    prepared, _ = sb.prepare_inputs(inputs, prep_dir / "stage2", sre, nfd, pl_re)
    if usage_inputs is inputs:
        usage_files = prepared
    else:
        usage_files, _ = sb.prepare_inputs(usage_inputs, prep_dir / "usage", sre, nfd, pl_re)
    timings["prepare_s"] = round(time.time() - t, 1)

    vocab_all, merges = sb.model_parts(tok)
    regular = {s: i for s, i in vocab_all.items() if i not in specials}
    n_base = cfg["n_base_merges"]

    # --- krok 1: uzycie i usuniecie lisci ------------------------------------------------
    t = time.time()
    usage, n_usage_tokens = count_usage(tok, usage_files, args.usage_sample_every)
    timings["usage_s"] = round(time.time() - t, 1)
    removed, rounds = prune_leaves(regular, merges, usage, set(specials.values()), args.min_count)
    zero_total = sum(1 for m in merges if usage.get(regular[m[0] + m[1]], 0) < args.min_count)
    kept_merges = [m for m in merges if (m[0] + m[1]) not in removed]
    n_base_new = sum(1 for m in merges[:n_base] if (m[0] + m[1]) not in removed)

    # --- przenumerowanie: kolejnosc starych ID, zwarte 0..N-1 --------------------------------
    kept_strings = sorted((s for s in regular if s not in removed), key=lambda s: regular[s])
    new_regular = {s: i for i, s in enumerate(kept_strings)}
    n_removed = len(removed)
    n_target = n_removed

    # --- krok 2: kodowanie probki pruned tokenizerem i dalsze scalenia ------------------------
    t = time.time()
    enc = sb.wide_tokenizer(new_regular, kept_merges, wide_pat)
    chunks, chunk_stats = sb.collect_chunks(enc, sb.iter_blocks(prepared, args.stage2_sample_every))
    timings["encode_chunks_s"] = round(time.time() - t, 1)
    t = time.time()
    tokstr = {i: s for s, i in new_regular.items()}
    ranks = {m: i for i, m in enumerate(kept_merges)}
    banned = set(new_regular) | set(specials.values()) | removed
    st2 = sb.Stage2(chunks, tokstr, ranks, banned, len(new_regular), cfg["max_token_bytes"],
                    args.min_pair_count, wide_pat if args.reach_filter else None)
    del chunks
    st2.run(n_target)
    timings["stage2_s"] = round(time.time() - t, 1)
    added = len(st2.new_tokens)
    if added < n_target and not args.allow_short:
        raise SystemExit(f"Dalsze scalenia: tylko {added} z {n_target} (za maly korpus / twarde filtry); uzyj --allow-short.")
    final_regular = dict(new_regular)
    for tid, s in st2.new_tokens:
        final_regular[s] = tid
    merges_final = kept_merges + st2.new_merges
    if len(final_regular) > s0:
        raise SystemExit("po recyklingu slownik nie miesci sie przed blokiem specjalnych (blad)")

    new_tok = sb.assemble_tokenizer(final_regular, merges_final, specials, wide_pat)
    tok_out = out / "tokenizer.json"
    new_tok.save(str(tok_out))

    new_cfg = dict(cfg)
    new_cfg.update({
        "tool": "tokenizer-recycle (na wejsciu tokenizer-train-super)",
        "n_base_merges": n_base_new,
        "n_merges_total": len(merges_final),
        "n_stage2_merges_done": len(merges_final) - n_base_new,
        "n_stage2_merges_requested": len(merges_final) - n_base_new,
        "actual_regular_tokens": len(final_regular),
        "tokenizer_json_sha256": base_train.sha256_file(tok_out),
        "recycle": {
            "source_tokenizer": str(tok_path),
            "source_sha256": base_train.sha256_file(tok_path),
            "min_count": args.min_count,
            "usage_files": [str(f) for f in usage_inputs],
            "usage_sample_every": args.usage_sample_every,
            "usage_tokens_counted": n_usage_tokens,
            "tokens_with_usage_below_min": zero_total,
            "removed_leaves": n_removed,
            "removed_base_merges": n_base - n_base_new,
            "removed_stage2_merges": n_removed - (n_base - n_base_new),
            "zero_usage_kept_as_ancestors": zero_total - n_removed,
            "leaf_rounds": rounds,
            "added_merges": added,
            "banned_unreachable": st2.banned_unreachable,
            "banned_duplicate_string": st2.banned_duplicate,
            "stage2_input_files": [str(f) for f in inputs],
            "stage2_sample_every": args.stage2_sample_every,
            "chunks": chunk_stats,
            "timings": {**timings, "total_s": round(time.time() - t0, 1)},
            "peak_rss_gb": sb.peak_rss_gb(),
        },
    })
    (out / "config.json").write_text(json.dumps(new_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.keep_prep:
        for f in prep_dir.rglob("*"):
            if f.is_file():
                f.unlink()
        for d in sorted((p for p in prep_dir.rglob("*") if p.is_dir()), reverse=True):
            d.rmdir()
        prep_dir.rmdir()
    return new_cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Recykling martwych tokenow: usun liscie bez uzycia, dopelnij scaleniami etapu 2.")
    p.add_argument("--tokenizer", type=Path, required=True, help="wynik tokenizer-train-super (katalog albo tokenizer.json obok config.json)")
    p.add_argument("--input", nargs="+", required=True, help="korpus etapu 2 (ten sam co przy budowie); NIGDY data/raw/test")
    p.add_argument("--usage-input", nargs="+", default=None, help="probka treningowa do liczenia uzycia (domyslnie = --input)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-count", type=int, default=1, help="kandydat: uzycie < tej liczby (1 = uzycie zero)")
    p.add_argument("--usage-sample-every", type=int, default=1)
    p.add_argument("--stage2-sample-every", type=int, default=None, help="domyslnie jak w config.json wejscia")
    p.add_argument("--min-pair-count", type=int, default=None, help="domyslnie jak w config.json wejscia")
    p.add_argument("--no-reach-filter", dest="reach_filter", action="store_false")
    p.add_argument("--allow-short", action="store_true")
    p.add_argument("--keep-prep", action="store_true")
    a = p.parse_args(argv)
    if a.min_count < 1:
        p.error("--min-count >= 1")
    _, cfg, _ = sb.load_parent(a.tokenizer)
    if a.stage2_sample_every is None:
        a.stage2_sample_every = cfg.get("stage2_sample_every", 1)
    if a.min_pair_count is None:
        a.min_pair_count = cfg.get("min_pair_count_stage2", 2)
    return a


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = recycle(args)
    r = cfg["recycle"]
    print(f"Zapisano {args.output}/tokenizer.json: usunieto {r['removed_leaves']}, dodano {r['added_merges']}, "
          f"scalen {cfg['n_merges_total']} (baza {cfg['n_base_merges']}), sha256 {cfg['tokenizer_json_sha256'][:16]}, "
          f"czas {r['timings']['total_s']} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
