"""GregA v6 trainer: two-stage SuperBPE as in v5.2 on the corpus-v3 training mix (DESIGN.md).

Stage 2 and the spread filter come from superbpe.py (`stage2_filtered`, `group_of` with codex grouped by project as
in v5.2 `groups10p`). Changes from v5.2:

- Data: the rows of a mix_v6.py plan; agent rows give their decoded bodies (user, assistant, tool_call,
  tool_result), every body or document is one training text (no chat rendering, no marker cutting, no JSON-escape
  rule, no in-trainer dedup: corpus v3 is deduplicated already).
- Regexes (`--regex`, `--digits`): regexes_v6.py. Training uses the stage regex followed by
  regexes_v6.TRAIN_NL_SPLIT, so no token crosses a newline (decision 17); the final tokenizer.json holds only the
  stage-2 regex. `equivalence` in the log compares ids with and without that split on a val sample.
- Normaliser: NFC for A (applied while training too), none for B and C (DESIGN.md decision 3).
- C2 / C3 (regexes_v6.py): stage 1 first splits with the stage-2 regex, then with its own; stage 2 as before.
  `--max-words N` keeps only stage-2 candidates of at most N whitespace-separated words (SuperBPE paper: 4; C4 =
  C2 with 4). `--drop-fffd` leaves out rows holding U+FFFD when the mix is planned here.
- Special block: the 256 `added_tokens` of Arek's v9.1 64k, same order and names, all special, at the end.
- Stage 2 takes the small agent sources (dataset04, mcp_atlas, codex, playwright_mcp) whole and every
  `--stage2-every`-th selected row of the other sources (v5: 15).

    code/py.sh code/train_v6.py --regex A --vocab 65536 --name a-native-64k --mix work/results/mix/full-max.json
    code/py.sh code/train_v6.py --regex A --name smoke-a-64k --mix work/results/mix/smoke-50M.json --stage2-every 1

Writes GREGA_WORK/build/v6/<name>.json and the run log GREGA_WORK/results/train/<name>.json (GREGA_WORK defaults to
GregA/work).
"""
import argparse
import collections
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

sys.dont_write_bytecode = True
# Memory: the Rust trainer and encoder run single-threaded unless --parallel. At
# 50 M characters this cut peak RSS from 0.97 to 0.56 GB in stage 1 and from 3.14 to 1.36 GB in stage 2 with the same
# output tokenizer (results/train/probe*-serial.json). Default since 2026-12-09: stage 1 multi-threaded on
# THREADS threads (3x faster at 1.5 G, 1.3x the peak RSS), stage 2 single-threaded (2.3x the RSS multi-threaded);
# `tokenizers` reads TOKENIZERS_PARALLELISM on every call, so set_parallel() switches it between the stages.
# --serial: both stages single-threaded; --parallel: both multi-threaded. RAYON_NUM_THREADS must be set before
# the thread pool starts, i.e. before `tokenizers` is imported.
THREADS = 6
os.environ.setdefault("RAYON_NUM_THREADS", str(THREADS))


def set_parallel(on):
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if on else "false"


set_parallel("--serial" not in sys.argv)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common_v6 as K  # noqa: E402
import mix_v6 as MX  # noqa: E402
import regexes_v6 as R  # noqa: E402
import superbpe as S  # noqa: E402
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers  # noqa: E402

SMALL = ("dataset04", "mcp_atlas", "codex", "playwright_mcp")
EDGE = ["Zażółć gęślą jaźń", "Zażółć gęślą jaźń",
        "emoji 👩‍💻🚀 ok", "日本語のテキストと中文", "ctl\x00\x07\x1b[0m\x7f", "a" + " " * 40 + "b\n\n\n\t\t  \n",
        "1234567 2026 3.14159 0001", "line1\r\nline2\n  - item:\n    {\"a\": [1, 2]}\n"]


def special_block():
    """The 256 added tokens of Arek's v9.1 64k (pinned by SHA-256), in order."""
    j = json.loads(K.pinned("arek_v9.1_64k").read_text(encoding="utf-8"))
    block = [t["content"] for t in sorted(j["added_tokens"], key=lambda t: t["id"])]
    assert len(block) == 256 and all(t["special"] for t in j["added_tokens"])
    return block


def pretok(regex, train_split=True, pre=None):
    """pre: a regex split applied before `regex` (C2 / C3 stage 1: the stage-2 regex)."""
    seq = [pre_tokenizers.Split(Regex(pre), behavior="isolated")] if pre else []
    seq.append(pre_tokenizers.Split(Regex(regex), behavior="isolated"))
    if train_split:
        seq.append(pre_tokenizers.Split(Regex(R.TRAIN_NL_SPLIT), behavior="isolated"))
    seq.append(pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False))
    return pre_tokenizers.Sequence(seq)


def stage1(texts, regex, vocab_size, normalizer, pre=None):
    """Stage-1 BPE with a normaliser and the training-only newline split. The returned tokenizer carries
    pretok(regex) without `pre`, so superbpe.with_regex can swap in the stage-2 regex."""
    tok = Tokenizer(models.BPE())
    if normalizer == "NFC":
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pretok(regex, pre=pre)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=S.MARKERS, min_frequency=2, max_token_length=S.MAX_BYTES,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.pre_tokenizer = pretok(regex)
    return tok


def finalize(tok, total, block, regex2):
    """Drop the trainer's 9 markers, renumber BPE ids from 0, append the special block; the pre-tokenizer becomes
    the stage-2 regex alone (the newline split was for training only)."""
    j = json.loads(tok.to_str())
    order = sorted((t for t in j["model"]["vocab"] if t not in S.MARKERS), key=j["model"]["vocab"].get)
    assert len(order) == total - 256, (len(order), total - 256)
    j["model"]["vocab"] = {t: k for k, t in enumerate(order)}
    j["added_tokens"] = [{"id": total - 256 + k, "content": t, "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": True} for k, t in enumerate(block)]
    train_pre = j["pre_tokenizer"]
    assert [p["type"] for p in train_pre["pretokenizers"]] == ["Split", "Split", "ByteLevel"]
    assert train_pre["pretokenizers"][0]["pattern"]["Regex"] == regex2
    j["pre_tokenizer"] = dict(train_pre, pretokenizers=[train_pre["pretokenizers"][0], train_pre["pretokenizers"][2]])
    return Tokenizer.from_str(json.dumps(j, ensure_ascii=False)), Tokenizer.from_str(
        json.dumps(dict(j, pre_tokenizer=train_pre), ensure_ascii=False))


def equivalence(final, trained, texts):
    """Texts whose ids differ between the final tokenizer and the same with the training-only newline split."""
    final.encode_special_tokens = trained.encode_special_tokens = True
    bad = [t for t, a, b in zip(texts, final.encode_batch(texts, add_special_tokens=False),
                                trained.encode_batch(texts, add_special_tokens=False)) if a.ids != b.ids]
    return {"texts": len(texts), "differ": len(bad), "examples": [t[:200] for t in bad[:3]]}


def val_sample(corpus, per_source=40, max_chars=20000):
    out = []
    for path in K.split_files(corpus, "val"):
        n = 0
        for s, _, r in K.iter_rows(corpus, "val", sources=[path.stem], limit=per_source):
            for _, t in K.row_texts(s, r):
                out.append(t[:max_chars])
                n += 1
    return out + EDGE


def piece_stats(texts, pts, merge_every=1 << 22):
    """Pre-tokenized pieces of `texts` under each pre-tokenizer of `pts` ({name: PreTokenizer}): total pieces, unique
    pieces and the summed byte length of the unique pieces (what the BPE trainer keeps per word). Unique pieces are
    tracked as 64-bit hashes in numpy arrays, deduplicated every `merge_every` new pieces, so the count itself stays
    small (16 bytes per unique piece)."""
    import array
    import numpy as np
    st = {k: {"pieces": 0, "h": array.array("q"), "l": array.array("l"),
              "uh": np.zeros(0, np.int64), "ul": np.zeros(0, np.int64)} for k in pts}

    def merge(d):
        h = np.concatenate([d["uh"], np.frombuffer(d["h"], dtype=np.int64)])
        ln = np.concatenate([d["ul"], np.frombuffer(d["l"], dtype=np.int64)])
        d["h"], d["l"] = array.array("q"), array.array("l")
        h, idx = np.unique(h, return_index=True)
        d["uh"], d["ul"] = h, ln[idx]

    n_texts = 0
    for t in texts:
        n_texts += 1
        for k, pt in pts.items():
            d = st[k]
            for piece, _ in pt.pre_tokenize_str(t):
                d["h"].append(hash(piece))
                d["l"].append(len(piece))
            if len(d["h"]) >= merge_every:
                d["pieces"] += len(d["h"])
                merge(d)
    out = {"texts": n_texts}
    for k, d in st.items():
        d["pieces"] += len(d["h"])
        merge(d)
        out[k] = {"pieces": d["pieces"], "unique": int(len(d["uh"])), "unique_bytes": int(d["ul"].sum()),
                  "unique_multi_byte": int((d["ul"] > 1).sum())}
    del st
    K.release()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--regex", required=True, choices=R.REGEXES)
    ap.add_argument("--max-words", type=int, help="stage-2 word cap (SuperBPE paper: 4)")
    ap.add_argument("--drop-fffd", action="store_true", help="leave out rows holding U+FFFD (mix planned here)")
    ap.add_argument("--digits", default="native", choices=("native", *R.DIGITS))
    ap.add_argument("--vocab", type=int, default=65536, choices=(65536, 131072))
    ap.add_argument("--name", help="design run (val out)")
    ap.add_argument("--final", action="store_true", help="final build (val in)")
    ap.add_argument("--mix", help="a mix_v6.py plan (GREGA_WORK/results/mix/<name>.json); else planned here")
    ap.add_argument("--budget", default="max", help="mix budget when no --mix is given (mix_v6.py)")
    ap.add_argument("--stage2-every", type=int, default=15)
    ap.add_argument("--parallel", action="store_true",
                    help="stage 2 multi-threaded too (about 2.3x its peak RSS)")
    ap.add_argument("--serial", action="store_true",
                    help="stage 1 single-threaded too (about 3x slower, about 1.3x less peak RSS)")
    ap.add_argument("--stop-after-stage1", action="store_true",
                    help="memory probe: train stage 1, write the run log, no tokenizer")
    ap.add_argument("--stage2-pieces-only", action="store_true",
                    help="memory estimate: count the unique stage-2 pieces of the stage-2 rows, then stop")
    ap.add_argument("--measure-pieces", action="store_true",
                    help="first pass: unique pre-tokenized pieces of stage 1 and stage 2 (memory extrapolation)")
    ap.add_argument("--corpus", default=str(K.CORPUS))
    args = ap.parse_args()
    assert args.final != bool(args.name), "give --name or --final"
    v = R.variant(args.regex, args.digits)
    name = args.name or f"GregA-v6-{args.regex}-{v['digits']}-{args.vocab // 1024}k"
    corpus = Path(args.corpus).expanduser()
    log = K.RunLog(name, "train_v6.py", vars(args), corpus)
    for k in ("stage1", "stage2", "train_nl_split", "stage1_pre"):
        if v[k]:
            log.regex(k, v[k])
    log.data["variant"] = {k: v[k] for k in ("regex", "digits", "pretype", "needs_patch", "normalizer")}
    log.data["variant"]["max_words"] = args.max_words
    assert not (args.parallel and args.serial), "--parallel and --serial exclude each other"
    log.data["tokenizers_parallelism"] = {"stage1": not args.serial, "stage2": args.parallel,
                                          "rayon_threads": os.environ["RAYON_NUM_THREADS"]}
    if args.mix:
        mix = json.loads(Path(args.mix).read_text(encoding="utf-8"))
        assert mix["corpus_bom_sha256"] == log.data["corpus_bom_sha256"], "plan made on another corpus"
        mix = mix["mix"]
    else:
        mix = MX.plan(corpus, args.budget, args.final, drop_fffd=args.drop_fffd)
    assert mix["final"] == args.final, "plan and run disagree on --final"
    assert not (args.mix and args.drop_fffd and not mix.get("drop_fffd")), "the --mix plan was made without --drop-fffd"
    log.data["mix"] = {k: mix[k] for k in ("budget", "final", "selected_keys_blake2b")}
    log.data["mix"]["drop_fffd"] = mix.get("drop_fffd", False)
    log.data["mix"]["shares"] = MX.shares(mix["units"], mix["budget"])
    block = special_block()
    log.tokenizer("special_block_source", K.pinned("arek_v9.1_64k"))
    # BPE vocabulary while training: the final size minus the special block, plus the 9 markers dropped by finalize
    vocab_size, n_super = args.vocab - 256 + len(S.MARKERS), args.vocab // 4
    nfc = v["normalizer"] == "NFC"

    def rows(stage2, counts, keys=False):
        kept = collections.Counter()
        for s, r, texts in MX.selected(corpus, mix):
            kept[s] += 1
            if stage2 and s not in SMALL and (kept[s] - 1) % args.stage2_every:
                continue
            c = counts[s]
            c["rows"] += 1
            g = hash(S.group_of(s, r, by_project=True)) if keys else None
            for _, t in texts:
                c["chars"] += len(t)
                if nfc:
                    t = unicodedata.normalize("NFC", t)
                yield (s, g, t) if keys else t

    mon = K.RssMonitor()
    if args.stage2_pieces_only:  # memory estimate of a run without training it
        tp, c2p = time.time(), collections.defaultdict(collections.Counter)
        log.data["pieces"] = {"stage2": piece_stats(rows(True, c2p), {"stage2": pretok(v["stage2"])})["stage2"],
                              "stage2_rows": sum(c["rows"] for c in c2p.values()),
                              "stage2_chars": sum(c["chars"] for c in c2p.values()),
                              "seconds": round(time.time() - tp), "peak_rss_gb": mon.stop()}
        log.data["stopped_after"] = "stage-2 piece count"
        log.write(K.RESULTS / "train" / f"{name}.json")
        print("pieces", log.data["pieces"], flush=True)
        return
    if args.measure_pieces:
        tp = time.time()
        pts = {"stage1": pretok(v["stage1"], pre=v["stage1_pre"]), "stage2": pretok(v["stage2"])}
        if args.stage2_every == 1:
            log.data["pieces"] = piece_stats(rows(False, collections.defaultdict(collections.Counter)), pts)
        else:
            log.data["pieces"] = piece_stats(rows(False, collections.defaultdict(collections.Counter)),
                                             {"stage1": pts["stage1"]})
            log.data["pieces"]["stage2"] = piece_stats(
                rows(True, collections.defaultdict(collections.Counter)), {"stage2": pts["stage2"]})["stage2"]
        log.data["pieces"]["seconds"] = round(time.time() - tp)
        log.data["pieces"]["peak_rss_gb"] = mon.reset()
        print("pieces", log.data["pieces"], flush=True)
        del pts
        K.release()
        mon.reset()

    t0 = time.time()
    c1 = collections.defaultdict(collections.Counter)
    tok = stage1(rows(False, c1), v["stage1"], vocab_size - n_super, v["normalizer"], pre=v["stage1_pre"])
    log.data["stage1"] = {"seconds": round(time.time() - t0), "peak_rss_gb": mon.reset(),
                          "rows": sum(c["rows"] for c in c1.values()), "chars": sum(c["chars"] for c in c1.values()),
                          "per_source": {s: dict(c) for s, c in sorted(c1.items())}}
    print("stage1", {k: x for k, x in log.data["stage1"].items() if k != "per_source"}, flush=True)
    del c1
    K.release()
    if args.stop_after_stage1:
        log.data["stopped_after"] = "stage1"
        log.data["finalize_peak_rss_gb"] = mon.stop()
        res = log.write(K.RESULTS / "train" / f"{name}.json")
        print("stopped after stage 1; peak RSS", res["peak_rss_gb"], "GB")
        return

    set_parallel(args.parallel)
    t1 = time.time()
    c2 = collections.defaultdict(collections.Counter)
    passes = iter([c2])

    def make_rows(keys):
        return rows(True, next(passes, collections.defaultdict(collections.Counter)), keys)

    tok, skipped, fstats = S.stage2_filtered(tok, make_rows, v["stage2"], ("groups", 10), vocab_size, n_super,
                                             args.max_words)
    log.data["stage2"] = {"seconds": round(time.time() - t1), "peak_rss_gb": mon.reset(), "every": args.stage2_every,
                          "small_whole": SMALL, "skipped": skipped, "filter": fstats, "spread_filter": "groups10p",
                          "rows": sum(c["rows"] for c in c2.values()), "chars": sum(c["chars"] for c in c2.values()),
                          "per_source": {s: dict(c) for s, c in sorted(c2.items())}}
    print("stage2", {k: x for k, x in log.data["stage2"].items() if k != "per_source"}, flush=True)
    del c2
    K.release()

    final, trained = finalize(tok, args.vocab, block, v["stage2"])
    del tok
    out = K.BUILD / "v6" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    final.save(str(out))
    log.tokenizer("output", out)
    log.data["equivalence"] = equivalence(final, trained, val_sample(corpus))
    log.data["vocab"] = final.get_vocab_size()
    log.data["finalize_peak_rss_gb"] = mon.stop()
    log.data["rss_samples"] = mon.samples
    res = log.write(K.RESULTS / "train" / f"{name}.json")
    print(json.dumps({k: res[k] for k in ("name", "vocab", "equivalence", "peak_rss_gb", "seconds")}, indent=1,
                     ensure_ascii=False))
    print("wrote", out, res["tokenizers"]["output"]["sha256"])


if __name__ == "__main__":
    main()
