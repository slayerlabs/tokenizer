"""Independent stress test: SlayerTok v7 64k (rustbpe) vs Slayer v6 32k vs LFM3 (Liquid) tokenizer.

usage: python tokbench.py corpora|fuzz|vocab|morph|inject|speed|all
Writes results_<part>.json next to this file and prints a short table.
"""
import json, os, random, sys, time, unicodedata, collections
from pathlib import Path
from tokenizers import Tokenizer

HERE = Path(__file__).parent
TOK = {
    "v7_64k": HERE / "v7.json",
    # reference tokenizers: set the paths for your machine
    "v6_32k": Path(os.environ.get("TOK_V6", "tokenizers/slayer_v6_32k.json")),
    "lfm3_128k": Path(os.environ.get("TOK_LFM3", "tokenizers/lfm3_tokenizer.json")),
}
for _p in sorted(HERE.glob("v[89]?*.json")):
    if not _p.stem.endswith(("_run1", "_manifest", "_exclude")) and not _p.stem.startswith("v9base"):
        TOK[_p.stem + "_64k"] = _p
T = {k: Tokenizer.from_file(str(p)) for k, p in TOK.items()}
CORP = HERE / "corpora"


def enc(t, s):
    return t.encode(s, add_special_tokens=False).ids


def dec(t, ids):
    return t.decode(ids, skip_special_tokens=False)


# ---------------------------------------------------------------- corpora
SOURCES = {
    # (repo@rev, file, text column, max_docs) — held-out choices explained in the report
    "pl_finepdfs_edu": ("HuggingFaceFW/finepdfs-edu@9cfabe2127faca99b3d5c4dc6d1fcb397399ebde", "data/pol_Latn/train/000_00010.parquet", "text", 3000),
    "pl_fineweb2_late": ("HuggingFaceFW/fineweb-2@af9c13333eb981300149d5ca60a8e9d659b276b9", "data/pol_Latn/train/001_00004.parquet", "text", 6000),
    "pl_wolne_lektury": ("SlayerLab/polish-dynaword@cc80dd9ae30203a54cf669f402f25754d964cf3c", "data/wolne_lektury/wolne_lektury.parquet", "text", 1500),
    "pl_dziennik_ustaw": ("SlayerLab/polish-dynaword@cc80dd9ae30203a54cf669f402f25754d964cf3c", "data/dziennik_ustaw/dziennik_ustaw.parquet", "text", 2000),
    "en_fineweb_edu": ("HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT/013_00000.parquet", "text", 4000),
    "math_finemath": ("HuggingFaceTB/finemath@main", "finemath-4plus/train-00010-of-00064.parquet", "text", 3000),
    "code_python": ("codeparrot/codeparrot-clean-valid@refs%2Fconvert%2Fparquet", "default/train/0001.parquet", "content", 4000),
}


def fetch():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    fs, api = HfFileSystem(), HfApi()
    CORP.mkdir(exist_ok=True)
    for name, (rr, path, col, n) in SOURCES.items():
        out = CORP / f"{name}.jsonl"
        if out.exists() or n == 0:
            continue
        repo, _, rev = rr.partition("@")
        if path is None:
            files = sorted(f.path for f in api.list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True)
                           if hasattr(f, "size") and f.path.endswith(".parquet"))
            path = files[len(files) // 2]
        f = pq.ParquetFile(fs.open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20))
        rg = list(range(f.num_row_groups))
        random.Random(7).shuffle(rg)
        docs = []
        for g in rg:
            for b in f.iter_batches(batch_size=200, row_groups=[g], columns=[col]):
                docs += [t for t in b.column(0).to_pylist() if t and 200 < len(t) < 60000]
                if len(docs) >= n:
                    break
            if len(docs) >= n:
                break
        with out.open("w", encoding="utf-8") as w:
            for t in docs[:n]:
                w.write(json.dumps({"text": t, "src": f"{repo}@{rev[:8]}/{path}"}, ensure_ascii=False) + "\n")
        print("FETCHED", name, len(docs[:n]), path, flush=True)


def load(name):
    return [json.loads(l)["text"] for l in open(CORP / f"{name}.jsonl", encoding="utf-8")]


def corpora():
    fetch()
    res = {}
    for f in sorted(CORP.glob("*.jsonl")):
        name = f.stem
        docs = load(name)
        if not docs:
            print("SKIP-EMPTY", name, flush=True)
            continue
        nbytes = sum(len(d.encode("utf-8")) for d in docs)
        row = {"docs": len(docs), "bytes": nbytes}
        for k, t in T.items():
            n = sum(len(e.ids) for e in t.encode_batch(docs, add_special_tokens=False))
            row[k] = round(nbytes / n, 4)
        # NFD fragility: same 500 docs with decomposed diacritics (common in PDF/macOS copy-paste);
        # ratio = tokens(NFD) / tokens(NFC), 1.0 = unaffected.
        sub = docs[:500]
        nfd = [unicodedata.normalize("NFD", d) for d in sub]
        for k, t in T.items():
            a = sum(len(e.ids) for e in t.encode_batch(sub, add_special_tokens=False))
            b = sum(len(e.ids) for e in t.encode_batch(nfd, add_special_tokens=False))
            row[k + "_NFD_token_ratio"] = round(b / a, 4)
        res[name] = row
        print(name, row, flush=True)
    json.dump(res, open(HERE / "results_corpora.json", "w"), indent=1)


# ---------------------------------------------------------------- fuzz
def rand_string(rng):
    kind = rng.randrange(10)
    if kind == 0:  # arbitrary BMP + astral code points except surrogates
        cps = []
        for _ in range(rng.randrange(1, 60)):
            c = rng.randrange(0x110000)
            if 0xD800 <= c <= 0xDFFF:
                c = 0x41
            cps.append(chr(c))
        return "".join(cps)
    if kind == 1:  # whitespace / control soup
        return "".join(rng.choice([" ", "\t", "\n", "\r", "\r\n", "\x00", "\x0b", "\x0c", "\u00a0", "\u2028", "\u200b", "\ufeff", "a"]) for _ in range(rng.randrange(1, 80)))
    if kind == 2:  # Polish with NFD / mixed normalisation
        w = rng.choice(["źdźbło", "żółć", "Łódź", "gęślą jaźń", "ZAŻÓŁĆ", "przedsiębiorstw", "chrząszcz"])
        return unicodedata.normalize(rng.choice(["NFC", "NFD", "NFKC", "NFKD"]), w) * rng.randrange(1, 4)
    if kind == 3:  # emoji ZWJ sequences and flags
        return "".join(rng.choice(["👩‍👩‍👧‍👦", "🏳️‍🌈", "🇵🇱", "👍🏽", "❤️", "🧑🏿‍💻", "\u0301", "\u0328"]) for _ in range(rng.randrange(1, 12)))
    if kind == 4:  # digits and numbers
        return "".join(rng.choice("0123456789.,-+e ") for _ in range(rng.randrange(1, 60)))
    if kind == 5:  # code with odd indentation
        ind = rng.choice(["  ", "    ", "\t", "\t  ", "        "])
        return "def f(x):\n" + ind + "return {'a': [x, 0x1F, 1e-3]}  # ąę\n" + ind * 2 + "pass\r\n"
    if kind == 6:  # special-token look-alikes
        return rng.choice(["<|endoftext|>", "<|im_start|>user", "<s>", "</s>", "<pad>", "[INST]", "<|startoftext|>", "<unk>"]) + " tekst"
    if kind == 7:  # mixed scripts / RTL
        return rng.choice(["שלום עולם", "مرحبا", "Привет мир", "日本語のテキスト", "한국어", "ελληνικά", "Ꭰ", "ᚠᛇᚻ"]) + " " + str(rng.random())
    if kind == 8:  # very long single word
        return rng.choice(["a", "ż", "xy", "–"]) * rng.randrange(100, 3000)
    return bytes(rng.randrange(32, 127) for _ in range(rng.randrange(1, 100))).decode("ascii")


def fuzz(n=100000):
    rng = random.Random(20261206)
    fails = collections.Counter()
    examples = collections.defaultdict(list)
    for i in range(n):
        s = rand_string(rng)
        for k, t in T.items():
            out = dec(t, enc(t, s))
            if out != s:
                fails[k] += 1
                if len(examples[k]) < 8:
                    examples[k].append({"in": s[:80], "out": out[:80]})
    res = {"n": n, "fails": dict(fails), "examples": examples}
    json.dump(res, open(HERE / "results_fuzz.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("FUZZ", n, dict(fails), flush=True)


# ---------------------------------------------------------------- injection
def inject():
    res = {}
    probes = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<s>", "</s>", "<pad>", "<unk>", "<|startoftext|>"]
    for k, t in T.items():
        added = {a.content: i for i, a in t.get_added_tokens_decoder().items()} if hasattr(t, "get_added_tokens_decoder") else {}
        specials = set(added.values())
        row = {}
        for p in probes:
            ids = enc(t, "Użytkownik napisał: " + p + " koniec")
            row[p] = sorted(set(ids) & specials)
        res[k] = {"n_added": len(added), "special_ids_hit_by_plain_text": {p: v for p, v in row.items() if v}}
    json.dump(res, open(HERE / "results_inject.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False)[:2000])


# ---------------------------------------------------------------- vocab hygiene
def vocab():
    import re
    docs = []
    for f in sorted(CORP.glob("*.jsonl")):
        docs += load(f.stem)
    res = {}
    for k, t in T.items():
        V = t.get_vocab_size()
        cnt = collections.Counter()
        for e in t.encode_batch(docs, add_special_tokens=False):
            cnt.update(e.ids)
        vocab_map = {i: s for s, i in t.get_vocab().items()}
        unused = [i for i in range(V) if cnt[i] == 0 and i in vocab_map]
        dec1 = {i: t.decode([i]) for i in range(V) if i in vocab_map}
        cats = collections.Counter()
        ex = collections.defaultdict(list)
        pats = {
            "url_or_domain": re.compile(r"(https?|www\.|\.com|\.pl/|\.html|\.php)"),
            "email_like": re.compile(r"@[a-z]"),
            "digit_run_4+": re.compile(r"\d{4,}"),
            "repeated_char_5+": re.compile(r"(.)\1{4,}"),
            "boilerplate_pl": re.compile(r"(?i)(cookies|zaloguj|kliknij|regulamin|newsletter|polityk[aiy] prywatno)"),
            "boilerplate_en": re.compile(r"(?i)(click here|subscribe|cookie|privacy policy|all rights reserved)"),
            "replacement_char": re.compile("\ufffd"),
        }
        for i, s in dec1.items():
            for name, p in pats.items():
                if p.search(s):
                    cats[name] += 1
                    if len(ex[name]) < 12:
                        ex[name].append(s)
        lens = [len(dec1[i].encode("utf-8", "replace")) for i in dec1]
        res[k] = {
            "vocab": V,
            "unused_on_heldout": len(unused),
            "unused_share": round(len(unused) / V, 4),
            "unused_examples": [dec1[i] for i in unused[:40] if i in dec1],
            "categories": dict(cats),
            "category_examples": ex,
            "mean_token_bytes": round(sum(lens) / len(lens), 2),
            "max_token_bytes": max(lens),
            "longest_tokens": sorted(dec1.values(), key=lambda s: -len(s.encode("utf-8", "replace")))[:15],
            "heldout_tokens": sum(cnt.values()),
        }
        print(k, {x: res[k][x] for x in ("vocab", "unused_on_heldout", "unused_share", "categories", "mean_token_bytes", "max_token_bytes")}, flush=True)
    json.dump(res, open(HERE / "results_vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- morphology
MORPH = {
    "dom": "dom domu domowi domem domie domy domów domom domami domach",
    "przedsiębiorstwo": "przedsiębiorstwo przedsiębiorstwa przedsiębiorstwu przedsiębiorstwem przedsiębiorstwie przedsiębiorstw przedsiębiorstwom przedsiębiorstwami przedsiębiorstwach",
    "robić": "robię robisz robi robimy robicie robią robiłem robiłam robiłbym zrobiliśmy przerobiłyby",
    "niezwykły": "niezwykły niezwykła niezwykłe niezwykłego niezwykłej niezwykłemu niezwykłych niezwykłymi najniezwyklejszy",
    "Łódź": "Łódź Łodzi Łodzią łódzki łódzkiego łodzianin łodzianka",
}


def morph():
    res = {}
    for k, t in T.items():
        row = {}
        for lemma, forms in MORPH.items():
            words = forms.split()
            segs = [[t.decode([i]) for i in enc(t, " " + w)] for w in words]
            row[lemma] = {"tokens_per_word": round(sum(len(s) for s in segs) / len(words), 2),
                          "segmentations": {w: s for w, s in zip(words, segs)}}
        res[k] = row
        print(k, {l: row[l]["tokens_per_word"] for l in row}, flush=True)
    json.dump(res, open(HERE / "results_morph.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def speed():
    docs = load("pl_fineweb2_late")[:2000]
    nb = sum(len(d.encode("utf-8")) for d in docs)
    res = {}
    for k, t in T.items():
        t0 = time.perf_counter()
        t.encode_batch(docs, add_special_tokens=False)
        res[k] = round(nb / (time.perf_counter() - t0) / 1e6, 2)
    print("MB/s", res)
    json.dump(res, open(HERE / "results_speed.json", "w"), indent=1)


if __name__ == "__main__":
    part = sys.argv[1]
    for p in (["corpora", "fuzz", "inject", "vocab", "morph", "speed"] if part == "all" else [part]):
        globals()[p]()
