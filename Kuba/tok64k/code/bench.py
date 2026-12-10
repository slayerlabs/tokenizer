"""Head-to-head benchmark & vocabulary hygiene audit comparing Kuba/tok64k candidates,
Ania/tok64k (cleanl16), and Arek/Slayer v8 (v9d) on 11 unseen held-out test sets.
"""
import json, os, random, re, sys, time, unicodedata
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
BENCH = Path(os.environ.get("KUBA_BENCH_DIR", ROOT / "bench_data"))

SETS = [
    ("pl_flores_dev", "PL"),
    ("pl_web_b", "PL"),
    ("pl_wolne_lektury", "PL"),
    ("pl_dziennik_ustaw", "PL"),
    ("pl_finepdfs", "PL"),
    ("en_flores_dev", "EN"),
    ("en_edu_b", "EN"),
    ("code_b", "CODE"),
    ("math_finemath", "MATH"),
    ("agent_b", "AGENT"),
    ("agent_b_calls", "AGENT"),
]

PL_DIACR = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def _byte_alphabet():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + k); k += 1
    order = dict(zip(bs, cs))
    return [chr(order[b]) for b in range(256)]


BYTE_OF = {c: b for b, c in enumerate(_byte_alphabet())}


def decode_bl(s):
    raw = bytes(BYTE_OF[c] for c in s)
    try:
        return raw, raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw, None


def read_docs(path):
    raw = path.read_text(encoding="utf-8")
    return [d for d in raw.split("\x00\n") if d]


def load_bench():
    data = {}
    for name, dom in SETS:
        p = BENCH / f"{name}.txt"
        if p.exists():
            data[name] = (dom, read_docs(p))
    return data


def boundary_mismatch(tk, data):
    rng = random.Random(11)
    groups = {"PL": ["pl_flores_dev", "pl_web_b"], "EN": ["en_flores_dev", "en_edu_b"],
              "CODE": ["code_b"], "AGENT": ["agent_b"]}
    out = {}
    for g, files in groups.items():
        docs = [d[:3000] for f in files if f in data for d in data[f][1] if len(d) > 200]
        bad, total = 0, 0
        for _ in range(400):
            d = rng.choice(docs)
            pos = [m.end() for m in re.finditer(r"\w(?= )|: |\"", d) if 20 < m.end() < len(d) - 20]
            if not pos:
                continue
            c = rng.choice(pos)
            p = tk.encode(d[:c], add_special_tokens=False).ids
            f = tk.encode(d, add_special_tokens=False).ids
            bad += (f[:len(p)] != p)
            total += 1
        out[g] = round(100.0 * bad / max(1, total), 1)
    return out


def eval_tokenizer(label, path, data):
    tk = Tokenizer.from_file(str(path))
    tk.encode_special_tokens = True
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    vocab = j["model"]["vocab"]
    merges = j["model"]["merges"]
    added_ids = {t["id"] for t in j.get("added_tokens", [])}
    id2tok = {i: t for t, i in vocab.items()}

    per_file = {}
    dom_scores = {}
    used_ids = set()
    pl_words = 0
    pl_toks = 0
    for name, (dom, docs) in data.items():
        tot_b = sum(len(d.encode("utf-8")) for d in docs)
        tot_t = 0
        for i in range(0, len(docs), 500):
            for e in tk.encode_batch(docs[i:i + 500], add_special_tokens=False):
                tot_t += len(e.ids)
                used_ids.update(e.ids)
        bpt = tot_b / tot_t
        per_file[name] = round(bpt, 3)
        dom_scores.setdefault(dom, []).append(bpt)
        if dom == "PL":
            pl_toks += tot_t
            pl_words += sum(len(re.findall(r"\b\w+\b", d)) for d in docs)

    dom_means = {d: round(sum(v) / len(v), 3) for d, v in dom_scores.items()}

    # NFD and no-diacritics multiplier on pl_flores_dev
    pl_fl = data["pl_flores_dev"][1]
    t_nfc = sum(len(e.ids) for e in tk.encode_batch(pl_fl, add_special_tokens=False))
    t_nfd = sum(len(e.ids) for e in tk.encode_batch([unicodedata.normalize("NFD", d) for d in pl_fl], add_special_tokens=False))
    t_nod = sum(len(e.ids) for e in tk.encode_batch([d.translate(PL_DIACR) for d in pl_fl], add_special_tokens=False))
    nfd_x = round(t_nfd / t_nfc, 3)
    nod_x = round(t_nod / t_nfc, 3)

    # PL / EN parallel ratio on FLORES+ dev
    en_fl = data["en_flores_dev"][1]
    t_en = sum(len(e.ids) for e in tk.encode_batch(en_fl, add_special_tokens=False))
    pl_en_ratio = round(t_nfc / t_en, 3)

    # Encode speed (single-thread MB/s on pl_web_b + code_b)
    speed_docs = data["pl_web_b"][1][:1500] + data["code_b"][1]
    speed_bytes = sum(len(d.encode("utf-8")) for d in speed_docs)
    t0 = time.perf_counter()
    for d in speed_docs:
        tk.encode(d, add_special_tokens=False)
    mb_s = round((speed_bytes / 1e6) / max(1e-6, time.perf_counter() - t0), 2)

    # Hygiene audit on vocab
    non_added = [i for i in range(len(vocab)) if i not in added_ids]
    unused = sum(1 for i in non_added if i not in used_ids)
    nfd_toks = 0
    inv_utf8 = 0
    cjk_toks = 0
    nl_punct = 0
    longest = 0
    parent_cnt = Counter()
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ")
        parent_cnt[a] += 1; parent_cnt[b] += 1
    leaf_inv = 0
    whole_ids, whole_txts = [], []
    for i in non_added:
        raw, txt = decode_bl(id2tok[i])
        longest = max(longest, len(raw))
        if txt is None:
            inv_utf8 += 1
            if i >= 256 and parent_cnt[id2tok[i]] == 0:
                leaf_inv += 1
        else:
            whole_ids.append(i); whole_txts.append(txt)
            if unicodedata.normalize("NFC", txt) != txt:
                nfd_toks += 1
            if any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in txt):
                cjk_toks += 1
            if re.search(r"[^\s\r\n][\r\n]", txt):
                nl_punct += 1

    # Unreachable check
    unreach = 0
    for i in range(0, len(whole_ids), 2000):
        encs = tk.encode_batch(whole_txts[i:i + 2000], add_special_tokens=False)
        for tid, e in zip(whole_ids[i:i + 2000], encs):
            if e.ids != [tid]:
                unreach += 1

    # Indented-digit check ("    123" -> 4 tokens with 4-space token)
    ind_toks = tk.encode("    123", add_special_tokens=False).tokens
    indent_dig_toks = len(ind_toks)

    # Boundary mismatch
    b_mis = boundary_mismatch(tk, data)

    return {
        "label": label, "vocab": tk.get_vocab_size(), "domains": dom_means, "per_file": per_file,
        "pl_tok_per_word": round(pl_toks / pl_words, 3), "pl_en_flores": pl_en_ratio,
        "nfd_x": nfd_x, "no_diacr_x": nod_x, "mb_s": mb_s,
        "unused": unused, "unreachable": unreach, "nfd_toks": nfd_toks,
        "byte_frags": inv_utf8, "leaf_inv_utf8": leaf_inv, "cjk_toks": cjk_toks,
        "nl_punct_toks": nl_punct, "longest_B": longest,
        "indent_123_toks": indent_dig_toks, "boundary_pct": b_mis,
    }


def main():
    data = load_bench()
    targets = [
        ("Arek Slayer v8", REPO / "Arek/Slayer/slayer-v8-64k/tokenizer.json"),
        ("Ania tok64k", REPO / "Ania/tok64k/tokenizer.json"),
    ]
    for arg in sys.argv[1:]:
        p = Path(arg)
        targets.append((p.stem, p))

    results = []
    for label, path in targets:
        if not path.exists():
            print(f"SKIP missing {path}", file=sys.stderr)
            continue
        r = eval_tokenizer(label, path, data)
        results.append(r)
        print(f"EVAL {label:20s} PL={r['domains']['PL']:.3f} EN={r['domains']['EN']:.3f} "
              f"CODE={r['domains']['CODE']:.3f} MATH={r['domains']['MATH']:.3f} AGENT={r['domains']['AGENT']:.3f} "
              f"NFDx={r['nfd_x']:.3f} nfd_toks={r['nfd_toks']} unreach={r['unreachable']} "
              f"leaf_inv={r['leaf_inv_utf8']} cjk={r['cjk_toks']} bnd={r['boundary_pct']}", flush=True)

    # Markdown summary
    md = ["# Benchmark comparison (11 unseen held-out sets)\n",
          "Bytes/token (higher = better compression).\n",
          "| tokenizer | PL | EN | CODE | MATH | AGENT | PL/EN | PL tok/w | NFD× | no-diacr× | unused | unreach | NFD toks | CJK toks | leaf inv | `punct+\\n` | max B | MB/s |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        d = r["domains"]
        md.append(f"| {r['label']} | {d['PL']:.3f} | {d['EN']:.3f} | {d['CODE']:.3f} | {d['MATH']:.3f} | {d['AGENT']:.3f} | "
                  f"{r['pl_en_flores']:.3f} | {r['pl_tok_per_word']:.3f} | {r['nfd_x']:.3f} | {r['no_diacr_x']:.3f} | "
                  f"{r['unused']} | {r['unreachable']} | {r['nfd_toks']} | {r['cjk_toks']} | {r['leaf_inv_utf8']} | "
                  f"{r['nl_punct_toks']} | {r['longest_B']} | {r['mb_s']:.2f} |")

    md.append("\n## Per-file bytes/token\n")
    fnames = [n for n, _ in SETS if n in data]
    md.append("| tokenizer | " + " | ".join(fnames) + " |")
    md.append("|---|" + "---:|" * len(fnames))
    for r in results:
        md.append("| " + r["label"] + " | " + " | ".join(f"{r['per_file'][f]:.3f}" for f in fnames) + " |")

    md.append("\n## Prompt-boundary mismatch (% cuts that tokenize differently mid-prompt)\n")
    md.append("| tokenizer | PL | EN | CODE | AGENT |")
    md.append("|---|---:|---:|---:|---:|")
    for r in results:
        b = r["boundary_pct"]
        md.append(f"| {r['label']} | {b['PL']:.1f}% | {b['EN']:.1f}% | {b['CODE']:.1f}% | {b['AGENT']:.1f}% |")

    out_md = "\n".join(md) + "\n"
    print("\n" + out_md)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.md").write_text(out_md, encoding="utf-8")
    (out_dir / "bench.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
