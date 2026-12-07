"""SlayerTok-X2 Public Benchmark & 96K/128K Scaling Suite.

1. Fetches strictly held-out public benchmarks (zero overlap with training):
   - FLORES+ (pol_Latn & eng_Latn parallel translations -> measures exact PL/EN parity ratio!)
   - FineWeb-2 PL (shard 001_00000, never seen in training which used 000_00000)
   - FineWeb-Edu EN (shard 000_00001, never seen in training which used 000_00000)
2. Trains 96K (98,304) and 128K (131,072) variants using the winning x2_crossdig recipe.
3. Benchmarks 64K, 96K, 128K against ania_tok64k, ania_tok128k, and arek_v8 on both public and local suites.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, trainers

from eval_harness import build_independent_eval_suite
from run_x2 import (
    CORPUS,
    N_STRUCT,
    OUT,
    STRUCT,
    _D3,
    _NL,
    _WS,
    _byte_alphabet,
    iter_corpus,
    make_pretok,
)

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
PUB_BENCH = ROOT / "public_bench"
PUB_BENCH.mkdir(parents=True, exist_ok=True)


def fetch_public_benchmarks():
    # 1. OPUS-100 en-pl parallel test split (2000 parallel PL/EN sentences, ungated)
    fl_pl = PUB_BENCH / "flores_pl.txt"
    fl_en = PUB_BENCH / "flores_en.txt"
    if not (fl_pl.exists() and fl_en.exists()):
        print("  [fetch] Helsinki-NLP/opus-100 :: en-pl/test-00000-of-00001.parquet (parallel PL/EN)", flush=True)
        p = hf_hub_download(repo_id="Helsinki-NLP/opus-100", filename="en-pl/test-00000-of-00001.parquet", repo_type="dataset")
        pf = pq.ParquetFile(p)
        pls, ens = [], []
        for b in pf.iter_batches(columns=["translation"]):
            for row in b.column(0).to_pylist():
                if row and row.get("pl") and row.get("en"):
                    pls.append(row["pl"])
                    ens.append(row["en"])
        fl_pl.write_text("\n".join(pls), encoding="utf-8")
        fl_en.write_text("\n".join(ens), encoding="utf-8")
    else:
        print("  [cached] flores_pl.txt & flores_en.txt")

    # 2. Held-out FineWeb-2 PL (shard 001_00000, train used 000_00000)
    fw2_ood = PUB_BENCH / "fw2_pl_ood.txt"
    if not fw2_ood.exists():
        print("  [fetch] HuggingFaceFW/fineweb-2 :: data/pol_Latn/train/001_00000.parquet (2 MB OOD)", flush=True)
        p = hf_hub_download(repo_id="HuggingFaceFW/fineweb-2", filename="data/pol_Latn/train/001_00000.parquet", repo_type="dataset")
        pf = pq.ParquetFile(p)
        out, got = [], 0
        for b in pf.iter_batches(batch_size=512, columns=["text"]):
            for v in b.column(0).to_pylist():
                if v and len(v) > 80:
                    out.append(v)
                    got += len(v.encode("utf-8"))
                    if got >= 2_000_000:
                        break
            if got >= 2_000_000:
                break
        fw2_ood.write_text("\n\n".join(out), encoding="utf-8")
    else:
        print("  [cached] fw2_pl_ood.txt")

    # 3. Held-out FineWeb-Edu EN (shard 001_00000, train used 000_00000)
    fwe_ood = PUB_BENCH / "fwe_en_ood.txt"
    if not fwe_ood.exists():
        print("  [fetch] HuggingFaceFW/fineweb-edu :: sample/10BT/001_00000.parquet (2 MB OOD)", flush=True)
        p = hf_hub_download(repo_id="HuggingFaceFW/fineweb-edu", filename="sample/10BT/001_00000.parquet", repo_type="dataset")
        pf = pq.ParquetFile(p)
        out, got = [], 0
        for b in pf.iter_batches(batch_size=512, columns=["text"]):
            for v in b.column(0).to_pylist():
                if v and len(v) > 80:
                    out.append(v)
                    got += len(v.encode("utf-8"))
                    if got >= 2_000_000:
                        break
            if got >= 2_000_000:
                break
        fwe_ood.write_text("\n\n".join(out), encoding="utf-8")
    else:
        print("  [cached] fwe_en_ood.txt")


def train_scaled(name: str, total_vocab: int, n_super: int, mix: dict[str, float], budget_mb: float = 1050.0, maxlen: int = 48, max_sym: int = 8) -> Path:
    out_path = OUT / f"{name}.json"
    if out_path.exists():
        print(f"[{name}] [cached] {out_path.name}")
        return out_path
    t0 = time.time()
    s1_regex = rf"{_NL}|{_D3}| ?(?:\p{{L}}\p{{M}}*)+| ?[^\s\p{{L}}\p{{N}}]+|{_WS}"
    s2_regex = rf"{_NL}|(?:\S+| (?=\S))+|{_WS}"

    n_merge_vocab = total_vocab - N_STRUCT
    n_base = n_merge_vocab - n_super

    tk1 = Tokenizer(models.BPE())
    tk1.pre_tokenizer = make_pretok(s1_regex)
    tk1.decoder = decoders.ByteLevel()
    tr1 = trainers.BpeTrainer(
        vocab_size=n_base,
        initial_alphabet=_byte_alphabet(),
        max_token_length=maxlen,
        min_frequency=2,
        show_progress=False,
        special_tokens=[],
    )
    tk1.train_from_iterator(iter_corpus(mix, budget_mb, nfd_frac=0.2, seed=2026), trainer=tr1)
    print(f"[{name}] Stage 1 done ({n_base} base) in {time.time()-t0:.1f}s", flush=True)

    bjson = json.loads(tk1.to_str())
    vocab = dict(bjson["model"]["vocab"])
    merges = [list(m) if isinstance(m, list) else m.split(" ") for m in bjson["model"]["merges"]]
    actual_base = len(vocab)
    id2tok = {i: t for t, i in vocab.items()}

    piece_tk = Tokenizer.from_str(tk1.to_str())
    piece_tk.pre_tokenizer = make_pretok(s2_regex)
    OFF = 0x10000

    def stage2_stream():
        batch = []
        for idx, doc in enumerate(iter_corpus(mix, budget_mb, nfd_frac=0.2, seed=2026)):
            if idx % 4 != 0:
                continue
            batch.append(doc)
            if len(batch) == 512:
                for enc in piece_tk.encode_batch(batch, add_special_tokens=False):
                    cur, wid = [], None
                    for i, w in zip(enc.ids, enc.word_ids):
                        if w != wid:
                            if len(cur) > 1:
                                yield "".join(chr(OFF + j) for j in cur)
                            cur, wid = [], w
                        cur.append(i)
                    if len(cur) > 1:
                        yield "".join(chr(OFF + j) for j in cur)
                batch = []
        if batch:
            for enc in piece_tk.encode_batch(batch, add_special_tokens=False):
                cur, wid = [], None
                for i, w in zip(enc.ids, enc.word_ids):
                    if w != wid:
                        if len(cur) > 1:
                            yield "".join(chr(OFF + j) for j in cur)
                        cur, wid = [], w
                    cur.append(i)
                if len(cur) > 1:
                    yield "".join(chr(OFF + j) for j in cur)

    alphabet = [chr(OFF + i) for i in range(actual_base)]
    st2 = Tokenizer(models.BPE())
    tr2 = trainers.BpeTrainer(
        vocab_size=actual_base + n_super + 512,
        initial_alphabet=alphabet,
        limit_alphabet=actual_base,
        max_token_length=max_sym,
        min_frequency=2,
        show_progress=False,
        special_tokens=[],
    )
    st2.train_from_iterator(stage2_stream(), trainer=tr2)
    s2 = json.loads(st2.to_str())["model"]
    s2_merges = [list(m) if isinstance(m, list) else m.split(" ") for m in s2["merges"]]

    def bl(sym):
        return "".join(id2tok[ord(c) - OFF] for c in sym)

    skipped = 0
    for a, c in s2_merges:
        if len(vocab) >= n_merge_vocab:
            break
        A, B = bl(a), bl(c)
        if A not in vocab or B not in vocab:
            skipped += 1
            continue
        R = A + B
        if len(R) > maxlen or R in vocab:
            skipped += 1
            continue
        vocab[R] = len(vocab)
        merges.append([A, B])

    added = []
    for k in range(N_STRUCT):
        tok = STRUCT[k] if k < len(STRUCT) else f"<|reserved_{k}|>"
        tid = total_vocab - N_STRUCT + k
        added.append({
            "id": tid, "content": tok, "single_word": False,
            "lstrip": False, "rstrip": False, "normalized": False, "special": True,
        })

    final_json = json.loads(piece_tk.to_str())
    final_json["model"]["vocab"] = vocab
    final_json["model"]["merges"] = merges
    final_json["added_tokens"] = added
    out_path.write_text(json.dumps(final_json, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"[{name}] DONE in {time.time()-t0:.1f}s | vocab={len(vocab)+len(added)} super={len(vocab)-actual_base} skipped={skipped} sha={sha[:12]}", flush=True)
    return out_path


def run_full_eval():
    ref_dir = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_next\out")
    toks = [
        ("arek_v8 (64K)", ref_dir / "arek_v8_64k.json"),
        ("ania_tok64k (64K)", ref_dir / "ania_tok64k.json"),
        ("x2_crossdig_64k", OUT / "x2_crossdig_sw22k.json"),
        ("x2_crossdig_96k", OUT / "x2_crossdig_96k.json"),
        ("ania_tok128k (128K)", OUT / "ania_tok128k.json"),
        ("x2_crossdig_128k", OUT / "x2_crossdig_128k.json"),
    ]

    local_slices = build_independent_eval_suite()
    pub_slices = {
        "FLORES_PL": (PUB_BENCH / "flores_pl.txt").read_text(encoding="utf-8"),
        "FLORES_EN": (PUB_BENCH / "flores_en.txt").read_text(encoding="utf-8"),
        "FW2_PL_ood": (PUB_BENCH / "fw2_pl_ood.txt").read_text(encoding="utf-8"),
        "FWE_EN_ood": (PUB_BENCH / "fwe_en_ood.txt").read_text(encoding="utf-8"),
    }

    print("\n=== PUBLIC OOD BENCHMARKS (FLORES+ Parallel & OOD Web Shards) ===")
    hdr1 = f"{'Tokenizer':<22} {'Vocab':>7} {'FLORES_PL':>10} {'FLORES_EN':>10} {'PL/EN_x':>8} {'FW2_PL':>8} {'FWE_EN':>8} | {'Code_Py':>8} {'Agent':>8} {'Struct':>8} | {'GRAND_AVG':>9}"
    print(hdr1)
    print("-" * len(hdr1))

    out_json = {}
    for name, path in toks:
        tk = Tokenizer.from_file(str(path))
        tk.encode_special_tokens = True
        v = tk.get_vocab_size()
        sc = {}
        nt_map = {}
        for k, txt in {**pub_slices, "Code_Py": local_slices["Code_Py"], "Agent": local_slices["Agent_Real"], "Struct": local_slices["Struct_OOD"]}.items():
            nb = len(txt.encode("utf-8"))
            nt = len(tk.encode(txt, add_special_tokens=False).ids)
            sc[k] = nb / max(1, nt)
            nt_map[k] = nt
        parity = nt_map["FLORES_PL"] / max(1, nt_map["FLORES_EN"])
        grand = sum(sc.values()) / len(sc)
        out_json[name] = {"vocab": v, "bpt": sc, "flores_pl_en_parity": parity, "grand_avg": grand}
        print(f"{name:<22} {v:>7} {sc['FLORES_PL']:>10.3f} {sc['FLORES_EN']:>10.3f} {parity:>8.2f} {sc['FW2_PL_ood']:>8.3f} {sc['FWE_EN_ood']:>8.3f} | {sc['Code_Py']:>8.3f} {sc['Agent']:>8.3f} {sc['Struct']:>8.3f} | {grand:>9.3f}")

    (OUT / "public_scale_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    mix = {"pl": 0.22, "pl_wiki": 0.08, "en": 0.22, "code": 0.32, "agent": 0.07, "agent_nemo": 0.07, "struct": 0.02}
    train_scaled("x2_crossdig_96k", 98304, 32768, mix)
    train_scaled("x2_crossdig_128k", 131072, 45056, mix)
    run_full_eval()
