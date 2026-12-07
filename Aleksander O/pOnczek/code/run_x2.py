"""SlayerTok-X2: Next-Gen 65,536-vocab SOTA ablations.

Tests 3 hypotheses to crush 64k baselines and approach 128k compression:
  X2-A (x2_d3_sw22k_m48):       R2L 1..3 digits, 22,528 inside-line superwords, maxlen=48, max_sym=8, PL=30% (+Wiki PL)
  X2-B (x2_crossdig_sw22k_m48): R2L 1..3 digits in Stage 1, Stage 2 allows digits inside line-chunks (e.g. utf-8, v2/, Art. 1)
  X2-C (x2_d1_sw22k_m48):       Single digits (arithmetic-optimal), 22,528 superwords, maxlen=48, max_sym=8

Evaluated against ania_tok64k, ania_tok128k (128K!), arek_v8, and x1_d3_sw16k on strictly held-out eval_harness.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from eval_harness import run_benchmark

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
CORPUS = ROOT / "corpus"
OUT = ROOT / "artifacts"
REPO = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayerlabs-tokenizer")

TOTAL = 65536
N_STRUCT = 256

_NL = r"[\r\n]"
_WS = r"[^\S\r\n]{1,16}"
_D1 = r"\p{N}"
_D3 = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"

STRUCT = [
    "<|eot|>", "<|bos|>", "<|pad|>", "<|im_start|>", "<|im_end|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
    "<|think_start|>", "<|think_end|>",
    "<|tool_call_start|>", "<|tool_call_end|>",
    "<|tool_result_start|>", "<|tool_result_end|>",
    "<|untrusted_start|>", "<|untrusted_end|>",
    "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
]


def _byte_alphabet():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + k)
            k += 1
    order = dict(zip(bs, cs))
    return [chr(order[b]) for b in range(256)]


def make_pretok(regex: str):
    return pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
    ])


def fetch_pl_wiki():
    out_p = CORPUS / "pl_wiki.jsonl"
    if out_p.exists() and out_p.stat().st_size > 1_000_000:
        print(f"  [cached] pl_wiki.jsonl ({out_p.stat().st_size/1e6:.1f} MB)")
        return
    print("  [fetch] wikimedia/wikipedia :: 20231101.pl/train-00000-of-00006.parquet (cap 90 MB, CC-BY-SA/GFDL)", flush=True)
    p = hf_hub_download(repo_id="wikimedia/wikipedia", filename="20231101.pl/train-00000-of-00006.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    cap_b, got_b = int(90 * 1e6), 0
    with out_p.open("w", encoding="utf-8") as fout:
        for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
            for v in batch.column(0).to_pylist():
                if not v or len(v) < 60:
                    continue
                fout.write(json.dumps(v, ensure_ascii=False) + "\n")
                got_b += len(v.encode("utf-8"))
                if got_b >= cap_b:
                    return


def iter_corpus(mix: dict[str, float], budget_mb: float, nfd_frac: float = 0.2, seed: int = 2026):
    rng = random.Random(seed)
    for dom, frac in mix.items():
        p = CORPUS / f"{dom}.jsonl"
        if not p.exists():
            continue
        target = int(budget_mb * 1e6 * frac)
        got = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                yield s
                got += len(s.encode("utf-8"))
                if dom in ("pl", "pl_wiki") and nfd_frac > 0 and rng.random() < nfd_frac:
                    nfd = unicodedata.normalize("NFD", s)
                    yield nfd
                    got += len(nfd.encode("utf-8"))
                if got >= target:
                    break


def train_x2(name: str, mix: dict[str, float], budget_mb: float, n_super: int, digits: str = "d3", cross_digits: bool = False, maxlen: int = 48, max_sym: int = 8) -> Path:
    out_path = OUT / f"{name}.json"
    t0 = time.time()
    dig = _D1 if digits == "d1" else _D3
    s1_regex = rf"{_NL}|{dig}| ?(?:\p{{L}}\p{{M}}*)+| ?[^\s\p{{L}}\p{{N}}]+|{_WS}"
    if cross_digits:
        # Stage 2 allows letters, punct, digits, and single spaces inside a line; NEVER \n or 2+ spaces (indentation)
        s2_regex = rf"{_NL}|(?:\S+| (?=\S))+|{_WS}"
    else:
        s2_regex = rf"{_NL}|{dig}|(?:[^\s\p{{N}}]+| (?=[^\s\p{{N}}]))+|{_WS}"

    n_merge_vocab = TOTAL - N_STRUCT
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
        tid = TOTAL - N_STRUCT + k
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


def main():
    mix = {
        "pl": 0.22,
        "pl_wiki": 0.08,
        "en": 0.22,
        "code": 0.32,
        "agent": 0.07,
        "agent_nemo": 0.07,
        "struct": 0.02,
    }
    budget = 1050.0
    cands = [
        ("x2_d3_sw22k_m48", train_x2("x2_d3_sw22k_m48", mix, budget, n_super=22528, digits="d3", cross_digits=False, maxlen=48, max_sym=8)),
        ("x2_crossdig_sw22k", train_x2("x2_crossdig_sw22k", mix, budget, n_super=22528, digits="d3", cross_digits=True, maxlen=48, max_sym=8)),
        ("x2_d1_sw22k_m48", train_x2("x2_d1_sw22k_m48", mix, budget, n_super=22528, digits="d1", cross_digits=False, maxlen=48, max_sym=8)),
    ]

    ref_dir = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_next\out")
    ania128 = OUT / "ania_tok128k.json"
    if not ania128.exists():
        ania128.write_bytes(subprocess.check_output(["git", "-C", str(REPO), "show", "HEAD:Ania/tok64k/tokenizer-128k.json"]))

    all_toks = [
        ("ania_tok64k", ref_dir / "ania_tok64k.json"),
        ("ania_tok128k (128K)", ania128),
        ("arek_v8", ref_dir / "arek_v8_64k.json"),
        ("x1_d3_sw16k", OUT / "x1_d3_sw16k.json"),
    ] + cands
    results = run_benchmark(all_toks)
    (OUT / "x2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
