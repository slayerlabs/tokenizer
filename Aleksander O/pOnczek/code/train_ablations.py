"""SlayerTok-X1 Ablation Trainer (exact 65,536 vocab).

Trains 4 controlled hypotheses on the strictly separated SlayerTok-X1 corpus:
  H1: x1_clean_sw0     - clean-lines BPE without superwords (pure BPE control)
  H2: x1_clean_sw12k   - clean-lines + 12,288 inside-line superwords (balanced boundary/compression)
  H3: x1_clean_sw16k   - clean-lines + 16,384 inside-line superwords (max agent/code/EN compression)
  H4: x1_d3_sw16k      - clean-lines + R2L 1..3 digit grouping + 16,384 superwords (digit ablation)

All candidates preserve:
- Exact 65,536 vocabulary (65,280 BPE + 256 structural tokens at IDs 65280..65535)
- Isolated newlines (0 newline+punct or newline+indent merges)
- Isolated 1..16-space indentations (Python / JSON / YAML friendly)
- 0 unreachable tokens, 100% byte-level roundtrip, 20% NFD Polish augmentation (no NFC normalizer)
"""
from __future__ import annotations

import hashlib
import json
import random
import time
import unicodedata
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from eval_harness import run_benchmark

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
CORPUS = ROOT / "corpus"
OUT = ROOT / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)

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
                if dom == "pl" and nfd_frac > 0 and rng.random() < nfd_frac:
                    nfd = unicodedata.normalize("NFD", s)
                    yield nfd
                    got += len(nfd.encode("utf-8"))
                if got >= target:
                    break


def train_variant(name: str, mix: dict[str, float], budget_mb: float, n_super: int, digits: str = "d1", maxlen: int = 32, max_sym: int = 6) -> Path:
    out_path = OUT / f"{name}.json"
    t0 = time.time()
    dig = _D1 if digits == "d1" else _D3
    s1_regex = rf"{_NL}|{dig}| ?(?:\p{{L}}\p{{M}}*)+| ?[^\s\p{{L}}\p{{N}}]+|{_WS}"
    s2_regex = rf"{_NL}|{dig}|(?:[^\s\p{{N}}]+| (?=[^\s\p{{N}}]))+|{_WS}"

    n_merge_vocab = TOTAL - N_STRUCT
    n_base = n_merge_vocab - n_super

    # Stage 1: word-level BPE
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
    skipped = 0

    if n_super > 0:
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
        final_json = json.loads(piece_tk.to_str())
    else:
        final_json = bjson

    # Add 256 structural tokens at IDs 65280..65535
    added = []
    for k in range(N_STRUCT):
        tok = STRUCT[k] if k < len(STRUCT) else f"<|reserved_{k}|>"
        tid = TOTAL - N_STRUCT + k
        added.append({
            "id": tid, "content": tok, "single_word": False,
            "lstrip": False, "rstrip": False, "normalized": False, "special": True,
        })

    final_json["model"]["vocab"] = vocab
    final_json["model"]["merges"] = merges
    final_json["added_tokens"] = added
    out_path.write_text(json.dumps(final_json, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"[{name}] DONE in {time.time()-t0:.1f}s | vocab={len(vocab)+len(added)} super={len(vocab)-actual_base} skipped={skipped} sha={sha[:12]}", flush=True)
    return out_path


def main():
    # Agentic + Python/Multi-code + EN + PL mix (1.05 GB total)
    mix = {
        "pl": 0.24,
        "en": 0.24,
        "code": 0.36,
        "agent": 0.07,
        "agent_nemo": 0.07,
        "struct": 0.02,
    }
    budget = 950.0
    cands = [
        ("x1_clean_sw0", train_variant("x1_clean_sw0", mix, budget, n_super=0, digits="d1")),
        ("x1_clean_sw12k", train_variant("x1_clean_sw12k", mix, budget, n_super=12288, digits="d1")),
        ("x1_clean_sw16k", train_variant("x1_clean_sw16k", mix, budget, n_super=16384, digits="d1")),
        ("x1_d3_sw16k", train_variant("x1_d3_sw16k", mix, budget, n_super=16384, digits="d3")),
    ]

    ref_dir = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_next\out")
    all_toks = [
        ("ania_tok64k", ref_dir / "ania_tok64k.json"),
        ("arek_v8", ref_dir / "arek_v8_64k.json"),
    ] + cands
    results = run_benchmark(all_toks)
    (OUT / "ablation_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
