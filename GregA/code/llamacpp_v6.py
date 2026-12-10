"""HF tokenizers vs stock upstream llama.cpp ids (DESIGN.md decisions 2, 3, 18).

Upstream: a fresh clone of ggml-org/llama.cpp at 0a59041a37667478c8dd35f5b37ed264455372ef in
LLAMACPP_UPSTREAM (default GREGA_WORK/llama.cpp-upstream-0a59041a), unmodified, `llama-tokenize` built for CPU. Never a patched fork.

For a candidate whose stage-2 regex is an upstream pre-type verbatim (A = `raon`, B = `exaone-moe`; regexes_v6),
write a vocab-only GGUF the way convert_hf_to_gguf.py `_set_vocab_gpt2` does (token list by id, BPE tokens NORMAL,
added tokens CONTROL because all are special, merges, `tokenizer.ggml.pre`, add_bos false) with the clone's own
`gguf-py`, then run `llama-tokenize --ids --no-bos --no-parse-special --no-escape` on every text (one file per
text, read verbatim) and require ids identical to HF (`encode_special_tokens = True`, no added special tokens).
convert_hf_to_gguf.py itself is not used: it imports torch and transformers and the pre-type would be picked by a
hash table that does not know our tokenizers. For a tokenizer with an NFC normaliser the GGUF also gets
`tokenizer.ggml.normalizer.nfc = true` (written by no converter at 0a59041a, read only for UGM; llama.cpp applies
NFC for `raon` unconditionally, src/llama-vocab.cpp line 695).

Variants without an upstream pre-type are reported as "needs a patch" and not run.

NFD test (DESIGN.md decision 3, exception): NFD forms of Polish val texts and edge strings are compared with HF both with the
NFC normaliser (as shipped) and with a copy without it, so the log shows whether the normaliser is needed.

    code/py.sh code/llamacpp_v6.py work/build/v6/smoke-a-native-64k.json --regex A --digits native --name smoke-a
"""
import os
import argparse
import json
import subprocess
import sys
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402
import regexes_v6 as R  # noqa: E402

UPSTREAM = Path(os.environ.get("LLAMACPP_UPSTREAM", K.WORK / "llama.cpp-upstream-0a59041a")).expanduser()
TOKENIZE = UPSTREAM / "build/bin/llama-tokenize"
NFD_EDGE = ["Zażółć gęślą jaźń", "ŻÓŁW Łódź źdźbło ćma śnieg", "Ångström café naïve résumé",
            "Ñandú über Straße", "kość, ość i gęś.\nNowa linia: ąęłńóśźż ĄĘŁŃÓŚŹŻ"]


def gguf_module():
    sys.path.insert(0, str(UPSTREAM / "gguf-py"))
    import gguf
    assert Path(gguf.__file__).is_relative_to(UPSTREAM), gguf.__file__
    return gguf


def write_gguf(tok_json, pretype, out):
    """Vocab-only GGUF (architecture llama with tiny dummy hyperparameters, no tensors)."""
    gguf = gguf_module()
    j = json.loads(Path(tok_json).read_text(encoding="utf-8"))
    vocab = dict(j["model"]["vocab"])
    added = {t["id"]: t for t in j["added_tokens"]}
    for i, t in added.items():
        vocab.setdefault(t["content"], i)
    n = max(vocab.values()) + 1
    rev = {i: t for t, i in vocab.items()}
    tokens, types = [], []
    for i in range(n):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(gguf.TokenType.UNUSED)
        elif i in added:
            tokens.append(rev[i])
            types.append(gguf.TokenType.CONTROL if added[i]["special"] else gguf.TokenType.USER_DEFINED)
        else:
            tokens.append(rev[i])
            types.append(gguf.TokenType.NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]]
    w = gguf.GGUFWriter(str(out), "llama")
    w.add_name("v6-vocab-only")
    w.add_context_length(4096)
    w.add_embedding_length(64)
    w.add_block_count(1)
    w.add_feed_forward_length(128)
    w.add_head_count(1)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_vocab_size(n)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pretype)
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    ids = {t["content"]: t["id"] for t in j["added_tokens"]}
    for key, fn in (("<|bos|>", w.add_bos_token_id), ("<|eot|>", w.add_eos_token_id), ("<|pad|>", w.add_pad_token_id)):
        if key in ids:
            fn(ids[key])
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    if (j.get("normalizer") or {}).get("type") == "NFC":
        w.add_normalizer_nfc(True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {"tokens": n, "merges": len(merges), "pre": pretype}


def llama_ids(gguf_path, text, tmp):
    p = Path(tmp) / f"{abs(hash(text))}-{time.monotonic_ns()}.txt"
    p.write_bytes(text.encode("utf-8"))
    r = subprocess.run([str(TOKENIZE), "-m", str(gguf_path), "-f", str(p), "--ids", "--no-bos", "--no-parse-special",
                        "--no-escape", "--log-disable"], capture_output=True, timeout=120)
    p.unlink()
    if r.returncode != 0:
        return {"error": r.stderr.decode("utf-8", "replace")[-500:]}
    lines = [ln for ln in r.stdout.decode("utf-8", "replace").splitlines() if ln.startswith("[")]
    return json.loads(lines[-1]) if lines else []


def compare(hf, gguf_path, texts, workers=8):
    """[(name, text)] -> {"texts", "equal", "mismatches": [...]} with HF ids from `hf`."""
    hf.encode_special_tokens = True
    want = [e.ids for e in hf.encode_batch([t for _, t in texts], add_special_tokens=False)]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(lambda t: llama_ids(gguf_path, t[1], tmp), texts))
    bad = []
    for (name, t), a, b in zip(texts, want, got):
        if a != b:
            k = next((i for i, (x, y) in enumerate(zip(a, b if isinstance(b, list) else [])) if x != y),
                     min(len(a), len(b) if isinstance(b, list) else 0))
            bad.append({"text": name, "hf_len": len(a), "llama": b if isinstance(b, dict) else len(b),
                        "first_diff": k, "context": t[max(0, k - 20):k + 40] if isinstance(b, list) else t[:80],
                        "hf": a[max(0, k - 3):k + 5], "llama_ids": b[max(0, k - 3):k + 5] if isinstance(b, list) else None})
    return {"texts": len(texts), "equal": len(texts) - len(bad), "mismatches": bad[:20]}


def val_texts(corpus, per_source, max_chars):
    import checks_v6 as CH
    out = [(f"edge/{k}", v) for k, v in CH.EDGE.items()]
    for s, i, r in K.iter_rows(corpus, "val", limit=per_source):
        for part, t in K.row_texts(s, r, parts=("user", "assistant", "reasoning", "tool_call", "tool_result")):
            out.append((f"val/{s}:{i}:{part}", t[:max_chars]))
    return out


def without_normalizer(tok_json):
    from tokenizers import Tokenizer
    j = json.loads(Path(tok_json).read_text(encoding="utf-8"))
    j["normalizer"] = None
    return Tokenizer.from_str(json.dumps(j, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tokenizer")
    ap.add_argument("--regex", required=True, choices=("A", "B", "C"))
    ap.add_argument("--digits", default="native", choices=("native", *R.DIGITS))
    ap.add_argument("--name", required=True)
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--per-source", type=int, default=10, help="val rows per source and config")
    ap.add_argument("--max-chars", type=int, default=20000)
    args = ap.parse_args()
    from tokenizers import Tokenizer
    corpus = Path(args.corpus).expanduser()
    log = K.RunLog(args.name, "llamacpp_v6.py", vars(args), corpus)
    log.tokenizer("checked", args.tokenizer)
    v = R.variant(args.regex, args.digits)
    log.regex("stage2", v["stage2"])
    log.data["upstream"] = {"dir": str(UPSTREAM), "commit": R.UPSTREAM_COMMIT, "binary": str(TOKENIZE),
                            "head": subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
                                                   capture_output=True, text=True).stdout.strip(),
                            "dirty": bool(subprocess.run(["git", "-C", str(UPSTREAM), "status", "--porcelain",
                                                          "--untracked-files=no"],
                                                         capture_output=True, text=True).stdout.strip())}
    assert log.data["upstream"]["head"] == R.UPSTREAM_COMMIT and not log.data["upstream"]["dirty"]
    if v["needs_patch"]:
        out = log.write(K.RESULTS / "llamacpp" / f"{args.name}.json", status="needs a patch",
                        why=f"stage-2 regex of {args.regex}/{v['digits']} is not an upstream pre-type")
        print("needs a patch:", out["why"])
        return
    gdir = K.BUILD / "v6" / "gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    gpath = gdir / f"{Path(args.tokenizer).stem}.gguf"
    log.data["gguf"] = write_gguf(args.tokenizer, v["pretype"], gpath)
    log.tokenizer("gguf", gpath)
    hf = Tokenizer.from_file(args.tokenizer)
    texts = val_texts(corpus, args.per_source, args.max_chars)
    res = {"status": "ok", "plain": compare(hf, gpath, texts)}
    nfd = [(f"nfd/{k}", unicodedata.normalize("NFD", t)) for k, t in
           [(f"edge{n}", s) for n, s in enumerate(NFD_EDGE)] + [(n, t) for n, t in texts if "/c4_pl" in n
                                                                or "/fineweb2_pl" in n or "/speakleash_pl" in n][:60]]
    nfd = [(k, t) for k, t in nfd if t != unicodedata.normalize("NFC", t)]
    res["nfd_with_normalizer"] = compare(hf, gpath, nfd)
    res["nfd_without_normalizer"] = compare(without_normalizer(args.tokenizer), gpath, nfd)
    res["normalizer"] = (json.loads(hf.to_str()).get("normalizer") or {}).get("type")
    ok = res["plain"]["equal"] == res["plain"]["texts"] and res["nfd_with_normalizer"]["equal"] == len(nfd)
    res["status"] = "ok" if ok else "MISMATCH"
    out = log.write(K.RESULTS / "llamacpp" / f"{args.name}.json", **res)
    print(json.dumps({"status": res["status"], "pre": v["pretype"], "normalizer": res["normalizer"],
                      **{k: {"texts": res[k]["texts"], "equal": res[k]["equal"]}
                         for k in ("plain", "nfd_with_normalizer", "nfd_without_normalizer")},
                      "seconds": out["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
