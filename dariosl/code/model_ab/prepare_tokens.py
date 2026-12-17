"""Tokenizacja korpusu E-005 jednym tokenizerem do plikow .bin (uint32) z liczba bajtow na shard.

Konwencja (identyczna dla wszystkich tokenizerow): kazdy dokument = [BOS] + tokeny dokumentu,
bez tokenow specjalnych dodawanych przez post-processor (`add_special_tokens=False`), bez normalizacji
w tokenizerze (korpus jest juz po NFC). Bajty = len(text.encode("utf-8")) z TEKSTU dokumentu.

Kontrole (blad przerywa przygotowanie):
- decode(encode(x)) == x (co `--verify-every`-ty dokument treningowy, WSZYSTKIE dokumenty evalu);
- zaden dokument nie koduje sie do tokenu dodanego (specjalnego) poza naszym BOS;
- wszystkie id < rozmiar slownika.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def load_tokenizer(path: str) -> tuple[Tokenizer, int, set[int], int]:
    tk = Tokenizer.from_file(path)
    bos = tk.token_to_id("<|bos|>")
    if bos is None:
        raise SystemExit("tokenizer nie ma <|bos|>")
    added = set(tk.get_added_tokens_decoder().keys())
    return tk, bos, added, tk.get_vocab_size(with_added_tokens=True)


def encode_docs(tk: Tokenizer, bos: int, added: set[int], vocab: int, texts: list[str], verify_every: int,
                where: str) -> tuple[np.ndarray, list[int]]:
    """Zwraca (splaszczone id uint32, dlugosci [BOS]+tokeny na dokument)."""
    encs = tk.encode_batch(texts, add_special_tokens=False)
    chunks, lens = [], []
    added_arr = np.fromiter(added, dtype=np.int64) if added else np.zeros(0, dtype=np.int64)
    for i, (t, e) in enumerate(zip(texts, encs)):
        ids = np.asarray(e.ids, dtype=np.int64)
        if ids.size and (ids.max() >= vocab):
            raise SystemExit(f"{where}: id poza slownikiem")
        if added_arr.size and np.isin(ids, added_arr).any():
            raise SystemExit(f"{where}: dokument {i} koduje sie do tokenu dodanego/specjalnego (wstrzykniecie)")
        if verify_every and i % verify_every == 0 and tk.decode(e.ids, skip_special_tokens=False) != t:
            raise SystemExit(f"{where}: decode(encode(x)) != x dla dokumentu {i}")
        chunks.append(np.concatenate(([bos], ids)).astype(np.uint32))
        lens.append(int(ids.size) + 1)
    return (np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint32)), lens


def prepare(tokenizer_path: str, corpus: Path, out: Path, verify_every: int = 50) -> dict:
    tk, bos, added, vocab = load_tokenizer(tokenizer_path)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = {
        "tokenizer": tokenizer_path,
        "tokenizer_sha256": hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest(),
        "vocab": vocab, "bos_id": bos, "shards": {}, "eval": {},
    }
    for sp in sorted((corpus / "train").glob("shard-*.jsonl")):
        done = out / "train" / f"{sp.stem}.json"
        if done.exists():  # wznowienie
            meta["shards"][sp.stem] = json.loads(done.read_text())
            continue
        rows = [json.loads(x) for x in sp.read_text(encoding="utf-8").split("\n") if x.strip()]
        texts = [r["text"] for r in rows]
        flat, lens = encode_docs(tk, bos, added, vocab, texts, verify_every, sp.name)
        flat.tofile(out / "train" / f"{sp.stem}.bin")
        info = {"bytes": sum(len(t.encode("utf-8")) for t in texts), "docs": len(texts), "tokens": int(flat.size)}
        done.write_text(json.dumps(info))
        meta["shards"][sp.stem] = info
    for ep in sorted((corpus / "eval").glob("*.jsonl")):
        rows = [json.loads(x) for x in ep.read_text(encoding="utf-8").split("\n") if x.strip()]
        texts = [r["text"] for r in rows]
        flat, lens = encode_docs(tk, bos, added, vocab, texts, 1, ep.name)
        flat.tofile(out / "eval" / f"{ep.stem}.bin")
        docs = [{"id": r["id"], "bytes": len(r["text"].encode("utf-8")), "n_ids": n} for r, n in zip(rows, lens)]
        (out / "eval" / f"{ep.stem}.docs.json").write_text(json.dumps(docs))
        meta["eval"][ep.stem] = {"docs": len(docs), "bytes": sum(d["bytes"] for d in docs), "tokens": int(flat.size)}
    meta["seconds"] = round(time.time() - t0, 1)
    meta["train_bytes"] = sum(s["bytes"] for s in meta["shards"].values())
    meta["train_tokens"] = sum(s["tokens"] for s in meta["shards"].values())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify-every", type=int, default=50, help="0 = bez weryfikacji, 1 = kazdy dokument")
    a = ap.parse_args()
    m = prepare(a.tokenizer, Path(a.corpus), Path(a.out), a.verify_every)
    print(f"{a.out}: {m['train_bytes']:,} B tekstu, {m['train_tokens']:,} tokenow, "
          f"{m['train_bytes'] / max(1, m['train_tokens']):.3f} B/tok, {m['seconds']} s")


if __name__ == "__main__":
    main()
