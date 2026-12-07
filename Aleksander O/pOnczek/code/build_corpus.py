"""Reproducible, permissively-licensed corpus builder for SlayerTok-X1 (65,536 vocab).

Strictly separated from eval_harness.py. Records full provenance, licenses, and sha256 in corpus/manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import random
import uuid
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
CORPUS = ROOT / "corpus"
CORPUS.mkdir(parents=True, exist_ok=True)

STRIP_TOKENS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|tool_call|>", "<|eot_id|>")


def clean_text(s: str) -> str:
    for bad in STRIP_TOKENS:
        if bad in s:
            s = s.replace(bad, "")
    return s


def write_parquet_domain(out_path: Path, sources: list[tuple[str, str, str, float, str]]) -> dict:
    """sources: list of (repo_id, filename, col, cap_mb, license)"""
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"  [cached] {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)")
        return {"file": out_path.name, "bytes": out_path.stat().st_size, "cached": True}

    meta_sources = []
    total_bytes, total_docs = 0, 0
    with out_path.open("w", encoding="utf-8") as fout:
        for repo_id, filename, col, cap_mb, lic in sources:
            print(f"  [fetch] {repo_id} :: {filename} (cap {cap_mb} MB, {lic})", flush=True)
            p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
            pf = pq.ParquetFile(p)
            cap_b = int(cap_mb * 1e6)
            got_b, got_d = 0, 0
            for batch in pf.iter_batches(batch_size=1024, columns=[col] if col else None):
                vals = batch.column(0).to_pylist() if col else batch.to_pylist()
                for v in vals:
                    if not v:
                        continue
                    s = clean_text(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                    if len(s) < 40:
                        continue
                    fout.write(json.dumps(s, ensure_ascii=False) + "\n")
                    nb = len(s.encode("utf-8"))
                    got_b += nb
                    got_d += 1
                    if got_b >= cap_b:
                        break
                if got_b >= cap_b:
                    break
            total_bytes += got_b
            total_docs += got_d
            meta_sources.append({"repo": repo_id, "file": filename, "license": lic, "bytes": got_b, "docs": got_d})
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"file": out_path.name, "bytes": total_bytes, "docs": total_docs, "sha256": sha, "sources": meta_sources}


def write_jsonl_domain(out_path: Path, sources: list[tuple[str, str, str | None, float, str]]) -> dict:
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"  [cached] {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)")
        return {"file": out_path.name, "bytes": out_path.stat().st_size, "cached": True}

    meta_sources = []
    total_bytes, total_docs = 0, 0
    with out_path.open("w", encoding="utf-8") as fout:
        for repo_id, filename, col, cap_mb, lic in sources:
            print(f"  [fetch] {repo_id} :: {filename} (cap {cap_mb} MB, {lic})", flush=True)
            p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
            cap_b = int(cap_mb * 1e6)
            got_b, got_d = 0, 0
            with open(p, "r", encoding="utf-8", errors="ignore") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    val = obj.get(col) if (col and isinstance(obj, dict)) else obj
                    if not val:
                        continue
                    s = clean_text(val if isinstance(val, str) else json.dumps(val, ensure_ascii=False))
                    if len(s) < 40:
                        continue
                    fout.write(json.dumps(s, ensure_ascii=False) + "\n")
                    nb = len(s.encode("utf-8"))
                    got_b += nb
                    got_d += 1
                    if got_b >= cap_b:
                        break
            total_bytes += got_b
            total_docs += got_d
            meta_sources.append({"repo": repo_id, "file": filename, "license": lic, "bytes": got_b, "docs": got_d})
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"file": out_path.name, "bytes": total_bytes, "docs": total_docs, "sha256": sha, "sources": meta_sources}


def generate_structured_synthetic(out_path: Path, cap_mb: float = 15.0) -> dict:
    """Deterministic, high-diversity structured formats (YAML, TOML, XML, CSV, JSON-RPC, logs, paths)."""
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        return {"file": out_path.name, "bytes": out_path.stat().st_size, "cached": True}
    rng = random.Random(20261207)
    verbs = ["get", "list", "create", "update", "delete", "query", "sync", "validate", "parse", "deploy", "fetch", "run"]
    nouns = ["invoice", "cluster", "metric", "pipeline", "dataset", "webhook", "session", "replica", "record", "schema", "index", "secret"]
    envs = ["prod-eu", "staging-us", "dev-local", "edge-pl", "batch-gpu"]
    levels = ["INFO", "WARN", "ERROR", "DEBUG"]
    cap_b = int(cap_mb * 1e6)
    got_b, got_d = 0, 0
    with out_path.open("w", encoding="utf-8") as fout:
        while got_b < cap_b:
            v, n, env = rng.choice(verbs), rng.choice(nouns), rng.choice(envs)
            uid = str(uuid.UUID(int=rng.getrandbits(128)))
            ts = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z"
            kind = got_d % 5
            if kind == 0:
                doc = json.dumps({
                    "jsonrpc": "2.0", "id": uid, "method": f"tools/{v}_{n}",
                    "params": {"env": env, "limit": rng.randint(1, 500), "since": ts, "strict": bool(rng.randint(0, 1))}
                }, indent=2)
            elif kind == 1:
                doc = f"apiVersion: v1\nkind: {n.title()}Config\nmetadata:\n  name: {v}-{n}-{rng.randint(1,99)}\n  namespace: {env}\nspec:\n  replicas: {rng.randint(1,8)}\n  timeout_ms: {rng.randint(100,9000)}\n  updated_at: \"{ts}\"\n"
            elif kind == 2:
                doc = f"[{n}.{env}]\nid = \"{uid}\"\naction = \"{v}\"\nretries = {rng.randint(0,5)}\nrate = {rng.uniform(0.1, 99.9):.2f}\n"
            elif kind == 3:
                doc = f"<{n} id=\"{uid}\" env=\"{env}\" ts=\"{ts}\">\n  <action>{v}</action>\n  <status code=\"{rng.choice([200,201,400,404,500,502])}\">ok</status>\n</{n}>"
            else:
                doc = f"{ts} {rng.choice(levels)} [{env}/{n}] req={uid} path=/var/log/{n}/{v}.log url=https://api.example.org/v2/{n}?id={uid[:8]}&limit={rng.randint(5,50)} latency_ms={rng.randint(2,1800)}"
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            got_b += len(doc.encode("utf-8"))
            got_d += 1
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"file": out_path.name, "bytes": got_b, "docs": got_d, "sha256": sha, "license": "CC0-1.0 (synthetic)"}


def main():
    manifest = {"version": "slayertok-x1-corpus-v1", "domains": {}}
    print("=== Building SlayerTok-X1 Corpus (Apache-2.0 / MIT / CC-BY-4.0 / ODC-By) ===", flush=True)

    # 1. Polish (~260 MB)
    manifest["domains"]["pl"] = write_parquet_domain(CORPUS / "pl.jsonl", [
        ("HuggingFaceFW/fineweb-2", "data/pol_Latn/train/000_00000.parquet", "text", 230.0, "ODC-By"),
        ("PolskiAgentW/monitor-polski-md", "data/monitor-polski-md.parquet", "markdown", 30.0, "CC0-1.0"),
    ])

    # 2. English (~260 MB)
    manifest["domains"]["en"] = write_parquet_domain(CORPUS / "en.jsonl", [
        ("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet", "text", 260.0, "ODC-By"),
    ])

    # 3. Code: Python-heavy + multi-lang (~380 MB)
    manifest["domains"]["code"] = write_jsonl_domain(CORPUS / "code.jsonl", [
        ("bigcode/the-stack-smol-xl", "data/python/data.json", "content", 200.0, "Permissive (The Stack)"),
        ("bigcode/the-stack-smol-xl", "data/typescript/data.json", "content", 50.0, "Permissive (The Stack)"),
        ("bigcode/the-stack-smol-xl", "data/javascript/data.json", "content", 40.0, "Permissive (The Stack)"),
        ("bigcode/the-stack-smol-xl", "data/rust/data.json", "content", 35.0, "Permissive (The Stack)"),
        ("bigcode/the-stack-smol-xl", "data/sql/data.json", "content", 30.0, "Permissive (The Stack)"),
        ("bigcode/the-stack-smol-xl", "data/shell/data.json", "content", 25.0, "Permissive (The Stack)"),
    ])

    # 4. Agentic (~140 MB)
    manifest["domains"]["agent"] = write_parquet_domain(CORPUS / "agent.jsonl", [
        ("argilla/apigen-function-calling", "data/train-00000-of-00001.parquet", None, 70.0, "CC-BY-4.0"),
    ])
    manifest["domains"]["agent_nemo"] = write_jsonl_domain(CORPUS / "agent_nemo.jsonl", [
        ("nvidia/Nemotron-Agentic-v1", "data/tool_calling.jsonl", None, 70.0, "CC-BY-4.0"),
    ])

    # 5. Structured OOD synthetic (~15 MB)
    manifest["domains"]["struct"] = generate_structured_synthetic(CORPUS / "struct.jsonl", cap_mb=15.0)

    (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== CORPUS BUILD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
