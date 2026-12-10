"""Fetch unseen held-out benchmark sets (disjoint from Kuba/tok64k training corpus) into BENCH_DIR.

Covers: Polish (FLORES+ dev, FineWeb-2 001_00007, Wolne Lektury, Dziennik Ustaw, FinePDFs-Edu 000_00010),
English (FLORES+ dev, FineWeb-Edu 013_00005), Code (7 fresh 2025 GitHub repos), Math (FineMath 4+ 00010),
and Agent (APIGen-MT-5k Hermes/Qwen conversations + tool calls).
"""
import hashlib, json, os, random, subprocess, tempfile, unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(os.environ.get("KUBA_BENCH_DIR", ROOT / "bench_data"))

FLORES_DEV = ("israel/flores_plus", "1d1f263512cd1486de8ff1836c057f90f9f788ac", "validation.csv")
FW2 = ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/pol_Latn/train/001_00007.parquet")
FPDF_EDU = ("HuggingFaceFW/finepdfs-edu", "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde", "data/pol_Latn/train/000_00010.parquet")
DYNA_WL = ("SlayerLab/polish-dynaword", "cc80dd9ae30203a54cf669f402f25754d964cf3c", "data/wolne_lektury/wolne_lektury.parquet")
DYNA_DU = ("SlayerLab/polish-dynaword", "cc80dd9ae30203a54cf669f402f25754d964cf3c", "data/dziennik_ustaw/dziennik_ustaw.parquet")
FWE = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT/013_00005.parquet")
FMATH = ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594", "finemath-4plus/train-00010-of-00064.parquet")
APIGEN_MT = ("Salesforce/APIGen-MT-5k", "abc4a517d67c541f85f6470cbd8fd3186b36830e", "apigen-mt_5k.json")

CODE_B = [
    ("python", "karpathy/nanochat", "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd", ["*.py"]),
    ("python", "usestrix/strix", "a5156209d2534d7e330177f55a56d8864ff251ab", ["/strix/**/*.py"]),
    ("typescript", "google-gemini/gemini-cli", "8ba1fdb293b6647f5f66a0a2fe91cb590d16b6f6", ["/packages/**/*.ts"]),
    ("rust", "BloopAI/vibe-kanban", "09576b3e6589abe3ee11d090fc1abd506bc39272", ["*.rs"]),
    ("go", "TecharoHQ/anubis", "c7971de2bd79d4b132bb314165a1ba2301b2b257", ["*.go"]),
    ("java", "agentscope-ai/agentscope-java", "d42bc7799b847d313478daa96e667f0eb7f47b72", ["*.java"]),
    ("csharp", "AIDotNet/OpenDeepWiki", "4703a5e55d96c457f6dd270380df39a373147829", ["*.cs"]),
]
SKIP_PARTS = {".git", "node_modules", "vendor", "dist", "build", "target", "__pycache__", "test", "tests", "fixtures"}


def hf_file(repo, rev, path):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo, filename=path, revision=rev, repo_type="dataset")


def write_set(name, docs):
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCH_DIR / f"{name}.txt"
    h, n, b = hashlib.sha256(), 0, 0
    with out.open("w", encoding="utf-8", newline="\n") as w:
        for d in docs:
            d = unicodedata.normalize("NFC", d.replace("\x00", ""))
            if not d.strip():
                continue
            rec = d + "\x00\n"
            w.write(rec)
            rb = rec.encode("utf-8")
            h.update(rb)
            b += len(rb)
            n += 1
    print(f"BENCH {name:20s} docs={n:5d} bytes={b/1e6:5.2f} MB sha={h.hexdigest()[:10]}", flush=True)
    return {"docs": n, "bytes": b, "sha256": h.hexdigest()}


def parquet_sample(repo, rev, path, col, seed, max_docs=None, max_bytes=None):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    f = pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20))
    rg = list(range(f.num_row_groups))
    random.Random(seed).shuffle(rg)
    docs, got = [], 0
    for g in rg:
        for b in f.iter_batches(batch_size=256, row_groups=[g], columns=[col]):
            for t in b.column(0).to_pylist():
                if t and 200 < len(t) < 60000:
                    docs.append(t)
                    got += len(t.encode("utf-8"))
                    if (max_docs and len(docs) >= max_docs) or (max_bytes and got >= max_bytes):
                        return docs
    return docs


def fetch_flores():
    import pyarrow.csv as pc
    t = pc.read_csv(hf_file(*FLORES_DEV)).select(["id", "URL", "pol_Latn", "eng_Latn"]).to_pylist()
    t.sort(key=lambda r: r["id"])
    res = {}
    for name, col in (("pl_flores_dev", "pol_Latn"), ("en_flores_dev", "eng_Latn")):
        docs, cur, url = [], [], None
        for r in t:
            if r["URL"] != url and cur:
                docs.append(" ".join(cur)); cur = []
            url = r["URL"]; cur.append(r[col])
        docs.append(" ".join(cur))
        res[name] = write_set(name, docs)
    return res


def fetch_agent():
    rows = json.load(open(hf_file(*APIGEN_MT), encoding="utf-8"))
    random.Random(5).shuffle(rows)
    qwen_head = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
    qwen_tail = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
                 "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
    docs, calls, got, got_calls = [], [], 0, 0
    for r in rows:
        tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
        tlist = [t if isinstance(t, dict) and t.get("type") == "function" and "function" in t else {"type": "function", "function": t} for t in tools]
        system = r.get("system", "").rstrip() + "\n\n" + qwen_head + "\n".join(json.dumps(t, ensure_ascii=False) for t in tlist) + qwen_tail
        turns, segs = [("system", system)], []
        for c in r["conversations"]:
            role, v = c["from"], c["value"]
            if role == "function_call":
                fc = json.loads(v)
                seg = "<tool_call>\n" + json.dumps({"name": fc["name"], "arguments": fc.get("arguments", {})}, ensure_ascii=False) + "\n</tool_call>"
                segs.append(seg)
                turns.append(("assistant", seg))
            elif role == "observation":
                turns.append(("user", f"<tool_response>\n{v}\n</tool_response>"))
            else:
                turns.append(({"human": "user", "gpt": "assistant"}.get(role, role), v))
        d = "\n".join(f"{role}\n{txt}" for role, txt in turns)
        if got < 2_000_000:
            docs.append(d); got += len(d.encode())
        if segs:
            c = "\n".join(segs)
            calls.append(c); got_calls += len(c.encode())
        if got >= 2_000_000 and got_calls >= 300_000:
            break
    return {"agent_b": write_set("agent_b", docs), "agent_b_calls": write_set("agent_b_calls", calls)}


def fetch_code():
    docs = []
    with tempfile.TemporaryDirectory() as tmp:
        for lang, repo, commit, pats in CODE_B:
            d = Path(tmp) / repo.replace("/", "_")
            d.mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=d, check=True)
            subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=d, check=True)
            subprocess.run(["git", "sparse-checkout", "set", "--no-cone", *pats], cwd=d, check=True)
            subprocess.run(["git", "fetch", "-q", "--depth=1", "--filter=blob:none", "origin", commit], cwd=d, check=True)
            subprocess.run(["git", "checkout", "-q", commit], cwd=d, check=True)
            files = sorted(p for p in d.rglob("*") if p.is_file() and ".git" not in p.parts)
            random.Random(f"code_b:{repo}").shuffle(files)
            got = 0
            for p in files:
                rel = p.relative_to(d)
                if SKIP_PARTS & set(rel.parts) or ".min." in p.name or "generated" in p.name.lower():
                    continue
                sz = p.stat().st_size
                if not 200 <= sz <= 100_000:
                    continue
                try:
                    txt = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                docs.append(txt); got += sz
                if got >= 250_000:
                    break
    return {"code_b": write_set("code_b", docs)}


def main():
    tasks = {
        "flores": fetch_flores,
        "pl_web_b": lambda: {"pl_web_b": write_set("pl_web_b", parquet_sample(*FW2, "text", 2, max_docs=3000))},
        "pl_finepdfs": lambda: {"pl_finepdfs": write_set("pl_finepdfs", parquet_sample(*FPDF_EDU, "text", 7, max_docs=500, max_bytes=4_000_000))},
        "pl_wolne_lektury": lambda: {"pl_wolne_lektury": write_set("pl_wolne_lektury", parquet_sample(*DYNA_WL, "text", 7, max_docs=1500))},
        "pl_dziennik_ustaw": lambda: {"pl_dziennik_ustaw": write_set("pl_dziennik_ustaw", parquet_sample(*DYNA_DU, "text", 7, max_docs=500, max_bytes=5_000_000))},
        "en_edu_b": lambda: {"en_edu_b": write_set("en_edu_b", parquet_sample(*FWE, "text", 4, max_bytes=2_000_000))},
        "math_finemath": lambda: {"math_finemath": write_set("math_finemath", parquet_sample(*FMATH, "text", 7, max_docs=600, max_bytes=3_000_000))},
        "agent": fetch_agent,
        "code_b": fetch_code,
    }
    manifest = {}
    with ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(fn): nm for nm, fn in tasks.items()}
        for f in as_completed(futs):
            nm = futs[f]
            try:
                manifest.update(f.result())
            except Exception as e:
                print(f"FAIL {nm}: {type(e).__name__}: {e}", flush=True)
    (BENCH_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("BENCH-FETCH-DONE", len(manifest), flush=True)


if __name__ == "__main__":
    main()
