"""Shared helpers of the GregA v6 pipeline.

Corpus v3 readers (training text of a row, val lines, split files), file hashes, peak RSS, memory release and the
JSON run log every v6 script writes. Standard library only, so the tests import it without the heavy packages.

Paths: GREGA_DATA (default GregA/data/) holds the downloaded data and the built corpora; GREGA_WORK (default
GregA/work/) holds builds, results, the downloaded baselines and chat templates. Neither is part of the repository.
"""
import ctypes
import gc
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent  # GregA/code
GREGA = HERE.parent
REPO = GREGA.parent
DATA = Path(os.environ.get("GREGA_DATA", GREGA / "data")).expanduser()
WORK = Path(os.environ.get("GREGA_WORK", GREGA / "work")).expanduser()
RESULTS = WORK / "results"
BUILD = WORK / "build"
CORPUS = DATA / "slayer-tokenizer-corpus-v3"
SPLITS = ("train", "val", "test_id", "test_ood")
TEST_SPLITS = ("test_id", "test_ood")
AGENTS = ("dataset04", "mcp_atlas", "playwright_mcp", "codex", "toolbench", "terminalbench", "hermes_agent")
POLISH, ENGLISH = ("c4_pl", "fineweb2_pl", "speakleash_pl"), ("c4_en", "wikipedia_en")
OTHER_LANGS = {"deu_Latn": "German", "spa_Latn": "Spanish", "fra_Latn": "French", "ita_Latn": "Italian",
               "ces_Latn": "Czech", "ukr_Cyrl": "Ukrainian", "nld_Latn": "Dutch"}
CODE_LANGS = {"py": "Python", "js": "JavaScript", "ts": "TypeScript", "java": "Java", "c": "C", "cpp": "C++",
              "go": "Go", "rs": "Rust", "sh": "Shell", "md": "Markdown"}
TRAIN_PARTS = ("user", "assistant", "tool_call", "tool_result")  # decision 12; reasoning out (decision 13)
PART_NAMES = {"user": "agent user", "assistant": "agent assistant", "tool_call": "tool calls",
              "tool_result": "tool results", "reasoning": "reasoning"}
SUB = ("fineweb2_other", "stackv2_edu")  # sources whose `config` is the language

# Baselines of the evaluation, pinned by file and SHA-256: paths relative to the repo root, or "work:" paths under
# WORK for tokenizers not in this repository (fetched by `download.py work`).
BASELINES = {
    "arek_v9.1_64k": ("work:baselines/arek-v9.1-64k/tokenizer.json",
                      "1088a8609d6b16e5399ab99ae79c907c8408db9958558ef7c11200c90ade224d", "Arek v9.1 64k"),
    "arek_v9.1_128k": ("work:baselines/arek-v9.1-128k/tokenizer.json",
                       "e2637af23648144a486cf602cff3c8ea6ebc22cdfd5b2e78021afe72f03ae04b", "Arek v9.1 128k"),
    "ania_tok64k": ("Ania/tok64k/tokenizer.json",
                    "a50a17c01607c8e2a45a23164b61efdbef271f0c045381762a5a06415899b77c", "Ania tok64k"),
    "ania_tok128k": ("Ania/tok64k/tokenizer-128k.json",
                     "a1fb6e5e4e39e33571ebe1bffa8433b065bc36d7b4123acf4cb5b8807bfecb8f", "Ania tok128k"),
    "ponczek_v2_64k": ("Aleksander O/pOnczek/tokenizer-v2-64k.json",
                       "02c1be6c917d15321465d5bf91a76ef13d2cd29075a3320eaa3fda9388899a1a", "pOnczek v2 64k"),
    "ponczek_128k": ("Aleksander O/pOnczek/tokenizer-128k.json",
                     "bbc09d81876d0c1fe58184a01eb2020dd3e89fd7446a32c97d413eeca5fb478f", "pOnczek 128k (v1 recipe)"),
    "grega_v5.2_64k": ("GregA/published/v5.2/GregA-v5.2-64k.json",
                       "6f54d40fe79a5acaf7a8c6b2a02a07eccbac678657d7a5618c17bc470c0849b5", "GregA v5.2 64k"),
    "grega_v5.2_128k": ("GregA/published/v5.2/GregA-v5.2-128k.json",
                        "b264754e0583aac971bc30e6f1a72616b1c24777d072d9a424a5923fe2c63925", "GregA v5.2 128k"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def pinned(key):
    """Path of a baseline after checking its SHA-256."""
    rel, digest, _ = BASELINES[key]
    path = WORK / rel[5:] if rel.startswith("work:") else REPO / rel
    got = sha256(path)
    assert got == digest, f"{rel}: sha256 {got} != pinned {digest}"
    return path


def peak_rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 3)


def rss_gb():
    """Current resident set size of this process in GB (VmRSS)."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1e6
    return 0.0


class RssMonitor:
    """Samples VmRSS every `every` seconds in a thread, so each stage gets its own peak (ru_maxrss only grows).
    The Rust training code of `tokenizers` releases the GIL, so the thread keeps sampling during training."""

    def __init__(self, every=0.25):
        import threading
        self.every, self.peak, self.samples, self._stop = every, 0.0, 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_gb())
            self.samples += 1
            self._stop.wait(self.every)

    def reset(self):
        """Returns the peak since the last reset and starts a new one."""
        now = rss_gb()
        p, self.peak = max(self.peak, now), now
        return round(p, 3)

    def stop(self):
        self._stop.set()
        self._t.join()
        return round(max(self.peak, rss_gb()), 3)


def release():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def load_val_lines(corpus):
    """{source: set of line indices of data/train/<source>.jsonl that are val rows} (v2-copied sources only)."""
    v = json.loads((Path(corpus) / "val.json").read_text(encoding="utf-8"))
    return {s: set(d.get("lines") or []) for s, d in v["sources"].items()}


def split_files(corpus, split):
    return sorted((Path(corpus) / "data" / split).glob("*.jsonl"))


def check_split_access(split, final):
    """Design work reads train and val only; test splits need --final (decision 18)."""
    if split in TEST_SPLITS and not final:
        raise PermissionError(f"{split} is read only with --final")


def iter_rows(corpus, split, sources=None, final=False, with_val_lines=False, limit=None):
    """(source, line index, row) of data/<split>/*.jsonl. For train the val lines of val.json are skipped unless
    with_val_lines; test splits only with final=True. `limit`: at most that many rows per source and per config
    (the language of fineweb2_other and stackv2_edu rows), so a small slice still covers every language."""
    check_split_access(split, final)
    skip = load_val_lines(corpus) if split == "train" and not with_val_lines else {}
    for path in split_files(corpus, split):
        s = path.stem
        if sources and s not in sources:
            continue
        drop = skip.get(s, set())
        n = {}  # rows yielded per config (fineweb2_other, stackv2_edu mix languages in one file)
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i in drop:
                    continue
                row = json.loads(line)
                if limit:
                    sub = sub_of(s, row)
                    if n.get(sub, 0) >= limit:
                        if s not in SUB:
                            break
                        continue
                    n[sub] = n.get(sub, 0) + 1
                yield s, i, row


def sub_of(source, row):
    return row.get("config") if source in SUB else None


def row_texts(source, row, parts=TRAIN_PARTS):
    """[(part, text)] of one row: the `bodies` of an agent row (only `parts`), else the document `text` with part
    `text` or `tool_definition`."""
    if row["kind"] == "chat":
        return [(b["part"], b["text"]) for b in row.get("bodies") or [] if b["part"] in parts]
    return [("tool_definition" if row["kind"] == "tool_definition" else "text", row["text"])]


def domain_of(source, sub, part):
    """Evaluation / mix domain of a text, the rows of corpus v3 stats.md."""
    if source in POLISH:
        return "Polish"
    if source in ENGLISH:
        return "English"
    if source == "fineweb2_other":
        return OTHER_LANGS.get(sub, sub)
    if source == "stackv2_edu":
        return CODE_LANGS.get(sub, sub)
    if part == "tool_definition":
        return "tool definitions"
    return PART_NAMES.get(part)


class RunLog:
    """The JSON log of one run: tokenizers version, corpus bom.json SHA-256, tokenizer SHA-256s, regexes,
    parameters, peak RSS and time (DESIGN.md, Paths)."""

    def __init__(self, name, script, params, corpus=None):
        import importlib.util
        self.t0 = time.time()
        tv = None
        if importlib.util.find_spec("tokenizers"):
            import tokenizers
            tv = tokenizers.__version__
        self.data = {"name": name, "script": script, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "python": platform.python_version(), "tokenizers_version": tv, "params": params,
                     "corpus": str(corpus) if corpus else None,
                     "corpus_bom_sha256": sha256(Path(corpus) / "bom.json") if corpus else None,
                     "tokenizers": {}, "regexes": {}}

    def tokenizer(self, key, path):
        self.data["tokenizers"][key] = {"path": str(path), "sha256": sha256(path)}

    def regex(self, key, value):
        self.data["regexes"][key] = value

    def write(self, path, **extra):
        self.data.update(extra)
        self.data["peak_rss_gb"] = peak_rss_gb()
        self.data["seconds"] = round(time.time() - self.t0, 1)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
        return self.data
