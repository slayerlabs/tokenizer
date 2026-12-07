"""Tokenizer registry for the bench: name -> loader returning a uniform wrapper.

Wrapper API: encode(text)->list[int] (no special tokens added; special-token strings in text stay plain text),
decode(ids)->str, vocab_size, id_to_bytes(id)->bytes, special_ids (control/added ids excluded from vocab stats).

Comparison tokenizer files are downloaded into bench/tokenizers/ (gitignored) at the revisions recorded in
bench/tokenizers.json (first download resolves the revision and records it; later runs reuse it).
Every code/out/*.json is auto-registered as `ours:<stem>`.

usage: python code/bench_registry.py download     # fetch/convert everything, write bench/tokenizers.json
       python code/bench_registry.py list
"""
import hashlib, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKDIR = ROOT / "bench" / "tokenizers"
RECORD = ROOT / "bench" / "tokenizers.json"
OURS = ROOT / "code" / "out"
# workshop repo (github tokenizer repo) checkout; override with TOKLAB=<path>
WORKSHOP = Path(os.environ.get("TOKLAB", ROOT.parent / "tokenizer-lab" / "repo"))

# name -> spec. kind: hf (HF hub file), file (local tokenizer.json), spm (sentencepiece), tiktoken, convert_*
SPECS = {
    "arek_v8": {"kind": "file", "path": "Arek/Slayer/slayer-v8-64k/tokenizer.json", "expect_sha256": "42fd68001620360a229ab58b06ec2036b67ade70b7becacb64643122e3d67ec0"},
    "bielik_v3_apt4": {"kind": "hf", "repo": "speakleash/Bielik-4.5B-v3.0-Instruct-FP8-Dynamic", "file": "tokenizer.json", "note": "speakleash/Bielik-4.5B-v3.0-Instruct is gated (403 for this account); same-org FP8 release ships the same tokenizer"},
    "bielik_11b_v3": {"kind": "hf", "repo": "speakleash/Bielik-11B-v3.0-Instruct", "file": "tokenizer.json"},
    "pllum_12b": {"kind": "hf", "repo": "CYFRAGOVPL/PLLuM-12B-instruct-2412", "file": "tokenizer.json"},
    "pllum_llama_8b": {"kind": "hf", "repo": "CYFRAGOVPL/Llama-PLLuM-8B-instruct-2412", "file": "tokenizer.json"},
    "mistral_nemo_tekken": {"kind": "hf", "repo": "mistralai/Mistral-Nemo-Instruct-2407", "file": "tokenizer.json"},
    "eurollm_9b": {"kind": "hf", "repo": "adamo1139/EuroLLM-9B-Instruct-ungated", "file": "tokenizer.json", "note": "utter-project/EuroLLM-9B-Instruct is gated (403 for this account); ungated mirror"},
    "salamandra_7b": {"kind": "hf", "repo": "BSC-LT/salamandra-7b-instruct", "file": "tokenizer.json"},
    "teuken_7b": {"kind": "spm", "repo": "openGPT-X/Teuken-7B-instruct-research-v0.4", "file": "tokenizer.model"},
    "apertus_8b": {"kind": "hf", "repo": "swiss-ai/Apertus-8B-Instruct-2509", "file": "tokenizer.json"},
    "lfm2": {"kind": "hf", "repo": "LiquidAI/LFM2-1.2B", "file": "tokenizer.json"},
    "llama3": {"kind": "hf", "repo": "unsloth/Llama-3.1-8B-Instruct", "file": "tokenizer.json", "note": "ungated mirror of meta-llama/Llama-3.1-8B-Instruct (gated: manual)"},
    "qwen3": {"kind": "hf", "repo": "Qwen/Qwen3-8B", "file": "tokenizer.json"},
    "gemma3": {"kind": "hf", "repo": "unsloth/gemma-3-4b-it", "file": "tokenizer.json", "note": "ungated mirror of google/gemma-3-4b-it (gated: manual)"},
    "gpt4o_o200k": {"kind": "tiktoken", "encoding": "o200k_base"},
    "slayer1b_1.09_32k": {"kind": "hf", "repo": "SlayerLab/Slayer1B-1.09-Instruct-26.11", "file": "tokenizer.json", "note": "SlayerLab/Slayer1B-1.09 (base) has no tokenizer file; the Instruct release ships it"},
    "ws_ppuzio_dynaword_64k": {"kind": "file", "path": "ppuzio/tokenizers/dynaword-64k-220mb/tokenizer.json",
                               "note": "trained on SlayerLab/polish-dynaword incl. wolne_lektury and dziennik_ustaw: overlaps pl_wolne_lektury/pl_dziennik_ustaw"},
    "ws_maciej_hplt_64k": {"kind": "convert_slayerlabs", "path": "maciej/tokenizers/hplt-pl-64k-pl.json"},
    "ws_arek_64k_v1": {"kind": "convert_model_only", "path": "Arek/64000/slayer-v1.json",
                       "pattern": r" ?[^\W\d]+| ?\d+| ?[^\s\w]+|\s+", "pattern_note": "meta.regex_pretok (exact)"},
    "ws_arek_64k_v2": {"kind": "convert_model_only", "path": "Arek/64000/slayer-v2.json",
                       "pattern": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                       "pattern_note": "reconstructed from meta.pretok: cl100k regex with \\p{N}{1,3} -> \\p{N}+"},
}


def _git_head(repo):
    """Commit of a checkout's HEAD read from .git files (no git command)."""
    g = Path(repo) / ".git"
    head = (g / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    if (g / ref).exists():
        return (g / ref).read_text().strip()
    for line in (g / "packed-refs").read_text().splitlines() if (g / "packed-refs").exists() else []:
        if line.endswith(" " + ref):
            return line.split()[0]
    return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_record():
    return json.loads(RECORD.read_text()) if RECORD.exists() else {}


def save_record(r):
    RECORD.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n")


# ---------------------------------------------------------------- wrappers
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_DECODER = {c: b for b, c in _bytes_to_unicode().items()}
# control ids for the injection test = added/control tokens shaped like markup (<...>, [...], <|...|>), whether flagged
# special or not (Qwen's <tool_call> is not); plain-text added tokens ("\n" in Gemma, "python" in LFM2) are not control
CONTROL = re.compile(r"^(<[^<>\s]{1,64}>|\[[^\[\]\s]{1,64}\]|<\|.{1,64}\|>)$", re.S)


class HFTok:
    kind = "hf"

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.path = str(path)
        self.t = Tokenizer.from_file(self.path)
        self.t.no_truncation()  # some files ship truncation (Bielik APT4: 32768) which would silently cut long docs
        self.t.no_padding()
        self.t.encode_special_tokens = True
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self.bytelevel = "ByteLevel" in json.dumps(cfg.get("decoder")) or "ByteLevel" in json.dumps(cfg.get("pre_tokenizer"))
        self.normalizer = cfg.get("normalizer")
        added = self.t.get_added_tokens_decoder()
        self.special_ids = set(added)  # every added token is excluded from vocab stats
        self.control_ids = {i for i, a in added.items() if CONTROL.match(a.content)}
        self.special_strings = {a.content: i for i, a in added.items() if i in self.control_ids}
        self.vocab_size = self.t.get_vocab_size(with_added_tokens=True)
        self._id2tok = {i: s for s, i in self.t.get_vocab(with_added_tokens=True).items()}

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [e.ids for e in self.t.encode_batch(texts, add_special_tokens=False)]

    def encode_default(self, text):
        """Encoding as most pipelines do by default (special strings in text -> control ids)."""
        self.t.encode_special_tokens = False
        try:
            return self.t.encode(text, add_special_tokens=False).ids
        finally:
            self.t.encode_special_tokens = True

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)

    def normalize(self, text):
        n = self.t.normalizer
        return n.normalize_str(text) if n is not None else text

    def id_to_bytes(self, i):
        s = self._id2tok.get(i)
        if s is None:
            return b""
        if i in self.special_ids:
            return s.encode("utf-8")
        if self.bytelevel:
            try:
                return bytes(BYTE_DECODER[c] for c in s)
            except KeyError:
                return s.encode("utf-8")
        if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            return bytes([int(s[3:5], 16)])
        return s.replace("▁", " ").encode("utf-8")

    def ids(self):
        return sorted(self._id2tok)


class SPMTok:
    kind = "spm"

    def __init__(self, path):
        import sentencepiece as spm
        self.path = str(path)
        self.sp = spm.SentencePieceProcessor(model_file=self.path)
        self.vocab_size = self.sp.get_piece_size()
        from sentencepiece import sentencepiece_model_pb2 as pb
        m = pb.ModelProto()
        m.ParseFromString(Path(path).read_bytes())
        # piece types: 1 NORMAL, 2 UNKNOWN, 3 CONTROL, 4 USER_DEFINED, 5 UNUSED, 6 BYTE
        self.special_ids = {i for i, p in enumerate(m.pieces) if p.type in (2, 3, 4, 5)}
        self.control_ids = {i for i, p in enumerate(m.pieces) if p.type in (2, 3, 4) and CONTROL.match(p.piece)}
        self.special_strings = {self.sp.id_to_piece(i): i for i in self.control_ids}
        self.normalizer = "sentencepiece"

    def encode(self, text):
        return self.sp.encode(text)

    def encode_batch(self, texts):
        return self.sp.encode(texts, num_threads=1)

    encode_default = encode  # sentencepiece always matches user_defined symbols in text

    def decode(self, ids):
        return self.sp.decode(ids)

    def normalize(self, text):
        return self.sp.normalize(text) if hasattr(self.sp, "normalize") else text

    def id_to_bytes(self, i):
        if self.sp.is_byte(i):
            return bytes([int(self.sp.id_to_piece(i)[3:5], 16)])
        return self.sp.id_to_piece(i).replace("▁", " ").encode("utf-8")

    def ids(self):
        return list(range(self.vocab_size))


class TiktokenTok:
    kind = "tiktoken"

    def __init__(self, encoding):
        import tiktoken
        self.path = f"tiktoken:{encoding}"
        self.e = tiktoken.get_encoding(encoding)
        self.vocab_size = self.e.n_vocab
        self.special_strings = dict(self.e._special_tokens)
        self.special_ids = set(self.special_strings.values())
        self.control_ids = self.special_ids
        self.normalizer = None

    def encode(self, text):
        return self.e.encode_ordinary(text)

    def encode_batch(self, texts):
        return [self.e.encode_ordinary(t) for t in texts]

    def encode_default(self, text):
        return self.e.encode(text, allowed_special="all")

    def decode(self, ids):
        return self.e.decode(ids)

    def normalize(self, text):
        return text

    def id_to_bytes(self, i):
        try:
            return self.e.decode_single_token_bytes(i)
        except KeyError:
            return b""

    def ids(self):
        return [i for i in range(self.vocab_size) if self.id_to_bytes(i) or i in self.special_ids]


# ---------------------------------------------------------------- conversion of workshop formats
def _hf_json(vocab, merges, pattern, specials):
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for s, i in specials.items()],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
    }


def convert(spec, src, dst):
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    if spec["kind"] == "convert_slayerlabs":
        id2s = {int(k): v for k, v in d["vocab"].items()}
        vocab = {s: i for i, s in id2s.items()}
        merges = [f"{id2s[a]} {id2s[b]}" for a, b in d["merges"]]
        out = _hf_json(vocab, merges, d["pattern"], d.get("special_tokens", {}))
    else:  # {"meta", "model": {"type": "BPE", "vocab", "merges"}}
        m = d["model"]
        merges = [x if isinstance(x, str) else " ".join(x) for x in m["merges"]]
        out = _hf_json(m["vocab"], merges, spec["pattern"], {})
    dst.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- registry
def ours():
    if not OURS.exists():
        return {}
    return {f"ours:{p.stem}": {"kind": "ours", "path": str(p)} for p in sorted(OURS.glob("*.json")) if not p.stem.endswith("_manifest")}


def all_specs():
    return {**SPECS, **ours()}


def download(names=None):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    TOKDIR.mkdir(parents=True, exist_ok=True)
    rec = load_record()
    for name, spec in SPECS.items():
        if names and name not in names:
            continue
        r = rec.get(name, {})
        r.update({k: v for k, v in spec.items() if k not in ("expect_sha256",)})
        try:
            if spec["kind"] == "hf":
                rev = r.get("revision") or api.model_info(spec["repo"]).sha
                p = hf_hub_download(spec["repo"], spec["file"], revision=rev, local_dir=TOKDIR / name)
                r.update({"revision": rev, "local": str(Path(p).relative_to(ROOT))})
            elif spec["kind"] == "spm":
                rev = r.get("revision") or api.model_info(spec["repo"]).sha
                p = hf_hub_download(spec["repo"], spec["file"], revision=rev, local_dir=TOKDIR / name)
                r.update({"revision": rev, "local": str(Path(p).relative_to(ROOT))})
            elif spec["kind"] == "file":
                p = WORKSHOP / spec["path"]
                r.update({"source": f"workshop:{spec['path']}", "local": str(p)})
            elif spec["kind"].startswith("convert_"):
                src = WORKSHOP / spec["path"]
                p = TOKDIR / name / "tokenizer.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                convert(spec, src, p)
                r.update({"source": f"workshop:{spec['path']}", "source_sha256": sha256(src), "local": str(p.relative_to(ROOT)),
                          "converted": "HF tokenizer.json: Split(regex, Isolated) + ByteLevel(use_regex=False), ByteLevel decoder"})
            elif spec["kind"] == "tiktoken":
                import tiktoken
                tiktoken.get_encoding(spec["encoding"])
                r.update({"tiktoken_version": tiktoken.__version__, "local": f"tiktoken:{spec['encoding']}"})
                p = None
            if p is not None:
                r["sha256"] = sha256(p)
                if spec.get("expect_sha256") and r["sha256"] != spec["expect_sha256"]:
                    raise ValueError(f"sha256 mismatch {r['sha256']} != {spec['expect_sha256']}")
            if r.get("source", "").startswith("workshop:"):
                r["workshop_repo"] = str(WORKSHOP)
                r["workshop_commit"] = _git_head(WORKSHOP)
            r["status"] = "ok"
            r.pop("reason", None)
            load(name, r)  # must load
        except Exception as e:
            r.update({"status": "skipped", "reason": f"{type(e).__name__}: {str(e)[:300]}"})
        rec[name] = r
        print(name, r["status"], r.get("reason", r.get("revision", r.get("local"))), flush=True)
    for name, spec in ours().items():
        rec[name] = {"kind": "ours", "local": str(Path(spec["path"]).relative_to(ROOT)), "sha256": sha256(spec["path"]), "status": "ok"}
    save_record(rec)


def available():
    rec = load_record()
    names = [n for n, r in rec.items() if r.get("status") == "ok" and not n.startswith("ours:")]
    return names + list(ours())


def load(name, r=None):
    if name.startswith("ours:"):
        return HFTok(all_specs()[name]["path"])
    r = r or load_record()[name]
    loc = r["local"]
    if loc.startswith("tiktoken:"):
        return TiktokenTok(loc.split(":", 1)[1])
    p = Path(loc) if Path(loc).is_absolute() else ROOT / loc
    return SPMTok(p) if r["kind"] == "spm" else HFTok(p)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "download":
        download(sys.argv[2:] or None)
    else:
        for n in available():
            t = load(n)
            print(n, t.vocab_size, t.kind)
